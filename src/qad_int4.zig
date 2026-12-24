//! Production Metal 4 engine for Meta QAD INT4 (`fractional_q4_gs256`, 4.125 bpw exact).
//!
//! Wire format:
//! - `weight_packed`: `uint8   [N, K/2]`   (unsigned `uint4 [0..15]`, low nibble = even col, high nibble = odd col)
//! - `weight_scale`:  `float16 [N, K/256]` (FP16 per-group scale)
//! - `weight_offset`: `float16 [N, K/256]` (FP16 fractional zero-point)
//! - Exact dequant:   `w = (float(q) + float(weight_offset)) * float(weight_scale)`
//! - Shapes: `K % 256 == 0` and any `N >= 1` (optimized for `N % 64 == 0`, e.g. `vocab_size = 202,048`).
//!
//! All 11 kernels resolve exclusively to precompiled functions in `sushi.metallib`
//! (`src/kernels/qad_int4_msl.zig`, registered in `src/tensor/metallib_shared.zig`) — zero runtime Metal compilation.

const std = @import("std");
const api = @import("tensor/api.zig");
const nax_gate = @import("nax_gate.zig");
const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

pub const Arr = api.Arr;
pub const Stream = api.Stream;
pub const Dtype = api.Dtype;

const qad_root = @This();

pub const GROUP_SIZE: usize = 256;

pub const ActMode = enum {
    /// Dynamic per-token symmetric INT8 activations (matches Meta QAD training exact).
    w4a8,
    /// Native 16-bit activations (zero activation quantization, e.g. DFlash-2 INT4 assistant).
    w4a16,
    /// W4A16 on decode/verify (`M < 32` or non-NAX), strict W4A8 NAX on prefill (`M >= 32`).
    hybrid,
};

pub const Weight = struct {
    weight_packed: Arr,
    weight_scale: Arr,
    weight_offset: Arr,
    n: usize,
    k: usize,

    pub fn init(weight_packed: Arr, weight_scale: Arr, weight_offset: Arr) !Weight {
        if (weight_packed.ctx == null or weight_scale.ctx == null or weight_offset.ctx == null) {
            return error.InvalidQadWeight;
        }
        if (api.dtype(weight_packed) != .uint8) return error.InvalidQadWeightDtype;
        if (api.dtype(weight_scale) != .float16 or api.dtype(weight_offset) != .float16) {
            return error.InvalidQadScaleDtype;
        }
        var wb: [8]c_int = undefined;
        var sb: [8]c_int = undefined;
        var ob: [8]c_int = undefined;
        const wsh = try readShape(weight_packed, &wb);
        const ssh = try readShape(weight_scale, &sb);
        const osh = try readShape(weight_offset, &ob);
        if (wsh.len != 2 or ssh.len != 2 or osh.len != 2) return error.InvalidQadShape;
        if (wsh[0] <= 0 or wsh[1] <= 0) return error.InvalidQadShape;
        const n: usize = @intCast(wsh[0]);
        const k_half: usize = @intCast(wsh[1]);
        const k: usize = std.math.mul(usize, k_half, 2) catch return error.ShapeOverflow;
        if (k % GROUP_SIZE != 0) return error.InvalidQadShape;
        const kg: usize = k / GROUP_SIZE;
        if (ssh[0] != wsh[0] or osh[0] != wsh[0] or ssh[1] <= 0 or osh[1] <= 0) return error.InvalidQadScaleShape;
        if (@as(usize, @intCast(ssh[1])) != kg or @as(usize, @intCast(osh[1])) != kg) {
            return error.InvalidQadScaleShape;
        }
        return .{
            .weight_packed = weight_packed,
            .weight_scale = weight_scale,
            .weight_offset = weight_offset,
            .n = n,
            .k = k,
        };
    }

    pub fn deinit(self: *Weight) void {
        api.free(self.weight_packed);
        api.free(self.weight_scale);
        api.free(self.weight_offset);
        self.weight_packed = api.none;
        self.weight_scale = api.none;
        self.weight_offset = api.none;
        self.n = 0;
        self.k = 0;
    }

    pub fn rows(self: Weight) usize {
        return self.n;
    }

    pub fn cols(self: Weight) usize {
        return self.k;
    }

    pub fn byteSize(self: Weight) usize {
        return qad_root.byteSize(self.n, self.k);
    }
};

pub const QuantizedAct = struct {
    xq: Arr,
    xs: Arr,
    xsum: Arr,
    rows: c_int,
    rpad: c_int,
    k: c_int,

    pub fn deinit(self: *QuantizedAct) void {
        api.free(self.xq);
        api.free(self.xs);
        api.free(self.xsum);
        self.xq = api.none;
        self.xs = api.none;
        self.xsum = api.none;
        self.rows = 0;
        self.rpad = 0;
        self.k = 0;
    }
};

/// Exact static D97 billing bytes for a `fractional_q4_gs256` weight (`4.125 bpw`):
/// `N * (K/2) + 2 * N * (K/256) * sizeof(f16)`.
pub fn byteSize(n: usize, k: usize) usize {
    const packed_bytes = n * (k / 2);
    const meta_bytes = 2 * n * (k / GROUP_SIZE) * @sizeOf(f16);
    return packed_bytes + meta_bytes;
}

// ── Cached Precompiled Kernel Definitions (zero MSL strings linked at runtime) ──

var k_quant_a8: ?api.Kernel = null;
var k_gemv_m1_nr2: ?api.Kernel = null;
var k_gemv_m1_splitk: ?api.Kernel = null;
var k_gemv_w4a8_m1_nr4: ?api.Kernel = null;
var k_nax_kpar_f16_bn16: ?api.Kernel = null;
var k_nax_kpar_f16_bn32: ?api.Kernel = null;
var k_nax_kpar_i8_bn32: ?api.Kernel = null;
var k_prefill_w4a8_64x64: ?api.Kernel = null;
var k_prefill_w4a16_128x64: ?api.Kernel = null;
var k_smat_w4a16: ?api.Kernel = null;
var k_embed_gather: ?api.Kernel = null;

fn getKernel(
    slot: *?api.Kernel,
    name: []const u8,
    ins: []const []const u8,
    outs: []const []const u8,
    shape_hint: []const u8,
) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, ins, outs, shape_hint, "", true, false);
    slot.* = k;
    return k;
}

fn isSupportedFloat(dt: Dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn readShape(a: Arr, buf: *[8]c_int) ![]const c_int {
    const sh = api.getShape(a);
    if (sh.len == 0 or sh.len > 8) return error.InvalidQadShape;
    @memcpy(buf[0..sh.len], sh);
    return buf[0..sh.len];
}

fn flattenRows(x: Arr, expected_k: ?usize) !struct { x2: Arr, rows: c_int, k: c_int, xsh: [8]c_int, ndim: usize } {
    if (x.ctx == null) return error.InvalidInput;
    const dt = api.dtype(x);
    if (!isSupportedFloat(dt)) return error.UnsupportedDtype;
    var xsh: [8]c_int = @splat(0);
    const sh = try readShape(x, &xsh);
    if (sh.len < 2) return error.InvalidQadShape;
    const k_c = sh[sh.len - 1];
    if (k_c <= 0 or @mod(k_c, @as(c_int, GROUP_SIZE)) != 0) return error.InvalidQadShape;
    if (expected_k) |ek| {
        if (@as(usize, @intCast(k_c)) != ek) return error.QadKDimMismatch;
    }
    const rows_usize = api.size(x) / @as(usize, @intCast(k_c));
    if (rows_usize == 0) return error.InvalidQadShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;
    const xc = try api.contiguous(x);
    defer api.free(xc);
    const x2 = if (sh.len == 2) try api.retain(xc) else try api.reshape(xc, &.{ rows, k_c });
    return .{ .x2 = x2, .rows = rows, .k = k_c, .xsh = xsh, .ndim = sh.len };
}

fn reshapeToLeading(y2: Arr, xsh: []const c_int, n: c_int) !Arr {
    if (xsh.len == 2) return y2;
    defer api.free(y2);
    var out_sh: [8]c_int = undefined;
    @memcpy(out_sh[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_sh[xsh.len - 1] = n;
    return api.reshape(y2, out_sh[0..xsh.len]);
}

fn ceilDiv(a: i64, b: i64) i64 {
    return @divTrunc(a + b - 1, b);
}

fn padRowsForW4A8(rows: c_int) !c_int {
    const pad_unit: i64 = if (rows >= 32) 64 else 16;
    return std.math.cast(c_int, ceilDiv(@as(i64, rows), pad_unit) * pad_unit) orelse return error.ShapeOverflow;
}

// ── Public API ──

/// Dynamic per-token symmetric INT8 quantization + per-256 `xsum` (exact Meta QAD formula).
/// Accepts `[..., M, K]` in `bfloat16`/`float16`/`float32` (`K % 256 == 0`).
pub fn quantizeAct(_: Stream, x: Arr) !QuantizedAct {
    const flat = try flattenRows(x, null);
    defer api.free(flat.x2);
    return quantizeAct2D(flat.x2, flat.rows, flat.k);
}

fn quantizeAct2D(x2: Arr, rows: c_int, k: c_int) !QuantizedAct {
    const dt = api.dtype(x2);
    const rpad = try padRowsForW4A8(rows);
    const kg: c_int = @divExact(k, @as(c_int, GROUP_SIZE));

    var cfg: api.KernelConfig = .{
        .grid = .{ 256, rpad, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ rpad, k }, .int8);
    try cfg.addOutput(&.{rpad}, .float16);
    try cfg.addOutput(&.{ rpad, kg }, .float32);
    try cfg.addTemplate("T", .{ .dtype = dt });

    const mk = try getKernel(
        &k_quant_a8,
        "sushi_qad_quant_a8_per_tok",
        &.{"x"},
        &.{ "xq", "xs", "xsum" },
        "x_shape",
    );
    const outs = try api.launch3(mk, &.{x2}, &cfg);
    return .{
        .xq = outs[0],
        .xs = outs[1],
        .xsum = outs[2],
        .rows = rows,
        .rpad = rpad,
        .k = k,
    };
}

// ── Individual Kernel Launchers ──

fn launchGemvM1Nr2(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 8) * 128) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_nr2,
        "sushi_qad_gemv_m1_nr2",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchGemvM1SplitK(x2: Arr, w: Weight, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 4) * 256) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, 1, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ 1, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_splitk,
        "sushi_qad_gemv_m1_splitk",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchGemvW4A8M1Nr4(qa: QuantizedAct, w: Weight, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 16) * 128) orelse return error.ShapeOverflow;
    const m_arr = try api.newInt(qa.rows);
    defer api.free(m_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, qa.rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ qa.rows, n_c }, out_dtype);
    const mk = try getKernel(
        &k_gemv_w4a8_m1_nr4,
        "sushi_qad_gemv_w4a8_m1_nr4",
        &.{ "xq", "xs", "w_pk", "w_sc", "w_off", "M_size" },
        &.{"y"},
        "xq_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ qa.xq, qa.xs, w.weight_packed, w.weight_scale, w.weight_offset, m_arr }, &cfg);
}

fn launchNaxKparF16(x2: Arr, w: Weight, rows: c_int, comptime bn: i64, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), bn) * 256) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 32)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const slot = if (bn == 16) &k_nax_kpar_f16_bn16 else &k_nax_kpar_f16_bn32;
    const kname = if (bn == 16) "sushi_qad_nax_kpar_f16_bn16" else "sushi_qad_nax_kpar_f16_bn32";
    const mk = try getKernel(slot, kname, &.{ "x", "w_pk", "w_sc", "w_off" }, &.{"y"}, "x_shape w_pk_shape");
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchNaxKparI8Bn32(qa: QuantizedAct, w: Weight, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 32) * 256) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, qa.rows), 32)) orelse return error.ShapeOverflow;
    const m_arr = try api.newInt(qa.rows);
    defer api.free(m_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ qa.rows, n_c }, out_dtype);
    const mk = try getKernel(
        &k_nax_kpar_i8_bn32,
        "sushi_qad_nax_kpar_i8_bn32",
        &.{ "xq", "xs", "xsum", "w_pk", "w_sc", "w_off", "M_size" },
        &.{"y"},
        "xq_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ qa.xq, qa.xs, qa.xsum, w.weight_packed, w.weight_scale, w.weight_offset, m_arr }, &cfg);
}

fn launchPrefillW4A8(qa: QuantizedAct, w: Weight, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 64) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, qa.rows), 64)) orelse return error.ShapeOverflow;
    const m_arr = try api.newInt(qa.rows);
    defer api.free(m_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ qa.rows, n_c }, out_dtype);
    const mk = try getKernel(
        &k_prefill_w4a8_64x64,
        "sushi_qad_prefill_w4a8_64x64_16x64",
        &.{ "xq", "xs", "xsum", "w_pk", "w_sc", "w_off", "M_size" },
        &.{"y"},
        "xq_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ qa.xq, qa.xs, qa.xsum, w.weight_packed, w.weight_scale, w.weight_offset, m_arr }, &cfg);
}

fn launchPrefillW4A16(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 64) * 256) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 128)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_prefill_w4a16_128x64,
        "sushi_qad_prefill_w4a16_f16_128x64",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchSmatW4A16(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 64) * 256) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 64)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_smat_w4a16,
        "sushi_qad_smat_w4a16",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn usesW4A8(mode: ActMode, rows: c_int, nax: bool) bool {
    return switch (mode) {
        .w4a8 => true,
        .w4a16 => false,
        .hybrid => nax and rows >= 32,
    };
}

fn dispatchW4A8Core(qa: QuantizedAct, w: Weight, out_dtype: Dtype, nax: bool) !Arr {
    if (qa.rows == 1 or !nax) {
        return launchGemvW4A8M1Nr4(qa, w, out_dtype);
    }
    if (qa.rows <= 32) {
        return launchNaxKparI8Bn32(qa, w, out_dtype);
    }
    return launchPrefillW4A8(qa, w, out_dtype);
}

fn dispatchW4A16Core(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype, nax: bool) !Arr {
    const dt = api.dtype(x2);
    if (rows == 1) {
        if (w.n <= 2048 and w.k >= 2048) {
            return launchGemvM1SplitK(x2, w, out_dtype);
        }
        return launchGemvM1Nr2(x2, w, 1, out_dtype);
    }
    if (!nax or dt == .float32) {
        if (rows <= 4) return launchGemvM1Nr2(x2, w, rows, out_dtype);
        return launchSmatW4A16(x2, w, rows, out_dtype);
    }
    if (rows <= 32) {
        if (rows <= 16 and w.n <= 2048) return launchNaxKparF16(x2, w, rows, 16, out_dtype);
        return launchNaxKparF16(x2, w, rows, 32, out_dtype);
    }
    return launchPrefillW4A16(x2, w, rows, out_dtype);
}

/// Auto-dispatched QAD INT4 matrix multiply (`x @ W^T`):
/// - `M=1`: GEMV (`m1_nr2` / `m1_splitk` / `w4a8_m1_nr4`)
/// - `M=2..32`: NAX-KPar (`f16_bn16` / `f16_bn32` / `i8_bn32`)
/// - `M>=33` (and `M>=32` on hybrid/w4a8 prefill): NAX prefill (`w4a8_64x64_16x64` / `w4a16_f16_128x64`)
/// - M1–M4 non-NAX: `qad_smat_w4a16` (`6,144 B` TG SRAM) / `qad_gemv_*`
pub fn matmul(_: Stream, x: Arr, w: Weight, mode: ActMode, out_dtype_opt: ?Dtype) !Arr {
    const flat = try flattenRows(x, w.k);
    defer api.free(flat.x2);
    const out_dtype = out_dtype_opt orelse api.dtype(flat.x2);
    if (!isSupportedFloat(out_dtype)) return error.UnsupportedDtype;
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const nax = nax_gate.verifyQmmNaxAvailable();

    const y2 = if (usesW4A8(mode, flat.rows, nax)) blk: {
        var qa = try quantizeAct2D(flat.x2, flat.rows, flat.k);
        defer qa.deinit();
        break :blk try dispatchW4A8Core(qa, w, out_dtype, nax);
    } else try dispatchW4A16Core(flat.x2, w, flat.rows, out_dtype, nax);

    return reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
}

/// Projects an already-quantized activation `qa` against `w`, reshaping output to `x_shape[..-1] ++ [N]`.
pub fn matmulPreQuant(_: Stream, qa: QuantizedAct, x_shape: []const c_int, w: Weight, out_dtype: Dtype) !Arr {
    if (!isSupportedFloat(out_dtype)) return error.UnsupportedDtype;
    if (qa.rows <= 0 or qa.rpad < qa.rows or @as(usize, @intCast(qa.k)) != w.k) {
        return error.InvalidQuantizedActivation;
    }
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const nax = nax_gate.verifyQmmNaxAvailable();
    const y2 = try dispatchW4A8Core(qa, w, out_dtype, nax);
    return reshapeToLeading(y2, x_shape, n_c);
}

/// Shared-input QAD INT4 projections: quantizes `x` ONCE across N sibling projections (e.g. `[q, gate, k, v]` or `[gate, up]`).
pub fn matmulShared(
    _: Stream,
    x: Arr,
    weights: []const Weight,
    outs: []Arr,
    mode: ActMode,
    out_dtype_opt: ?Dtype,
) !void {
    if (outs.len < weights.len) return error.InvalidSharedArgs;
    if (weights.len == 0) return;

    const flat = try flattenRows(x, weights[0].k);
    defer api.free(flat.x2);
    for (weights[1..]) |w| {
        if (w.k != @as(usize, @intCast(flat.k))) return error.QadKDimMismatch;
    }
    const out_dtype = out_dtype_opt orelse api.dtype(flat.x2);
    if (!isSupportedFloat(out_dtype)) return error.UnsupportedDtype;
    const nax = nax_gate.verifyQmmNaxAvailable();

    @memset(outs[0..weights.len], api.none);
    errdefer for (outs[0..weights.len]) |*a| {
        api.free(a.*);
        a.* = api.none;
    };

    if (usesW4A8(mode, flat.rows, nax)) {
        var qa = try quantizeAct2D(flat.x2, flat.rows, flat.k);
        defer qa.deinit();
        for (weights, 0..) |w, i| {
            const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
            const y2 = try dispatchW4A8Core(qa, w, out_dtype, nax);
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }

    for (weights, 0..) |w, i| {
        const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
        const y2 = try dispatchW4A16Core(flat.x2, w, flat.rows, out_dtype, nax);
        outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
    }
}

/// Raw un-normed BF16 embedding gather-dequant for `embed_tokens`.
/// Accepts 1D `[T]` (or arbitrary `[...]` token IDs) in `uint32` or `int32`; out-of-range IDs yield zero rows.
/// Returns `[..., K]` in `bfloat16`.
pub fn embedGather(_: Stream, w: Weight, token_ids: Arr) !Arr {
    if (token_ids.ctx == null) return error.InvalidInput;
    const id_dt = api.dtype(token_ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;
    var ib: [8]c_int = @splat(0);
    const ish = try readShape(token_ids, &ib);
    const total_toks = api.size(token_ids);
    if (total_toks == 0) return error.InvalidQadShape;
    const t_c: c_int = std.math.cast(c_int, total_toks) orelse return error.ShapeOverflow;
    const k_c: c_int = std.math.cast(c_int, w.k) orelse return error.ShapeOverflow;

    const idsc = try api.contiguous(token_ids);
    defer api.free(idsc);
    const ids1 = if (ish.len == 1) try api.retain(idsc) else try api.reshape(idsc, &.{t_c});
    defer api.free(ids1);

    const gx: c_int = @divExact(k_c, 8);
    const tg_x: c_int = @min(gx, @as(c_int, 256));

    var cfg: api.KernelConfig = .{
        .grid = .{ gx, t_c, 1 },
        .group = .{ tg_x, 1, 1 },
    };
    try cfg.addOutput(&.{ t_c, k_c }, .bfloat16);
    try cfg.addTemplate("IT", .{ .dtype = id_dt });

    const mk = try getKernel(
        &k_embed_gather,
        "sushi_qad_embed_gather",
        &.{ "w_pk", "w_sc", "w_off", "ids" },
        &.{"y"},
        "w_pk_shape ids_shape",
    );
    const y2 = try api.launch1(mk, &.{ w.weight_packed, w.weight_scale, w.weight_offset, ids1 }, &cfg);
    if (ish.len == 1) return y2;
    defer api.free(y2);
    var out_sh: [8]c_int = undefined;
    if (ish.len + 1 > 8) return error.InvalidQadShape;
    @memcpy(out_sh[0..ish.len], ish);
    out_sh[ish.len] = k_c;
    return api.reshape(y2, out_sh[0 .. ish.len + 1]);
}

// ── Unit Tests & Exact CPU FP64 Reference Oracle ──

const CpuQadWeight = struct {
    w: Weight,
    w_pk: []u8,
    w_sc: []f16,
    w_off: []f16,

    fn deinit(self: *CpuQadWeight, al: std.mem.Allocator) void {
        self.w.deinit();
        al.free(self.w_pk);
        al.free(self.w_sc);
        al.free(self.w_off);
    }
};

fn makeSyntheticQadWeight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !CpuQadWeight {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const k_half = k / 2;
    const kg = k / GROUP_SIZE;

    const w_pk = try al.alloc(u8, n * k_half);
    errdefer al.free(w_pk);
    for (w_pk) |*b| b.* = rnd.int(u8);

    const w_sc = try al.alloc(f16, n * kg);
    errdefer al.free(w_sc);
    for (w_sc) |*v| v.* = @floatCast(0.004 + rnd.float(f32) * 0.02);

    const w_off = try al.alloc(f16, n * kg);
    errdefer al.free(w_off);
    for (w_off) |*v| v.* = @floatCast(-8.0 + (rnd.float(f32) * 2.0 - 1.0) * 1.5);

    const pk_arr = try api.newData(w_pk.ptr, &.{ @intCast(n), @intCast(k_half) }, .uint8);
    errdefer api.free(pk_arr);
    const sc_arr = try api.newData(w_sc.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(sc_arr);
    const off_arr = try api.newData(w_off.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(off_arr);

    const w = try Weight.init(pk_arr, sc_arr, off_arr);
    return .{ .w = w, .w_pk = w_pk, .w_sc = w_sc, .w_off = w_off };
}

fn roundToDtypeF32(v: f32, dt: Dtype) f32 {
    return switch (dt) {
        .float16 => @floatCast(@as(f16, @floatCast(v))),
        .bfloat16 => blk: {
            const bits: u32 = @bitCast(v);
            const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            break :blk @bitCast(@as(u32, bf) << 16);
        },
        else => v,
    };
}

fn makeSyntheticAct(al: std.mem.Allocator, shape: []const c_int, dt: Dtype, seed: u64) !struct { arr: Arr, host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const host = try al.alloc(f32, count);
    errdefer al.free(host);
    for (host) |*v| v.* = roundToDtypeF32((rnd.float(f32) * 2.0 - 1.0) * 0.5, dt);
    const f32_arr = try api.newData(host.ptr, shape, .float32);
    defer api.free(f32_arr);
    const arr = if (dt == .float32) try api.retain(f32_arr) else try api.astype(f32_arr, dt);
    return .{ .arr = arr, .host = host };
}

fn cpuRint(x: f32) f32 {
    const rem2 = @rem(x, 2.0);
    return @round(x - rem2) + blk: {
        if (rem2 == 0.5 or rem2 == -0.5) break :blk 0.0;
        if (rem2 == 1.5) break :blk 2.0;
        if (rem2 == -1.5) break :blk -2.0;
        break :blk @round(rem2);
    };
}

fn cpuRefQadFp64(
    al: std.mem.Allocator,
    x_host: []const f32,
    wt: CpuQadWeight,
    m: usize,
    w4a8: bool,
    round_w_bf16: bool,
) ![]f64 {
    const n = wt.w.n;
    const k = wt.w.k;
    const k_half = k / 2;
    const kg = k / GROUP_SIZE;
    const out = try al.alloc(f64, m * n);
    errdefer al.free(out);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);

    for (0..m) |row| {
        const xr = x_host[row * k .. (row + 1) * k];
        var tok_scale: f64 = 1.0;
        if (w4a8) {
            var amax: f32 = 0.0;
            for (xr) |v| amax = @max(amax, @abs(v));
            const sh: f16 = if (amax > 0.0) @floatCast(@max(amax / 127.0, 5.960464477539063e-8)) else 0.0;
            const sf: f32 = @floatCast(sh);
            tok_scale = @floatCast(sf);
            const inv_s: f32 = if (sf > 0.0) 1.0 / sf else 0.0;
            for (xr, 0..) |v, idx| {
                xq[idx] = @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0));
            }
        }
        for (0..n) |col| {
            var acc: f64 = 0.0;
            for (0..kg) |g| {
                const s: f64 = @floatCast(wt.w_sc[col * kg + g]);
                const o: f64 = @floatCast(wt.w_off[col * kg + g]);
                const pk_row = wt.w_pk[col * k_half + g * 128 ..][0..128];
                if (w4a8) {
                    var idot: i64 = 0;
                    var isum: i64 = 0;
                    for (0..128) |bi| {
                        const byte = pk_row[bi];
                        const q0: i64 = byte & 0x0F;
                        const q1: i64 = byte >> 4;
                        const x0: i64 = xq[g * 256 + bi * 2];
                        const x1: i64 = xq[g * 256 + bi * 2 + 1];
                        idot += q0 * x0 + q1 * x1;
                        isum += x0 + x1;
                    }
                    acc += (@as(f64, @floatFromInt(idot)) + o * @as(f64, @floatFromInt(isum))) * s;
                } else {
                    var gacc: f64 = 0.0;
                    for (0..128) |bi| {
                        const byte = pk_row[bi];
                        const w0_raw: f64 = (@as(f64, @floatFromInt(byte & 0x0F)) + o) * s;
                        const w1_raw: f64 = (@as(f64, @floatFromInt(byte >> 4)) + o) * s;
                        const w0: f64 = if (round_w_bf16) @as(f64, roundToDtypeF32(@floatCast(w0_raw), .bfloat16)) else w0_raw;
                        const w1: f64 = if (round_w_bf16) @as(f64, roundToDtypeF32(@floatCast(w1_raw), .bfloat16)) else w1_raw;
                        gacc += w0 * @as(f64, xr[g * 256 + bi * 2]) + w1 * @as(f64, xr[g * 256 + bi * 2 + 1]);
                    }
                    acc += gacc;
                }
            }
            out[row * n + col] = acc * tok_scale;
        }
    }
    return out;
}

const Metrics = struct { rmse: f64, cossim: f64 };

fn evalMetrics(al: std.mem.Allocator, got_arr: Arr, ref: []const f64) !Metrics {
    const f32_arr = if (api.dtype(got_arr) == .float32) try api.retain(got_arr) else try api.astype(got_arr, .float32);
    defer api.free(f32_arr);
    const got = try api.data(f32, f32_arr);
    try testing.expectEqual(ref.len, got.len);
    var sq_err: f64 = 0.0;
    var dot: f64 = 0.0;
    var n_g: f64 = 0.0;
    var n_r: f64 = 0.0;
    for (got, ref) |g, r| {
        const gf: f64 = g;
        const d = gf - r;
        sq_err += d * d;
        dot += gf * r;
        n_g += gf * gf;
        n_r += r * r;
    }
    const rmse = @sqrt(sq_err / @as(f64, @floatFromInt(ref.len)));
    const denom = @sqrt(n_g) * @sqrt(n_r);
    const cossim = if (denom > 0.0) dot / denom else 1.0;
    _ = al;
    return .{ .rmse = rmse, .cossim = cossim };
}

test "qad_int4: host byteSize exact 4.125 bpw and Weight validation" {
    // 4.125 bpw = 33/8 bits per weight = 33/64 bytes per weight.
    // 202048 x 4096 (Glimmer vocab_size, N % 64 == 0, N % 128 != 0):
    try testing.expectEqual(@as(usize, 202048 * 2048 + 2 * 202048 * 16 * 2), byteSize(202048, 4096));
    try testing.expectEqual(@as(usize, 4096 * 4096 * 33 / 64), byteSize(4096, 4096));
    try expectError(error.InvalidQadWeight, Weight.init(api.none, api.none, api.none));
}

test "qad_int4: all 11 GPU kernels parity vs CPU FP64 across M=1,4,8,16,32,128 and N=256,320" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const k: usize = 1024;
    for ([_]usize{ 256, 320 }) |n| {
        var wt = try makeSyntheticQadWeight(al, n, k, 0xA100 + n);
        defer wt.deinit(al);

        // 1. Direct verification of every M=1 GEMV kernel (nr2, splitk, w4a8_m1_nr4).
        {
            const act = try makeSyntheticAct(al, &.{ 1, @intCast(k) }, .float16, 0xB100 + n);
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            const ref16 = try cpuRefQadFp64(al, act.host, wt, 1, false, false);
            defer al.free(ref16);
            const ref8 = try cpuRefQadFp64(al, act.host, wt, 1, true, false);
            defer al.free(ref8);

            const y_nr2 = try launchGemvM1Nr2(act.arr, wt.w, 1, .float16);
            defer api.free(y_nr2);
            const m_nr2 = try evalMetrics(al, y_nr2, ref16);
            try testing.expect(m_nr2.rmse < 5.0e-4 and m_nr2.cossim >= 0.999999);

            const y_sk = try launchGemvM1SplitK(act.arr, wt.w, .float16);
            defer api.free(y_sk);
            const m_sk = try evalMetrics(al, y_sk, ref16);
            try testing.expect(m_sk.rmse < 5.0e-4 and m_sk.cossim >= 0.999999);

            var qa = try quantizeAct(s, act.arr);
            defer qa.deinit();
            const y_a8 = try launchGemvW4A8M1Nr4(qa, wt.w, .float16);
            defer api.free(y_a8);
            const m_a8 = try evalMetrics(al, y_a8, ref8);
            try testing.expect(m_a8.rmse < 5.0e-4 and m_a8.cossim >= 0.999999);
        }

        // 2. Auto-dispatched matmul across M=1,4,8,16,32,128 for w4a8, w4a16, hybrid (f16 -> f16 and bf16 -> f32).
        for ([_]usize{ 1, 4, 8, 16, 32, 128 }) |m| {
            const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .float16, 0xC100 + n * 13 + m);
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            const ref16 = try cpuRefQadFp64(al, act.host, wt, m, false, false);
            defer al.free(ref16);
            const ref8 = try cpuRefQadFp64(al, act.host, wt, m, true, false);
            defer al.free(ref8);

            const y_a8 = try matmul(s, act.arr, wt.w, .w4a8, .float16);
            defer api.free(y_a8);
            const ma8 = try evalMetrics(al, y_a8, ref8);
            try testing.expect(ma8.rmse < 5.0e-4 and ma8.cossim >= 0.999999);

            const y_a16 = try matmul(s, act.arr, wt.w, .w4a16, .float16);
            defer api.free(y_a16);
            const ma16 = try evalMetrics(al, y_a16, ref16);
            try testing.expect(ma16.rmse < 5.0e-4 and ma16.cossim >= 0.999999);

            const y_hyb = try matmul(s, act.arr, wt.w, .hybrid, .float32);
            defer api.free(y_hyb);
            const expect_w4a8 = usesW4A8(.hybrid, @intCast(m), nax_gate.verifyQmmNaxAvailable());
            const mhyb = try evalMetrics(al, y_hyb, if (expect_w4a8) ref8 else ref16);
            try testing.expect(mhyb.rmse < 5.0e-4 and mhyb.cossim >= 0.999999);
        }

        // 3. Explicit NAX-KPar bn16/bn32 (f16 + bf16) and prefill W4A16 (including unaligned M=37 tail!).
        if (nax_gate.verifyQmmNaxAvailable()) {
            const act37 = try makeSyntheticAct(al, &.{ 37, @intCast(k) }, .float16, 0xD100 + n);
            defer {
                api.free(act37.arr);
                al.free(act37.host);
            }
            const ref37 = try cpuRefQadFp64(al, act37.host, wt, 37, false, false);
            defer al.free(ref37);
            const y_pf16 = try launchPrefillW4A16(act37.arr, wt.w, 37, .float16);
            defer api.free(y_pf16);
            const m_pf16 = try evalMetrics(al, y_pf16, ref37);
            try testing.expect(m_pf16.rmse < 5.0e-4 and m_pf16.cossim >= 0.999999);

            const act8_f16 = try makeSyntheticAct(al, &.{ 8, @intCast(k) }, .float16, 0xD180 + n);
            defer {
                api.free(act8_f16.arr);
                al.free(act8_f16.host);
            }
            const ref8_f16 = try cpuRefQadFp64(al, act8_f16.host, wt, 8, false, false);
            defer al.free(ref8_f16);
            const y_bn16_f = try launchNaxKparF16(act8_f16.arr, wt.w, 8, 16, .float32);
            defer api.free(y_bn16_f);
            const m_bn16_f = try evalMetrics(al, y_bn16_f, ref8_f16);
            try testing.expect(m_bn16_f.rmse < 5.0e-4 and m_bn16_f.cossim >= 0.999999);
            const y_bn32_f = try launchNaxKparF16(act8_f16.arr, wt.w, 8, 32, .float32);
            defer api.free(y_bn32_f);
            const m_bn32_f = try evalMetrics(al, y_bn32_f, ref8_f16);
            try testing.expect(m_bn32_f.rmse < 5.0e-4 and m_bn32_f.cossim >= 0.999999);

            const act8_bf = try makeSyntheticAct(al, &.{ 8, @intCast(k) }, .bfloat16, 0xD200 + n);
            defer {
                api.free(act8_bf.arr);
                al.free(act8_bf.host);
            }
            const ref8_bf = try cpuRefQadFp64(al, act8_bf.host, wt, 8, false, true);
            defer al.free(ref8_bf);
            const y_bn16 = try launchNaxKparF16(act8_bf.arr, wt.w, 8, 16, .float32);
            defer api.free(y_bn16);
            const m_bn16 = try evalMetrics(al, y_bn16, ref8_bf);
            try testing.expect(m_bn16.rmse < 5.0e-4 and m_bn16.cossim >= 0.999999);
            const y_bn32 = try launchNaxKparF16(act8_bf.arr, wt.w, 8, 32, .float32);
            defer api.free(y_bn32);
            const m_bn32 = try evalMetrics(al, y_bn32, ref8_bf);
            try testing.expect(m_bn32.rmse < 5.0e-4 and m_bn32.cossim >= 0.999999);

            const act37_bf = try makeSyntheticAct(al, &.{ 37, @intCast(k) }, .bfloat16, 0xD300 + n);
            defer {
                api.free(act37_bf.arr);
                al.free(act37_bf.host);
            }
            const ref37_bf = try cpuRefQadFp64(al, act37_bf.host, wt, 37, false, true);
            defer al.free(ref37_bf);
            const y_pf_bf = try launchPrefillW4A16(act37_bf.arr, wt.w, 37, .float32);
            defer api.free(y_pf_bf);
            const m_pf_bf = try evalMetrics(al, y_pf_bf, ref37_bf);
            try testing.expect(m_pf_bf.rmse < 5.0e-4 and m_pf_bf.cossim >= 0.999999);
        }

        // 4. Non-NAX M1-M4 fallback (`qad_smat_w4a16`, 6,144 B TG SRAM) across M=8,32,70 (aligned & tail!).
        {
            const scope = device.withProfile(device.simdOnly());
            defer scope.end();
            try testing.expect(!nax_gate.verifyQmmNaxAvailable());
            for ([_]usize{ 8, 32, 70 }) |m| {
                const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .float16, 0xE100 + n + m);
                defer {
                    api.free(act.arr);
                    al.free(act.host);
                }
                const ref16 = try cpuRefQadFp64(al, act.host, wt, m, false, false);
                defer al.free(ref16);
                const y_smat = try matmul(s, act.arr, wt.w, .w4a16, .float16);
                defer api.free(y_smat);
                const ms = try evalMetrics(al, y_smat, ref16);
                try testing.expect(ms.rmse < 5.0e-4 and ms.cossim >= 0.999999);
            }
        }
    }
}

test "qad_int4: matmulShared and embedGather raw BF16 parity vs CPU FP64" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    const k: usize = 512;
    var w0 = try makeSyntheticQadWeight(al, 256, k, 0xF101);
    defer w0.deinit(al);
    var w1 = try makeSyntheticQadWeight(al, 320, k, 0xF102);
    defer w1.deinit(al);

    // matmulShared across M=1, M=16, M=64
    for ([_]usize{ 1, 16, 64 }) |m| {
        const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .float16, 0xF200 + m);
        defer {
            api.free(act.arr);
            al.free(act.host);
        }
        var outs = [_]Arr{ api.none, api.none };
        defer for (outs) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w1.w }, &outs, .w4a8, .float16);

        for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = outs[0], .wt = w0 }, .{ .out = outs[1], .wt = w1 } }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, m, true, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }
    }

    // embedGather (u32 and i32 ids, including out-of-range id -> exact zero row!)
    const ids_u32 = [_]u32{ 0, 7, 319, 9999 };
    const ids_arr = try api.newData(&ids_u32, &.{ids_u32.len}, .uint32);
    defer api.free(ids_arr);
    const emb = try embedGather(s, w1.w, ids_arr);
    defer api.free(emb);
    try testing.expectEqual(Dtype.bfloat16, api.dtype(emb));
    try testing.expectEqualSlices(c_int, &.{ 4, @intCast(k) }, api.getShape(emb));

    const emb_f32 = try api.astype(emb, .float32);
    defer api.free(emb_f32);
    const got = try api.data(f32, emb_f32);

    const k_half = k / 2;
    const kg = k / GROUP_SIZE;
    for (ids_u32, 0..) |vid, ti| {
        for (0..k) |col| {
            const expected: f32 = if (vid >= w1.w.n) 0.0 else blk: {
                const byte = w1.w_pk[@as(usize, vid) * k_half + (col / 2)];
                const q: u8 = if ((col & 1) == 0) (byte & 0x0F) else (byte >> 4);
                const g = col / GROUP_SIZE;
                const sc: f32 = @floatCast(w1.w_sc[@as(usize, vid) * kg + g]);
                const off: f32 = @floatCast(w1.w_off[@as(usize, vid) * kg + g]);
                break :blk roundToDtypeF32((@as(f32, @floatFromInt(q)) + off) * sc, .bfloat16);
            };
            try testing.expectEqual(expected, got[ti * k + col]);
        }
    }
}
