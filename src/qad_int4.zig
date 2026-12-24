//! Production Metal 4 engine for Meta QAD INT4 (`fractional_q4_gs256`, 4.125 bpw exact).
//!
//! Wire format:
//! - `weight_packed`: `uint8   [N, K/2]`   (unsigned `uint4 [0..15]`, low nibble = even col, high nibble = odd col)
//! - `weight_scale`:  `float16 [N, K/256]` (FP16 per-group scale)
//! - `weight_offset`: `float16 [N, K/256]` (FP16 fractional zero-point)
//! - Exact dequant:   `w = (float(q) + float(weight_offset)) * float(weight_scale)`
//! - Shapes: `K % 256 == 0` and any `N >= 1` (optimized for `N % 64 == 0`, e.g. `vocab_size = 202,048`).
//!
//! All 23 kernels resolve exclusively to precompiled functions in `sushi.metallib`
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

    pub fn isValid(self: Weight) bool {
        return self.weight_packed.ctx != null and
            self.weight_scale.ctx != null and
            self.weight_offset.ctx != null and
            self.n > 0 and self.k > 0 and self.k % GROUP_SIZE == 0;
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
var k_gemv_mr4_u4: ?api.Kernel = null;
var k_gemv_m1_nr2_shared2: ?api.Kernel = null;
var k_gemv_m1_nr2_shared3: ?api.Kernel = null;
var k_gemv_m1_nr2_swiglu: ?api.Kernel = null;
var k_gemv_m1_nr2_shared4: ?api.Kernel = null;
var k_gemv_w4a8_m1_nr4: ?api.Kernel = null;
var k_nax_kpar_f16_bn32: ?api.Kernel = null;
var k_nax_kpar_f16_bn32_shared2: ?api.Kernel = null;
var k_nax_kpar_f16_bn32_shared3: ?api.Kernel = null;
var k_nax_kpar_f16_bn32_shared4: ?api.Kernel = null;
var k_nax_kpar_f16_bn16: ?api.Kernel = null;
var k_nax_kpar_f16_bn16_shared2: ?api.Kernel = null;
var k_nax_kpar_f16_bn16_shared3: ?api.Kernel = null;
var k_nax_kpar_f16_bn16_swiglu: ?api.Kernel = null;
var k_nax_kpar_f16_bn16_shared4: ?api.Kernel = null;
var k_nax_kpar_i8_bn32: ?api.Kernel = null;
var k_prefill_w4a8_64x64: ?api.Kernel = null;
var k_prefill_w4a16_128x64: ?api.Kernel = null;
var k_smat_w4a16: ?api.Kernel = null;
var k_smat_kpar_f16_m8_n16: ?api.Kernel = null;
var k_smat_kpar_f16_m8_n16_shared2: ?api.Kernel = null;
var k_smat_kpar_f16_m8_n16_shared3: ?api.Kernel = null;
var k_smat_kpar_f16_m8_n16_shared4: ?api.Kernel = null;
var k_smat_kpar_f16_m8_n16_swiglu: ?api.Kernel = null;
var k_smat_kpar_f16_n16: ?api.Kernel = null;
var k_smat_kpar_f16_n16_shared2: ?api.Kernel = null;
var k_smat_kpar_f16_n16_shared3: ?api.Kernel = null;
var k_smat_kpar_f16_n16_shared4: ?api.Kernel = null;
var k_smat_kpar_f16_n16_swiglu: ?api.Kernel = null;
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

fn isSupportedInputFloat(dt: Dtype) bool {
    return dt == .bfloat16 or dt == .float16;
}

fn isSupportedOutputFloat(dt: Dtype) bool {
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
    if (!isSupportedInputFloat(dt)) return error.UnsupportedDtype;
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
    const x_aligned = if (api.isOurs(xc) and (api.core_mod.of(xc).offset & 15) != 0)
        try api.copyOwned(xc)
    else
        try api.retain(xc);
    defer api.free(x_aligned);
    const x2 = if (sh.len == 2) try api.retain(x_aligned) else try api.reshape(x_aligned, &.{ rows, k_c });
    return .{ .x2 = x2, .rows = rows, .k = k_c, .xsh = xsh, .ndim = sh.len };
}

fn reshapeToLeading(y2: Arr, xsh: []const c_int, n: c_int) !Arr {
    if (xsh.len < 2 or xsh.len > 8) return error.InvalidQadShape;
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
    const pad_unit: i64 = if (rows > 32) 64 else 16;
    return std.math.cast(c_int, ceilDiv(@as(i64, rows), pad_unit) * pad_unit) orelse return error.ShapeOverflow;
}

// ── Public API ──

/// Dynamic per-token symmetric INT8 quantization + per-256 `xsum` (exact Meta QAD formula).
/// Accepts `[..., M, K]` in `bfloat16`/`float16` (`K % 256 == 0`).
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

fn launchGemvMr4U4(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 4) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 4)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_mr4_u4,
        "sushi_qad_gemv_mr4_u4",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchGemvM1Nr2Shared2(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![2]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 8) + ceilDiv(@as(i64, n1), 8);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_nr2_shared2,
        "sushi_qad_gemv_m1_nr2_shared2",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off" },
        &.{ "y0", "y1" },
        "x_shape w0_pk_shape w1_pk_shape",
    );
    return api.launch2(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
    }, &cfg);
}

fn launchGemvM1Nr2Shared3(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![3]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 8) + ceilDiv(@as(i64, n1), 8) + ceilDiv(@as(i64, n2), 8);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_nr2_shared3,
        "sushi_qad_gemv_m1_nr2_shared3",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off" },
        &.{ "y0", "y1", "y2" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape",
    );
    return api.launch3(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
    }, &cfg);
}

fn launchGemvM1Nr2Swiglu(x2: Arr, gate_w: Weight, up_w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, gate_w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 8) * 128) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_nr2_swiglu,
        "sushi_qad_gemv_m1_nr2_swiglu",
        &.{ "x", "wg_pk", "wg_sc", "wg_off", "wu_pk", "wu_sc", "wu_off" },
        &.{"y"},
        "x_shape wg_pk_shape",
    );
    return api.launch1(mk, &.{
        x2,
        gate_w.weight_packed,
        gate_w.weight_scale,
        gate_w.weight_offset,
        up_w.weight_packed,
        up_w.weight_scale,
        up_w.weight_offset,
    }, &cfg);
}

fn launchGemvM1Nr2Shared4(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![4]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const n3: c_int = std.math.cast(c_int, weights[3].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 8) + ceilDiv(@as(i64, n1), 8) +
        ceilDiv(@as(i64, n2), 8) + ceilDiv(@as(i64, n3), 8);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, rows, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addOutput(&.{ rows, n3 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_gemv_m1_nr2_shared4,
        "sushi_qad_gemv_m1_nr2_shared4",
        &.{
            "x",
            "w0_pk",
            "w0_sc",
            "w0_off",
            "w1_pk",
            "w1_sc",
            "w1_off",
            "w2_pk",
            "w2_sc",
            "w2_off",
            "w3_pk",
            "w3_sc",
            "w3_off",
        },
        &.{ "y0", "y1", "y2", "y3" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape w3_pk_shape",
    );
    var out = [4]Arr{ api.none, api.none, api.none, api.none };
    try api.launch(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
        weights[3].weight_packed,
        weights[3].weight_scale,
        weights[3].weight_offset,
    }, &cfg, &out);
    return out;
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

fn launchNaxKparF16(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 32) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn32,
        "sushi_qad_nax_kpar_f16_bn32",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchNaxKparF16Shared2(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![2]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 32) + ceilDiv(@as(i64, n1), 32);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn32_shared2,
        "sushi_qad_nax_kpar_f16_bn32_shared2",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off" },
        &.{ "y0", "y1" },
        "x_shape w0_pk_shape w1_pk_shape",
    );
    return api.launch2(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
    }, &cfg);
}

fn launchNaxKparF16Shared3(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![3]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 32) + ceilDiv(@as(i64, n1), 32) + ceilDiv(@as(i64, n2), 32);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn32_shared3,
        "sushi_qad_nax_kpar_f16_bn32_shared3",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off" },
        &.{ "y0", "y1", "y2" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape",
    );
    return api.launch3(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
    }, &cfg);
}

fn launchNaxKparF16Bn16(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 16) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn16,
        "sushi_qad_nax_kpar_f16_n16",
        &.{ "x", "w_pk", "w_sc", "w_off" },
        &.{"y"},
        "x_shape w_pk_shape",
    );
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchNaxKparF16Bn16Shared2(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![2]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn16_shared2,
        "sushi_qad_nax_kpar_f16_n16_shared2",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off" },
        &.{ "y0", "y1" },
        "x_shape w0_pk_shape w1_pk_shape",
    );
    return api.launch2(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
    }, &cfg);
}

fn launchNaxKparF16Bn16Shared3(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![3]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16) + ceilDiv(@as(i64, n2), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn16_shared3,
        "sushi_qad_nax_kpar_f16_n16_shared3",
        &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off" },
        &.{ "y0", "y1", "y2" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape",
    );
    return api.launch3(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
    }, &cfg);
}

fn launchNaxKparF16Bn16Shared4(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![4]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const n3: c_int = std.math.cast(c_int, weights[3].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16) +
        ceilDiv(@as(i64, n2), 16) + ceilDiv(@as(i64, n3), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addOutput(&.{ rows, n3 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn16_shared4,
        "sushi_qad_nax_kpar_f16_n16_shared4",
        &.{
            "x",
            "w0_pk",
            "w0_sc",
            "w0_off",
            "w1_pk",
            "w1_sc",
            "w1_off",
            "w2_pk",
            "w2_sc",
            "w2_off",
            "w3_pk",
            "w3_sc",
            "w3_off",
        },
        &.{ "y0", "y1", "y2", "y3" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape w3_pk_shape",
    );
    var out = [4]Arr{ api.none, api.none, api.none, api.none };
    try api.launch(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
        weights[3].weight_packed,
        weights[3].weight_scale,
        weights[3].weight_offset,
    }, &cfg, &out);
    return out;
}

fn launchNaxKparF16Bn16Swiglu(x2: Arr, gate_w: Weight, up_w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, gate_w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 16) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn16_swiglu,
        "sushi_qad_nax_kpar_f16_n16_swiglu",
        &.{ "x", "wg_pk", "wg_sc", "wg_off", "wu_pk", "wu_sc", "wu_off" },
        &.{"y"},
        "x_shape wg_pk_shape",
    );
    return api.launch1(mk, &.{
        x2,
        gate_w.weight_packed,
        gate_w.weight_scale,
        gate_w.weight_offset,
        up_w.weight_packed,
        up_w.weight_scale,
        up_w.weight_offset,
    }, &cfg);
}

fn launchNaxKparF16Shared4(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![4]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const n3: c_int = std.math.cast(c_int, weights[3].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 32) + ceilDiv(@as(i64, n1), 32) +
        ceilDiv(@as(i64, n2), 32) + ceilDiv(@as(i64, n3), 32);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addOutput(&.{ rows, n3 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = try getKernel(
        &k_nax_kpar_f16_bn32_shared4,
        "sushi_qad_nax_kpar_f16_bn32_shared4",
        &.{
            "x",
            "w0_pk",
            "w0_sc",
            "w0_off",
            "w1_pk",
            "w1_sc",
            "w1_off",
            "w2_pk",
            "w2_sc",
            "w2_off",
            "w3_pk",
            "w3_sc",
            "w3_off",
        },
        &.{ "y0", "y1", "y2", "y3" },
        "x_shape w0_pk_shape w1_pk_shape w2_pk_shape w3_pk_shape",
    );
    var out = [4]Arr{ api.none, api.none, api.none, api.none };
    try api.launch(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
        weights[3].weight_packed,
        weights[3].weight_scale,
        weights[3].weight_offset,
    }, &cfg, &out);
    return out;
}

fn launchNaxKparI8Bn32(qa: QuantizedAct, w: Weight, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 32) * 128) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, qa.rows), 16)) orelse return error.ShapeOverflow;
    const m_arr = try api.newInt(qa.rows);
    defer api.free(m_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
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
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 64) * 256) orelse return error.ShapeOverflow;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, qa.rows), 128)) orelse return error.ShapeOverflow;
    const m_arr = try api.newInt(qa.rows);
    defer api.free(m_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 256, 1, 1 },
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

fn launchSmatKparF16(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 16) * 128) orelse return error.ShapeOverflow;
    const is_m8 = rows <= 8;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), if (is_m8) 8 else 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = if (is_m8)
        try getKernel(&k_smat_kpar_f16_m8_n16, "sushi_qad_smat_kpar_f16_m8_n16", &.{ "x", "w_pk", "w_sc", "w_off" }, &.{"y"}, "x_shape w_pk_shape")
    else
        try getKernel(&k_smat_kpar_f16_n16, "sushi_qad_smat_kpar_f16_n16", &.{ "x", "w_pk", "w_sc", "w_off" }, &.{"y"}, "x_shape w_pk_shape");
    return api.launch1(mk, &.{ x2, w.weight_packed, w.weight_scale, w.weight_offset }, &cfg);
}

fn launchSmatKparF16Shared2(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![2]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const is_m8 = rows <= 8;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), if (is_m8) 8 else 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = if (is_m8)
        try getKernel(&k_smat_kpar_f16_m8_n16_shared2, "sushi_qad_smat_kpar_f16_m8_n16_shared2", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off" }, &.{ "y0", "y1" }, "x_shape w0_pk_shape w1_pk_shape")
    else
        try getKernel(&k_smat_kpar_f16_n16_shared2, "sushi_qad_smat_kpar_f16_n16_shared2", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off" }, &.{ "y0", "y1" }, "x_shape w0_pk_shape w1_pk_shape");
    return api.launch2(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
    }, &cfg);
}

fn launchSmatKparF16Shared3(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![3]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16) + ceilDiv(@as(i64, n2), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const is_m8 = rows <= 8;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), if (is_m8) 8 else 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = if (is_m8)
        try getKernel(&k_smat_kpar_f16_m8_n16_shared3, "sushi_qad_smat_kpar_f16_m8_n16_shared3", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off" }, &.{ "y0", "y1", "y2" }, "x_shape w0_pk_shape w1_pk_shape w2_pk_shape")
    else
        try getKernel(&k_smat_kpar_f16_n16_shared3, "sushi_qad_smat_kpar_f16_n16_shared3", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off" }, &.{ "y0", "y1", "y2" }, "x_shape w0_pk_shape w1_pk_shape w2_pk_shape");
    return api.launch3(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
    }, &cfg);
}

fn launchSmatKparF16Shared4(x2: Arr, weights: []const Weight, rows: c_int, out_dtype: Dtype) ![4]Arr {
    const n0: c_int = std.math.cast(c_int, weights[0].n) orelse return error.ShapeOverflow;
    const n1: c_int = std.math.cast(c_int, weights[1].n) orelse return error.ShapeOverflow;
    const n2: c_int = std.math.cast(c_int, weights[2].n) orelse return error.ShapeOverflow;
    const n3: c_int = std.math.cast(c_int, weights[3].n) orelse return error.ShapeOverflow;
    const tgs = ceilDiv(@as(i64, n0), 16) + ceilDiv(@as(i64, n1), 16) +
        ceilDiv(@as(i64, n2), 16) + ceilDiv(@as(i64, n3), 16);
    const gx: c_int = std.math.cast(c_int, tgs * 128) orelse return error.ShapeOverflow;
    const is_m8 = rows <= 8;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), if (is_m8) 8 else 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n0 }, out_dtype);
    try cfg.addOutput(&.{ rows, n1 }, out_dtype);
    try cfg.addOutput(&.{ rows, n2 }, out_dtype);
    try cfg.addOutput(&.{ rows, n3 }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = if (is_m8)
        try getKernel(&k_smat_kpar_f16_m8_n16_shared4, "sushi_qad_smat_kpar_f16_m8_n16_shared4", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off", "w3_pk", "w3_sc", "w3_off" }, &.{ "y0", "y1", "y2", "y3" }, "x_shape w0_pk_shape w1_pk_shape w2_pk_shape w3_pk_shape")
    else
        try getKernel(&k_smat_kpar_f16_n16_shared4, "sushi_qad_smat_kpar_f16_n16_shared4", &.{ "x", "w0_pk", "w0_sc", "w0_off", "w1_pk", "w1_sc", "w1_off", "w2_pk", "w2_sc", "w2_off", "w3_pk", "w3_sc", "w3_off" }, &.{ "y0", "y1", "y2", "y3" }, "x_shape w0_pk_shape w1_pk_shape w2_pk_shape w3_pk_shape");
    var out = [4]Arr{ api.none, api.none, api.none, api.none };
    try api.launch(mk, &.{
        x2,
        weights[0].weight_packed,
        weights[0].weight_scale,
        weights[0].weight_offset,
        weights[1].weight_packed,
        weights[1].weight_scale,
        weights[1].weight_offset,
        weights[2].weight_packed,
        weights[2].weight_scale,
        weights[2].weight_offset,
        weights[3].weight_packed,
        weights[3].weight_scale,
        weights[3].weight_offset,
    }, &cfg, &out);
    return out;
}

fn launchSmatKparF16Swiglu(x2: Arr, gate_w: Weight, up_w: Weight, rows: c_int, out_dtype: Dtype) !Arr {
    const n_c: c_int = std.math.cast(c_int, gate_w.n) orelse return error.ShapeOverflow;
    const gx: c_int = std.math.cast(c_int, ceilDiv(@as(i64, n_c), 16) * 128) orelse return error.ShapeOverflow;
    const is_m8 = rows <= 8;
    const gy: c_int = std.math.cast(c_int, ceilDiv(@as(i64, rows), if (is_m8) 8 else 16)) orelse return error.ShapeOverflow;
    var cfg: api.KernelConfig = .{
        .grid = .{ gx, gy, 1 },
        .group = .{ 128, 1, 1 },
    };
    try cfg.addOutput(&.{ rows, n_c }, out_dtype);
    try cfg.addTemplate("T", .{ .dtype = api.dtype(x2) });
    const mk = if (is_m8)
        try getKernel(&k_smat_kpar_f16_m8_n16_swiglu, "sushi_qad_smat_kpar_f16_m8_n16_swiglu", &.{ "x", "wg_pk", "wg_sc", "wg_off", "wu_pk", "wu_sc", "wu_off" }, &.{"y"}, "x_shape wg_pk_shape")
    else
        try getKernel(&k_smat_kpar_f16_n16_swiglu, "sushi_qad_smat_kpar_f16_n16_swiglu", &.{ "x", "wg_pk", "wg_sc", "wg_off", "wu_pk", "wu_sc", "wu_off" }, &.{"y"}, "x_shape wg_pk_shape");
    return api.launch1(mk, &.{
        x2,
        gate_w.weight_packed,
        gate_w.weight_scale,
        gate_w.weight_offset,
        up_w.weight_packed,
        up_w.weight_scale,
        up_w.weight_offset,
    }, &cfg);
}

fn naxPrefillAvailable() bool {
    return nax_gate.verifyQmmNaxAvailable();
}

/// Cooperative input tensors (`get_left_input_cooperative_tensor` / `get_right_input_cooperative_tensor`)
/// require macOS 26.3+ (`qsaNaxOsOk`), while prefill NAX (`get_destination_cooperative_tensor`) runs on 26.2+.
fn naxCoopAvailable() bool {
    return nax_gate.verifyQmmNaxAvailable() and nax_gate.qsaNaxOsOk();
}

fn usesW4A8With(mode: ActMode, rows: c_int, nax_prefill: bool, nax_coop: bool) bool {
    return switch (mode) {
        .w4a8 => true,
        .w4a16 => false,
        .hybrid => (nax_coop and rows >= 32) or (nax_prefill and rows > 32),
    };
}

/// True when `matmul` / `matmulShared` will quantize activations to W4A8 for `(mode, rows)` on this device.
pub fn usesW4A8(mode: ActMode, rows: c_int) bool {
    return usesW4A8With(mode, rows, naxPrefillAvailable(), naxCoopAvailable());
}

/// True when `matmulSwiglu` can run a fused W4A16 SwiGLU kernel for `(mode, rows)` on this device.
pub fn canFuseSwiglu(mode: ActMode, rows: c_int) bool {
    const nax_prefill = naxPrefillAvailable();
    const nax_coop = naxCoopAvailable();
    if (usesW4A8With(mode, rows, nax_prefill, nax_coop)) return false;
    return rows >= 1 and rows <= 32;
}

fn dispatchW4A8Core(qa: QuantizedAct, w: Weight, out_dtype: Dtype, nax_prefill: bool, nax_coop: bool) !Arr {
    if (qa.rows == 1 or !nax_prefill) {
        return launchGemvW4A8M1Nr4(qa, w, out_dtype);
    }
    if (qa.rows <= 32) {
        if (nax_coop) return launchNaxKparI8Bn32(qa, w, out_dtype);
        return launchGemvW4A8M1Nr4(qa, w, out_dtype);
    }
    return launchPrefillW4A8(qa, w, out_dtype);
}

fn dispatchW4A16Core(x2: Arr, w: Weight, rows: c_int, out_dtype: Dtype, nax_prefill: bool, nax_coop: bool) !Arr {
    if (rows == 1) return launchGemvM1Nr2(x2, w, 1, out_dtype);
    if (!nax_prefill) {
        if (rows <= 32) return launchSmatKparF16(x2, w, rows, out_dtype);
        return launchSmatW4A16(x2, w, rows, out_dtype);
    }
    if (rows <= 32) {
        if (nax_coop) {
            if ((rows <= 8 and w.n <= 65536) or (rows <= 16 and w.n <= 8192)) return launchNaxKparF16Bn16(x2, w, rows, out_dtype);
            return launchNaxKparF16(x2, w, rows, out_dtype);
        }
        return launchSmatKparF16(x2, w, rows, out_dtype);
    }
    return launchPrefillW4A16(x2, w, rows, out_dtype);
}

/// Auto-dispatched QAD INT4 matrix multiply (`x @ W^T`):
/// - `M=1`: GEMV (`m1_nr2` / `w4a8_m1_nr4`)
/// - `M=2..32`: NAX-KPar 4-SG (`f16_bn32` / `i8_bn32`, `BM=16, BN=32, 4 KiB` TG, gated on macOS 26.3+ coop tensors)
/// - `M>=33` (and `M>=32` on hybrid/w4a8 prefill): NAX prefill (`w4a8_128x64` 4-sub `uint4` swizzled / `w4a16_f16_128x64`)
/// - M1–M4 non-NAX: `smat_kpar_f16_m8_n16` (`M=2..8`) / `smat_kpar_f16_n16` (`M=9..32`) / double-buffered `smat_w4a16` (`M>32`, `20,480 B` TG) / `gemv_*`
pub fn matmul(_: Stream, x: Arr, w: Weight, mode: ActMode, out_dtype_opt: ?Dtype) !Arr {
    if (!w.isValid()) return error.InvalidQadWeight;
    const flat = try flattenRows(x, w.k);
    defer api.free(flat.x2);
    const out_dtype = out_dtype_opt orelse api.dtype(flat.x2);
    if (!isSupportedOutputFloat(out_dtype)) return error.UnsupportedDtype;
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const nax_prefill = naxPrefillAvailable();
    const nax_coop = naxCoopAvailable();

    const y2 = if (usesW4A8With(mode, flat.rows, nax_prefill, nax_coop)) blk: {
        var qa = try quantizeAct2D(flat.x2, flat.rows, flat.k);
        defer qa.deinit();
        break :blk try dispatchW4A8Core(qa, w, out_dtype, nax_prefill, nax_coop);
    } else try dispatchW4A16Core(flat.x2, w, flat.rows, out_dtype, nax_prefill, nax_coop);

    return reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
}

fn validatePreQuant(qa: QuantizedAct, x_shape: []const c_int, w: Weight) !void {
    if (!w.isValid()) return error.InvalidQadWeight;
    if (qa.xq.ctx == null or qa.xs.ctx == null or qa.xsum.ctx == null) {
        return error.InvalidQuantizedActivation;
    }
    if (qa.rows <= 0 or qa.k <= 0 or @mod(qa.k, @as(c_int, GROUP_SIZE)) != 0 or @as(usize, @intCast(qa.k)) != w.k) {
        return error.InvalidQuantizedActivation;
    }
    const min_rpad = std.math.cast(c_int, ceilDiv(@as(i64, qa.rows), 16) * 16) orelse return error.ShapeOverflow;
    if (qa.rpad < min_rpad) return error.InvalidQuantizedActivation;
    if (api.dtype(qa.xq) != .int8 or api.dtype(qa.xs) != .float16 or api.dtype(qa.xsum) != .float32) {
        return error.InvalidQuantizedActivation;
    }
    const xq_sh = api.getShape(qa.xq);
    const xs_sh = api.getShape(qa.xs);
    const xsum_sh = api.getShape(qa.xsum);
    const kg: c_int = @divExact(qa.k, @as(c_int, GROUP_SIZE));
    if (xq_sh.len != 2 or xq_sh[0] != qa.rpad or xq_sh[1] != qa.k) return error.InvalidQuantizedActivation;
    if (xs_sh.len != 1 or xs_sh[0] != qa.rpad) return error.InvalidQuantizedActivation;
    if (xsum_sh.len != 2 or xsum_sh[0] != qa.rpad or xsum_sh[1] != kg) return error.InvalidQuantizedActivation;

    if (x_shape.len < 2 or x_shape.len > 8) return error.InvalidQadShape;
    if (x_shape[x_shape.len - 1] != qa.k) return error.QadKDimMismatch;
    var lead_rows: usize = 1;
    for (x_shape[0 .. x_shape.len - 1]) |d| {
        if (d <= 0) return error.InvalidQadShape;
        lead_rows = std.math.mul(usize, lead_rows, @intCast(d)) catch return error.ShapeOverflow;
    }
    if (lead_rows != @as(usize, @intCast(qa.rows))) return error.InvalidQadShape;
}

/// Projects an already-quantized activation `qa` against `w`, reshaping output to `x_shape[..-1] ++ [N]`.
pub fn matmulPreQuant(_: Stream, qa: QuantizedAct, x_shape: []const c_int, w: Weight, out_dtype: Dtype) !Arr {
    if (!isSupportedOutputFloat(out_dtype)) return error.UnsupportedDtype;
    try validatePreQuant(qa, x_shape, w);
    const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
    const y2 = try dispatchW4A8Core(qa, w, out_dtype, naxPrefillAvailable(), naxCoopAvailable());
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
    for (weights) |w| {
        if (!w.isValid()) return error.InvalidQadWeight;
    }

    const flat = try flattenRows(x, weights[0].k);
    defer api.free(flat.x2);
    for (weights[1..]) |w| {
        if (w.k != @as(usize, @intCast(flat.k))) return error.QadKDimMismatch;
    }
    const out_dtype = out_dtype_opt orelse api.dtype(flat.x2);
    if (!isSupportedOutputFloat(out_dtype)) return error.UnsupportedDtype;
    const nax_prefill = naxPrefillAvailable();
    const nax_coop = naxCoopAvailable();

    @memset(outs[0..weights.len], api.none);
    errdefer for (outs[0..weights.len]) |*a| {
        api.free(a.*);
        a.* = api.none;
    };

    if (usesW4A8With(mode, flat.rows, nax_prefill, nax_coop)) {
        var qa = try quantizeAct2D(flat.x2, flat.rows, flat.k);
        defer qa.deinit();
        for (weights, 0..) |w, i| {
            const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
            const y2 = try dispatchW4A8Core(qa, w, out_dtype, nax_prefill, nax_coop);
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }

    if (flat.rows == 1 and weights.len == 4) {
        const ys = try launchGemvM1Nr2Shared4(flat.x2, weights, 1, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }
    if (flat.rows == 1 and weights.len == 3) {
        const ys = try launchGemvM1Nr2Shared3(flat.x2, weights, 1, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }
    if (flat.rows == 1 and weights.len == 2) {
        const ys = try launchGemvM1Nr2Shared2(flat.x2, weights, 1, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }
    if (nax_coop and flat.rows >= 2 and flat.rows <= 32 and weights.len == 4) {
        const ys = if (flat.rows <= 16)
            try launchNaxKparF16Bn16Shared4(flat.x2, weights, flat.rows, out_dtype)
        else
            try launchNaxKparF16Shared4(flat.x2, weights, flat.rows, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }
    if (nax_coop and flat.rows >= 2 and flat.rows <= 32 and weights.len == 3) {
        const ys = try launchNaxKparF16Shared3(flat.x2, weights, flat.rows, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }
    if (nax_coop and flat.rows >= 2 and flat.rows <= 32 and weights.len == 2) {
        const ys = if (flat.rows <= 12)
            try launchNaxKparF16Bn16Shared2(flat.x2, weights, flat.rows, out_dtype)
        else
            try launchNaxKparF16Shared2(flat.x2, weights, flat.rows, out_dtype);
        for (ys, 0..) |y2, i| {
            const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
            outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
        }
        return;
    }

    if (!nax_coop and flat.rows >= 2 and flat.rows <= 32) {
        if (weights.len == 4) {
            const ys = try launchSmatKparF16Shared4(flat.x2, weights, flat.rows, out_dtype);
            for (ys, 0..) |y2, i| {
                const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
                outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
            }
            return;
        }
        if (weights.len == 3) {
            const ys = try launchSmatKparF16Shared3(flat.x2, weights, flat.rows, out_dtype);
            for (ys, 0..) |y2, i| {
                const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
                outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
            }
            return;
        }
        if (weights.len == 2) {
            const ys = try launchSmatKparF16Shared2(flat.x2, weights, flat.rows, out_dtype);
            for (ys, 0..) |y2, i| {
                const n_c: c_int = std.math.cast(c_int, weights[i].n) orelse return error.ShapeOverflow;
                outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
            }
            return;
        }
    }

    for (weights, 0..) |w, i| {
        const n_c: c_int = std.math.cast(c_int, w.n) orelse return error.ShapeOverflow;
        const y2 = try dispatchW4A16Core(flat.x2, w, flat.rows, out_dtype, nax_prefill, nax_coop);
        outs[i] = try reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
    }
}

/// Fused QAD INT4 Gate+Up+SwiGLU (`silu(x @ gate_w^T) * (x @ up_w^T)`):
/// - `M=1`: `sushi_qad_gemv_m1_nr2_swiglu` (0 B TG, 0 barriers, shares `x` in registers)
/// - `M=2..32` (NAX): `sushi_qad_nax_kpar_f16_n16_swiglu` (4 KiB TG, <64 GPR, beats spilled bn32_swiglu by 2.2x)
/// - `M=2..32` (non-NAX Metal 3.2): `sushi_qad_smat_kpar_f16_{m8_,}n16_swiglu` (3/6 KiB TG, 1 barrier total)
/// Returns `error.UnsupportedFusedSwiglu` when `!canFuseSwiglu(mode, rows)` (W4A8 / prefill).
pub fn matmulSwiglu(_: Stream, x: Arr, gate_w: Weight, up_w: Weight, mode: ActMode, out_dtype_opt: ?Dtype) !Arr {
    if (!gate_w.isValid() or !up_w.isValid()) return error.InvalidQadWeight;
    if (gate_w.n != up_w.n) return error.InvalidSharedArgs;
    if (gate_w.k != up_w.k) return error.QadKDimMismatch;
    const flat = try flattenRows(x, gate_w.k);
    defer api.free(flat.x2);
    const out_dtype = out_dtype_opt orelse api.dtype(flat.x2);
    if (!isSupportedOutputFloat(out_dtype)) return error.UnsupportedDtype;
    const nax_prefill = naxPrefillAvailable();
    const nax_coop = naxCoopAvailable();
    if (usesW4A8With(mode, flat.rows, nax_prefill, nax_coop)) return error.UnsupportedFusedSwiglu;
    const n_c: c_int = std.math.cast(c_int, gate_w.n) orelse return error.ShapeOverflow;
    const y2 = if (flat.rows == 1)
        try launchGemvM1Nr2Swiglu(flat.x2, gate_w, up_w, 1, out_dtype)
    else if (nax_coop and flat.rows >= 2 and flat.rows <= 32)
        try launchNaxKparF16Bn16Swiglu(flat.x2, gate_w, up_w, flat.rows, out_dtype)
    else if (flat.rows >= 2 and flat.rows <= 32)
        try launchSmatKparF16Swiglu(flat.x2, gate_w, up_w, flat.rows, out_dtype)
    else
        return error.UnsupportedFusedSwiglu;
    return reshapeToLeading(y2, flat.xsh[0..flat.ndim], n_c);
}

/// Raw un-normed BF16 embedding gather-dequant for `embed_tokens`.
/// Accepts 1D `[T]` (or arbitrary `[...]` token IDs) in `uint32` or `int32`; out-of-range IDs yield zero rows.
/// Returns `[..., K]` in `bfloat16`.
pub fn embedGather(_: Stream, w: Weight, token_ids: Arr) !Arr {
    if (!w.isValid()) return error.InvalidQadWeight;
    if (token_ids.ctx == null) return error.InvalidInput;
    const id_dt = api.dtype(token_ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;
    var ib: [8]c_int = @splat(0);
    const ish = try readShape(token_ids, &ib);
    if (ish.len + 1 > 8) return error.InvalidQadShape;
    const total_toks = api.size(token_ids);
    if (total_toks == 0) return error.InvalidQadShape;
    const t_c: c_int = std.math.cast(c_int, total_toks) orelse return error.ShapeOverflow;
    const k_c: c_int = std.math.cast(c_int, w.k) orelse return error.ShapeOverflow;

    const idsc = try api.contiguous(token_ids);
    defer api.free(idsc);
    const ids1 = if (ish.len == 1) try api.retain(idsc) else try api.reshape(idsc, &.{t_c});
    defer api.free(ids1);

    const blocks: i64 = @divExact(@as(i64, k_c), 8);
    const tg_x: c_int = @intCast(@min(blocks, @as(i64, 256)));
    const gx: c_int = std.math.cast(c_int, ceilDiv(blocks, tg_x) * tg_x) orelse return error.ShapeOverflow;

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
            const sh: f16 = @floatCast(std.math.clamp(amax / 127.0, 5.9604644775390625e-8, 65504.0));
            const sf: f32 = @floatCast(sh);
            tok_scale = @floatCast(sf);
            const inv_s: f32 = 1.0 / sf;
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

test "qad_int4: host byteSize exact 4.125 bpw, dispatch gates, and validation" {
    // 4.125 bpw = 33/8 bits per weight = 33/64 bytes per weight.
    // 202048 x 4096 (Glimmer vocab_size, N % 64 == 0, N % 128 != 0):
    try testing.expectEqual(@as(usize, 202048 * 2048 + 2 * 202048 * 16 * 2), byteSize(202048, 4096));
    try testing.expectEqual(@as(usize, 4096 * 4096 * 33 / 64), byteSize(4096, 4096));
    try expectError(error.InvalidQadWeight, Weight.init(api.none, api.none, api.none));

    try testing.expectEqual(@as(c_int, 16), try padRowsForW4A8(1));
    try testing.expectEqual(@as(c_int, 16), try padRowsForW4A8(16));
    try testing.expectEqual(@as(c_int, 32), try padRowsForW4A8(17));
    try testing.expectEqual(@as(c_int, 32), try padRowsForW4A8(32));
    try testing.expectEqual(@as(c_int, 64), try padRowsForW4A8(33));
    try testing.expectEqual(@as(c_int, 64), try padRowsForW4A8(64));
    try testing.expectEqual(@as(c_int, 128), try padRowsForW4A8(65));
    try testing.expectEqual(@as(c_int, 192), try padRowsForW4A8(129));

    // Hybrid W4A8 policy across M5 26.3+ (coop), M5 26.2 (prefill-only), and M1-M4 (no NAX).
    try testing.expect(!usesW4A8With(.hybrid, 31, true, true));
    try testing.expect(usesW4A8With(.hybrid, 32, true, true));
    try testing.expect(!usesW4A8With(.hybrid, 32, true, false));
    try testing.expect(usesW4A8With(.hybrid, 33, true, false));
    try testing.expect(!usesW4A8With(.hybrid, 128, false, false));
    try testing.expect(usesW4A8With(.w4a8, 1, false, false));
    try testing.expect(!usesW4A8With(.w4a16, 128, true, true));

    const empty_qa: QuantizedAct = .{ .xq = api.none, .xs = api.none, .xsum = api.none, .rows = 1, .rpad = 16, .k = 256 };
    const dummy_w: Weight = .{ .weight_packed = api.none, .weight_scale = api.none, .weight_offset = api.none, .n = 64, .k = 256 };
    try expectError(error.InvalidQadWeight, matmulPreQuant(api.nonGpuStream(), empty_qa, &.{ 1, 256 }, dummy_w, .float16));
}

test "qad_int4: all 9 GPU kernels parity vs CPU FP64 across M=1,4,8,16,32,128 and N=256,320" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const k: usize = 1024;
    for ([_]usize{ 256, 320 }) |n| {
        var wt = try makeSyntheticQadWeight(al, n, k, 0xA100 + n);
        defer wt.deinit(al);

        // 1. Direct verification of every M=1 / M<=4 GEMV kernel (nr2, mr4_u4, w4a8_m1_nr4).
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

            var qa = try quantizeAct(s, act.arr);
            defer qa.deinit();
            const y_a8 = try launchGemvW4A8M1Nr4(qa, wt.w, .float16);
            defer api.free(y_a8);
            const m_a8 = try evalMetrics(al, y_a8, ref8);
            try testing.expect(m_a8.rmse < 5.0e-4 and m_a8.cossim >= 0.999999);
        }
        for ([_]usize{ 2, 3, 4 }) |mr| {
            const act = try makeSyntheticAct(al, &.{ @intCast(mr), @intCast(k) }, .bfloat16, 0xB200 + n + mr);
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            const ref16 = try cpuRefQadFp64(al, act.host, wt, mr, false, false);
            defer al.free(ref16);
            const y_mr = try launchGemvMr4U4(act.arr, wt.w, @intCast(mr), .float32);
            defer api.free(y_mr);
            const m_mr = try evalMetrics(al, y_mr, ref16);
            try testing.expect(m_mr.rmse < 5.0e-4 and m_mr.cossim >= 0.999999);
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
            const expect_w4a8 = usesW4A8(.hybrid, @intCast(m));
            const mhyb = try evalMetrics(al, y_hyb, if (expect_w4a8) ref8 else ref16);
            try testing.expect(mhyb.rmse < 5.0e-4 and mhyb.cossim >= 0.999999);
        }

        // 3. Explicit NAX-KPar bn32 (f16 + bf16) and prefill W4A16 (including unaligned M=37 tail!).
        if (naxCoopAvailable()) {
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
            const y_bn32_f = try launchNaxKparF16(act8_f16.arr, wt.w, 8, .float32);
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
            const y_bn32 = try launchNaxKparF16(act8_bf.arr, wt.w, 8, .float32);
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

    // matmulShared across M=1, M=16, M=64 (w4a8) + fused M=1 shared2/shared4 (w4a16/hybrid)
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
    {
        var w2 = try makeSyntheticQadWeight(al, 19, k, 0xF103);
        defer w2.deinit(al);
        var w3 = try makeSyntheticQadWeight(al, 5, k, 0xF104);
        defer w3.deinit(al);
        const act = try makeSyntheticAct(al, &.{ 1, @intCast(k) }, .bfloat16, 0xF288);
        defer {
            api.free(act.arr);
            al.free(act.host);
        }
        var outs2 = [_]Arr{ api.none, api.none };
        defer for (outs2) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w2.w }, &outs2, .hybrid, .float32);
        for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = outs2[0], .wt = w0 }, .{ .out = outs2[1], .wt = w2 } }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, 1, false, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }
        var outs4 = [_]Arr{ api.none, api.none, api.none, api.none };
        defer for (outs4) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w1.w, w2.w, w3.w }, &outs4, .hybrid, .float32);
        for ([_]struct { out: Arr, wt: CpuQadWeight }{
            .{ .out = outs4[0], .wt = w0 },
            .{ .out = outs4[1], .wt = w1 },
            .{ .out = outs4[2], .wt = w2 },
            .{ .out = outs4[3], .wt = w3 },
        }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, 1, false, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }
        // Fused M=2..32 NAX-KPar shared2 & shared4 (including unaligned M=7, 17, 31 and odd N=19, 5)
        for ([_]usize{ 2, 7, 17, 31 }) |mr| {
            const act_m = try makeSyntheticAct(al, &.{ @intCast(mr), @intCast(k) }, .bfloat16, 0xF290 + mr);
            defer {
                api.free(act_m.arr);
                al.free(act_m.host);
            }
            var m_outs2 = [_]Arr{ api.none, api.none };
            defer for (m_outs2) |a| api.free(a);
            try matmulShared(s, act_m.arr, &.{ w0.w, w2.w }, &m_outs2, .hybrid, .float32);
            for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = m_outs2[0], .wt = w0 }, .{ .out = m_outs2[1], .wt = w2 } }) |pair| {
                const ref = try cpuRefQadFp64(al, act_m.host, pair.wt, mr, false, naxCoopAvailable());
                defer al.free(ref);
                const met = try evalMetrics(al, pair.out, ref);
                try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
            }
            var m_outs4 = [_]Arr{ api.none, api.none, api.none, api.none };
            defer for (m_outs4) |a| api.free(a);
            try matmulShared(s, act_m.arr, &.{ w0.w, w1.w, w2.w, w3.w }, &m_outs4, .hybrid, .float32);
            for ([_]struct { out: Arr, wt: CpuQadWeight }{
                .{ .out = m_outs4[0], .wt = w0 },
                .{ .out = m_outs4[1], .wt = w1 },
                .{ .out = m_outs4[2], .wt = w2 },
                .{ .out = m_outs4[3], .wt = w3 },
            }) |pair| {
                const ref = try cpuRefQadFp64(al, act_m.host, pair.wt, mr, false, naxCoopAvailable());
                defer al.free(ref);
                const met = try evalMetrics(al, pair.out, ref);
                try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
            }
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

    // Unsupported dtype / rank-8 token_ids rejected before GPU launch.
    const ids_rank8 = try api.zeros(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, .uint32);
    defer api.free(ids_rank8);
    try expectError(error.InvalidQadShape, embedGather(s, w1.w, ids_rank8));

    // Non-multiple-of-256 thread blocks in embedGather (K=2304 -> 288 blocks -> gx rounded up to 512).
    {
        const k_odd: usize = 2304;
        var w_odd = try makeSyntheticQadWeight(al, 64, k_odd, 0xF303);
        defer w_odd.deinit(al);
        const emb_odd = try embedGather(s, w_odd.w, ids_arr);
        defer api.free(emb_odd);
        try testing.expectEqualSlices(c_int, &.{ 4, @intCast(k_odd) }, api.getShape(emb_odd));
        const emb_odd_f32 = try api.astype(emb_odd, .float32);
        defer api.free(emb_odd_f32);
        const got_odd = try api.data(f32, emb_odd_f32);
        const kh_o = k_odd / 2;
        const kg_o = k_odd / GROUP_SIZE;
        for (ids_u32, 0..) |vid, ti| {
            for (0..k_odd) |col| {
                const expected: f32 = if (vid >= w_odd.w.n) 0.0 else blk: {
                    const byte = w_odd.w_pk[@as(usize, vid) * kh_o + (col / 2)];
                    const q: u8 = if ((col & 1) == 0) (byte & 0x0F) else (byte >> 4);
                    const g = col / GROUP_SIZE;
                    const sc: f32 = @floatCast(w_odd.w_sc[@as(usize, vid) * kg_o + g]);
                    const off: f32 = @floatCast(w_odd.w_off[@as(usize, vid) * kg_o + g]);
                    break :blk roundToDtypeF32((@as(f32, @floatFromInt(q)) + off) * sc, .bfloat16);
                };
                try testing.expectEqual(expected, got_odd[ti * k_odd + col]);
            }
        }
    }
}

test "qad_int4: adversarial edge cases (zero/tiny/huge/NaN quant, cancellation, unaligned M/N, 26.2/SIMD, i32 negative embed, preQuant bounds)" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    // 1. Exact W4A16 dequant cancellation: q=7, off=-7, sc=fp16(0.01) must yield exact 0.0 (no premature FP16 off*sc rounding!).
    {
        const n: usize = 64;
        const k: usize = 256;
        const w_pk = try al.alloc(u8, n * (k / 2));
        defer al.free(w_pk);
        @memset(w_pk, 0x77);
        const w_sc = try al.alloc(f16, n * (k / GROUP_SIZE));
        defer al.free(w_sc);
        @memset(w_sc, @as(f16, @floatCast(@as(f32, 0.01))));
        const w_off = try al.alloc(f16, n * (k / GROUP_SIZE));
        defer al.free(w_off);
        @memset(w_off, @as(f16, -7.0));

        const pk_a = try api.newData(w_pk.ptr, &.{ @intCast(n), @intCast(k / 2) }, .uint8);
        const sc_a = try api.newData(w_sc.ptr, &.{ @intCast(n), @intCast(k / GROUP_SIZE) }, .float16);
        const off_a = try api.newData(w_off.ptr, &.{ @intCast(n), @intCast(k / GROUP_SIZE) }, .float16);
        var w = try Weight.init(pk_a, sc_a, off_a);
        defer w.deinit();

        const x_host = try al.alloc(f32, 33 * k);
        defer al.free(x_host);
        @memset(x_host, 1.0);
        const x32 = try api.newData(x_host.ptr, &.{ 33, @intCast(k) }, .float32);
        defer api.free(x32);
        const x16 = try api.astype(x32, .float16);
        defer api.free(x16);

        const y_smat = try launchSmatW4A16(x16, w, 33, .float32);
        defer api.free(y_smat);
        for (try api.data(f32, y_smat)) |v| try testing.expectEqual(@as(f32, 0.0), v);

        if (naxCoopAvailable()) {
            const x8_f32 = try api.newData(x_host.ptr, &.{ 8, @intCast(k) }, .float32);
            defer api.free(x8_f32);
            const x8_f16 = try api.astype(x8_f32, .float16);
            defer api.free(x8_f16);
            const y_bn32 = try launchNaxKparF16(x8_f16, w, 8, .float32);
            defer api.free(y_bn32);
            for (try api.data(f32, y_bn32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
        }
        if (naxPrefillAvailable()) {
            const y_pf = try launchPrefillW4A16(x16, w, 33, .float32);
            defer api.free(y_pf);
            for (try api.data(f32, y_pf)) |v| try testing.expectEqual(@as(f32, 0.0), v);
        }
    }

    // 2. quantizeAct adversarial rows: all-zero, tiny-amax (1e-7), ultra-tiny (1e-20), huge finite (1e8), and NaN.
    {
        const k: usize = 256;
        const n: usize = 64;
        var wt = try makeSyntheticQadWeight(al, n, k, 0x9001);
        defer wt.deinit(al);

        const m: usize = 5;
        const x_host = try al.alloc(f32, m * k);
        defer al.free(x_host);
        @memset(x_host, 0.0);
        // Row 0: exact all-zero
        // Row 1: tiny-amax (1e-7 -> amax/127 < 2^-24 -> clamped to fp16(2^-24))
        x_host[1 * k + 0] = roundToDtypeF32(1.0e-7, .bfloat16);
        x_host[1 * k + 17] = roundToDtypeF32(-2.0e-7, .bfloat16);
        // Row 2: ultra-tiny (1e-20 -> quantizes to 0 with scale fp16(2^-24))
        x_host[2 * k + 3] = roundToDtypeF32(1.0e-20, .bfloat16);
        // Row 3: huge finite (1e8 -> amax/127 > 65504 -> clamped to fp16(65504), no 0*inf NaN!)
        x_host[3 * k + 5] = roundToDtypeF32(1.0e8, .bfloat16);
        x_host[3 * k + 9] = roundToDtypeF32(-5.0e7, .bfloat16);
        // Row 4: contains NaN -> propagates NaN to xs[4] and output row 4
        x_host[4 * k + 11] = std.math.nan(f32);
        x_host[4 * k + 12] = 0.25;

        const x_f32 = try api.newData(x_host.ptr, &.{ @intCast(m), @intCast(k) }, .float32);
        defer api.free(x_f32);
        // float32 inputs are rejected cleanly (no silent precision loss); bf16/f16 inputs + f32 outputs supported.
        try expectError(error.UnsupportedDtype, quantizeAct(s, x_f32));
        try expectError(error.UnsupportedDtype, matmul(s, x_f32, wt.w, .w4a16, .float32));
        const x_arr = try api.astype(x_f32, .bfloat16);
        defer api.free(x_arr);
        var qa = try quantizeAct(s, x_arr);
        defer qa.deinit();
        try testing.expectEqual(@as(c_int, 16), qa.rpad);

        const xs_f32 = try api.astype(qa.xs, .float32);
        defer api.free(xs_f32);
        const xs_vals = try api.data(f32, xs_f32);
        const expected_min_scale: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 1)))); // exact 2^-24 subnormal
        try testing.expectEqual(expected_min_scale, xs_vals[0]);
        try testing.expectEqual(expected_min_scale, xs_vals[1]);
        try testing.expectEqual(expected_min_scale, xs_vals[2]);
        try testing.expectEqual(@as(f32, 65504.0), xs_vals[3]);
        try testing.expect(std.math.isNan(xs_vals[4]));
        // Padding rows [5..16) stay exact 0.0
        for (xs_vals[5..16]) |pv| try testing.expectEqual(@as(f32, 0.0), pv);

        const y_a8 = try matmulPreQuant(s, qa, &.{ @intCast(m), @intCast(k) }, wt.w, .float32);
        defer api.free(y_a8);
        const y_vals = try api.data(f32, y_a8);
        // Row 0 & Row 2: exact 0.0
        for (y_vals[0..n]) |v| try testing.expectEqual(@as(f32, 0.0), v);
        for (y_vals[2 * n .. 3 * n]) |v| try testing.expectEqual(@as(f32, 0.0), v);
        // Row 1: matches CPU FP64 W4A8 reference
        const ref_row1 = try cpuRefQadFp64(al, x_host[1 * k .. 2 * k], wt, 1, true, false);
        defer al.free(ref_row1);
        for (y_vals[1 * n .. 2 * n], ref_row1) |got_v, ref_v| {
            try testing.expect(@abs(@as(f64, got_v) - ref_v) < 1.0e-8);
        }
        // Row 3: all finite (no 0*inf NaN!)
        for (y_vals[3 * n .. 4 * n]) |v| try testing.expect(std.math.isFinite(v));
        // Row 4: all NaN (propagates NaN cleanly)
        for (y_vals[4 * n .. 5 * n]) |v| try testing.expect(std.math.isNan(v));

        // matmulPreQuant defensive validation (rank 0/1/9, mismatched K/rows, underpadded rpad).
        try expectError(error.InvalidQadShape, matmulPreQuant(s, qa, &.{}, wt.w, .float32));
        try expectError(error.InvalidQadShape, matmulPreQuant(s, qa, &.{@intCast(k)}, wt.w, .float32));
        const rank9 = [_]c_int{ 1, 1, 1, 1, 1, 1, 1, 5, @intCast(k) };
        try expectError(error.InvalidQadShape, matmulPreQuant(s, qa, &rank9, wt.w, .float32));
        try expectError(error.InvalidQadShape, matmulPreQuant(s, qa, &.{ 4, @intCast(k) }, wt.w, .float32));
        try expectError(error.QadKDimMismatch, matmulPreQuant(s, qa, &.{ 5, @intCast(k * 2) }, wt.w, .float32));
        var bad_rpad = qa;
        bad_rpad.rpad = 5;
        try expectError(error.InvalidQuantizedActivation, matmulPreQuant(s, bad_rpad, &.{ 5, @intCast(k) }, wt.w, .float32));
    }

    // 3. Unaligned M={1,2,3,7,17,33,63,65,129}, N={64,192,320,5}, K=256 (KG=1 < 8), 3D [2,5,K], and misaligned slice!
    {
        const k: usize = 256;
        for ([_]usize{ 64, 192, 320, 5 }) |n| {
            var wt = try makeSyntheticQadWeight(al, n, k, 0x9100 + n);
            defer wt.deinit(al);
            const ms_list: []const usize = if (n == 5) &.{ 1, 7, 17, 33, 65 } else &.{ 1, 2, 3, 7, 17, 33, 63, 65, 129 };
            for (ms_list) |m| {
                const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .float16, 0x9200 + n * 31 + m);
                defer {
                    api.free(act.arr);
                    al.free(act.host);
                }
                const ref8 = try cpuRefQadFp64(al, act.host, wt, m, true, false);
                defer al.free(ref8);
                const ref16 = try cpuRefQadFp64(al, act.host, wt, m, false, false);
                defer al.free(ref16);

                const y8 = try matmul(s, act.arr, wt.w, .w4a8, .float32);
                defer api.free(y8);
                const m8 = try evalMetrics(al, y8, ref8);
                try testing.expect(m8.rmse < 5.0e-4 and m8.cossim >= 0.999999);

                const y16 = try matmul(s, act.arr, wt.w, .w4a16, .float32);
                defer api.free(y16);
                const m16 = try evalMetrics(al, y16, ref16);
                try testing.expect(m16.rmse < 5.0e-4 and m16.cossim >= 0.999999);
            }
        }

        // 3D [2, 5, 256] + misaligned 1-row slice (offset = 2 bytes)
        var wt = try makeSyntheticQadWeight(al, 192, k, 0x9300);
        defer wt.deinit(al);
        const act3d = try makeSyntheticAct(al, &.{ 2, 5, @intCast(k) }, .bfloat16, 0x9301);
        defer {
            api.free(act3d.arr);
            al.free(act3d.host);
        }
        const y3d = try matmul(s, act3d.arr, wt.w, .w4a8, .float32);
        defer api.free(y3d);
        try testing.expectEqualSlices(c_int, &.{ 2, 5, 192 }, api.getShape(y3d));
        const ref3d = try cpuRefQadFp64(al, act3d.host, wt, 10, true, false);
        defer al.free(ref3d);
        const m3d = try evalMetrics(al, y3d, ref3d);
        try testing.expect(m3d.rmse < 5.0e-4 and m3d.cossim >= 0.999999);

        const big = try makeSyntheticAct(al, &.{ 1, @intCast(k + 4) }, .float16, 0x9302);
        defer {
            api.free(big.arr);
            al.free(big.host);
        }
        const sliced = try api.slice(big.arr, &.{ 0, 1 }, &.{ 1, @intCast(k + 1) }, &.{ 1, 1 });
        defer api.free(sliced);
        const ref_sl = try cpuRefQadFp64(al, big.host[1 .. k + 1], wt, 1, true, false);
        defer al.free(ref_sl);
        const y_sl = try matmul(s, sliced, wt.w, .w4a8, .float32);
        defer api.free(y_sl);
        const m_sl = try evalMetrics(al, y_sl, ref_sl);
        try testing.expect(m_sl.rmse < 5.0e-4 and m_sl.cossim >= 0.999999);

        // M5 macOS 26.2 (nax_prefill=true, nax_coop=false) + M1-M4 simdOnly (bf16/f16 + w4a8)
        if (naxPrefillAvailable()) {
            const sc262 = device.withProfile(.from("applegpu_g17s", device.Os.parse("26.2"), false));
            defer sc262.end();
            try testing.expect(naxPrefillAvailable() and !naxCoopAvailable());
            for ([_]usize{ 7, 32, 33 }) |m| {
                const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .float16, 0x9400 + m);
                defer {
                    api.free(act.arr);
                    al.free(act.host);
                }
                const ref8 = try cpuRefQadFp64(al, act.host, wt, m, true, false);
                defer al.free(ref8);
                const ref16 = try cpuRefQadFp64(al, act.host, wt, m, false, false);
                defer al.free(ref16);
                const y8 = try matmul(s, act.arr, wt.w, .w4a8, .float32);
                defer api.free(y8);
                const y16 = try matmul(s, act.arr, wt.w, .w4a16, .float32);
                defer api.free(y16);
                const m8 = try evalMetrics(al, y8, ref8);
                const m16 = try evalMetrics(al, y16, ref16);
                try testing.expect(m8.rmse < 5.0e-4 and m8.cossim >= 0.999999);
                try testing.expect(m16.rmse < 5.0e-4 and m16.cossim >= 0.999999);
            }
        }
        {
            const sc_simd = device.withProfile(device.simdOnly());
            defer sc_simd.end();
            for ([_]Dtype{ .bfloat16, .float16 }) |dt| {
                const act = try makeSyntheticAct(al, &.{ 17, @intCast(k) }, dt, 0x9500 + @as(u64, @intCast(@backingInt(dt))));
                defer {
                    api.free(act.arr);
                    al.free(act.host);
                }
                const ref16 = try cpuRefQadFp64(al, act.host, wt, 17, false, false);
                defer al.free(ref16);
                const y_s = try matmul(s, act.arr, wt.w, .w4a16, .float32);
                defer api.free(y_s);
                const ms = try evalMetrics(al, y_s, ref16);
                try testing.expect(ms.rmse < 5.0e-4 and ms.cossim >= 0.999999);
            }
            const act_a8 = try makeSyntheticAct(al, &.{ 17, @intCast(k) }, .float16, 0x9599);
            defer {
                api.free(act_a8.arr);
                al.free(act_a8.host);
            }
            const ref8 = try cpuRefQadFp64(al, act_a8.host, wt, 17, true, false);
            defer al.free(ref8);
            const y_a8 = try matmul(s, act_a8.arr, wt.w, .w4a8, .float32);
            defer api.free(y_a8);
            const ma8 = try evalMetrics(al, y_a8, ref8);
            try testing.expect(ma8.rmse < 5.0e-4 and ma8.cossim >= 0.999999);
        }

        // embedGather int32 negative + OOB + 2D [2, 3] shape
        const ids_i32 = [_]i32{ std.math.minInt(i32), -1, 0, 191, 192, 9999 };
        const ids_arr = try api.newData(&ids_i32, &.{ 2, 3 }, .int32);
        defer api.free(ids_arr);
        const emb = try embedGather(s, wt.w, ids_arr);
        defer api.free(emb);
        try testing.expectEqual(Dtype.bfloat16, api.dtype(emb));
        try testing.expectEqualSlices(c_int, &.{ 2, 3, @intCast(k) }, api.getShape(emb));
        const emb_f32 = try api.astype(emb, .float32);
        defer api.free(emb_f32);
        const got = try api.data(f32, emb_f32);
        const k_half = k / 2;
        const kg = k / GROUP_SIZE;
        for (ids_i32, 0..) |vid, ti| {
            for (0..k) |col| {
                const expected: f32 = if (vid < 0 or vid >= @as(i32, @intCast(wt.w.n))) 0.0 else blk: {
                    const row: usize = @intCast(vid);
                    const byte = wt.w_pk[row * k_half + (col / 2)];
                    const q: u8 = if ((col & 1) == 0) (byte & 0x0F) else (byte >> 4);
                    const g = col / GROUP_SIZE;
                    const sc: f32 = @floatCast(wt.w_sc[row * kg + g]);
                    const off: f32 = @floatCast(wt.w_off[row * kg + g]);
                    break :blk roundToDtypeF32((@as(f32, @floatFromInt(q)) + off) * sc, .bfloat16);
                };
                try testing.expectEqual(expected, got[ti * k + col]);
            }
        }
    }
}

test "qad_int4: fused SwiGLU (m1_nr2 + bn16 + bn32) and shared3 (m1_nr2 + bn16 + bn32) GPU parity" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const k: usize = 512;
    for ([_]usize{ 256, 320, 19 }) |n| {
        var wg = try makeSyntheticQadWeight(al, n, k, 0x7100 + n);
        defer wg.deinit(al);
        var wu = try makeSyntheticQadWeight(al, n, k, 0x7200 + n);
        defer wu.deinit(al);

        // Test M=1 (gemv_m1_nr2_swiglu), M=2,4,8 (bn16_swiglu), M=9,17,31 (bn32_swiglu)
        const ms = [_]usize{ 1, 2, 4, 8, 9, 17, 31 };
        for (ms) |m| {
            if (m >= 2 and !naxCoopAvailable()) continue;
            const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .bfloat16, 0x7300 + n * 17 + m);
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            var gu = [_]Arr{ api.none, api.none };
            defer for (gu) |a| api.free(a);
            try matmulShared(s, act.arr, &.{ wg.w, wu.w }, &gu, .hybrid, .float32);
            const g_vals = try api.data(f32, gu[0]);
            const u_vals = try api.data(f32, gu[1]);

            const y_f32 = try matmulSwiglu(s, act.arr, wg.w, wu.w, .hybrid, .float32);
            defer api.free(y_f32);
            const got_f32 = try api.data(f32, y_f32);
            try testing.expectEqual(g_vals.len, got_f32.len);
            for (got_f32, g_vals, u_vals) |got_v, gv, uv| {
                const ref_v: f32 = (gv / (1.0 + @exp(-gv))) * uv;
                try testing.expect(@abs(got_v - ref_v) <= 1.0e-3);
            }

            const y_bf = try matmulSwiglu(s, act.arr, wg.w, wu.w, .hybrid, .bfloat16);
            defer api.free(y_bf);
            const y_bf_f32 = try api.astype(y_bf, .float32);
            defer api.free(y_bf_f32);
            const got_bf = try api.data(f32, y_bf_f32);
            try testing.expectEqual(g_vals.len, got_bf.len);
            for (got_bf, g_vals, u_vals) |got_v, gv, uv| {
                const ref_v: f32 = (gv / (1.0 + @exp(-gv))) * uv;
                const ref_bf: f32 = roundToDtypeF32(ref_v, .bfloat16);
                try testing.expect(@abs(got_v - ref_bf) <= @max(1.0e-2, @abs(ref_bf) * 1.0e-2));
            }
        }
    }

    // shared3 (q + k + v with unaligned N!) across M=1,4,8,17,31
    {
        var wq = try makeSyntheticQadWeight(al, 192, k, 0x7401);
        defer wq.deinit(al);
        var wk = try makeSyntheticQadWeight(al, 37, k, 0x7402);
        defer wk.deinit(al);
        var wv = try makeSyntheticQadWeight(al, 19, k, 0x7403);
        defer wv.deinit(al);
        for ([_]usize{ 1, 4, 8, 17, 31 }) |m| {
            if (m >= 2 and !naxCoopAvailable()) continue;
            const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .bfloat16, 0x7500 + m);
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            var outs3 = [_]Arr{ api.none, api.none, api.none };
            defer for (outs3) |a| api.free(a);
            try matmulShared(s, act.arr, &.{ wq.w, wk.w, wv.w }, &outs3, .hybrid, .float32);
            for ([_]struct { out: Arr, wt: CpuQadWeight }{
                .{ .out = outs3[0], .wt = wq },
                .{ .out = outs3[1], .wt = wk },
                .{ .out = outs3[2], .wt = wv },
            }) |pair| {
                const ref = try cpuRefQadFp64(al, act.host, pair.wt, m, false, m >= 2);
                defer al.free(ref);
                const met = try evalMetrics(al, pair.out, ref);
                try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
            }
        }

        // Direct validation of bn16 single + shared2/3/4 vs CPU FP64 & error/fallback contracts.
        if (naxCoopAvailable()) {
            const act4 = try makeSyntheticAct(al, &.{ 4, @intCast(k) }, .float16, 0x7604);
            defer {
                api.free(act4.arr);
                al.free(act4.host);
            }
            const ref_q = try cpuRefQadFp64(al, act4.host, wq, 4, false, false);
            defer al.free(ref_q);
            const y_bn16 = try launchNaxKparF16Bn16(act4.arr, wq.w, 4, .float32);
            defer api.free(y_bn16);
            const m_bn16 = try evalMetrics(al, y_bn16, ref_q);
            try testing.expect(m_bn16.rmse < 5.0e-4 and m_bn16.cossim >= 0.999999);

            try testing.expect(canFuseSwiglu(.hybrid, 1));
            try testing.expect(canFuseSwiglu(.hybrid, 8));
            try testing.expect(canFuseSwiglu(.hybrid, 31));
            try testing.expect(!canFuseSwiglu(.hybrid, 32));
            try testing.expect(!canFuseSwiglu(.w4a8, 4));
            try expectError(error.UnsupportedFusedSwiglu, matmulSwiglu(s, act4.arr, wq.w, wq.w, .w4a8, .float32));
            try expectError(error.InvalidSharedArgs, matmulSwiglu(s, act4.arr, wq.w, wk.w, .hybrid, .float32));
        }

        // Non-NAX M=1..32 fuses SwiGLU via Metal 3.2 smat_kpar_f16_{m8_,}n16_swiglu; M>32 falls back.
        {
            const sc = device.withProfile(device.simdOnly());
            defer sc.end();
            try testing.expect(canFuseSwiglu(.hybrid, 1));
            try testing.expect(canFuseSwiglu(.hybrid, 4));
            try testing.expect(canFuseSwiglu(.hybrid, 16));
            try testing.expect(canFuseSwiglu(.hybrid, 32));
            try testing.expect(!canFuseSwiglu(.hybrid, 33));
        }
    }
}

test "qad_int4: prefill_w4a8 cross-group accumulation never overflows fp16 range on large K / coherent rows" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    // M=64 hits PREFILL_W4A8_64X64_16X64_SOURCE; K=4096 (KG=16) with scale=0.25 and coherent x=0.01
    // yields |y| ~ 120 (finite) while un-rescaled |y / ts0| ~ 1.5e6 >> 65504 (HALF_MAX).
    // A half4 accumulator overflows to +inf/NaN; float4 matches CPU FP64 accurately.
    const m: usize = 64;
    const n: usize = 64;
    const k: usize = 4096;
    const k_half = k / 2;
    const kg = k / GROUP_SIZE;

    const w_pk = try al.alloc(u8, n * k_half);
    defer al.free(w_pk);
    @memset(w_pk, 0xFF); // q = 15 everywhere
    const w_sc = try al.alloc(f16, n * kg);
    defer al.free(w_sc);
    @memset(w_sc, @as(f16, 0.25));
    const w_off = try al.alloc(f16, n * kg);
    defer al.free(w_off);
    // First half groups positive (+7), second half negative (-5) -> tests both large positive peak and cancellation.
    for (0..n) |col| {
        for (0..kg) |g| {
            w_off[col * kg + g] = if (g < kg / 2) @as(f16, -8.0) else @as(f16, -20.0);
        }
    }
    var w = blk: {
        const pk_arr = try api.newData(w_pk.ptr, &.{ @intCast(n), @intCast(k_half) }, .uint8);
        errdefer api.free(pk_arr);
        const sc_arr = try api.newData(w_sc.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
        errdefer api.free(sc_arr);
        const off_arr = try api.newData(w_off.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
        errdefer api.free(off_arr);
        break :blk try Weight.init(pk_arr, sc_arr, off_arr);
    };
    defer w.deinit();

    const wt = CpuQadWeight{ .w = w, .w_pk = w_pk, .w_sc = w_sc, .w_off = w_off };
    const x_host = try al.alloc(f32, m * k);
    defer al.free(x_host);
    const x_val = roundToDtypeF32(0.01, .bfloat16);
    @memset(x_host, x_val);
    const x_f32 = try api.newData(x_host.ptr, &.{ @intCast(m), @intCast(k) }, .float32);
    defer api.free(x_f32);
    const x_bf = try api.astype(x_f32, .bfloat16);
    defer api.free(x_bf);

    const ref = try cpuRefQadFp64(al, x_host, wt, m, true, false);
    defer al.free(ref);

    const y = try matmul(s, x_bf, w, .w4a8, .float32);
    defer api.free(y);
    const got = try api.data(f32, y);
    try testing.expectEqual(ref.len, got.len);
    for (got, ref) |gv, rv| {
        try testing.expect(std.math.isFinite(gv));
        try testing.expect(@abs(@as(f64, gv) - rv) <= @max(1.0e-2, @abs(rv) * 1.0e-3));
    }
}

test "qad_int4: non-NAX Metal 3.2 kpar_f16 ({m8_,}n16 + shared2/3/4 + swiglu) and db smat_w4a16 parity" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");
    const scope = device.withProfile(device.simdOnly());
    defer scope.end();

    const k: usize = 512;
    var w0 = try makeSyntheticQadWeight(al, 192, k, 0x8101);
    defer w0.deinit(al);
    var w1 = try makeSyntheticQadWeight(al, 37, k, 0x8102);
    defer w1.deinit(al);
    var w2 = try makeSyntheticQadWeight(al, 19, k, 0x8103);
    defer w2.deinit(al);
    var w3 = try makeSyntheticQadWeight(al, 5, k, 0x8104);
    defer w3.deinit(al);
    var w0u = try makeSyntheticQadWeight(al, 192, k, 0x8105);
    defer w0u.deinit(al);
    var w2u = try makeSyntheticQadWeight(al, 19, k, 0x8106);
    defer w2u.deinit(al);

    // 1. Single matmul across M=1,2,4,7,8,9,15,16,17,32,33,65,130, N=192/19, bf16+f16, out=bf16/f16/f32.
    const ms = [_]usize{ 1, 2, 4, 7, 8, 9, 15, 16, 17, 32, 33, 65, 130 };
    for (ms) |m| {
        for ([_]Dtype{ .bfloat16, .float16 }) |in_dt| {
            const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, in_dt, 0x8200 + m * 7 + @as(u64, @intCast(@backingInt(in_dt))));
            defer {
                api.free(act.arr);
                al.free(act.host);
            }
            for ([_]CpuQadWeight{ w0, w2 }) |wt| {
                const ref = try cpuRefQadFp64(al, act.host, wt, m, false, false);
                defer al.free(ref);
                for ([_]Dtype{ .float32, .float16, .bfloat16 }) |out_dt| {
                    const y = try matmul(s, act.arr, wt.w, .hybrid, out_dt);
                    defer api.free(y);
                    try testing.expectEqual(out_dt, api.dtype(y));
                    const met = try evalMetrics(al, y, ref);
                    const rmse_lim: f64 = if (out_dt == .bfloat16) 5.0e-3 else 1.5e-3;
                    const cos_lim: f64 = if (out_dt == .bfloat16) 0.9999 else 0.99999;
                    try testing.expect(met.rmse < rmse_lim and met.cossim >= cos_lim);
                }
            }
        }
    }

    // 2. Fused shared2/3/4 and SwiGLU across M=2,4,7,8,9,15,16,17,32 (covers both m8_n16 and n16!).
    for ([_]usize{ 2, 4, 7, 8, 9, 15, 16, 17, 32 }) |m| {
        const act = try makeSyntheticAct(al, &.{ @intCast(m), @intCast(k) }, .bfloat16, 0x8300 + m);
        defer {
            api.free(act.arr);
            al.free(act.host);
        }
        var o2 = [_]Arr{ api.none, api.none };
        defer for (o2) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w2.w }, &o2, .hybrid, .float32);
        for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = o2[0], .wt = w0 }, .{ .out = o2[1], .wt = w2 } }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, m, false, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }

        var o3 = [_]Arr{ api.none, api.none, api.none };
        defer for (o3) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w1.w, w2.w }, &o3, .hybrid, .float32);
        for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = o3[0], .wt = w0 }, .{ .out = o3[1], .wt = w1 }, .{ .out = o3[2], .wt = w2 } }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, m, false, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }

        var o4 = [_]Arr{ api.none, api.none, api.none, api.none };
        defer for (o4) |a| api.free(a);
        try matmulShared(s, act.arr, &.{ w0.w, w1.w, w2.w, w3.w }, &o4, .hybrid, .float32);
        for ([_]struct { out: Arr, wt: CpuQadWeight }{ .{ .out = o4[0], .wt = w0 }, .{ .out = o4[1], .wt = w1 }, .{ .out = o4[2], .wt = w2 }, .{ .out = o4[3], .wt = w3 } }) |pair| {
            const ref = try cpuRefQadFp64(al, act.host, pair.wt, m, false, false);
            defer al.free(ref);
            const met = try evalMetrics(al, pair.out, ref);
            try testing.expect(met.rmse < 5.0e-4 and met.cossim >= 0.999999);
        }

        inline for ([_]struct { g: CpuQadWeight, u: CpuQadWeight }{ .{ .g = w0, .u = w0u }, .{ .g = w2, .u = w2u } }) |pair| {
            var gu = [_]Arr{ api.none, api.none };
            defer for (gu) |a| api.free(a);
            try matmulShared(s, act.arr, &.{ pair.g.w, pair.u.w }, &gu, .hybrid, .float32);
            const gv = try api.data(f32, gu[0]);
            const uv = try api.data(f32, gu[1]);
            const y_sw = try matmulSwiglu(s, act.arr, pair.g.w, pair.u.w, .hybrid, .float32);
            defer api.free(y_sw);
            const got = try api.data(f32, y_sw);
            for (got, gv, uv) |got_v, g_v, u_v| {
                const ref_v: f32 = (g_v / (1.0 + @exp(-g_v))) * u_v;
                try testing.expect(@abs(got_v - ref_v) <= 1.0e-3);
            }
        }
    }

    // 3. Exact cancellation (q=7, off=-7, sc=fp16(0.01) -> exact 0.0) and extreme BF16 clamping (no inf/NaN!).
    {
        const n_c: usize = 32;
        const w_pk = try al.alloc(u8, n_c * (k / 2));
        defer al.free(w_pk);
        @memset(w_pk, 0x77);
        const w_sc = try al.alloc(f16, n_c * (k / GROUP_SIZE));
        defer al.free(w_sc);
        @memset(w_sc, @as(f16, @floatCast(@as(f32, 0.01))));
        const w_off = try al.alloc(f16, n_c * (k / GROUP_SIZE));
        defer al.free(w_off);
        @memset(w_off, @as(f16, -7.0));
        var wc = blk: {
            const pk_a = try api.newData(w_pk.ptr, &.{ @intCast(n_c), @intCast(k / 2) }, .uint8);
            const sc_a = try api.newData(w_sc.ptr, &.{ @intCast(n_c), @intCast(k / GROUP_SIZE) }, .float16);
            const off_a = try api.newData(w_off.ptr, &.{ @intCast(n_c), @intCast(k / GROUP_SIZE) }, .float16);
            break :blk try Weight.init(pk_a, sc_a, off_a);
        };
        defer wc.deinit();

        const x_ext_host = try al.alloc(f32, 33 * k);
        defer al.free(x_ext_host);
        for (x_ext_host, 0..) |*v, idx| v.* = if ((idx & 1) == 0) 1.0e8 else -1.0e8;
        const x_ext_f32 = try api.newData(x_ext_host.ptr, &.{ 33, @intCast(k) }, .float32);
        defer api.free(x_ext_f32);
        const x_ext_bf = try api.astype(x_ext_f32, .bfloat16);
        defer api.free(x_ext_bf);

        for ([_]usize{ 4, 16, 33 }) |m| {
            const xm = try api.slice(x_ext_bf, &.{ 0, 0 }, &.{ @intCast(m), @intCast(k) }, &.{ 1, 1 });
            defer api.free(xm);
            const yc = try matmul(s, xm, wc, .hybrid, .float32);
            defer api.free(yc);
            for (try api.data(f32, yc)) |v| try testing.expectEqual(@as(f32, 0.0), v);
            const yw = try matmul(s, xm, w2.w, .hybrid, .float32);
            defer api.free(yw);
            for (try api.data(f32, yw)) |v| try testing.expect(std.math.isFinite(v));
        }
    }
}
