//! Shared STQ trellis trunk bank & host LRU embedding gather machinery (`sushi_trellis`).
//!
//! Unifies the mechanical STQ bank plumbing shared across STQ architectures:
//! - `Quant` config-block parsing (`trunk_quant`, `expert_quant`, `synthetic`)
//! - `Bank` / `Lin` trunk descriptors & dense/decoded/i8/row32/counted/normed/SwiGLU dispatch
//! - `routedClamped` pair-major/pack-order routed MoE dispatch (pre-SiLU or post-SiLU clamp)
//! - `EmbedGather` host LRU decoded 128-id block gather with full shape validation AND exact
//!   `+ @sizeOf(Blocks)` cache byte accounting
const std = @import("std");
const trellis_call = @import("call.zig");
const builtin = @import("builtin");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const format = @import("expert_trellis.zig");
const kernels = @import("expert_trellis_kernels.zig");
const project_rows = @import("project_rows.zig");
const linear = @import("linear.zig");
const trunk = @import("trunk.zig");
const trunk_gemm = @import("trunk_gemm.zig");
const rate_groups = @import("rate_groups.zig");
const root = @import("root.zig");
const Arr = mlx.mlx_array;

/// What an STQ pack's `config.json` stamps: how its trunk banks and routed experts decode, and whether its codes are
/// synthetic (`--synthetic-codes`: the format is real, the weights are not). A BF16 checkpoint has neither block.
pub const Quant = struct {
    trunk: ?format.Decode = null,
    expert: ?format.Decode = null,
    synthetic: bool = false,
};

/// Parses a single STQ quant block (`trunk_quant` or `expert_quant`). Refuses non-tabled (EXL3) codebooks.
pub fn stqDecode(block: std.json.Value) !format.Decode {
    const spec = try root.parseQuantBlock(block);
    if (!spec.codebook.hasTable()) return error.NonStqCodebook;
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

/// Parses top-level `trunk_quant`, `expert_quant`, and `synthetic` from `config.json`'s root object.
pub fn parseQuant(obj: std.json.ObjectMap) !Quant {
    var q: Quant = .{};
    if (obj.get("trunk_quant")) |b| q.trunk = try stqDecode(b);
    if (obj.get("expert_quant")) |b| q.expert = try stqDecode(b);
    if (obj.get("synthetic")) |v| q.synthetic = v == .bool and v.bool;
    return q;
}

/// `parseQuant` over a `config.json` text slice.
pub fn parseQuantText(gpa: std.mem.Allocator, text: []const u8) !Quant {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.NonStqConfigObject;
    return parseQuant(parsed.value.object);
}

/// `parseQuant` over `config.json` in `dir`.
pub fn readQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Quant {
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const text = try d.readFileAlloc(io, "config.json", gpa, .limited(1 << 20));
    defer gpa.free(text);
    return parseQuantText(gpa, text);
}

/// A one-bank trellis linear: `w` U16 `[1, in/16, out/16, n]`, `suh` F16 `[1, in]`, `svh` F16 `[1, out]`.
pub const Bank = struct {
    w: Arr,
    suh: Arr,
    svh: Arr,
    dec: format.Decode,

    pub fn inDim(self: Bank) c_int {
        return mlx.getShape(self.w)[1] * 16;
    }

    pub fn outDim(self: Bank) c_int {
        return mlx.getShape(self.w)[2] * 16;
    }
};

/// A trunk linear `[out, in]`: stored dense weight (BF16 in the release) or STQ trellis bank (`stq`).
pub const Lin = struct {
    w: Arr = .{ .ctx = null },
    stq: ?Bank = null,

    pub fn dense(w: Arr) Lin {
        return .{ .w = w };
    }
};

/// Cap on a trunk bank decoded to f16 for one wide forward (128 MiB of f16).
pub const decoded_max_weights: usize = 1 << 26;

/// Policy knobs for `apply` and `applyStored`, preserving arch-specific joined-row and output-precision contracts.
pub const ApplyOpts = struct {
    joined_rows_max: c_int,
    lm_head_nax: bool = false,
    i8_row32: bool = true,
    /// When true, `17..32`-row joined projections round input through BF16 into FP32 so `projectRowsI8` writes FP32
    /// directly without BF16 output quantization; when false, `projectRowsI8` writes BF16 and widens to FP32.
    row32_f32_out: bool = false,
    /// When true, `applyWideDecoded` defers to int8 NAX prefill whenever `bankInt8Serves(b)` holds.
    wide_decoded_skip_i8: bool = false,
};

fn isEngineStream(s: mlx.mlx_stream) bool {
    return if (comptime @hasDecl(mlx, "engine")) mlx.engine.isStream(s) else false;
}

const DtypeView = struct {
    arr: Arr,
    owned: bool,

    fn deinit(self: DtypeView) void {
        if (self.owned) _ = mlx.mlx_array_free(self.arr);
    }
};

fn castArray(s: mlx.mlx_stream, x: Arr, dt: mlx.mlx_dtype) !Arr {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    return out;
}

/// Borrows `x` directly when its dtype already equals `dt` (zero copy / zero MLX graph node),
/// otherwise casts to `dt` and owns the temporary until `deinit`.
fn asDtype(s: mlx.mlx_stream, x: Arr, dt: mlx.mlx_dtype) !DtypeView {
    if (mlx.mlx_array_dtype(x) == dt) return .{ .arr = x, .owned = false };
    return .{ .arr = try castArray(s, x, dt), .owned = true };
}

/// Whether a wide chunk's rows through the bank can take `applyInner`: past the multi-row arms, as wide as the bank,
/// its output in whole 128-column tiles.
pub fn wideInnerApplies(x: Arr, b: Bank, joined_rows_max: c_int) bool {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_wideInnerApplies", .{x, b, joined_rows_max});
    const sh = mlx.getShape(x);
    return linear.force_arm == null and sh.len == 2 and sh[0] > @max(joined_rows_max, project_rows.PROJECT_ROWS_MAX) and
        sh[1] == b.inDim() and @rem(b.outDim(), 128) == 0;
}

/// Whether zero-middleman `int8 x int8` NAX prefill serves `b`.
pub fn bankInt8Serves(b: Bank) bool {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_bankInt8Serves", .{b});
    const sh = mlx.getShape(b.w);
    if (sh.len != 4 or @rem(b.inDim(), 128) != 0) return false;
    const rate = kernels.packedRate(sh[3]) catch return false;
    return kernels.int8NaxServes(b.dec, rate, b.outDim());
}

fn joinedWide(x: Arr, joined_rows_max: c_int) bool {
    const sh = mlx.getShape(x);
    if (sh.len != 2) return false;
    return sh[0] > project_rows.PROJECT_ROWS_MAX and sh[0] <= joined_rows_max;
}

pub fn joinedRow32(x: Arr, joined_rows_max: c_int) bool {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_joinedRow32", .{x, joined_rows_max});
    const sh = mlx.getShape(x);
    if (sh.len != 2) return false;
    return sh[0] > project_rows.ROWS_NAX_BF16_MAX and sh[0] <= joined_rows_max;
}

/// The bank's GEMM of rows already prepared (`prepareIndexed`'s f16 rows), before its finish: decoded to f16 and
/// multiplied where that serves, in the sorted GEMM's K order (the fused arm where MLX would split K), else the sorted
/// GEMM. Caller owns the returned array.
pub fn applyPreparedInner(s: mlx.mlx_stream, prepared: Arr, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyPreparedInner", .{s, prepared, b});
    const sh = mlx.getShape(prepared);
    const rows = sh[0];
    const in = sh[1];
    const out = b.outDim();
    const weights: usize = @as(usize, @intCast(in)) * @as(usize, @intCast(out));
    const exact_order = trunk_gemm.denseOrderMatches(rows, in, out);
    const use_decoded = trunk_gemm.decodedCanServe() and linear.force_arm == null and
        rows >= trunk_gemm.DECODED_MIN_ROWS and weights <= decoded_max_weights and
        (exact_order or isEngineStream(s));
    try b.dec.requireTable();
    kernels.setDecodeParams(b.dec);
    const inputs = try linear.gemmInputs(1, @intCast(rows), kernels.gemmWindowRows());
    if (use_decoded) {
        trunk_gemm.decoded_calls += 1;
        const w = try trunk_gemm.decodeDenseFor(s, b.w, b.dec);
        defer _ = mlx.mlx_array_free(w);
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, w, s));
        var mm = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(mm);
        if (exact_order) {
            try mlx.check(mlx.mlx_matmul(&mm, prepared, wt, s));
        } else if (comptime @hasDecl(mlx, "engine")) {
            const arm_m: usize = @max(1025, @as(usize, @intCast(@divTrunc(in, 3))) + 1);
            try mlx.check(mlx.engine.matmulRowsAs(&mm, prepared, wt, arm_m));
        } else unreachable;
        return mm;
    }
    return kernels.innerGemmSortedTable(s, prepared, b.w, inputs.slots, kernels.gemmWindowRows(), true, inputs.tab);
}

/// `applyPreparedInner` of `x` prepared for the bank. Caller owns the returned array.
pub fn applyInner(s: mlx.mlx_stream, x: Arr, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyInner", .{s, x, b});
    try b.dec.requireTable();
    kernels.setDecodeParams(b.dec);
    const xb = try asDtype(s, x, .bfloat16);
    defer xb.deinit();
    const rows = mlx.getShape(xb.arr)[0];
    const inputs = try linear.gemmInputs(1, @intCast(rows), kernels.gemmWindowRows());
    const prepared = try kernels.prepareIndexed(s, xb.arr, b.suh, inputs.slots);
    defer _ = mlx.mlx_array_free(prepared);
    return applyPreparedInner(s, prepared, b);
}

/// `applyPreparedInner` and its finish, BF16 rows. Caller owns the returned array.
pub fn applyPreparedStored(s: mlx.mlx_stream, prepared: Arr, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyPreparedStored", .{s, prepared, b});
    const inner = try applyPreparedInner(s, prepared, b);
    defer _ = mlx.mlx_array_free(inner);
    const inputs = try linear.gemmInputs(1, @intCast(mlx.getShape(prepared)[0]), kernels.gemmWindowRows());
    return kernels.finishIndexedAs(s, inner, b.svh, inputs.slots, .bfloat16);
}

pub fn applyPreparedInnerI8(s: mlx.mlx_stream, prepared: kernels.PreparedI8, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyPreparedInnerI8", .{s, prepared, b});
    try b.dec.requireTable();
    return kernels.innerDenseNaxI8For(s, prepared, b.w, b.dec);
}

pub fn applyInnerI8(s: mlx.mlx_stream, x: Arr, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyInnerI8", .{s, x, b});
    try b.dec.requireTable();
    const xb = try asDtype(s, x, .bfloat16);
    defer xb.deinit();
    const rows = mlx.getShape(xb.arr)[0];
    const inputs = try linear.gemmInputs(1, @intCast(rows), kernels.gemmWindowRows());
    var prepared = try kernels.prepareIndexedI8(s, xb.arr, b.suh, inputs.slots);
    defer prepared.deinit();
    return kernels.innerDenseNaxI8For(s, prepared, b.w, b.dec);
}

pub fn applyPreparedStoredI8(s: mlx.mlx_stream, prepared: kernels.PreparedI8, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyPreparedStoredI8", .{s, prepared, b});
    const inner = try applyPreparedInnerI8(s, prepared, b);
    defer _ = mlx.mlx_array_free(inner);
    const inputs = try linear.gemmInputs(1, @intCast(mlx.getShape(prepared.q)[0]), kernels.gemmWindowRows());
    return kernels.finishIndexedAs(s, inner, b.svh, inputs.slots, .bfloat16);
}

/// A wide chunk through a bank the shared decoded arm refuses (past `trunk_gemm.DECODED_MAX_WEIGHTS`, or a K order
/// only the fused arm keeps): `applyPreparedStored` of its prepared rows, the sorted GEMM's bytes. Null where the
/// shared arms serve. Caller owns the returned array.
pub fn applyWideDecoded(s: mlx.mlx_stream, x: Arr, b: Bank, skip_if_int8: bool) anyerror!?Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyWideDecoded", .{s, x, b, skip_if_int8});
    if (skip_if_int8 and bankInt8Serves(b)) return null;
    if (!trunk_gemm.decodedCanServe() or linear.force_arm != null) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 2) return null;
    const rows = sh[0];
    const in = sh[1];
    if (rows < trunk_gemm.DECODED_MIN_ROWS or in != b.inDim()) return null;
    const out = b.outDim();
    const weights: usize = @as(usize, @intCast(in)) * @as(usize, @intCast(out));
    if (weights > decoded_max_weights) return null;
    const exact_order = trunk_gemm.denseOrderMatches(rows, in, out);
    if (weights <= trunk_gemm.DECODED_MAX_WEIGHTS and exact_order) return null;
    if (!exact_order and !isEngineStream(s)) return null;
    try b.dec.requireTable();
    kernels.setDecodeParams(b.dec);
    const xb = try asDtype(s, x, .bfloat16);
    defer xb.deinit();
    const inputs = try linear.gemmInputs(1, @intCast(rows), kernels.gemmWindowRows());
    const prepared = try kernels.prepareIndexed(s, xb.arr, b.suh, inputs.slots);
    defer _ = mlx.mlx_array_free(prepared);
    return try applyPreparedStored(s, prepared, b);
}

/// `x · Wᵀ` through the bank as FP32. Caller owns the returned array.
pub fn apply(s: mlx.mlx_stream, x: Arr, b: Bank, opts: ApplyOpts) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_apply", .{s, x, b, opts});
    if (joinedRow32(x, opts.joined_rows_max)) {
        const lopts: linear.Opts = .{
            .rows = .{ .exact = true, .wide = true, .lm_head_nax = opts.lm_head_nax, .i8_row32 = opts.i8_row32 },
            .decoded_billed = true,
        };
        if (opts.row32_f32_out) {
            const xf = if (mlx.mlx_array_dtype(x) == .float32) blk: {
                const xb = try castArray(s, x, .bfloat16);
                defer _ = mlx.mlx_array_free(xb);
                break :blk try castArray(s, xb, .float32);
            } else try castArray(s, x, .float32);
            defer _ = mlx.mlx_array_free(xf);
            return linear.linearWith(s, xf, .{ .trellis = b.w, .suh = b.suh, .svh = b.svh }, b.dec, lopts);
        }
        const xb = try asDtype(s, x, .bfloat16);
        defer xb.deinit();
        const y = try linear.linearWith(s, xb.arr, .{ .trellis = b.w, .suh = b.suh, .svh = b.svh }, b.dec, lopts);
        defer _ = mlx.mlx_array_free(y);
        return castArray(s, y, .float32);
    }
    const wide = joinedWide(x, opts.joined_rows_max);
    if (!wide) {
        if (try applyWideDecoded(s, x, b, opts.wide_decoded_skip_i8)) |y| {
            defer _ = mlx.mlx_array_free(y);
            return castArray(s, y, .float32);
        }
    }
    return trunk.matmulThruBf16With(s, x, b.w, b.suh, b.svh, b.dec, wide, opts.lm_head_nax);
}

/// `apply` returning BF16 rows directly. Caller owns the returned array.
pub fn applyStored(s: mlx.mlx_stream, x: Arr, b: Bank, opts: ApplyOpts) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyStored", .{s, x, b, opts});
    if (joinedRow32(x, opts.joined_rows_max)) {
        const xb = try asDtype(s, x, .bfloat16);
        defer xb.deinit();
        const lopts: linear.Opts = .{
            .rows = .{ .exact = true, .wide = true, .i8_row32 = opts.i8_row32 },
            .decoded_billed = true,
        };
        return linear.linearWith(s, xb.arr, .{ .trellis = b.w, .suh = b.suh, .svh = b.svh }, b.dec, lopts);
    }
    const wide = joinedWide(x, opts.joined_rows_max);
    if (!wide) {
        if (try applyWideDecoded(s, x, b, opts.wide_decoded_skip_i8)) |y| return y;
        if (mlx.mlx_array_dtype(x) == .float32) return trunk.matmulThruBf16Stored(s, x, b.w, b.suh, b.svh, b.dec);
        const xb = try asDtype(s, x, .bfloat16);
        defer xb.deinit();
        return trunk.matmul(s, xb.arr, b.w, b.suh, b.svh, b.dec, false);
    }
    const xb = try asDtype(s, x, .bfloat16);
    defer xb.deinit();
    return trunk.matmul(s, xb.arr, b.w, b.suh, b.svh, b.dec, true);
}

/// `RMSNorm_w(apply(x, b))` with the bank's finish and the norm in one dispatch, `x` [T, in]; null where one launch
/// does not serve it. Caller owns the returned array.
pub fn applyNormed(s: mlx.mlx_stream, x: Arr, b: Bank, w: Arr, eps: f32) anyerror!?Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyNormed", .{s, x, b, w, eps});
    if (mlx.getShape(x).len != 2) return null;
    const scope = host_side.enter(s);
    defer scope.end();
    const eps_val = [_]f32{eps};
    const e = try host_side.made(mlx.mlx_array_new_data(&eps_val, &[_]c_int{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(e);
    return trunk.matmulThruBf16Normed(s, x, b.w, b.suh, b.svh, b.dec, w, e);
}

/// `apply(x, b)` left as its launch's k-split partials; null where `apply` folds its finish or does not serve.
pub fn applyParts(s: mlx.mlx_stream, x: Arr, b: Bank) anyerror!?linear.Parts {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyParts", .{s, x, b});
    return trunk.matmulThruBf16Parts(s, x, b.w, b.suh, b.svh, b.dec);
}

/// `apply(x, b)` in one launch that finishes its own partials on a stream with a counter page; null where unavailable.
pub fn applyFinished(s: mlx.mlx_stream, x: Arr, b: Bank) anyerror!?Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applyFinished", .{s, x, b});
    return trunk.matmulThruBf16Counted(s, x, b.w, b.suh, b.svh, b.dec);
}

/// `silu(apply(x, gate)) · apply(x, up)` of `x` [T, in] f32 in one launch; null where unavailable.
pub fn applySwiglu(s: mlx.mlx_stream, x: Arr, gate: Bank, up: Bank) anyerror!?Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_applySwiglu", .{s, x, gate, up});
    if (!std.meta.eql(gate.dec, up.dec)) return null;
    return trunk.matmulThruBf16Swiglu(
        s,
        x,
        .{ .w = gate.w, .s = gate.suh, .b = gate.svh },
        .{ .w = up.w, .s = up.suh, .b = up.svh },
        gate.dec,
    );
}

/// Builds an evaluated `[in, in]` BF16 identity matrix once so `decodeDenseWithEye` can reuse it across layers.
pub fn makeIdentityBf16(gpa: std.mem.Allocator, s: mlx.mlx_stream, in: usize) !Arr {
    const host = host_side.enter(s);
    defer host.end();
    const eye = try gpa.alloc(f32, in * in);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..in) |i| eye[i * in + i] = 1;
    const x = try host_side.made(mlx.mlx_array_new_data(eye.ptr, &[_]c_int{ @intCast(in), @intCast(in) }, 2, .float32));
    defer _ = mlx.mlx_array_free(x);
    const out = try castArray(s, x, .bfloat16);
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Decodes `b` to a dense BF16 `[out, in]` using a pre-built `[in, in]` BF16 identity matrix.
pub fn decodeDenseWithEye(s: mlx.mlx_stream, b: Bank, eye_bf16: Arr) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_decodeDenseWithEye", .{s, b, eye_bf16});
    const was_i8 = kernels.int8_prefill_force;
    kernels.int8_prefill_force = false;
    defer kernels.int8_prefill_force = was_i8;
    // Row i of the product is column i of W: [in, out] = Wᵀ, exact in BF16 (one term a sum).
    const wt = try trunk.matmul(s, eye_bf16, b.w, b.suh, b.svh, b.dec, false);
    defer _ = mlx.mlx_array_free(wt);
    var t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, wt, &[_]c_int{ 1, 0 }, 2, s));
    const bf = try asDtype(s, t, .bfloat16);
    defer bf.deinit();
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, bf.arr, false, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Decodes `b` to a dense BF16 `[out, in]` via the identity's rows through the kernel. Caller owns the result.
pub fn decodeDense(gpa: std.mem.Allocator, s: mlx.mlx_stream, b: Bank) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_decodeDense", .{gpa, s, b});
    const eye = try makeIdentityBf16(gpa, s, @intCast(b.inDim()));
    defer _ = mlx.mlx_array_free(eye);
    return decodeDenseWithEye(s, b, eye);
}

/// Runs routed MoE over `x` `[T, D]` through a clamped rate-grouped trellis bank (`clamp_mode` selects pre-SiLU or
/// post-SiLU clamping with positive integer `lim`), returning `[T, D]` in `out_dt`. Caller owns the result.
pub fn routedClamped(
    s: mlx.mlx_stream,
    dec: format.Decode,
    clamp_mode: root.ClampMode,
    lim: c_int,
    rb: *const rate_groups.Ragged,
    x: Arr,
    picks: Arr,
    weights: Arr,
    out_dt: mlx.mlx_dtype,
    routed_nax: bool,
) anyerror!Arr {
    if (comptime trellis_call.remote) return trellis_call.call("stq_bank_routedClamped", .{s, dec, clamp_mode, lim, rb, x, picks, weights, out_dt, routed_nax});
    const sh = mlx.getShape(picks);
    const t = sh[0];
    const k = sh[1];
    const picks_u = try asDtype(s, picks, .uint32);
    defer picks_u.deinit();
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, picks_u.arr, &[_]c_int{t * k}, 1, s));

    const weights_f = try asDtype(s, weights, .float32);
    defer weights_f.deinit();
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_reshape(&scores, weights_f.arr, &[_]c_int{t * k}, 1, s));

    const xb = try asDtype(s, x, .bfloat16);
    defer xb.deinit();

    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const y = if (@as(usize, @intCast(t)) <= kernels.DECODE_ROWS_MAX) switch (clamp_mode) {
        .pre_silu => try rate_groups.moeDecodeClampedWith(s, xb.arr, rb, flat, scores, k, .float32, null, null, lim, .{
            .routed_nax_off = !routed_nax,
            .nax_out_dtype = out_dt,
        }),
        .post_silu => try rate_groups.moeDecodePostSiluClamped(s, xb.arr, rb, flat, scores, k, .float32, null, null, lim),
    } else switch (clamp_mode) {
        .pre_silu => try rate_groups.moePrefillEarlyTo(s, xb.arr, rb, flat, scores, k, lim, null, out_dt),
        .post_silu => try rate_groups.moePrefillEarlyTo(s, xb.arr, rb, flat, scores, k, try root.signedClampLimit(.post_silu, lim), null, out_dt),
    };
    defer _ = mlx.mlx_array_free(y);

    const yc = try asDtype(s, y, out_dt);
    defer yc.deinit();
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, yc.arr, &[_]c_int{ t, mlx.getShape(x)[1] }, 2, s));
    return out;
}

/// Host STQ embedding gather with LRU decoded 128-id block cache (used off-GPU or as CPU oracle):
/// validates bank geometry (`[1, dim/16, vocab/16, n]`, 128-aligned `dim` and `vocab`, valid packed rate, scale sizes)
/// and accounts for both block slots and `@sizeOf(Blocks)` in `cacheBytes` / `bytes`.
pub const EmbedGather = struct {
    words: []u16,
    suh: []u16,
    svh: []u16,
    dim: usize,
    vocab: usize,
    n: u32,
    dec: format.Decode,
    cache: ?*Blocks = null,

    /// Decoded blocks, least recently used replaced first. A slot names its block only once its decode is whole.
    pub const Blocks = struct {
        rows: []f32,
        block: []u32,
        used: []u64,
        tick: u64 = 0,

        const none = std.math.maxInt(u32);

        fn slot(c: *const Blocks, s: usize) []f32 {
            const w = c.rows.len / c.block.len;
            return c.rows[s * w ..][0..w];
        }

        fn touch(c: *Blocks, s: usize) void {
            c.tick += 1;
            c.used[s] = c.tick;
        }

        fn find(c: *Blocks, b: u32) ?[]f32 {
            const s = std.mem.indexOfScalar(u32, c.block, b) orelse return null;
            c.touch(s);
            return c.slot(s);
        }

        fn oldest(c: *const Blocks) usize {
            return std.mem.indexOfMin(u64, c.used);
        }
    };

    /// The slots `cache_bytes` holds at `dim`.
    fn slotsFor(dim: usize, cache_bytes: u64) usize {
        if (dim == 0) return 0;
        const slot_bytes = std.math.mul(u64, @as(u64, dim), 128 * @sizeOf(f32)) catch return 0;
        return std.math.cast(usize, cache_bytes / slot_bytes) orelse std.math.maxInt(usize);
    }

    /// Bytes held by the host LRU block cache beside its copy of the bank, including `@sizeOf(Blocks)`.
    pub fn cacheBytes(dim: usize, cache_bytes: u64) u64 {
        const slots = slotsFor(dim, cache_bytes);
        if (slots == 0) return 0;
        const per_slot = (@as(u64, dim) *| 128 *| @sizeOf(f32)) +| @sizeOf(u32) +| @sizeOf(u64);
        return (@as(u64, slots) *| per_slot) +| @sizeOf(Blocks);
    }

    /// Test seam: the blocks `rows` has decoded in this process.
    pub var blocks_decoded: usize = 0;

    /// The default budget of decoded blocks a gather keeps (64 MiB).
    pub const block_cache_bytes: u64 = 64 << 20;

    /// A host copy of the bank's words and scales with the default LRU budget.
    pub fn of(gpa: std.mem.Allocator, b: Bank) !EmbedGather {
        return ofWith(gpa, b, block_cache_bytes);
    }

    /// `of`, keeping up to `cache_bytes` of decoded blocks. Refuses malformed bank/scale shapes by name.
    pub fn ofWith(gpa: std.mem.Allocator, b: Bank, cache_bytes: u64) !EmbedGather {
        for ([_]Arr{ b.w, b.suh, b.svh }) |a| try mlx.check(mlx.mlx_array_eval(a));
        const sh = mlx.getShape(b.w);
        if (sh.len != 4 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or sh[3] <= 0) return error.BadTrellisShape;
        const in_tiles: usize = @intCast(sh[1]);
        const out_tiles: usize = @intCast(sh[2]);
        const dim = std.math.mul(usize, in_tiles, 16) catch return error.BadTrellisShape;
        const vocab = std.math.mul(usize, out_tiles, 16) catch return error.BadTrellisShape;
        if (dim % 128 != 0 or vocab % 128 != 0) return error.BadTrellisShape;
        const n: u32 = @intCast(sh[3]);
        if (format.kFromPackedDim(n) == null) return error.BadTrellisShape;
        if (mlx.mlx_array_dtype(b.w) != .uint16 or
            mlx.mlx_array_dtype(b.suh) != .float16 or
            mlx.mlx_array_dtype(b.svh) != .float16) return error.BadTrellisShape;
        if (mlx.mlx_array_size(b.suh) < dim or mlx.mlx_array_size(b.svh) < vocab) return error.BadTrellisShape;
        const words_len = std.math.mul(usize, std.math.mul(usize, in_tiles, out_tiles) catch return error.BadTrellisShape, n) catch return error.BadTrellisShape;
        if (mlx.mlx_array_size(b.w) < words_len) return error.BadTrellisShape;
        try b.dec.requireTable();
        const words_src = (mlx.mlx_array_data_uint16(b.w) orelse return error.HostRead)[0..words_len];
        const suh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.suh) orelse return error.HostRead);
        const svh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.svh) orelse return error.HostRead);
        const words = try gpa.dupe(u16, words_src);
        errdefer gpa.free(words);
        const suh = try gpa.dupe(u16, suh_src[0..dim]);
        errdefer gpa.free(suh);
        const svh = try gpa.dupe(u16, svh_src[0..vocab]);
        errdefer gpa.free(svh);
        const slots = slotsFor(dim, cache_bytes);
        const cache: ?*Blocks = if (slots == 0) null else c: {
            const block_elems = std.math.mul(usize, dim, 128) catch return error.OutOfMemory;
            const kept_len = std.math.mul(usize, slots, block_elems) catch return error.OutOfMemory;
            const c = try gpa.create(Blocks);
            errdefer gpa.destroy(c);
            const kept = try gpa.alloc(f32, kept_len);
            errdefer gpa.free(kept);
            const block = try gpa.alloc(u32, slots);
            errdefer gpa.free(block);
            @memset(block, Blocks.none);
            const used = try gpa.alloc(u64, slots);
            @memset(used, 0);
            c.* = .{ .rows = kept, .block = block, .used = used };
            break :c c;
        };
        return .{ .words = words, .suh = suh, .svh = svh, .dim = dim, .vocab = vocab, .n = n, .dec = b.dec, .cache = cache };
    }

    pub fn deinit(self: *EmbedGather, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.suh);
        gpa.free(self.svh);
        if (self.cache) |c| {
            gpa.free(c.rows);
            gpa.free(c.block);
            gpa.free(c.used);
            gpa.destroy(c);
        }
    }

    /// Test seam: empties kept blocks so the next request for any block decodes it again.
    pub fn dropBlocks(self: EmbedGather) void {
        const c = self.cache orelse return;
        @memset(c.block, Blocks.none);
        @memset(c.used, 0);
    }

    /// Bytes the gather holds: the bank's stored bytes plus its decoded blocks, ids, ticks, and `Blocks` header.
    pub fn bytes(self: EmbedGather) u64 {
        const kept: u64 = if (self.cache) |c|
            @as(u64, c.rows.len) * @sizeOf(f32) + @as(u64, c.block.len) * @sizeOf(u32) + @as(u64, c.used.len) * @sizeOf(u64) + @sizeOf(Blocks)
        else
            0;
        return @as(u64, @sizeOf(u16)) * (@as(u64, self.words.len) + self.suh.len + self.svh.len) + kept;
    }

    /// Each id's row into `out` `[ids.len * dim]`, f32. Any id past the vocabulary is refused before mutating cache.
    pub fn rows(self: EmbedGather, gpa: std.mem.Allocator, ids: []const u32, out: []f32) !void {
        const d = self.dim;
        const want_out = std.math.mul(usize, ids.len, d) catch return error.BadTrellisShape;
        if (out.len != want_out) return error.BadTrellisShape;
        for (ids) |id| if (id >= self.vocab) return error.TokenOutOfRange;
        if (ids.len == 0) return;
        if (ids.len > std.math.maxInt(u32)) return error.BadTrellisShape;
        const order = try gpa.alloc(u32, ids.len);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sortUnstable(u32, order, ids, struct {
            fn lt(c: []const u32, a: u32, b: u32) bool {
                return if (c[a] != c[b]) c[a] < c[b] else a < b;
            }
        }.lt);
        const ot = self.vocab / 16;
        const sub = try gpa.alloc(u16, (d / 16) * 8 * self.n);
        defer gpa.free(sub);
        const own = try gpa.alloc(f32, if (self.cache == null) d * 128 else 0);
        defer gpa.free(own);
        var i: usize = 0;
        while (i < order.len) {
            const b = ids[order[i]] / 128;
            const b_usize: usize = b;
            const blk = (if (self.cache) |c| c.find(b) else null) orelse blk: {
                const s: ?usize = if (self.cache) |c| c.oldest() else null;
                const into = if (s) |k| self.cache.?.slot(k) else own;
                if (s) |k| self.cache.?.block[k] = Blocks.none;
                // The block's 8 output tiles over every input tile, in the bank's own order.
                for (0..d / 16) |tk| @memcpy(sub[tk * 8 * self.n ..][0 .. 8 * self.n], self.words[(tk * ot + b_usize * 8) * self.n ..][0 .. 8 * self.n]);
                try linear.decodeDense(gpa, sub, self.suh, self.svh[b_usize * 128 ..][0..128], d, 128, self.n, self.dec, into);
                if (builtin.is_test) blocks_decoded += 1;
                if (s) |k| {
                    self.cache.?.block[k] = b;
                    self.cache.?.touch(k);
                }
                break :blk into;
            };
            while (i < order.len and ids[order[i]] / 128 == b) : (i += 1) {
                const row = order[i];
                const col = ids[row] % 128;
                for (0..d) |k| out[row * d + k] = blk[k * 128 + col];
            }
        }
    }
};

test "stq_bank: EmbedGather.cacheBytes accounts for Blocks header, zero-slot budgets, and overflow bounds" {
    const t = std.testing;
    const dim: usize = 256;
    const block_bytes: u64 = dim * 128 * @sizeOf(f32);
    try t.expectEqual(@as(u64, 0), EmbedGather.cacheBytes(dim, 0));
    try t.expectEqual(@as(u64, 0), EmbedGather.cacheBytes(dim, block_bytes - 1));
    try t.expectEqual(@as(u64, 0), EmbedGather.cacheBytes(0, block_bytes));
    try t.expectEqual(@as(u64, 0), EmbedGather.cacheBytes(std.math.maxInt(usize), block_bytes));
    try t.expectEqual(std.math.maxInt(u64), EmbedGather.cacheBytes(1, std.math.maxInt(u64)));
    const two_slots = EmbedGather.cacheBytes(dim, 2 * block_bytes);
    const want = 2 * (block_bytes + @sizeOf(u32) + @sizeOf(u64)) + @sizeOf(EmbedGather.Blocks);
    try t.expectEqual(want, two_slots);
}
