//! FAST6-G1 uses packed int32 rows and one float32 scale per output channel.
//! FAST6 dense linear engine (`FAST6-PWL64-SWAR`, `BLK64-SPL42`, `G=64`, `6.25 bpw`).
//!
//! Legacy wire contract:
//! - Weights `w`: `int32`, shape `[N, K * 3 / 16]`, row-major, `K % 128 == 0`
//!   (`K = (w.shape[1] / 3) * 16`, `K_words % 24 == 0`), pre-rotated along `K` by
//!   `sm64_fwht128_v1`. Every `G = 64` weights packs into 12 contiguous `uint32` words
//!   (`48 bytes = 3 x uint4`, 16B aligned):
//!   - Words `0..7` (`H[0..7]`): high 4 bits `(u6 >> 2) & 0xF` (4 chunks of 16 weights).
//!   - Words `8..11` (`L[0..3]`): low 2 bits `u6 & 3` (4 chunks of 16 weights).
//! - Scales `sc`: `float16`, shape `[K / 64, N]` (group-major, contiguous in `N`, `G = 64` fixed).
//! - Routing:
//!   - `M <= 4` (or non-NAX fallback): FP16/BF16 `H128` rotation (`rotateA16Rows`, reusing
//!     `fast8_dense`'s precompiled metallib kernel) + coalesced W6A16 GEMV (zero activation
//!     quantization error on decode / small verify).
//!   - `5 <= M <= 64` (NAX, `N % 32 == 0`): `H128 + A128` activation quantization (`quantizeRows`,
//!     reusing `fast8_dense`'s precompiled metallib kernel) + double-buffered Metal 4 NAX
//!     `matmul2d(16, 32, 32)` verify kernel (`BM=16, BN=128, BK=64`, 4 SGs).
//!   - `M >= 65` (NAX, or unaligned `N % 32 != 0`): `H128 + A128` activation quantization +
//!     double-buffered Metal 4 NAX `matmul2d(16, 64, 32)` prefill kernel (`BM=64/128, BN=64, BK=128`).

const custom = @import("tensor/metallib_custom.zig");
const std = @import("std");
const mlx = @import("tensor.zig");
const nax_gate = @import("nax_gate.zig");
const fast8_dense = @import("fast8_dense.zig");
const fast6_g1_tables = @import("fast6_g1_tables.zig");
const test_support = @import("test_support.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

pub const KGrainOffset = fast8_dense.KGrainOffset;
pub const QuantizedActivation = fast8_dense.QuantizedActivation;
pub const rotateA16Rows = fast8_dense.rotateA16Rows;
pub const quantizeRows = fast8_dense.quantizeRows;

pub fn isFast6(w: mlx.mlx_array) bool {
    return w.ctx != null and mlx.mlx_array_dtype(w) == .int32;
}

/// Returns true if `(w, sc)` uses the `FAST6-G1` (`FAST6-V2-G1-EBCH12-C2K`) wire contract:
/// `w: int32 [N, K_words]` + `sc: float32 [1, N]`. Legacy `FAST6-v1` has `sc: float16 [K/64, N]`.
pub fn isFast6G1(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    return isFast6(w) and sc.ctx != null and mlx.mlx_array_dtype(sc) == .float32;
}

pub fn outDim(w: mlx.mlx_array) usize {
    return @intCast(mlx.getShape(w)[0]);
}

pub fn inDim(w: mlx.mlx_array) usize {
    const k_words = mlx.getShape(w)[1];
    return @intCast(@divExact(@as(i64, k_words), 3) * 16);
}

/// Returns `K` for either `FAST6-G1` (`sc: float32`) or legacy `FAST6-v1` (`sc: float16`), or `null` if invalid.
pub fn inDimFor(w: mlx.mlx_array, sc: mlx.mlx_array) ?usize {
    if (!isFast6(w) or sc.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[1] <= 0) return null;
    const k_words: usize = @intCast(wsh[1]);
    if (mlx.mlx_array_dtype(sc) == .float32) {
        return fast6_g1_tables.kFromWords(k_words);
    }
    if (mlx.mlx_array_dtype(sc) == .float16) {
        if (k_words % 24 != 0) return null;
        return (k_words / 3) * 16;
    }
    return null;
}

const msl = @import("kernels/fast6_dense_msl.zig");
pub const FAST6_SWAR_HEADER = msl.FAST6_SWAR_HEADER;
pub const FAST6_DEQUANT_HEADER = msl.FAST6_DEQUANT_HEADER;
pub const GEMV_W6A16_SOURCE = msl.GEMV_W6A16_SOURCE;
pub const DEQUANT_ROWS_SOURCE = msl.DEQUANT_ROWS_SOURCE;
pub const SCORE_SHORTLIST_SOURCE = msl.SCORE_SHORTLIST_SOURCE;
pub const W6A8_FALLBACK_SOURCE = msl.W6A8_FALLBACK_SOURCE;
pub const NAX_HEADER = msl.NAX_HEADER;
pub const NAX_VERIFY_SOURCE = msl.NAX_VERIFY_SOURCE;
pub const NAX_PREFILL_SOURCE = msl.NAX_PREFILL_SOURCE;
pub const G1_HEADER = msl.G1_HEADER;
pub const G1_QUANT_HEADER = msl.G1_QUANT_HEADER;
pub const G1_DEQUANT_HEADER = msl.G1_DEQUANT_HEADER;
pub const G1_NAX_HEADER = msl.G1_NAX_HEADER;
const g1_regnax_header = msl.g1_regnax_header;
pub const G1_QUANT_A8_SOURCE = msl.G1_QUANT_A8_SOURCE;
pub const G1_SG8X8_W6A16_SOURCE = msl.G1_SG8X8_W6A16_SOURCE;
pub const G1_SG8X8_F16_W6A16_SOURCE = msl.G1_SG8X8_F16_W6A16_SOURCE;
pub const G1_SMAT_W6A16_SOURCE = msl.G1_SMAT_W6A16_SOURCE;
pub const G1_DEQUANT_F16_SOURCE = msl.G1_DEQUANT_F16_SOURCE;
pub const G1_CAST_X_F16_SOURCE = msl.G1_CAST_X_F16_SOURCE;
pub const G1_GEMM_F16_SOURCE = msl.G1_GEMM_F16_SOURCE;
pub const G1_GEMM_F16_TILE_SOURCE = msl.G1_GEMM_F16_TILE_SOURCE;
pub const G1_GEMV_BM1_W6A16_SOURCE = msl.G1_GEMV_BM1_W6A16_SOURCE;
pub const G1_GEMV_BM1_NR2_W6A16_SOURCE = msl.G1_GEMV_BM1_NR2_W6A16_SOURCE;
pub const G1_GEMV_W6A16_SOURCE = msl.G1_GEMV_W6A16_SOURCE;
pub const G1_GEMV_W6A16_SPLITK_SOURCE = msl.G1_GEMV_W6A16_SPLITK_SOURCE;
const greedy_source = msl.greedy_source;
const greedy_multi_source = msl.greedy_multi_source;
const greedy_pick_source = msl.greedy_pick_source;
pub const G1_W6A8_FALLBACK_SOURCE = msl.G1_W6A8_FALLBACK_SOURCE;
const G1_REGNAX16_SOURCE = msl.G1_REGNAX16_SOURCE;
pub const G1_REGNAX32_SOURCE = msl.G1_REGNAX32_SOURCE;
pub const G1_TGNAX_SOURCE = msl.G1_TGNAX_SOURCE;
const g1_gather_source = msl.g1_gather_source;
pub const G1_DEQUANT_ROWS_SOURCE = msl.G1_DEQUANT_ROWS_SOURCE;
pub const G1_SCORE_SHORTLIST_SOURCE = msl.G1_SCORE_SHORTLIST_SOURCE;
pub const g1_score_spec = msl.g1_score_spec;
pub const metallib_specs = msl.metallib_specs;

// ── Cached MLX Metal Kernels ──

var gemv_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var w6a8_fallback_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_verify_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dequant_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var score_shortlist_kernel: ?mlx.mlx_fast_metal_kernel = null;

var g1_quant_a8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_sg8x8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_sg8x8_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_smat_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_dequant_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_cast_x_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemm_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemm_f16_tile_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_bm1_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_bm1_nr2_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_w6a16_splitk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_w6a8_fallback_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_regnax16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_regnax32_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_tgnax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gather_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_dequant_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_score_shortlist_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn applyKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    ins: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
    s: mlx.mlx_stream,
) !void {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    for (outs, 0..) |*o, i| {
        mlx.check(mlx.mlx_vector_array_get(o, ov, i)) catch |e| {
            for (outs[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
    }
}

fn isSupportedActDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn readShape(arr: mlx.mlx_array, buf: *[8]c_int) ![]const c_int {
    const sh = mlx.getShape(arr);
    if (sh.len > 8) return error.InvalidShape;
    @memcpy(buf[0..sh.len], sh);
    return buf[0..sh.len];
}

const WeightInfo = struct {
    n: c_int,
    k: c_int,
    k_words: c_int,
    is_g1: bool,
};

fn validateWeight(w: mlx.mlx_array, sc: mlx.mlx_array, expected_k: c_int) !WeightInfo {
    if (!isFast6(w) or sc.ctx == null) return error.InvalidFast6Weight;
    const sc_dt = mlx.mlx_array_dtype(sc);
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = try readShape(w, &wb);
    const ssh = try readShape(sc, &sb);
    if (wsh.len != 2) return error.InvalidFast6Shape;
    const n = wsh[0];
    const k_words = wsh[1];
    if (n <= 0 or k_words <= 0) return error.InvalidFast6Shape;

    if (sc_dt == .float32) {
        // FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`): `w: int32 [N, K_words]`, `sc: float32 [1, N]` (or `[N]`).
        const k_usize = fast6_g1_tables.kFromWords(@intCast(k_words)) orelse return error.InvalidFast6Shape;
        const k: c_int = std.math.cast(c_int, k_usize) orelse return error.Fast6ShapeOverflow;
        if (expected_k > 0 and k != expected_k) return error.Fast6KDimMismatch;
        const valid_sc = (ssh.len == 2 and ssh[0] == 1 and ssh[1] == n) or (ssh.len == 1 and ssh[0] == n);
        if (!valid_sc) return error.InvalidFast6ScaleShape;
        return .{ .n = n, .k = k, .k_words = k_words, .is_g1 = true };
    }
    if (sc_dt != .float16) return error.InvalidFast6ScaleDtype;
    if (ssh.len != 2) return error.InvalidFast6Shape;
    if (@mod(k_words, 24) != 0) return error.InvalidFast6Shape;
    const k: c_int = std.math.cast(c_int, @divExact(@as(i64, k_words), 3) * 16) orelse return error.Fast6ShapeOverflow;
    if (expected_k > 0 and k != expected_k) return error.Fast6KDimMismatch;
    const kg = @divExact(k, 64);
    if (ssh[0] != kg or ssh[1] != n) return error.InvalidFast6ScaleShape;
    return .{ .n = n, .k = k, .k_words = k_words, .is_g1 = false };
}

fn ensureContiguous(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

// ── Public API ──

const g1_regnax_max_rows = 64;

fn regSplits(batch: c_int, rows: c_int, k: c_int) c_int {
    if (batch != 1 or rows <= 8 or rows > g1_regnax_max_rows) return 1;
    if (rows > 32) return if (k >= 768) 4 else 1;
    return if (k >= 1536) 8 else if (k >= 768) 4 else 1;
}

/// Fused `H128` rotation + per-row `A_G1` INT8 quantization (`1` FP32 scale per row, 0 inner-K folds).
/// Accepts `[M, K]` or `[B, M, K]` in `bfloat16`/`float16`/`float32`, `K % 128 == 0`.
pub fn quantizeRowsG1(s: mlx.mlx_stream, x: mlx.mlx_array, k_offset: KGrainOffset) !QuantizedActivation {
    return quantizeG1(s, x, false, k_offset);
}

pub fn paddedRowsG1(rows: c_int) !c_int {
    const pad_unit: i64 = if (rows >= 128) 128 else if (rows > g1_regnax_max_rows) 64 else 32;
    return std.math.cast(c_int, @divTrunc(@as(i64, rows) + pad_unit - 1, pad_unit) * pad_unit) orelse return error.ShapeOverflow;
}

fn quantizeG1(s: mlx.mlx_stream, x: mlx.mlx_array, rotated: bool, k_offset: KGrainOffset) !QuantizedActivation {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len != 2 and xsh.len != 3) return error.InvalidShape;
    const batch: c_int = if (xsh.len == 2) 1 else xsh[0];
    const rows: c_int = if (xsh.len == 2) xsh[0] else xsh[1];
    const k: c_int = xsh[xsh.len - 1];
    if (batch <= 0 or rows <= 0 or k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;
    const k_off_i32 = try k_offset.fcIntForWidth(@intCast(k));

    const rpad = try paddedRowsG1(rows);

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xc, &[_]c_int{ batch, rows, k }, 3, s));

    const m_arr = try mlx.newInt(rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const rpad_arr = try mlx.newInt(rpad);
    defer _ = mlx.mlx_array_free(rpad_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROTATED", @intFromBool(rotated)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_OFFSET", k_off_i32));
    const mk = try makeKernel(&g1_quant_a8_kernel, "sushi_fast6_g1_quant_a8", &.{ "x", "M_size", "RPAD_size" }, &.{ "xq", "xs" }, G1_QUANT_A8_SOURCE, G1_QUANT_HEADER);
    var outs = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ x3, m_arr, rpad_arr }, &outs, s);
    return .{ .xq = outs[0], .xs = outs[1], .batch = batch, .rows = rows, .rpad = rpad, .k = k };
}

var greedy_kernel: ?mlx.mlx_fast_metal_kernel = null;
var greedy_multi_kernel: ?mlx.mlx_fast_metal_kernel = null;
var greedy_pick_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn greedyMultiRows(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array, tiles: c_int) !mlx.mlx_array {
    if (@mod(mlx.getShape(w)[0], 8) != 0) return error.InvalidShape;
    const rotated = try rotateA16Rows(s, x, .zero);
    defer _ = mlx.mlx_array_free(rotated);
    const rows = mlx.getShape(rotated)[0];
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const mask = if (suppress) |m| blk: {
        const shape = mlx.getShape(m);
        if (mlx.mlx_array_dtype(m) != .bool_ or shape.len != 1 or shape[0] != mlx.getShape(w)[0]) return error.InvalidShape;
        break :blk try ensureContiguous(s, m);
    } else try mlx.newData(&[_]bool{false}, &.{1}, .bool_);
    defer _ = mlx.mlx_array_free(mask);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, tiles, 2 }, 3, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", rows));
    const mk = try makeKernel(&greedy_multi_kernel, "sushi_fast6_g1_greedy_multi", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_multi_source, fast6_g1_tables.MSL_GEMV_HEADER);
    var pairs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ rotated, wc, scc, mask }, &pairs, s);
    defer _ = mlx.mlx_array_free(pairs[0]);

    const pick = try makeKernel(&greedy_pick_kernel, "sushi_dense_pick", &.{"pairs"}, &.{"ids"}, greedy_pick_source, "");
    const reduce = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(reduce);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(reduce, &[_]c_int{rows}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(reduce, 256, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(reduce, 256, 1, 1));
    var ids = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(pick, reduce, &pairs, &ids, s);
    return ids[0];
}

pub fn greedyArgmax(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, try fast8_dense.greedyWidth(x));
    if (!wi.is_g1 or (wi.n != 262144 and wi.n != 131072)) return error.InvalidShape;
    const rows = mlx.getShape(x)[0];
    if (rows >= 2) {
        return greedyMultiRows(s, x, w, sc, suppress, @divExact(wi.n, 8));
    }
    const mk = try makeKernel(&greedy_kernel, "sushi_fast6_g1_greedy", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_source, fast6_g1_tables.MSL_GEMV_HEADER);
    return fast8_dense.greedyRows(s, mk, x, w, sc, suppress, @divExact(wi.n, 8));
}

/// Pre-warms `sushi_fast6_g1_greedy`, `sushi_fast6_g1_greedy_multi` (`BM_V = 2..8`), and `sushi_dense_pick`
/// on a tiny dummy weight so greedy decode and verifyPlain rounds incur zero late PSO compilations after sealing.
pub fn warmGreedyHead(s: mlx.mlx_stream) !void {
    const k_words = comptime fast6_g1_tables.wordsForK(128);
    const z_w: [8 * k_words]i32 = @splat(0);
    const z_sc: [8]f32 = @splat(0);
    const z_x: [8 * 128]u16 = @splat(0);
    const dw = try mlx.newData(&z_w, &.{ 8, @intCast(k_words) }, .int32);
    defer _ = mlx.mlx_array_free(dw);
    const dsc = try mlx.newData(&z_sc, &.{ 1, 8 }, .float32);
    defer _ = mlx.mlx_array_free(dsc);
    const mk = try makeKernel(&greedy_kernel, "sushi_fast6_g1_greedy", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_source, fast6_g1_tables.MSL_GEMV_HEADER);
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |rows| {
        const x = try mlx.newData(&z_x, &.{ rows, 128 }, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids = if (rows == 1)
            try fast8_dense.greedyRows(s, mk, x, dw, dsc, null, 1)
        else
            try greedyMultiRows(s, x, dw, dsc, null, 1);
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_eval(ids));
    }
}

const g1_dequant_min_m: c_int = 512;
const g1_dequant_max_w16_bytes: u64 = 128 * 1024 * 1024;
const g1_cast_max_x16_bytes: u64 = 64 * 1024 * 1024;

fn nTileChunkForW16(n: c_int, k: c_int) c_int {
    const row_bytes = @as(u64, @intCast(k)) * 2;
    if (@as(u64, @intCast(n)) * row_bytes <= g1_dequant_max_w16_bytes) return n;
    return @intCast(@divFloor(g1_dequant_max_w16_bytes, row_bytes) & ~@as(u64, 63));
}

fn dequantG1W16(
    s: mlx.mlx_stream,
    wc: mlx.mlx_array,
    wi: WeightInfo,
) !mlx.mlx_array {
    const groups: i64 = @divExact(@as(i64, wi.k), 128);
    const grid_x: c_int = std.math.cast(c_int, groups * 16) orelse return error.ShapeOverflow;
    const grid_y: c_int = wi.n;
    const tg_x: c_int = if (@rem(grid_x, 128) == 0) 128 else 64;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ wi.n, wi.k }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    const mk = try makeKernel(&g1_dequant_f16_kernel, "sushi_fast6_g1_dequant_f16", &.{"w"}, &.{"w16"}, G1_DEQUANT_F16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{wc}, &outs, s);
    return outs[0];
}

fn castXF16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    rows: c_int,
    k: c_int,
) !mlx.mlx_array {
    const grid_x: c_int = std.math.cast(c_int, @divExact(@as(i64, k), 8)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, k }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const mk = try makeKernel(&g1_cast_x_f16_kernel, "sushi_fast6_g1_cast_x_f16", &.{"x"}, &.{"x16"}, G1_CAST_X_F16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{x_2d}, &outs, s);
    return outs[0];
}

fn gemmG1W16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w16: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const mk = try makeKernel(&g1_gemm_f16_kernel, "sushi_fast6_g1_gemm_f16", &.{ "x", "w16", "sc" }, &.{"y"}, G1_GEMM_F16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, w16, scc }, &outs, s);
    return outs[0];
}

fn gemmG1W16Tile(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w16: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
    n0: c_int,
    ld: c_int,
    into: mlx.mlx_array,
) !mlx.mlx_array {
    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, ld }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const off_data = [_]i32{ n0, ld };
    const off_arr = try mlx.newData(&off_data, &[_]c_int{2}, .int32);
    defer _ = mlx.mlx_array_free(off_arr);
    const mk = try makeKernel(&g1_gemm_f16_tile_kernel, "sushi_fast6_g1_gemm_f16_tile", &.{ "x", "w16", "sc", "off" }, &.{"y"}, G1_GEMM_F16_TILE_SOURCE, "");
    const iv = mlx.mlx_vector_array_new_data(&.{ x_2d, w16, scc, off_arr }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.kernelApplyInto(&ov, mk, iv, cfg, s, into) orelse return error.TensorUnsupported);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Pre-warm both `f16` and `bf16` input variants of `sushi_fast6_g1_gemm_f16_tile` on non-NAX
/// so large N-tiled prefill projections never trigger a late pipeline compile inside a request.
pub fn warmNonNaxGemmTile(s: mlx.mlx_stream) !void {
    if (!mlx.engine.isStream(s)) return;
    const api = @import("tensor/api.zig");
    const wi: WeightInfo = .{ .n = 64, .k = 128, .k_words = 26, .is_g1 = true };
    const w16 = try api.zeros(&.{ 64, 128 }, .float16);
    defer api.free(w16);
    const sc = try api.zeros(&.{64}, .float32);
    defer api.free(sc);
    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |in_dt| {
        const x = try api.zeros(&.{ 1, 128 }, in_dt);
        defer api.free(x);
        const y = try gemmG1W16Tile(s, x, w16, sc, wi, 1, .bfloat16, 0, 64, .{});
        defer api.free(y);
        try api.evalAll(&.{y});
    }
}

fn sliceG1Scales(s: mlx.mlx_stream, sc: mlx.mlx_array, n0: c_int, end: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_array_ndim(sc) == 2) {
        try mlx.check(mlx.mlx_slice(&out, sc, &.{ 0, n0 }, 2, &.{ 1, end }, 2, &.{ 1, 1 }, 2, s));
    } else {
        try mlx.check(mlx.mlx_slice(&out, sc, &.{n0}, 1, &.{end}, 1, &.{1}, 1, s));
    }
    return out;
}

fn tiledG1W16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    wc: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
    chunk: c_int,
) !mlx.mlx_array {
    const cooler = mlx.engine.isStream(s);
    defer if (cooler) mlx.engine.trimFreeAbove(256 << 20);
    const in_dtype = mlx.mlx_array_dtype(x_2d);
    const x16_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.k)) * 2;
    const cast = in_dtype != .float16 and x16_bytes <= g1_cast_max_x16_bytes;
    const act_in = if (cast) try castXF16(s, x_2d, rows, wi.k) else x_2d;
    defer if (cast) {
        _ = mlx.mlx_array_free(act_in);
    };

    const parts = if (cooler) mlx.mlx_vector_array{} else mlx.mlx_vector_array_new();
    defer if (!cooler) {
        _ = mlx.mlx_vector_array_free(parts);
    };
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    var n0: c_int = 0;
    while (n0 < wi.n) {
        var tile = wi;
        tile.n = @min(chunk, wi.n - n0);
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_slice(&w, wc, &.{ n0, 0 }, 2, &.{ n0 + tile.n, wi.k_words }, 2, &.{ 1, 1 }, 2, s));
        const w16 = try dequantG1W16(s, w, tile);
        defer _ = mlx.mlx_array_free(w16);
        if (cooler) {
            const out = try gemmG1W16Tile(s, act_in, w16, scc, tile, rows, out_dtype, n0, wi.n, y);
            _ = mlx.mlx_array_free(y);
            y = out;
        } else {
            const sc_slice = try sliceG1Scales(s, scc, n0, n0 + tile.n);
            defer _ = mlx.mlx_array_free(sc_slice);
            const out = try gemmG1W16(s, act_in, w16, sc_slice, tile, rows, out_dtype);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            try mlx.check(mlx.mlx_vector_array_append_value(parts, out));
        }
        n0 += tile.n;
    }
    if (!cooler) {
        try mlx.check(mlx.mlx_concatenate_axis(&y, parts, 1, s));
        try mlx.check(mlx.mlx_array_eval(y));
    }
    return y;
}

fn smatG1W6A16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const w16_bytes: u64 = @as(u64, @intCast(wi.n)) * @as(u64, @intCast(wi.k)) * 2;
    if (!nax_gate.verifyQmmNaxAvailable() and rows >= g1_dequant_min_m) {
        if (w16_bytes <= g1_dequant_max_w16_bytes) {
            defer if (w16_bytes >= 32 * 1024 * 1024 and mlx.engine.isStream(s)) mlx.engine.trimFreeAbove(256 << 20);
            const w16 = try dequantG1W16(s, wc, wi);
            defer _ = mlx.mlx_array_free(w16);
            const in_dtype = mlx.mlx_array_dtype(x_2d);
            const x16_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.k)) * 2;
            if (in_dtype != .float16 and x16_bytes <= g1_cast_max_x16_bytes) {
                const x16 = try castXF16(s, x_2d, rows, wi.k);
                defer _ = mlx.mlx_array_free(x16);
                return gemmG1W16(s, x16, w16, scc, wi, rows, out_dtype);
            }
            return gemmG1W16(s, x_2d, w16, scc, wi, rows, out_dtype);
        }
        const chunk = nTileChunkForW16(wi.n, wi.k);
        if (chunk >= 64) {
            const elem_bytes: u64 = if (out_dtype == .float32) 4 else 2;
            const out_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.n)) * elem_bytes;
            if (mlx.engine.isStream(s) or out_bytes <= g1_dequant_max_w16_bytes) {
                return tiledG1W16(s, x_2d, wc, scc, wi, rows, out_dtype, chunk);
            }
        }
    }

    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));

    const mk = try makeKernel(&g1_smat_w6a16_kernel, "sushi_fast6_g1_smat_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SMAT_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, wc, scc }, &outs, s);
    return outs[0];
}

const GemvG1Kind = enum {
    sg8x8,
    sg8x8_f16,
    bm1_nr2,
    bm1,
    splitk,
    gemv,
};

const GemvG1Plan = struct {
    kind: GemvG1Kind,
    bm_v: c_int,
    threads: c_int,
    rows_per_tg: i64,
    sg8x8_f16_splits: c_int,
    sg8x8_f16_bn_tiles: c_int,
};

fn planGemvG1(nax: bool, input_dtype: mlx.mlx_dtype, rows: c_int, n: c_int, k: c_int) GemvG1Plan {
    // Keep GEMV FP32 reduction order strictly invariant across rows=1..8 so greedy verify matches serial decode.
    // On both NAX and non-NAX, narrow shapes (N <= 1024) share 8-SG `splitk` (uniform NSG=8 across BM_V=1..8).
    // On NAX BF16 with N > 1024, N % 8 == 0, and K >= 512 and (K <= 4096 or N <= 4096) (Nano trunk incl. down_proj),
    // share native `sg8x8` MMA. For remaining N > 1024 shapes (Flash trunk/head), non-NAX uses `bm1_nr2` at M=1,
    // N >= 12288 (bit-exact with `gemv` at M=2..8, zero BF16->FP16 narrowing); all others share 8-SG `gemv`.
    if (n <= 1024) {
        return .{
            .kind = .splitk,
            .bm_v = @min(rows, 8),
            .threads = 256,
            .rows_per_tg = 4,
            .sg8x8_f16_splits = 4,
            .sg8x8_f16_bn_tiles = 1,
        };
    }
    if (nax and input_dtype == .bfloat16 and @mod(n, 8) == 0 and k >= 512 and (k <= 4096 or n <= 4096)) {
        return .{
            .kind = .sg8x8,
            .bm_v = 8,
            .threads = 256,
            .rows_per_tg = 8,
            .sg8x8_f16_splits = 4,
            .sg8x8_f16_bn_tiles = 1,
        };
    }
    const use_bm1_nr2 = !nax and rows == 1 and n >= 12288;
    return .{
        .kind = if (use_bm1_nr2) .bm1_nr2 else .gemv,
        .bm_v = @min(rows, 8),
        .threads = 256,
        .rows_per_tg = if (use_bm1_nr2) 16 else 8,
        .sg8x8_f16_splits = 4,
        .sg8x8_f16_bn_tiles = 1,
    };
}

fn gemvG1W6A16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const nax = nax_gate.verifyQmmNaxAvailable();
    const input_dtype = mlx.mlx_array_dtype(x_2d);
    const plan = planGemvG1(nax, input_dtype, rows, wi.n, wi.k);

    // Both G1 GEMV kernels omit the tail path for BM_V <= 7, so these tiles must be exact.
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + plan.rows_per_tg - 1, plan.rows_per_tg) * plan.threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, plan.bm_v) - 1, @as(i64, plan.bm_v))) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, plan.threads, 1, 1));
    switch (plan.kind) {
        .sg8x8_f16 => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLITS", plan.sg8x8_f16_splits));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN_TILES", plan.sg8x8_f16_bn_tiles));
        },
        .bm1, .bm1_nr2 => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
        },
        .splitk, .gemv => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", plan.bm_v));
        },
        .sg8x8 => {},
    }

    const mk = switch (plan.kind) {
        .sg8x8 => try makeKernel(&g1_sg8x8_kernel, "sushi_fast6_g1_sg8x8_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SG8X8_W6A16_SOURCE, fast6_g1_tables.MSL_SG8X8_HEADER),
        .sg8x8_f16 => try makeKernel(&g1_sg8x8_f16_kernel, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SG8X8_F16_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER),
        .bm1_nr2 => try makeKernel(&g1_gemv_bm1_nr2_w6a16_kernel, "sushi_fast6_g1_gemv_bm1_nr2_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_BM1_NR2_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER),
        .bm1 => try makeKernel(&g1_gemv_bm1_w6a16_kernel, "sushi_fast6_g1_gemv_bm1_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_BM1_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER),
        .splitk => try makeKernel(&g1_gemv_w6a16_splitk_kernel, "sushi_fast6_g1_gemv_w6a16_splitk", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_W6A16_SPLITK_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER),
        .gemv => try makeKernel(&g1_gemv_w6a16_kernel, "sushi_fast6_g1_gemv_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER),
    };
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, wc, scc }, &outs, s);
    return outs[0];
}

fn gemvW6A16(
    s: mlx.mlx_stream,
    x_rot_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const bm_v: c_int = if (rows <= 4) rows else 4;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 3, 4) * 128) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, bm_v) - 1, @as(i64, bm_v))) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", bm_v));

    const mk = try makeKernel(&gemv_w6a16_kernel, "sushi_fast6_gemv_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, GEMV_W6A16_SOURCE, FAST6_SWAR_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot_2d, wc, scc }, &outs, s);
    return outs[0];
}

/// W6A8 projection on an already-quantized `QuantizedActivation` (`xq`, `xs`).
/// Returns `[rows, N]` when `qa.batch == 1` or `[batch, rows, N]` when `qa.batch > 1`, in `out_dtype`.
pub fn linearPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (!isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (qa.batch <= 0 or qa.rows <= 0 or qa.rpad < qa.rows or qa.k <= 0 or @mod(qa.k, 128) != 0) {
        return error.InvalidQuantizedActivation;
    }
    const wi = try validateWeight(w, sc, qa.k);
    const scale_shape = [_]c_int{ qa.batch, qa.rpad, @divExact(qa.k, 128) };
    if (!std.mem.eql(c_int, mlx.getShape(qa.xq), &.{ qa.batch, qa.rpad, qa.k }) or
        !std.mem.eql(c_int, mlx.getShape(qa.xs), if (wi.is_g1) scale_shape[0..2] else &scale_shape) or
        mlx.mlx_array_dtype(qa.xq) != .int8 or mlx.mlx_array_dtype(qa.xs) != .float32)
        return error.InvalidQuantizedActivation;

    const nax = nax_gate.verifyQmmNaxAvailable();
    if (nax) {
        // NAX reads full row tiles even when the output stores are masked.
        const tile: i64 = if (wi.is_g1) 32 else 16;
        if (qa.rpad < @divTrunc(@as(i64, qa.rows) + tile - 1, tile) * tile) return error.InvalidQuantizedActivation;
    }

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);

    var out_shape_buf: [3]c_int = .{ qa.batch, qa.rows, wi.n };
    const out_shape: []const c_int = if (qa.batch == 1) out_shape_buf[1..3] else out_shape_buf[0..3];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));

    if (wi.is_g1) {
        if (!nax) {
            const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 15, 16) * 128) orelse return error.ShapeOverflow;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, qa.rows, qa.batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

            const mk = try makeKernel(&g1_w6a8_fallback_kernel, "sushi_fast6_g1_w6a8_fallback", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_W6A8_FALLBACK_SOURCE, G1_HEADER);
            var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
            try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
            return outs[0];
        }

        if (qa.rows <= g1_regnax_max_rows) {
            const bm: c_int = if (qa.rows <= 16) 16 else 32;
            const splits = regSplits(qa.batch, qa.rows, wi.k);
            const threads = splits * 32;
            const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 15, 16) * threads) orelse return error.ShapeOverflow;
            const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + bm - 1, bm)) orelse return error.ShapeOverflow;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLITS", splits));

            const mk = if (bm == 16)
                try makeKernel(&g1_regnax16_kernel, "sushi_fast6_g1_regnax16", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_REGNAX16_SOURCE, g1_regnax_header)
            else
                try makeKernel(&g1_regnax32_kernel, "sushi_fast6_g1_regnax32", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_REGNAX32_SOURCE, g1_regnax_header);
            var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
            try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
            return outs[0];
        }

        // Compact-TG Staged Metal 4 NAX prefill with SWZ=8 M-strip raster: `tgnax64` (BK=32 double-buffered, 8,192 B TG)
        // / `tgnax128` (BK=64 single-buffered, 7,456 B TG), both <= 8 KiB, 0 spills.
        const use_128 = qa.rows >= 128 and @mod(qa.rpad, 128) == 0;
        if (@mod(qa.rpad, 64) != 0) return error.InvalidQuantizedActivation;
        const bm_tile: c_int = if (use_128) 128 else 64;
        const tg_threads: c_int = if (use_128) 256 else 128;
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + @as(i64, bm_tile) - 1, @as(i64, bm_tile))) orelse return error.ShapeOverflow;

        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_TILE", bm_tile));

        const mk = try makeKernel(&g1_tgnax_kernel, "sushi_fast6_g1_tgnax", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_TGNAX_SOURCE, g1_regnax_header);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    if (!nax) {
        // Clean SIMD W6A8 fallback when NAX is unavailable.
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 3, 4) * 128) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, qa.rows, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

        const mk = try makeKernel(&w6a8_fallback_kernel, "sushi_fast6_w6a8_fallback", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, W6A8_FALLBACK_SOURCE, FAST6_SWAR_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    if (qa.rows <= 64 and @mod(wi.n, 32) == 0) {
        // Double-buffered Metal 4 NAX verify kernel (`BM=16, BN=128, BK=64`, 4 SGs).
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 127, 128) * 128) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + 15, 16)) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

        const mk = try makeKernel(&nax_verify_kernel, "sushi_fast6_nax_verify", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_VERIFY_SOURCE, NAX_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    // High-throughput double-buffered Metal 4 NAX prefill kernel (`BM=64/128, BN=64, BK=128`).
    const use_128 = qa.rows >= 128;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + @as(i64, bm) - 1, @as(i64, bm))) orelse return error.ShapeOverflow;
    const aligned_n = @mod(wi.n, 64) == 0;

    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&nax_prefill_kernel, "sushi_fast6_nax_prefill", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_PREFILL_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
    return outs[0];
}

fn reshapeToLeading(s: mlx.mlx_stream, y2d: mlx.mlx_array, xsh: []const c_int, n: c_int) !mlx.mlx_array {
    if (xsh.len == 2) return y2d;
    defer _ = mlx.mlx_array_free(y2d);
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

/// Dense FAST6 linear projection: accepts arbitrary leading dims `[..., M, K]`,
/// returns `[..., M, N]` in `x`'s dtype.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, k_offset: KGrainOffset) !mlx.mlx_array {
    return linearImpl(s, x, w, sc, false, null, k_offset);
}

/// BF16 inputs keep their native rotated storage. Accumulate and store logits in FP32.
pub fn linearF32Out(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearImpl(s, x, w, sc, false, .float32, .zero);
}

/// FAST6-G1 projection of H128-rotated rows. For A8, quantization uses the
/// supplied precision (the fused path keeps the rotation in f32).
pub fn linearRotated(s: mlx.mlx_stream, x_rot: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearImpl(s, x_rot, w, sc, true, null, .zero);
}

fn linearImpl(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, rotated: bool, output: ?mlx.mlx_dtype, k_offset: KGrainOffset) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0) return error.InvalidShape;
    const wi = try validateWeight(w, sc, k);
    if ((rotated or output != null) and !wi.is_g1) return error.InvalidFast6Weight;

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    const small_m_limit: c_int = if (wi.is_g1) 8 else 4;
    if (rows <= small_m_limit or !nax_gate.verifyQmmNaxAvailable()) {
        var promoted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(promoted);
        const promote = output != null and dt == .float16;
        if (promote) try mlx.check(mlx.mlx_astype(&promoted, x2, .float32, s));
        const x_rot = if (rotated) x2 else try rotateA16Rows(s, if (promote) promoted else x2, k_offset);
        defer if (!rotated) {
            _ = mlx.mlx_array_free(x_rot);
        };
        const y2 = if (wi.is_g1)
            (if (rows > 8)
                try smatG1W6A16(s, x_rot, w, sc, wi, rows, output orelse dt)
            else
                try gemvG1W6A16(s, x_rot, w, sc, wi, rows, output orelse dt))
        else
            try gemvW6A16(s, x_rot, w, sc, wi, rows, output orelse dt);
        return try reshapeToLeading(s, y2, xsh, wi.n);
    }

    const qa = if (wi.is_g1) try quantizeG1(s, x2, rotated, k_offset) else try quantizeRows(s, x2, false, k_offset);
    defer qa.deinit();
    const y2 = try linearPreQuant(s, qa, w, sc, output orelse dt);
    return try reshapeToLeading(s, y2, xsh, wi.n);
}

/// Shared-input FAST6 projections: rotates (`M <= 4` or non-NAX) or quantizes (`M >= 5` and NAX)
/// `x` ONCE and projects all siblings `(ws[i], scs[i])` into `outs[i]`.
pub fn linearShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    ws: []const mlx.mlx_array,
    scs: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !void {
    if (ws.len != scs.len or outs.len < ws.len) return error.InvalidSharedArgs;
    if (ws.len == 0) return;
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    // Validate all weights before allocating any outputs.
    var any_g1 = false;
    var any_v1 = false;
    for (ws, scs) |w, sc| {
        const wi = try validateWeight(w, sc, k);
        if (wi.is_g1) any_g1 = true else any_v1 = true;
    }

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    @memset(outs[0..ws.len], .{});
    errdefer for (outs[0..ws.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };

    const small_m_limit: c_int = if (any_g1 and !any_v1) 8 else 4;
    if (rows <= small_m_limit or !nax_gate.verifyQmmNaxAvailable()) {
        const x_rot = try rotateA16Rows(s, x2, .zero);
        defer _ = mlx.mlx_array_free(x_rot);
        for (ws, scs, 0..) |w, sc, i| {
            const wi = try validateWeight(w, sc, k);
            const y2 = if (wi.is_g1)
                (if (rows > 8)
                    try smatG1W6A16(s, x_rot, w, sc, wi, rows, dt)
                else
                    try gemvG1W6A16(s, x_rot, w, sc, wi, rows, dt))
            else
                try gemvW6A16(s, x_rot, w, sc, wi, rows, dt);
            outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
        }
        return;
    }

    const qa_g1: ?QuantizedActivation = if (any_g1) try quantizeRowsG1(s, x2, .zero) else null;
    defer if (qa_g1) |qa| qa.deinit();
    const qa_v1: ?QuantizedActivation = if (any_v1) try quantizeRows(s, x2, false, .zero) else null;
    defer if (qa_v1) |qa| qa.deinit();
    for (ws, scs, 0..) |w, sc, i| {
        const wi = try validateWeight(w, sc, k);
        const qa = if (wi.is_g1) qa_g1.? else qa_v1.?;
        const y2 = try linearPreQuant(s, qa, w, sc, dt);
        outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
    }
}

/// Dequantizes rows `[r0, r1)` of a 2D `FAST6` weight (`w: int32 [N, K*3/16]`, `sc: float16 [K/64, N]`)
/// via `H128^-1(decode_pwl64(w) * scales)` into contiguous `bfloat16 [r1 - r0, K]`.
/// Used once at load time by MTP draft rerank to build the 3-bit coarse `lm_head` shortlist table.
pub fn dequantizeChunk(
    s: mlx.mlx_stream,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    r0: c_int,
    r1: c_int,
) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (r0 < 0 or r1 <= r0 or r1 > wi.n) return error.InvalidRowRange;
    const n_rows = r1 - r0;

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const r0_arr = try mlx.newInt(r0);
    defer _ = mlx.mlx_array_free(r0_arr);

    const gx: c_int = @divExact(wi.k, 4);
    const tg_x: c_int = @min(gx, 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ n_rows, wi.k }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, n_rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));

    const mk = if (wi.is_g1)
        try makeKernel(&g1_dequant_rows_kernel, "sushi_fast6_g1_dequant_rows", &.{ "w", "sc", "r0" }, &.{"y"}, G1_DEQUANT_ROWS_SOURCE, G1_DEQUANT_HEADER)
    else
        try makeKernel(&dequant_rows_kernel, "sushi_fast6_dequant_rows", &.{ "w", "sc", "r0" }, &.{"y"}, DEQUANT_ROWS_SOURCE, FAST6_DEQUANT_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ wc, scc, r0_arr }, &outs, s);
    return outs[0];
}

/// Gather signed inverse-H128 embeddings into ids.shape ++ [K]. Invalid IDs yield zeros.
pub fn gatherDequantRows(s: mlx.mlx_stream, ids: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (!wi.is_g1) return error.InvalidFast6Weight;
    if (ids.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(ids);
    if (dt != .int32 and dt != .uint32) return error.InvalidIdsDtype;
    var buf: [8]c_int = undefined;
    const shape = try readShape(ids, &buf);
    if (shape.len != 1 and shape.len != 2) return error.InvalidShape;
    const rows = std.math.cast(c_int, mlx.mlx_array_size(ids)) orelse return error.ShapeOverflow;
    if (rows <= 0) return error.InvalidShape;
    buf[shape.len] = wi.k;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &buf, shape.len + 1, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(wi.k, 4), rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "IT", dt));
    const mk = try makeKernel(&g1_gather_kernel, "sushi_fast6_g1_gather", &.{ "w", "sc", "ids" }, &.{"y"}, g1_gather_source, G1_DEQUANT_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ w, sc, ids }, &outs, s);
    return outs[0];
}

/// Exact W6A16 `FAST6` shortlist rescoring for `S` candidate vocab rows (`ids`).
/// Accepts `x` (`[1, K]` or `[1, 1, K]`, BF16/FP16/FP32) and `ids` (`[S]` or `[1, S]`, uint32/int32).
/// Rotates `x` once via `rotateA16Rows` and returns scores in `x`'s dtype with shape `x.shape[..-1] ++ [S]`.
pub fn scoreShortlist(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    ids: mlx.mlx_array,
) !mlx.mlx_array {
    if (x.ctx == null or ids.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    const id_dt = mlx.mlx_array_dtype(ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;

    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    const wi = try validateWeight(w, sc, k);
    const total_rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (total_rows != 1) return error.InvalidShape;

    const s_usize = mlx.mlx_array_size(ids);
    if (s_usize == 0) return error.InvalidShape;
    const s_len: c_int = std.math.cast(c_int, s_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ 1, k }, 2, s));

    const x_rot = try rotateA16Rows(s, x2, .zero);
    defer _ = mlx.mlx_array_free(x_rot);

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const idsc = try ensureContiguous(s, ids);
    defer _ = mlx.mlx_array_free(idsc);
    var ids1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids1);
    try mlx.check(mlx.mlx_reshape(&ids1, idsc, &[_]c_int{s_len}, 1, s));

    const rows_per_tg: i64 = if (wi.is_g1) 16 else 4;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, s_len) + rows_per_tg - 1, rows_per_tg) * 128) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{s_len}, 1, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "IT", id_dt));

    const mk = if (wi.is_g1)
        try makeKernel(&g1_score_shortlist_kernel, "sushi_fast6_g1_score_shortlist", &.{ "x", "w", "sc", "ids" }, &.{"y"}, G1_SCORE_SHORTLIST_SOURCE, G1_HEADER)
    else
        try makeKernel(&score_shortlist_kernel, "sushi_fast6_score_shortlist", &.{ "x", "w", "sc", "ids" }, &.{"y"}, SCORE_SHORTLIST_SOURCE, FAST6_SWAR_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot, wc, scc, ids1 }, &outs, s);
    const y1d = outs[0];
    defer _ = mlx.mlx_array_free(y1d);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = s_len;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y1d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

// ── Unit Tests & CPU Reference Oracle ──

fn cpuSm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn cpuFwht128Inplace(buf: []f32) void {
    std.debug.assert(buf.len == 128);
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var j: usize = 0;
        while (j < 128) : (j += stride << 1) {
            for (0..stride) |i| {
                const a = buf[j + i];
                const b = buf[j + i + stride];
                buf[j + i] = a + b;
                buf[j + i + stride] = a - b;
            }
        }
    }
    const norm: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= norm;
}

fn cpuRotateRowOffset(src: []const f32, dst: []f32, k_offset: KGrainOffset) void {
    std.debug.assert(src.len == dst.len and src.len % 128 == 0);
    const k_base: usize = @intCast(k_offset.elements());
    for (0..src.len) |k| {
        dst[k] = src[k] * cpuSm64Sign(k_base + k);
    }
    var blk: usize = 0;
    while (blk < src.len) : (blk += 128) {
        cpuFwht128Inplace(dst[blk .. blk + 128]);
    }
}

fn cpuRotateRow(src: []const f32, dst: []f32) void {
    cpuRotateRowOffset(src, dst, .zero);
}

fn cpuRint(x: f32) f32 {
    return @round(x - @rem(x, 2.0)) + blk: {
        const rem2 = @rem(x, 2.0);
        if (rem2 == 0.5 or rem2 == -0.5) break :blk 0.0;
        if (rem2 == 1.5) break :blk 2.0;
        if (rem2 == -1.5) break :blk -2.0;
        break :blk @round(rem2);
    };
}

fn cpuQuantizeRow(rot: []const f32, xq: []i8, xs: []f32) void {
    const k = rot.len;
    const kg = k / 128;
    for (0..kg) |g| {
        const slice = rot[g * 128 .. (g + 1) * 128];
        var amax: f32 = 0.0;
        for (slice) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        xs[g] = scale;
        for (0..128) |i| {
            if (amax > 0.0) {
                const qf = std.math.clamp(cpuRint(slice[i] / scale), -127.0, 127.0);
                xq[g * 128 + i] = @intFromFloat(qf);
            } else {
                xq[g * 128 + i] = 0;
            }
        }
    }
}

fn cpuDecodeFast6U6(u6_code: u8) i8 {
    const b0: u8 = (u6_code >> 3) & 1;
    const b1: u8 = (u6_code >> 4) & 1;
    const s: u8 = (u6_code >> 5) & 1;
    const off: u8 = u6_code & 7;
    const mag: u8 = 1 + b0 * 17 + b1 * 42 + (b0 & b1) * 25 +
        (off << 1) + ((b0 * 7) & off) + (((b1 * 7) & off) * 3);
    const val_u8: u8 = (mag ^ (s *% 0xFF)) +% s;
    return @bitCast(val_u8);
}

fn cpuPackFast6Block(codes: *const [64]u8, dst: *[12]i32) void {
    var words: [12]u32 = @splat(0);
    for (0..4) |c| {
        const base = 16 * c;
        var h0: u32 = 0;
        var h1: u32 = 0;
        var l: u32 = 0;
        for (0..4) |b| {
            const w0 = codes[base + b];
            const w1 = codes[base + 4 + b];
            const w2 = codes[base + 8 + b];
            const w3 = codes[base + 12 + b];
            const hi0: u32 = (w0 >> 2) & 0xF;
            const hi1: u32 = (w1 >> 2) & 0xF;
            const hi2: u32 = (w2 >> 2) & 0xF;
            const hi3: u32 = (w3 >> 2) & 0xF;
            const lo0: u32 = w0 & 3;
            const lo1: u32 = w1 & 3;
            const lo2: u32 = w2 & 3;
            const lo3: u32 = w3 & 3;
            const shift: u5 = @intCast(b * 8);
            h0 |= (hi0 | (hi1 << 4)) << shift;
            h1 |= (hi2 | (hi3 << 4)) << shift;
            l |= (lo0 | (lo1 << 2) | (lo2 << 4) | (lo3 << 6)) << shift;
        }
        words[2 * c + 0] = h0;
        words[2 * c + 1] = h1;
        words[8 + c] = l;
    }
    for (0..12) |i| {
        dst[i] = @bitCast(words[i]);
    }
}

fn cpuRelL2(got: []const f32, ref: []const f32) f64 {
    std.debug.assert(got.len == ref.len);
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, ref) |g, r| {
        const d: f64 = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0.0) @sqrt(num / den) else @sqrt(num);
}

fn roundToDtypeF32(v: f32, dt: mlx.mlx_dtype) f32 {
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

const SyntheticCase = struct {
    w_arr: mlx.mlx_array,
    sc_arr: mlx.mlx_array,
    w_decoded: []i8,
    sc_host: []f16,

    fn deinit(self: SyntheticCase, al: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w_arr);
        _ = mlx.mlx_array_free(self.sc_arr);
        al.free(self.w_decoded);
        al.free(self.sc_host);
    }
};

fn makeSyntheticFast6Weight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !SyntheticCase {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const kg = k / 64;
    const k_words = kg * 12;
    const w_packed = try al.alloc(i32, n * k_words);
    defer al.free(w_packed);
    const w_decoded = try al.alloc(i8, n * k);
    errdefer al.free(w_decoded);

    var codes: [64]u8 = undefined;
    for (0..n) |row| {
        for (0..kg) |blk| {
            for (0..64) |j| {
                const u6_code: u8 = @intCast(rnd.uintLessThan(u32, 64));
                codes[j] = u6_code;
                w_decoded[row * k + blk * 64 + j] = cpuDecodeFast6U6(u6_code);
            }
            const dst: *[12]i32 = @ptrCast(w_packed[row * k_words + blk * 12 ..][0..12]);
            cpuPackFast6Block(&codes, dst);
        }
    }

    const sc_host = try al.alloc(f16, kg * n);
    errdefer al.free(sc_host);
    for (sc_host) |*v| {
        const sf: f32 = 0.002 + rnd.float(f32) * 0.02;
        v.* = @floatCast(sf);
    }

    const w_arr = try mlx.newData(w_packed.ptr, &[_]c_int{ @intCast(n), @intCast(k_words) }, .int32);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(sc_host.ptr, &[_]c_int{ @intCast(kg), @intCast(n) }, .float16);
    errdefer _ = mlx.mlx_array_free(sc_arr);
    try mlx.check(mlx.mlx_array_eval(w_arr));
    try mlx.check(mlx.mlx_array_eval(sc_arr));

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_decoded = w_decoded, .sc_host = sc_host };
}

fn makeSyntheticInput(al: std.mem.Allocator, s: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64) !struct { arr: mlx.mlx_array, f32_host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const f32_host = try al.alloc(f32, count);
    errdefer al.free(f32_host);
    for (f32_host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * 1.5;
        v.* = roundToDtypeF32(raw, dt);
    }
    const f32_arr = try mlx.newData(f32_host.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f32_arr, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return .{ .arr = out, .f32_host = f32_host };
}

fn cpuRefW6A16(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    dt: mlx.mlx_dtype,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        for (rot) |*v| v.* = roundToDtypeF32(v.*, dt);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const scale: f64 = @floatCast(sc_host[grp * n + col]);
                var partial: f64 = 0.0;
                for (0..64) |i| {
                    partial += @as(f64, rot[j + i]) * @as(f64, @floatFromInt(w_decoded[col * k + j + i]));
                }
                acc += partial * scale;
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

fn buildSampledCols(n: usize, buf: *[72]usize) []const usize {
    var k: usize = 0;
    const addRange = struct {
        fn run(dst: *[72]usize, len: *usize, start: usize, end: usize) void {
            for (start..end) |c| {
                var dup = false;
                for (dst[0..len.*]) |prev| {
                    if (prev == c) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[len.*] = c;
                    len.* += 1;
                }
            }
        }
    }.run;
    if (n <= 64) {
        addRange(buf, &k, 0, n);
        return buf[0..k];
    }
    if (n < 128) {
        addRange(buf, &k, 0, 64);
        addRange(buf, &k, n - 8, n);
        return buf[0..k];
    }
    // 8x8 layout spanning head [0..7], all 8 16-col sub-tiles of BN=128 (and all 64 residues mod 64), and tail [n-8..n-1].
    const mid128 = (n / 2) & ~@as(usize, 127);
    addRange(buf, &k, 0, 8);
    addRange(buf, &k, mid128 + 16, mid128 + 24);
    addRange(buf, &k, mid128 + 32, mid128 + 40);
    addRange(buf, &k, mid128 + 48, mid128 + 56);
    addRange(buf, &k, mid128 + 72, mid128 + 80);
    addRange(buf, &k, mid128 + 88, mid128 + 96);
    addRange(buf, &k, mid128 + 104, mid128 + 112);
    if ((n - 8) % 128 < 112) {
        addRange(buf, &k, mid128 + 120, mid128 + 128);
    }
    addRange(buf, &k, n - 8, n);
    return buf[0..k];
}

fn gatherSampledCols(al: std.mem.Allocator, full: []const f32, m: usize, n: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    for (0..m) |r| {
        for (cols, 0..) |c, ci| {
            out[r * cols.len + ci] = full[r * n + c];
        }
    }
    return out;
}

fn cpuRefW6A8SampledCols(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    cols: []const usize,
) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        cpuQuantizeRow(rot, xq, xs);
        for (cols, 0..) |col, ci| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const g128 = j / 128;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                const x_scale: f64 = xs[g128];
                var idot: i32 = 0;
                for (0..64) |i| {
                    idot += @as(i32, xq[j + i]) * @as(i32, w_decoded[col * k + j + i]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
            }
            out[row * cols.len + ci] = @floatCast(acc);
        }
    }
    return out;
}

fn cpuRefW6A8Exact(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        cpuQuantizeRow(rot, xq, xs);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const g128 = j / 128;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                const x_scale: f64 = xs[g128];
                var idot: i32 = 0;
                for (0..64) |i| {
                    idot += @as(i32, xq[j + i]) * @as(i32, w_decoded[col * k + j + i]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

test "fast6_dense: isFast6, outDim, inDim, and BLK64-SPL42 quarter decode host check" {
    const zeros_i32: [48]i32 = @splat(0);
    const w_i32 = try mlx.newData(&zeros_i32, &[_]c_int{ 2, 24 }, .int32);
    defer _ = mlx.mlx_array_free(w_i32);
    const zeros_i8: [16]i8 = @splat(0);
    const w_i8 = try mlx.newData(&zeros_i8, &[_]c_int{ 2, 8 }, .int8);
    defer _ = mlx.mlx_array_free(w_i8);
    try testing.expect(isFast6(w_i32));
    try testing.expect(!isFast6(w_i8));
    try testing.expect(!isFast6(.{ .ctx = null }));
    try testing.expectEqual(@as(usize, 2), outDim(w_i32));
    try testing.expectEqual(@as(usize, 128), inDim(w_i32));

    // Verify all 64 codes pack and unpack identically via the exact quarter formula used in DEQUANT_ROWS_SOURCE.
    var codes: [64]u8 = undefined;
    for (0..64) |i| codes[i] = @intCast(i);
    var packed_words: [12]i32 = undefined;
    cpuPackFast6Block(&codes, &packed_words);

    for (0..16) |col4| {
        const col = col4 * 4;
        const c = (col >> 4) & 3;
        const q = (col >> 2) & 3;
        const h: u32 = @bitCast(packed_words[2 * c + (q >> 1)]);
        const l: u32 = @bitCast(packed_words[8 + c]);
        const h_part: u32 = if ((q & 1) == 0) ((h << 2) & 0x3C3C3C3C) else ((h >> 2) & 0x3C3C3C3C);
        const l_part: u32 = (l >> @intCast(q * 2)) & 0x03030303;
        const u6x4: u32 = h_part | l_part;
        for (0..4) |b| {
            const got_u6: u8 = @truncate(u6x4 >> @intCast(b * 8));
            try testing.expectEqual(codes[col + b], got_u6);
            const expected_i8 = cpuDecodeFast6U6(codes[col + b]);
            // Verify PWL64 range: symmetric non-zero values in [-127, 127].
            try testing.expect(expected_i8 != 0);
        }
    }
}

test "fast6_dense: W6A16 GEMV parity M=1..4 across bf16/f16, aligned and unaligned N" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 1, .n = 384, .k = 512 },
        .{ .m = 2, .n = 512, .k = 128 },
        .{ .m = 3, .n = 387, .k = 512 },
        .{ .m = 4, .n = 2048, .k = 2048 },
        .{ .m = 4, .n = 512, .k = 384 },
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for (cases, 0..) |c, ci| {
            const wt = try makeSyntheticFast6Weight(al, c.n, c.k, 0x6801 + ci * 17);
            defer wt.deinit(al);
            try testing.expect(isFast6(wt.w_arr));
            try testing.expectEqual(c.n, outDim(wt.w_arr));
            try testing.expectEqual(c.k, inDim(wt.w_arr));

            const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(c.m), @intCast(c.k) }, dt, 0xA600 + ci * 31);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y);

            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(c.m), @intCast(c.n) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const got = try test_support.evalToF32(al, y, c.m * c.n, s);
            defer al.free(got);
            const ref = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k, dt);
            defer al.free(ref);

            const rel = cpuRelL2(got, ref);
            for (ref) |*v| v.* = roundToDtypeF32(v.*, dt);
            const rel_dt = cpuRelL2(got, ref);
            try testing.expect(rel < 3.5e-3);
            try testing.expect(rel_dt < 2.0e-4);
        }
    }
}

test "fast6_dense: W6A8 Metal 4 NAX verify & prefill parity M=8,32,128,256 across bf16/f16, unaligned N" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 8, .n = 64, .k = 512 }, // verify partial-128 tile (2 of 4 SGs active)
        .{ .m = 8, .n = 384, .k = 512 },
        .{ .m = 32, .n = 512, .k = 512 },
        .{ .m = 32, .n = 387, .k = 512 }, // exercises non-multiple-of-32 N prefill route
        .{ .m = 128, .n = 512, .k = 512 },
        .{ .m = 128, .n = 384, .k = 512 },
        .{ .m = 256, .n = 2048, .k = 512 },
        .{ .m = 133, .n = 6144, .k = 512 }, // unaligned M + wide N
    };

    for (cases, 0..) |c, ci| {
        // Generate synthetic weight once per shape and reuse across both bf16 and f16.
        const wt = try makeSyntheticFast6Weight(al, c.n, c.k, 0xB600 + ci * 23);
        defer wt.deinit(al);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(c.m), @intCast(c.k) }, dt, 0xC600 + ci * 29);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const qa = try quantizeRows(s, inp.arr, false, .zero);
            defer qa.deinit();
            const y_f32 = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y_f32);
            const got_f32 = try test_support.evalToF32(al, y_f32, c.m * c.n, s);
            defer al.free(got_f32);

            const y_dt = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y_dt);
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y_dt));
            const got_dt = try test_support.evalToF32(al, y_dt, c.m * c.n, s);
            defer al.free(got_dt);

            if (c.n > 512) {
                var col_buf: [72]usize = undefined;
                const cols = buildSampledCols(c.n, &col_buf);
                const ref_sub = try cpuRefW6A8SampledCols(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k, cols);
                defer al.free(ref_sub);
                const got_f32_sub = try gatherSampledCols(al, got_f32, c.m, c.n, cols);
                defer al.free(got_f32_sub);
                try testing.expect(cpuRelL2(got_f32_sub, ref_sub) < 1.0e-4);

                for (got_f32) |*v| {
                    try testing.expect(std.math.isFinite(v.*));
                    v.* = roundToDtypeF32(v.*, dt);
                }
                try testing.expect(cpuRelL2(got_dt, got_f32) < 1.0e-4);
            } else {
                const ref = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k);
                defer al.free(ref);
                try testing.expect(cpuRelL2(got_f32, ref) < 1.0e-4);

                for (ref) |*v| v.* = roundToDtypeF32(v.*, dt);
                try testing.expect(cpuRelL2(got_dt, ref) < 1.0e-4);
            }
        }
    }
}

test "fast6_dense: linearShared matches individual linear across M=1, M=16, M=128" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const k: usize = 512;
    const ns = [_]usize{ 384, 512, 640 };
    var wts: [3]SyntheticCase = undefined;
    for (ns, 0..) |n, i| {
        wts[i] = try makeSyntheticFast6Weight(al, n, k, 0xD600 + i * 41);
    }
    defer for (wts) |wt| wt.deinit(al);

    const ws = [_]mlx.mlx_array{ wts[0].w_arr, wts[1].w_arr, wts[2].w_arr };
    const scs = [_]mlx.mlx_array{ wts[0].sc_arr, wts[1].sc_arr, wts[2].sc_arr };

    for ([_]usize{ 1, 16, 128 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(m), @intCast(k) }, .bfloat16, 0xE600 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        var shared_outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (shared_outs) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try linearShared(s, inp.arr, &ws, &scs, &shared_outs);

        for (0..3) |i| {
            const single = try linear(s, inp.arr, ws[i], scs[i], .zero);
            defer _ = mlx.mlx_array_free(single);
            try testing.expectEqualSlices(c_int, mlx.getShape(single), mlx.getShape(shared_outs[i]));
            const g_sh = try test_support.evalToF32(al, shared_outs[i], m * ns[i], s);
            defer al.free(g_sh);
            const g_si = try test_support.evalToF32(al, single, m * ns[i], s);
            defer al.free(g_si);
            try testing.expectEqual(@as(f64, 0.0), cpuRelL2(g_sh, g_si));
        }
    }
}

test "fast6_dense: 3D batched quantizeRows + linearPreQuant parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const b: usize = 2;
    const m: usize = 20;
    const k: usize = 512;
    const n: usize = 384;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF610);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(b), @intCast(m), @intCast(k) }, .float16, 0xF620);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const qa = try quantizeRows(s, inp.arr, false, .zero);
    defer qa.deinit();
    try testing.expectEqual(@as(c_int, @intCast(b)), qa.batch);
    try testing.expectEqual(@as(c_int, @intCast(m)), qa.rows);

    const y = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
    defer _ = mlx.mlx_array_free(y);
    try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(b), @intCast(m), @intCast(n) }, mlx.getShape(y));

    const got = try test_support.evalToF32(al, y, b * m * n, s);
    defer al.free(got);
    const ref = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, b * m, n, k);
    defer al.free(ref);
    try testing.expect(cpuRelL2(got, ref) < 1.0e-4);
}

test "fast6_dense: non-NAX fallback parity for linear and linearPreQuant" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const m: usize = 16;
    const n: usize = 387;
    const k: usize = 512;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF630);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .float16, 0xF640);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
    defer scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const y_w6a16 = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
    defer _ = mlx.mlx_array_free(y_w6a16);
    const got16 = try test_support.evalToF32(al, y_w6a16, m * n, s);
    defer al.free(got16);
    const ref16 = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k, .float16);
    defer al.free(ref16);
    for (ref16) |*v| v.* = roundToDtypeF32(v.*, .float16);
    try testing.expect(cpuRelL2(got16, ref16) < 2.0e-4);

    const qa = try quantizeRows(s, inp.arr, false, .zero);
    defer qa.deinit();
    const y_w6a8 = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
    defer _ = mlx.mlx_array_free(y_w6a8);
    const got8 = try test_support.evalToF32(al, y_w6a8, m * n, s);
    defer al.free(got8);
    const ref8 = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k);
    defer al.free(ref8);
    try testing.expect(cpuRelL2(got8, ref8) < 1.0e-4);
}

test "fast6_dense: lm_head-width N=248320 M=1 W6A16 GEMV parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const m: usize = 1;
    const n: usize = 248320;
    const k: usize = 128;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF650);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(m), @intCast(k) }, .bfloat16, 0xF660);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
    defer _ = mlx.mlx_array_free(y);
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, @intCast(n) }, mlx.getShape(y));

    const got = try test_support.evalToF32(al, y, n, s);
    defer al.free(got);
    const ref = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k, .bfloat16);
    defer al.free(ref);
    for (ref) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
    try testing.expect(cpuRelL2(got, ref) < 2.0e-4);
}

test "fast6_dense: dequantizeChunk H128^-1 parity vs full linear" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 300;
    const k: usize = 512;
    const r0: c_int = 64;
    const r1: c_int = 211;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF670);
    defer wt.deinit(al);

    const dq = try dequantizeChunk(s, wt.w_arr, wt.sc_arr, r0, r1);
    defer _ = mlx.mlx_array_free(dq);
    try testing.expectEqualSlices(c_int, &[_]c_int{ r1 - r0, @intCast(k) }, mlx.getShape(dq));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dq));

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(k) }, .bfloat16, 0xF680);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    var dqt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dqt);
    try mlx.check(mlx.mlx_transpose_axes(&dqt, dq, &[_]c_int{ 1, 0 }, 2, s));
    var dense_y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense_y);
    try mlx.check(mlx.mlx_matmul(&dense_y, inp.arr, dqt, s));

    const full_y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
    defer _ = mlx.mlx_array_free(full_y);

    const got_dq = try test_support.evalToF32(al, dense_y, @intCast(r1 - r0), s);
    defer al.free(got_dq);
    const got_full = try test_support.evalToF32(al, full_y, n, s);
    defer al.free(got_full);

    const rel = cpuRelL2(got_dq, got_full[@intCast(r0)..@intCast(r1)]);
    try testing.expect(rel < 8.0e-3);
}

test "fast6_dense: scoreShortlist exact parity vs linear across bf16/f16, u32/i32 ids" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 1024;
    const k: usize = 512;
    const ids_u32 = [_]u32{ 0, 7, 31, 64, 127, 255, 511, 777, 1023, 42, 99, 512, 888, 12, 900, 1 };
    const ids_i32 = [_]i32{ 0, 7, 31, 64, 127, 255, 511, 777, 1023, 42, 99, 512, 888, 12, 900, 1 };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const dt_u64: u64 = @intCast(@backingInt(dt));
        const wt = try makeSyntheticFast6Weight(al, n, k, 0xF690 + dt_u64);
        defer wt.deinit(al);

        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, 1, @intCast(k) }, dt, 0xF6A0 + dt_u64);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        const full_y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n, s);
        defer al.free(full_f32);

        const u_arr = try mlx.newData(&ids_u32, &[_]c_int{@intCast(ids_u32.len)}, .uint32);
        defer _ = mlx.mlx_array_free(u_arr);
        const i_arr = try mlx.newData(&ids_i32, &[_]c_int{@intCast(ids_i32.len)}, .int32);
        defer _ = mlx.mlx_array_free(i_arr);

        for ([_]mlx.mlx_array{ u_arr, i_arr }) |id_arr| {
            const sc_y = try scoreShortlist(s, inp.arr, wt.w_arr, wt.sc_arr, id_arr);
            defer _ = mlx.mlx_array_free(sc_y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, @intCast(ids_u32.len) }, mlx.getShape(sc_y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(sc_y));

            const got = try test_support.evalToF32(al, sc_y, ids_u32.len, s);
            defer al.free(got);
            for (ids_u32, 0..) |id, idx| {
                try testing.expectApproxEqAbs(full_f32[id], got[idx], 1e-6);
            }
        }
    }
}

// ── FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`) CPU Reference Oracle & GPU Parity Tests ──

const SyntheticFast6G1 = struct {
    w_arr: mlx.mlx_array,
    sc_arr: mlx.mlx_array,
    w_dec: []i8,
    ws_row: []f32,
    n: usize,
    k: usize,

    fn deinit(self: SyntheticFast6G1, al: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w_arr);
        _ = mlx.mlx_array_free(self.sc_arr);
        al.free(self.w_dec);
        al.free(self.ws_row);
    }
};

fn makeSyntheticFast6G1Weight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !SyntheticFast6G1 {
    std.debug.assert(k % 128 == 0);
    const g_cnt = k / 128;
    const k_words = fast6_g1_tables.wordsForK(k);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();

    const w_host = try al.alloc(i32, n * k_words);
    defer al.free(w_host);
    @memset(w_host, 0);

    const w_dec = try al.alloc(i8, n * k);
    errdefer al.free(w_dec);
    const ws_row = try al.alloc(f32, n);
    errdefer al.free(ws_row);

    for (0..n) |row| {
        const sc_val: f32 = 0.002 + 0.01 * r.float(f32);
        ws_row[row] = sc_val;
        const row_u32: []u32 = @ptrCast(w_host[row * k_words .. (row + 1) * k_words]);
        const meta_u16: []u16 = @ptrCast(row_u32[24 * g_cnt ..]);

        for (0..g_cnt) |g| {
            const blk = row_u32[g * 24 .. (g + 1) * 24];
            for (blk) |*word| word.* = r.int(u32);
            const meta: u16 = r.int(u16);
            meta_u16[g] = meta;
            var dec_blk: [128]i8 = undefined;
            fast6_g1_tables.decodeBlock128(blk, meta, &dec_blk);
            @memcpy(w_dec[row * k + g * 128 .. row * k + (g + 1) * 128], &dec_blk);
        }
    }

    const w_arr = try mlx.newData(w_host.ptr, &[_]c_int{ @intCast(n), @intCast(k_words) }, .int32);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(ws_row.ptr, &[_]c_int{ 1, @intCast(n) }, .float32);
    errdefer _ = mlx.mlx_array_free(sc_arr);

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_dec = w_dec, .ws_row = ws_row, .n = n, .k = k };
}

fn cpuFast6G1RefA16(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize) ![]f32 {
    return cpuFast6G1RefRotated(al, x_f32, wt, m, .float32);
}

fn cpuFast6G1RefRotated(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, rotation_dtype: mlx.mlx_dtype) ![]f32 {
    const out = try al.alloc(f32, m * wt.n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        for (rot) |*v| v.* = roundToDtypeF32(v.*, rotation_dtype);
        for (0..wt.n) |n_idx| {
            var acc: f32 = 0.0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += rot[k_idx] * @as(f32, @floatFromInt(w_row[k_idx]));
            }
            out[row * wt.n + n_idx] = acc * wt.ws_row[n_idx];
        }
    }
    return out;
}

fn cpuFast6G1RefA8(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize) ![]f32 {
    const out = try al.alloc(f32, m * wt.n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);
    const xq = try al.alloc(i8, wt.k);
    defer al.free(xq);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        var amax: f32 = 0.0;
        for (rot) |v| amax = @max(amax, @abs(v));
        const xs: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        const inv_s: f32 = if (xs > 0.0) 1.0 / xs else 0.0;
        for (rot, 0..) |v, j| {
            xq[j] = if (xs > 0.0) @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0)) else 0;
        }
        for (0..wt.n) |n_idx| {
            var acc: i32 = 0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += @as(i32, xq[k_idx]) * @as(i32, w_row[k_idx]);
            }
            out[row * wt.n + n_idx] = @as(f32, @floatFromInt(acc)) * (xs * wt.ws_row[n_idx]);
        }
    }
    return out;
}

fn cpuFast6G1RefA8SampledCols(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);
    const xq = try al.alloc(i8, wt.k);
    defer al.free(xq);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        var amax: f32 = 0.0;
        for (rot) |v| amax = @max(amax, @abs(v));
        const xs: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        const inv_s: f32 = if (xs > 0.0) 1.0 / xs else 0.0;
        for (rot, 0..) |v, j| {
            xq[j] = if (xs > 0.0) @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0)) else 0;
        }
        for (cols, 0..) |n_idx, ci| {
            var acc: i32 = 0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += @as(i32, xq[k_idx]) * @as(i32, w_row[k_idx]);
            }
            out[row * cols.len + ci] = @as(f32, @floatFromInt(acc)) * (xs * wt.ws_row[n_idx]);
        }
    }
    return out;
}

fn cpuFast6G1RefA16SampledCols(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        for (cols, 0..) |n_idx, ci| {
            var acc: f32 = 0.0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += rot[k_idx] * @as(f32, @floatFromInt(w_row[k_idx]));
            }
            out[row * cols.len + ci] = acc * wt.ws_row[n_idx];
        }
    }
    return out;
}

test "fast6_dense: FAST6-G1 wordsForK/kFromWords bijective host check (512/2048 & 640/2560)" {
    const ks = [_]usize{ 128, 256, 384, 512, 640, 768, 1024, 2048, 2560, 4096 };
    for (ks) |k| {
        const kw = fast6_g1_tables.wordsForK(k);
        try testing.expect(kw % 2 == 0); // 8B row alignment
        try testing.expectEqual(@as(?usize, k), fast6_g1_tables.kFromWords(kw));
    }
    try testing.expectEqual(@as(usize, 98), fast6_g1_tables.wordsForK(512));
    try testing.expectEqual(@as(usize, 124), fast6_g1_tables.wordsForK(640));
    try testing.expectEqual(@as(usize, 392), fast6_g1_tables.wordsForK(2048));
    try testing.expectEqual(@as(usize, 490), fast6_g1_tables.wordsForK(2560));
    try testing.expectEqual(@as(?usize, null), fast6_g1_tables.kFromWords(24));
    try testing.expectEqual(@as(?usize, null), fast6_g1_tables.kFromWords(122));
}

test "fast6_dense: FAST6-G1 GPU parity on 2048x512, 512x2048, 2560x640, 640x2560 across M=1..8,17,64,65,256" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const engine_scope = mlx.engine.enter(s);
    defer engine_scope.end();
    const al = testing.allocator;

    const ShapeCase = struct { n: usize, k: usize };
    const shapes = [_]ShapeCase{
        .{ .n = 2048, .k = 512 }, // Qwen4 down
        .{ .n = 512, .k = 2048 }, // Qwen4 gate/up (N <= 1024 -> split-K!)
        .{ .n = 2560, .k = 640 }, // QFN down (odd G=5!)
        .{ .n = 640, .k = 2560 }, // QFN gate/up (N <= 1024 -> split-K!)
    };
    const ms = [_]usize{ 1, 8, 64, 256, 3, 17, 5, 6, 7, 2, 4, 65 };

    for (shapes, 0..) |sh, si| {
        const wt = try makeSyntheticFast6G1Weight(al, sh.n, sh.k, 0x6100 + si);
        defer wt.deinit(al);
        try testing.expect(isFast6G1(wt.w_arr, wt.sc_arr));
        try testing.expectEqual(@as(?usize, sh.k), inDimFor(wt.w_arr, wt.sc_arr));

        for (ms, 0..) |m, mi| {
            if (m == 65 and si != 0) continue;
            const dt: mlx.mlx_dtype = if (m == 3 and si < 2) .float32 else if ((si + mi) % 2 == 0) .bfloat16 else .float16;
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(sh.k) }, dt, 0x6200 + si * 16 + mi);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y = if (m == 17 and si == 0 and nax_gate.verifyQmmNaxAvailable()) blk: {
                const qa = try quantizeRowsG1(s, inp.arr, .zero);
                defer qa.deinit();
                try testing.expectEqual(32, qa.rpad);
                break :blk try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, dt);
            } else try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(m), @intCast(sh.n) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const got = try test_support.evalToF32(al, y, m * sh.n, s);
            defer al.free(got);

            if (m <= 8) {
                const rotated = try rotateA16Rows(s, inp.arr, .zero);
                defer _ = mlx.mlx_array_free(rotated);
                const wi = try validateWeight(wt.w_arr, wt.sc_arr, @intCast(sh.k));
                const separate = try gemvG1W6A16(s, rotated, wt.w_arr, wt.sc_arr, wi, @intCast(m), dt);
                defer _ = mlx.mlx_array_free(separate);
                const expected = try test_support.evalToF32(al, separate, m * sh.n, s);
                defer al.free(expected);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(got));
            }

            const tol: f64 = if (dt == .float32) 1.0e-4 else if (dt == .bfloat16) 8.0e-3 else 3.0e-3;
            if (m >= 64) {
                for (got) |v| try testing.expect(std.math.isFinite(v));
                var col_buf: [72]usize = undefined;
                const cols = buildSampledCols(sh.n, &col_buf);
                const ref_sub = if (!nax_gate.verifyQmmNaxAvailable())
                    try cpuFast6G1RefA16SampledCols(al, inp.f32_host, wt, m, cols)
                else
                    try cpuFast6G1RefA8SampledCols(al, inp.f32_host, wt, m, cols);
                defer al.free(ref_sub);
                const got_sub = try gatherSampledCols(al, got, m, sh.n, cols);
                defer al.free(got_sub);
                try testing.expect(cpuRelL2(ref_sub, got_sub) < tol);
            } else {
                const ref = if (m <= 8 or !nax_gate.verifyQmmNaxAvailable())
                    try cpuFast6G1RefA16(al, inp.f32_host, wt, m)
                else
                    try cpuFast6G1RefA8(al, inp.f32_host, wt, m);
                defer al.free(ref);
                try testing.expect(cpuRelL2(ref, got) < tol);
            }
        }
    }

    {
        // Exercise the last unpaired output and isolate GEMV from rotation and BF16 rounding.
        const n = 1025;
        const k = 128;
        const m = 7;
        const wt = try makeSyntheticFast6G1Weight(al, n, k, 0x6401);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ m, k }, .bfloat16, 0x6402);
        defer al.free(inp.f32_host);
        defer _ = mlx.mlx_array_free(inp.arr);
        const wi = try validateWeight(wt.w_arr, wt.sc_arr, k);
        const y = try gemvG1W6A16(s, inp.arr, wt.w_arr, wt.sc_arr, wi, m, .bfloat16);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, m * n, s);
        defer al.free(got);
        const ref = try al.alloc(f32, got.len);
        defer al.free(ref);
        for (ref, 0..) |*v, i| {
            var sum: f32 = 0;
            for (0..k) |j| sum += inp.f32_host[i / n * k + j] * @as(f32, @floatFromInt(wt.w_dec[i % n * k + j]));
            v.* = roundToDtypeF32(sum * wt.ws_row[i % n], .bfloat16);
        }
        try testing.expect(cpuRelL2(ref, got) < 1e-3);
    }
}

test "fast6_dense: FAST6-G1 linearShared, dequantizeChunk, scoreShortlist, and non-NAX fallback parity" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const engine_scope = mlx.engine.enter(s);
    defer engine_scope.end();
    const al = testing.allocator;

    const k: usize = 640; // QFN odd G=5
    const n0: usize = 333; // unaligned N <= 1024
    const n1: usize = 1111; // unaligned N > 1024

    const w0 = try makeSyntheticFast6G1Weight(al, n0, k, 0x6301);
    defer w0.deinit(al);
    const w1 = try makeSyntheticFast6G1Weight(al, n1, k, 0x6302);
    defer w1.deinit(al);

    // linearShared across M=1, M=16, M=128
    for ([_]usize{ 1, 16, 128 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .bfloat16, 0x6310 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        var shared_outs = [_]mlx.mlx_array{ .{}, .{} };
        try linearShared(s, inp.arr, &.{ w0.w_arr, w1.w_arr }, &.{ w0.sc_arr, w1.sc_arr }, &shared_outs);
        defer {
            for (shared_outs) |a| _ = mlx.mlx_array_free(a);
        }

        const y0 = try linear(s, inp.arr, w0.w_arr, w0.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(y0);
        const y1 = try linear(s, inp.arr, w1.w_arr, w1.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(y1);

        const g0 = try test_support.evalToF32(al, shared_outs[0], m * n0, s);
        defer al.free(g0);
        const r0 = try test_support.evalToF32(al, y0, m * n0, s);
        defer al.free(r0);
        try testing.expect(cpuRelL2(r0, g0) < 1e-6);

        const g1 = try test_support.evalToF32(al, shared_outs[1], m * n1, s);
        defer al.free(g1);
        const r1 = try test_support.evalToF32(al, y1, m * n1, s);
        defer al.free(r1);
        try testing.expect(cpuRelL2(r1, g1) < 1e-6);
    }

    // dequantizeChunk H128^-1 parity vs linear
    {
        const dq = try dequantizeChunk(s, w0.w_arr, w0.sc_arr, 17, 145);
        defer _ = mlx.mlx_array_free(dq);
        try testing.expectEqualSlices(c_int, &[_]c_int{ 128, @intCast(k) }, mlx.getShape(dq));
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(k) }, .bfloat16, 0x6320);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const full_y = try linear(s, inp.arr, w0.w_arr, w0.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n0, s);
        defer al.free(full_f32);

        const dq_f32 = try test_support.evalToF32(al, dq, 128 * k, s);
        defer al.free(dq_f32);
        var got_slice = try al.alloc(f32, 128);
        defer al.free(got_slice);
        for (0..128) |r_idx| {
            var acc: f32 = 0.0;
            for (0..k) |j| acc += inp.f32_host[j] * dq_f32[r_idx * k + j];
            got_slice[r_idx] = acc;
        }
        try testing.expect(cpuRelL2(full_f32[17..145], got_slice) < 8.0e-3);
    }

    // scoreShortlist exact parity vs linear
    {
        const ids_u32 = [_]u32{ 0, 1, 17, 64, 127, 255, 332 };
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, 1, @intCast(k) }, .bfloat16, 0x6330);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const full_y = try linear(s, inp.arr, w0.w_arr, w0.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n0, s);
        defer al.free(full_f32);
        const id_arr = try mlx.newData(&ids_u32, &[_]c_int{@intCast(ids_u32.len)}, .uint32);
        defer _ = mlx.mlx_array_free(id_arr);
        const sc_y = try scoreShortlist(s, inp.arr, w0.w_arr, w0.sc_arr, id_arr);
        defer _ = mlx.mlx_array_free(sc_y);
        const got = try test_support.evalToF32(al, sc_y, ids_u32.len, s);
        defer al.free(got);
        for (ids_u32, 0..) |id, idx| {
            try testing.expectApproxEqAbs(full_f32[id], got[idx], 2e-2);
        }
    }

    // non-NAX W6A8 fallback parity
    {
        const device = @import("sushi_device");
        const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
        defer scope.end();
        try testing.expect(!nax_gate.verifyQmmNaxAvailable());
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 16, @intCast(k) }, .float16, 0x6340);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const qa = try quantizeRowsG1(s, inp.arr, .zero);
        defer qa.deinit();
        const y = try linearPreQuant(s, qa, w0.w_arr, w0.sc_arr, .float16);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, 16 * n0, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefA8(al, inp.f32_host, w0, 16);
        defer al.free(ref);
        try testing.expect(cpuRelL2(ref, got) < 3.0e-3);
    }
}

test "fast6_dense: linearPreQuant rejects tight NAX tiles and mismatched scale ranks" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const g1 = try makeSyntheticFast6G1Weight(al, 32, 128, 71);
    defer g1.deinit(al);
    const v1 = try makeSyntheticFast6Weight(al, 32, 128, 72);
    defer v1.deinit(al);
    const bytes: [31 * 128]i8 = @splat(0);
    const scales: [31]f32 = @splat(0);
    for ([_]c_int{ 15, 31 }) |pad| {
        const q = try mlx.newData(&bytes, &.{ 1, pad, 128 }, .int8);
        defer _ = mlx.mlx_array_free(q);
        const xs = try mlx.newData(&scales, &.{ 1, pad }, .float32);
        defer _ = mlx.mlx_array_free(xs);
        const grouped = try mlx.newData(&scales, &.{ 1, pad, 1 }, .float32);
        defer _ = mlx.mlx_array_free(grouped);
        var qa = QuantizedActivation{ .xq = q, .xs = xs, .batch = 1, .rows = 9, .rpad = pad, .k = 128 };
        if (pad == 31) {
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, g1.w_arr, g1.sc_arr, .bfloat16));
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, v1.w_arr, v1.sc_arr, .bfloat16));
        } else {
            qa.xs = grouped;
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, v1.w_arr, v1.sc_arr, .bfloat16));
        }
    }
}

test "fast6_dense: linearRotated matches FAST6-G1 linear byte for byte" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const wt = try makeSyntheticFast6G1Weight(al, 1031, 128, 74);
    defer wt.deinit(al);
    for ([_]c_int{ 7, 9 }) |rows| {
        const dt: mlx.mlx_dtype = if (rows == 7) .bfloat16 else .float32;
        const input = try makeSyntheticInput(al, s, &.{ rows, 128 }, dt, 75);
        defer al.free(input.f32_host);
        defer _ = mlx.mlx_array_free(input.arr);
        const rot = try rotateA16Rows(s, input.arr, .zero);
        defer _ = mlx.mlx_array_free(rot);
        const expected = try linear(s, input.arr, wt.w_arr, wt.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(expected);
        const got = try linearRotated(s, rot, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(got);
        const count = @as(usize, @intCast(rows)) * 1031;
        const a = try test_support.evalToF32(al, expected, count, s);
        defer al.free(a);
        const b = try test_support.evalToF32(al, got, count, s);
        defer al.free(b);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
    }
}

test "fast6_dense: FAST6-G1 SG8x8 BF16 partial M and uneven K splits" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const k = 7 * 128;
    const n = 1032;
    const wt = try makeSyntheticFast6G1Weight(al, n, k, 76);
    defer wt.deinit(al);
    const input = try makeSyntheticInput(al, s, &.{ 7, k }, .bfloat16, 77);
    defer al.free(input.f32_host);
    defer _ = mlx.mlx_array_free(input.arr);
    const y = try linear(s, input.arr, wt.w_arr, wt.sc_arr, .zero);
    defer _ = mlx.mlx_array_free(y);
    const got = try test_support.evalToF32(al, y, 7 * n, s);
    defer al.free(got);
    const ref = try cpuFast6G1RefA16(al, input.f32_host, wt, 7);
    defer al.free(ref);
    try testing.expect(cpuRelL2(ref, got) < 8.0e-3);
}

test "fast6_dense: FAST6-G1 split K partial row tile and uneven groups" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    inline for (.{ .{ .m = 9, .k = 13 * 128, .n = 1040 }, .{ .m = 17, .k = 768, .n = 19 } }) |case| {
        const k = case.k;
        const n = case.n;
        const m = case.m;
        const wt = try makeSyntheticFast6G1Weight(al, n, k, 78);
        defer wt.deinit(al);
        const input = try makeSyntheticInput(al, s, &.{ m, k }, .bfloat16, 79);
        defer al.free(input.f32_host);
        defer _ = mlx.mlx_array_free(input.arr);
        const y = try linear(s, input.arr, wt.w_arr, wt.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, m * n, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefA8(al, input.f32_host, wt, m);
        defer al.free(ref);
        try testing.expect(cpuRelL2(ref, got) < 8.0e-3);
    }
}

test "fast6_dense: FAST6-G1 gathered embeddings and FP32 logits" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const k = 384;
    const wt = try makeSyntheticFast6G1Weight(al, 67, k, 0x6351);
    defer wt.deinit(al);

    const indices = [_]u32{ 66, 3, 66, 0xffffffff };
    for ([_]mlx.mlx_dtype{ .int32, .uint32 }) |dt| {
        const ids = try mlx.newData(&indices, if (dt == .int32) &.{ 2, 2 } else &.{4}, dt);
        defer _ = mlx.mlx_array_free(ids);
        const y = try gatherDequantRows(s, ids, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, if (dt == .int32) &.{ 2, 2, k } else &.{ 4, k }, mlx.getShape(y));
        const got = try test_support.evalToF32(al, y, indices.len * k, s);
        defer al.free(got);
        for (indices, 0..) |id, row| {
            var ref: [k]f32 = @splat(0);
            if (id < wt.n) {
                for (&ref, 0..) |*v, j| v.* = @as(f32, @floatFromInt(wt.w_dec[id * k + j])) * wt.ws_row[id];
                for (0..k / 128) |g| cpuFwht128Inplace(ref[g * 128 ..][0..128]);
            }
            for (ref, 0..) |v, j| try testing.expect(@abs(got[row * k + j] - v * cpuSm64Sign(j)) < 1e-2);
        }
    }

    for ([_]usize{ 1, 4, 8, 16, 65 }) |m| {
        const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), k }, .bfloat16, 0x6360 + m);
        defer al.free(inp.f32_host);
        defer _ = mlx.mlx_array_free(inp.arr);
        const y = try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, &.{ @intCast(m), @intCast(wt.n) }, mlx.getShape(y));
        const got = try test_support.evalToF32(al, y, m * wt.n, s);
        defer al.free(got);
        const ref = if (m > 8 and nax_gate.verifyQmmNaxAvailable())
            try cpuFast6G1RefA8(al, inp.f32_host, wt, m)
        else
            try cpuFast6G1RefRotated(al, inp.f32_host, wt, m, .bfloat16);
        defer al.free(ref);
        try testing.expect(cpuRelL2(got, ref) < 1e-5);
    }
}

test "FAST6 verify tiles and native BF16 to FP32 bindings" {
    try testing.expectEqual(4, regSplits(1, 9, 768));
    try testing.expectEqual(8, regSplits(1, 32, 1536));
    try testing.expectEqual(4, regSplits(1, 33, 1536));
    try testing.expectEqual(4, regSplits(1, 64, 768));
    try testing.expectEqual(1, regSplits(1, 65, 1536));
    var resolved: custom.Resolved = undefined;
    const q = custom.RuntimeInput{ .name = "xq", .dtype = .int8 };
    const xs = custom.RuntimeInput{ .name = "xs", .dtype = .float32 };
    const m = custom.RuntimeInput{ .name = "M_size", .dtype = .int32, .scalar = true };
    const x = custom.RuntimeInput{ .name = "x", .dtype = .bfloat16 };
    const w = custom.RuntimeInput{ .name = "w", .dtype = .int32 };
    const sc = custom.RuntimeInput{ .name = "sc", .dtype = .float32 };
    const t = custom.RuntimeTarg{ .name = "T", .value = .{ .dtype = .bfloat16 } };
    for ([_][]const u8{ "sushi_fast6_g1_regnax16", "sushi_fast6_g1_regnax32" }) |name| {
        try testing.expect(custom.resolveSpecs(metallib_specs, name, &.{ q, xs, w, sc, m }, &.{.bfloat16}, &.{ t, .{ .name = "SPLITS", .value = .{ .int = 4 } } }, &resolved));
    }
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.bfloat16}, &.{t}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.float32}, &.{t}, &resolved));
    for ([_][]const u8{ "sushi_fast6_g1_gemv_w6a16", "sushi_fast6_g1_gemv_w6a16_splitk" }) |name| {
        try testing.expect(custom.resolveSpecs(metallib_specs, name, &.{ x, w, sc }, &.{.float32}, &.{ t, .{ .name = "BM_V", .value = .{ .int = 3 } } }, &resolved));
    }
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_w6a16", &.{ x, w, sc }, &.{.float32}, &.{}, &resolved));
}

test "fast6_dense greedy head CPU bindings" {
    var out: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_greedy", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
        .{ .name = "suppress", .dtype = .bool_ },
    }, &.{.uint32}, &.{}, &out));
    for ([_]i32{ 2, 3, 4, 5, 6, 7, 8 }) |bm_v| {
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_greedy_multi", &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w", .dtype = .int32 },
            .{ .name = "sc", .dtype = .float32 },
            .{ .name = "suppress", .dtype = .bool_ },
        }, &.{.uint32}, &.{.{ .name = "BM_V", .value = .{ .int = bm_v } }}, &out));
    }
}

test "fast6_dense: pre-dequant W16 GEMM matches fused smatG1W6A16 on non-NAX" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    // Spec resolution checks for the three new pre-dequant kernels.
    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_dequant_f16", &.{
        .{ .name = "w", .dtype = .int32 },
    }, &.{.float16}, &.{}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_cast_x_f16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
    }, &.{.float16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16", &.{
        .{ .name = "x", .dtype = .float16 },
        .{ .name = "w16", .dtype = .float16 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .float16 } }}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w16", .dtype = .float16 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { m: c_int, n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .m = 512, .n = 193, .k = 256, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x7101 },
        .{ .m = 547, .n = 129, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x7102 },
        .{ .m = 600, .n = 67, .k = 3072, .dt = .bfloat16, .out_dt = .float32, .seed = 0x7103 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ c.m, @intCast(c.k) }, c.dt, c.seed + 10);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const wi = try validateWeight(wt.w_arr, wt.sc_arr, @intCast(c.k));

        // Reference: fused smatG1W6A16 directly.
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const threads: c_int = 256;
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, c.m) + 127, 128)) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ c.m, wi.n }, 2, c.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", c.dt));
        const mk_ref = try makeKernel(&g1_smat_w6a16_kernel, "sushi_fast6_g1_smat_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SMAT_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
        var ref_outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk_ref, cfg, &.{ inp.arr, wt.w_arr, wt.sc_arr }, &ref_outs, s);
        defer _ = mlx.mlx_array_free(ref_outs[0]);

        // Candidate: smatG1W6A16 dispatches pre-dequant path (non-NAX, M >= 512, W16 <= 128 MiB).
        const got_arr = try smatG1W6A16(s, inp.arr, wt.w_arr, wt.sc_arr, wi, c.m, c.out_dt);
        defer _ = mlx.mlx_array_free(got_arr);

        const count = @as(usize, @intCast(c.m)) * c.n;
        const ref = try test_support.evalToF32(al, ref_outs[0], count, s);
        defer al.free(ref);
        const got = try test_support.evalToF32(al, got_arr, count, s);
        defer al.free(got);
        try testing.expect(cpuRelL2(ref, got) < 1e-5);

        // Also verify direct non-pre-cast path when x is bfloat16.
        if (c.dt == .bfloat16) {
            const w16 = try dequantG1W16(s, wt.w_arr, wi);
            defer _ = mlx.mlx_array_free(w16);
            const got_direct_arr = try gemmG1W16(s, inp.arr, w16, wt.sc_arr, wi, c.m, c.out_dt);
            defer _ = mlx.mlx_array_free(got_direct_arr);
            const got_direct = try test_support.evalToF32(al, got_direct_arr, count, s);
            defer al.free(got_direct);
            try testing.expect(cpuRelL2(ref, got_direct) < 1e-5);
        }
    }
}

test "fast6_dense: non-NAX sg8x8_f16 matches CPU ref for M=1..8 and tail N" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "SPLITS", .value = .{ .int = 4 } },
        .{ .name = "BN_TILES", .value = .{ .int = 2 } },
    }, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.float32}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "SPLITS", .value = .{ .int = 8 } },
        .{ .name = "BN_TILES", .value = .{ .int = 1 } },
    }, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .n = 1031, .k = 512, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x8101 },
        .{ .n = 193, .k = 768, .dt = .float16, .out_dt = .float16, .seed = 0x8102 },
        .{ .n = 1032, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x8103 },
        .{ .n = 4096, .k = 512, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x8104 },
        .{ .n = 4105, .k = 512, .dt = .bfloat16, .out_dt = .float32, .seed = 0x8105 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        for (1..9) |m| {
            const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), @intCast(c.k) }, c.dt, c.seed + m);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y = if (c.dt == .bfloat16 and c.out_dt == .float32)
                try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
            else
                try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y);
            const got = try test_support.evalToF32(al, y, m * c.n, s);
            defer al.free(got);
            const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, m, c.dt);
            defer al.free(ref);
            const tol: f32 = if (c.dt == .float32) 1.0e-4 else if (c.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
            try testing.expect(cpuRelL2(ref, got) < tol);
        }
    }
}

test "fast6_dense: CPU tiled G1 scales select the last axis for both ranks" {
    // Requires C-MLX CPU stream (removed in zero-MLX build).
    return error.SkipZigTest;
}

test "fast6_dense: CPU tiled G1 Flash widths and warm bindings" {
    for ([_]c_int{ 5632, 22528 }) |k| {
        const n: c_int = if (k == 5632) 22528 else 5632;
        const chunk = nTileChunkForW16(n, k);
        try testing.expect(chunk > 0 and chunk < n and @mod(chunk, 64) == 0);
        try testing.expect(chunk * k * 2 <= g1_dequant_max_w16_bytes);
        try testing.expect((chunk + 64) * k * 2 > g1_dequant_max_w16_bytes);
    }
    for ([_]custom.Dtype{ .float16, .bfloat16 }) |dt| {
        var resolved: custom.Resolved = undefined;
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16_tile", &.{
            .{ .name = "x", .dtype = dt },
            .{ .name = "w16", .dtype = .float16 },
            .{ .name = "sc", .dtype = .float32 },
            .{ .name = "off", .dtype = .int32 },
        }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = dt } }}, &resolved));
        try testing.expectEqual(0, resolved.intSlice().len + resolved.flagSlice().len);
    }
}

test "fast6_dense: non-NAX BM_V=1 tg_book parity across bf16/f16/f32, bf16->f32, and tail N" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    }, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.float32}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    }, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .n = 1031, .k = 1024, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x9101 },
        .{ .n = 1029, .k = 640, .dt = .bfloat16, .out_dt = .float32, .seed = 0x9102 },
        .{ .n = 1035, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x9103 },
        .{ .n = 1033, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x9104 },
        .{ .n = 193, .k = 768, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x9105 },
        .{ .n = 195, .k = 640, .dt = .bfloat16, .out_dt = .float32, .seed = 0x9106 },
        .{ .n = 197, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x9107 },
        .{ .n = 199, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x9108 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ 1, @intCast(c.k) }, c.dt, c.seed + 17);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const y = if (c.dt == .bfloat16 and c.out_dt == .float32)
            try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
        else
            try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, c.n, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, 1, c.dt);
        defer al.free(ref);
        const tol: f32 = if (c.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
        try testing.expect(cpuRelL2(ref, got) < tol);
    }
}

test "fast6_dense: non-NAX BM_V=1 NR2 parity across bf16/f16/f32, bf16->f32, and tail N >= 12288" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const resolve_cases = [_]struct { x_dt: custom.Dtype, y_dt: custom.Dtype }{
        .{ .x_dt = .bfloat16, .y_dt = .bfloat16 },
        .{ .x_dt = .bfloat16, .y_dt = .float32 },
        .{ .x_dt = .float16, .y_dt = .float16 },
        .{ .x_dt = .float32, .y_dt = .float32 },
    };
    for (resolve_cases) |rc| {
        var resolved: custom.Resolved = undefined;
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_nr2_w6a16", &.{
            .{ .name = "x", .dtype = rc.x_dt },
            .{ .name = "w", .dtype = .int32 },
            .{ .name = "sc", .dtype = .float32 },
        }, &.{rc.y_dt}, &.{
            .{ .name = "T", .value = .{ .dtype = rc.x_dt } },
        }, &resolved));
    }

    const al = testing.allocator;
    const shapes = [_]struct { n: usize, k: usize, seed: u64 }{
        .{ .n = 12288, .k = 1024, .seed = 0x9201 }, // N % 16 == 0, G = 8 (exercises g + 4 < G prefetch)
        .{ .n = 12289, .k = 640, .seed = 0x9202 }, // odd N (N % 16 == 1, has_n1 = false on tail SG)
        .{ .n = 12303, .k = 640, .seed = 0x9203 }, // N % 16 == 15 (odd tail on SG 7)
    };
    const dtypes = [_]struct { dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype }{
        .{ .dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .dt = .bfloat16, .out_dt = .float32 },
        .{ .dt = .float16, .out_dt = .float16 },
        .{ .dt = .float32, .out_dt = .float32 },
    };

    for (shapes) |sh| {
        const wt = try makeSyntheticFast6G1Weight(al, sh.n, sh.k, sh.seed);
        defer wt.deinit(al);
        for (dtypes, 0..) |d, di| {
            const inp = try makeSyntheticInput(al, s, &.{ 1, @intCast(sh.k) }, d.dt, sh.seed + 17 + di);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y = if (d.dt == .bfloat16 and d.out_dt == .float32)
                try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
            else
                try linear(s, inp.arr, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqual(d.out_dt, mlx.mlx_array_dtype(y));
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(sh.n) }, mlx.getShape(y));
            const got = try test_support.evalToF32(al, y, sh.n, s);
            defer al.free(got);
            const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, 1, d.dt);
            defer al.free(ref);
            const tol: f32 = if (d.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
            try testing.expect(cpuRelL2(ref, got) < tol);
        }
    }
}

test "fast6_dense: planGemvG1 NAX and non-NAX routing is width-invariant across rows=1..8" {
    // NAX narrow (N <= 1024) shapes share 8-SG splitk across rows=1..8.
    for ([_][2]c_int{ .{ 24, 3072 }, .{ 72, 3072 }, .{ 768, 3072 }, .{ 1024, 3072 } }) |nk| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
            const p = planGemvG1(true, .bfloat16, r, nk[0], nk[1]);
            try testing.expectEqual(GemvG1Kind.splitk, p.kind);
            try testing.expectEqual(@as(c_int, 256), p.threads);
            try testing.expectEqual(@as(i64, 4), p.rows_per_tg);
        }
    }
    // NAX BF16 N > 1024, N % 8 == 0, K >= 512 and (K <= 4096 or N <= 4096) shapes share native sg8x8 across rows=1..8.
    for ([_][2]c_int{ .{ 1536, 5632 }, .{ 3072, 3072 }, .{ 3072, 4096 }, .{ 3072, 12288 }, .{ 4096, 3072 }, .{ 4608, 3072 }, .{ 5632, 768 }, .{ 12288, 3072 }, .{ 18528, 3072 } }) |nk| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
            const p = planGemvG1(true, .bfloat16, r, nk[0], nk[1]);
            try testing.expectEqual(GemvG1Kind.sg8x8, p.kind);
            try testing.expectEqual(@as(c_int, 8), p.bm_v);
            try testing.expectEqual(@as(c_int, 256), p.threads);
            try testing.expectEqual(@as(i64, 8), p.rows_per_tg);
        }
    }
    // NAX (K > 4096 and N > 4096), K < 512, N % 8 != 0, or non-BF16 shapes share 8-SG 1-row/SG gemv across rows=1..8.
    for ([_][2]c_int{ .{ 4104, 128 }, .{ 4105, 768 }, .{ 5632, 5632 }, .{ 5632, 11264 }, .{ 15440, 5632 }, .{ 262144, 5632 } }) |nk| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
            const p = planGemvG1(true, .bfloat16, r, nk[0], nk[1]);
            try testing.expectEqual(GemvG1Kind.gemv, p.kind);
            try testing.expectEqual(@as(c_int, 256), p.threads);
            try testing.expectEqual(@as(i64, 8), p.rows_per_tg);
        }
    }
    for ([_]mlx.mlx_dtype{ .float16, .float32 }) |dt| {
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
            const p = planGemvG1(true, dt, r, 3072, 3072);
            try testing.expectEqual(GemvG1Kind.gemv, p.kind);
            try testing.expectEqual(@as(c_int, 256), p.threads);
            try testing.expectEqual(@as(i64, 8), p.rows_per_tg);
        }
    }
    // Non-NAX N <= 1024 shares 8-SG splitk across rows=1..8 regardless of dtype.
    for ([_][2]c_int{ .{ 512, 2048 }, .{ 1024, 5632 } }) |nk| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
            for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
                const p = planGemvG1(false, dt, r, nk[0], nk[1]);
                try testing.expectEqual(GemvG1Kind.splitk, p.kind);
                try testing.expectEqual(@as(c_int, 256), p.threads);
                try testing.expectEqual(@as(i64, 4), p.rows_per_tg);
            }
        }
    }
    // Non-NAX 1024 < N < 12288 shares gemv across rows=1..8 (zero BF16->FP16 narrowing).
    for ([_][2]c_int{ .{ 2048, 512 }, .{ 5632, 5632 } }) |nk| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
            for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
                const p = planGemvG1(false, dt, r, nk[0], nk[1]);
                try testing.expectEqual(GemvG1Kind.gemv, p.kind);
                try testing.expectEqual(@as(c_int, 256), p.threads);
                try testing.expectEqual(@as(i64, 8), p.rows_per_tg);
            }
        }
    }
    // Non-NAX N >= 12288 uses bm1_nr2 at M=1 (bit-exact with gemv at M=2..8).
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const p1 = planGemvG1(false, dt, 1, 12288, 512);
        try testing.expectEqual(GemvG1Kind.bm1_nr2, p1.kind);
        try testing.expectEqual(@as(c_int, 256), p1.threads);
        try testing.expectEqual(@as(i64, 16), p1.rows_per_tg);
        for ([_]c_int{ 2, 3, 4, 5, 6, 7, 8 }) |r| {
            const p = planGemvG1(false, dt, r, 12288, 512);
            try testing.expectEqual(GemvG1Kind.gemv, p.kind);
            try testing.expectEqual(@as(c_int, 256), p.threads);
            try testing.expectEqual(@as(i64, 8), p.rows_per_tg);
        }
    }
}

test "fast6_dense: FAST6-G1 linear/linearF32Out/greedyArgmax row 0 is bit-exact across rows=1..8" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;

    const shapes = [_]struct { n: usize, k: usize }{
        // .splitk on NAX & non-NAX (N <= 1024)
        .{ .n = 24, .k = 3072 },
        .{ .n = 768, .k = 3072 },
        // .sg8x8 on NAX BF16 (N > 1024, N % 8 == 0, 512 <= K <= 4096); .gemv on non-NAX
        .{ .n = 3072, .k = 3072 },
        .{ .n = 5632, .k = 768 },
        // .gemv (8-SG TG-LUT 1-row/SG) on NAX & non-NAX (K > 4096 or K < 512)
        .{ .n = 5632, .k = 5632 },
        .{ .n = 4104, .k = 128 },
        // Non-NAX .bm1_nr2 (M=1) vs .gemv (M=2..8)
        .{ .n = 12288, .k = 512 },
    };
    const profiles = [_]struct { nax: bool }{
        .{ .nax = true },
        .{ .nax = false },
    };
    for (profiles) |prof| {
        if (prof.nax and !nax_gate.verifyQmmNaxAvailable()) continue;
        const dev_scope = if (prof.nax) null else device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
        defer if (dev_scope) |ds| ds.end();
        for (shapes, 0..) |sh, si| {
            const wt = try makeSyntheticFast6G1Weight(al, sh.n, sh.k, 0x1743 + si);
            defer wt.deinit(al);
            const inp8 = try makeSyntheticInput(al, s, &.{ 8, @intCast(sh.k) }, .bfloat16, 0x2743 + si);
            defer {
                _ = mlx.mlx_array_free(inp8.arr);
                al.free(inp8.f32_host);
            }
            var ref_bf_bytes: []u8 = &.{};
            defer if (ref_bf_bytes.len > 0) al.free(ref_bf_bytes);
            var ref_f32_bytes: []u8 = &.{};
            defer if (ref_f32_bytes.len > 0) al.free(ref_f32_bytes);
            for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
                const ru: usize = @intCast(r);
                const x_r = try mlx.newData(inp8.f32_host[0 .. ru * sh.k].ptr, &.{ r, @intCast(sh.k) }, .float32);
                defer _ = mlx.mlx_array_free(x_r);
                var x_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x_bf);
                try mlx.check(mlx.mlx_astype(&x_bf, x_r, .bfloat16, s));

                const y_bf = try linear(s, x_bf, wt.w_arr, wt.sc_arr, .zero);
                defer _ = mlx.mlx_array_free(y_bf);
                const y_f32 = try linearF32Out(s, x_bf, wt.w_arr, wt.sc_arr);
                defer _ = mlx.mlx_array_free(y_f32);
                try mlx.check(mlx.mlx_array_eval(y_bf));
                try mlx.check(mlx.mlx_array_eval(y_f32));

                const bf_data = mlx.mlx_array_data_bfloat16(y_bf).?;
                const f32_data = mlx.mlx_array_data_float32(y_f32).?;
                const row_bf = std.mem.sliceAsBytes(bf_data[0..sh.n]);
                const row_f32 = std.mem.sliceAsBytes(f32_data[0..sh.n]);
                if (r == 1) {
                    ref_bf_bytes = try al.dupe(u8, row_bf);
                    ref_f32_bytes = try al.dupe(u8, row_f32);
                } else {
                    try testing.expectEqualSlices(u8, ref_bf_bytes, row_bf);
                    try testing.expectEqualSlices(u8, ref_f32_bytes, row_f32);
                }
            }
        }
    }

    // greedyArgmax (sushi_fast6_g1_greedy vs sushi_fast6_g1_greedy_multi): row-0 ID exact across rows=1..8.
    const vocab: usize = 131072;
    const k_head: usize = 128;
    const wt_head = try makeSyntheticFast6G1Weight(al, vocab, k_head, 0x3743);
    defer wt_head.deinit(al);
    const inp_h = try makeSyntheticInput(al, s, &.{ 8, @intCast(k_head) }, .bfloat16, 0x4743);
    defer {
        _ = mlx.mlx_array_free(inp_h.arr);
        al.free(inp_h.f32_host);
    }
    var ref_id: u32 = 0;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |r| {
        const ru: usize = @intCast(r);
        const x_r = try mlx.newData(inp_h.f32_host[0 .. ru * k_head].ptr, &.{ r, @intCast(k_head) }, .float32);
        defer _ = mlx.mlx_array_free(x_r);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_r, .bfloat16, s));
        const ids = try greedyArgmax(s, x_bf, wt_head.w_arr, wt_head.sc_arr, null);
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_eval(ids));
        const got_id = mlx.mlx_array_data_uint32(ids).?[0];
        if (r == 1) {
            ref_id = got_id;
        } else {
            try testing.expectEqual(ref_id, got_id);
        }
    }
}

test "fast6_dense: K_OFFSET metallib bindings resolve omitted and explicit grain offsets" {
    var resolved: custom.Resolved = undefined;
    for ([_]custom.Dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const ins = [_]custom.RuntimeInput{
            .{ .name = "x", .dtype = dt },
            .{ .name = "M_size", .dtype = .int32, .scalar = true },
            .{ .name = "RPAD_size", .dtype = .int32, .scalar = true },
        };
        const t_arg = custom.RuntimeTarg{ .name = "T", .value = .{ .dtype = dt } };
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_quant_a8", &ins, &.{ .int8, .float32 }, &.{t_arg}, &resolved));
        try testing.expectEqual(@as(usize, 2), resolved.intSlice().len);
        try testing.expectEqual(@as(i32, 0), resolved.intSlice()[0].value);
        try testing.expectEqual(@as(i32, 0), resolved.intSlice()[1].value);
        for ([_]u32{ 0, 768, 2048, 6144 }) |k_lo| {
            const k_off = try KGrainOffset.checkedFromElements(k_lo);
            const k_fc = try k_off.fcInt();
            try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_quant_a8", &ins, &.{ .int8, .float32 }, &.{
                t_arg,
                .{ .name = "ROTATED", .value = .{ .int = 0 } },
                .{ .name = "K_OFFSET", .value = .{ .int = k_fc } },
            }, &resolved));
            try testing.expectEqual(@as(usize, 2), resolved.intSlice().len);
            try testing.expectEqual(@as(i32, 0), resolved.intSlice()[0].value);
            try testing.expectEqual(k_fc, resolved.intSlice()[1].value);
        }
    }
}

test "fast6_dense: KGrainOffset native G1 quantize and linear parity across k_offset=0,768,2048,6144,8064" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;

    const k_cases = [_]u32{ 0, 768, 2048, 6144, 8064 };
    const k: usize = 512;
    const n: usize = 256;
    const wt = try makeSyntheticFast6G1Weight(al, n, k, 0x6F01);
    defer wt.deinit(al);

    for (k_cases, 0..) |k_lo, ki| {
        const k_off = try KGrainOffset.checkedFromElements(k_lo);
        const k_base: usize = @intCast(k_off.elements());

        var sf_f32: [k]f32 = undefined;
        for (&sf_f32, 0..) |*slot, j| {
            slot.* = if (cpuSm64Sign(j) == cpuSm64Sign(k_base + j)) 1.0 else -1.0;
        }
        const sf_arr_f32 = try mlx.newData(&sf_f32, &.{ 1, @intCast(k) }, .float32);
        defer _ = mlx.mlx_array_free(sf_arr_f32);
        var sf_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sf_bf);
        try mlx.check(mlx.mlx_astype(&sf_bf, sf_arr_f32, .bfloat16, s));

        // Cover M=1, 4, 8 (W6A16 GEMV/SG8x8 via rotateA16Rows) and M=16, 65 (A8 NAX via quantizeRowsG1 / non-NAX smat).
        for ([_]usize{ 1, 4, 8, 16, 65 }) |m| {
            const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), @intCast(k) }, .bfloat16, 0x6F20 + ki * 31 + m);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            var x_fixed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_fixed);
            try mlx.check(mlx.mlx_multiply(&x_fixed, inp.arr, sf_bf, s));

            // 1. quantizeRowsG1 bit-exact parity vs legacy sign_fix + quantizeRowsG1(.zero).
            const qa_n = try quantizeRowsG1(s, inp.arr, k_off);
            defer qa_n.deinit();
            const qa_l = try quantizeRowsG1(s, x_fixed, .zero);
            defer qa_l.deinit();
            const q_n = try test_support.evalToF32(al, qa_n.xq, @intCast(qa_n.rpad * qa_n.k), s);
            defer al.free(q_n);
            const q_l = try test_support.evalToF32(al, qa_l.xq, @intCast(qa_l.rpad * qa_l.k), s);
            defer al.free(q_l);
            try testing.expectEqualSlices(f32, q_l, q_n);
            const xs_n = try test_support.evalToF32(al, qa_n.xs, @intCast(qa_n.rpad), s);
            defer al.free(xs_n);
            const xs_l = try test_support.evalToF32(al, qa_l.xs, @intCast(qa_l.rpad), s);
            defer al.free(xs_l);
            try testing.expectEqualSlices(f32, xs_l, xs_n);

            // 2. Full FAST6-G1 linear bit-exact parity vs legacy sign_fix + linear(.zero).
            const y_n = try linear(s, inp.arr, wt.w_arr, wt.sc_arr, k_off);
            defer _ = mlx.mlx_array_free(y_n);
            const y_l = try linear(s, x_fixed, wt.w_arr, wt.sc_arr, .zero);
            defer _ = mlx.mlx_array_free(y_l);
            const got = try test_support.evalToF32(al, y_n, m * n, s);
            defer al.free(got);
            const leg = try test_support.evalToF32(al, y_l, m * n, s);
            defer al.free(leg);
            try testing.expectEqualSlices(f32, leg, got);

            // 3. Also verify against FP64 unsharded SplitMix64(k_lo + j) + FWHT128 + dot reference.
            const ref = try al.alloc(f32, m * n);
            defer al.free(ref);
            var rot: [k]f32 = undefined;
            if (m > 8 and nax_gate.verifyQmmNaxAvailable()) {
                var xq_cpu: [k]i8 = undefined;
                for (0..m) |row| {
                    cpuRotateRowOffset(inp.f32_host[row * k ..][0..k], &rot, k_off);
                    var amax: f32 = 0.0;
                    for (rot) |v| amax = @max(amax, @abs(v));
                    const xs: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
                    const inv_s: f32 = if (xs > 0.0) 1.0 / xs else 0.0;
                    for (rot, 0..) |v, j| {
                        xq_cpu[j] = if (xs > 0.0) @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0)) else 0;
                    }
                    for (0..n) |n_idx| {
                        var acc: i32 = 0;
                        const w_row = wt.w_dec[n_idx * k ..][0..k];
                        for (0..k) |j| acc += @as(i32, xq_cpu[j]) * @as(i32, w_row[j]);
                        ref[row * n + n_idx] = roundToDtypeF32(@as(f32, @floatFromInt(acc)) * (xs * wt.ws_row[n_idx]), .bfloat16);
                    }
                }
                try testing.expect(cpuRelL2(got, ref) < 1e-2);
            } else {
                for (0..m) |row| {
                    cpuRotateRowOffset(inp.f32_host[row * k ..][0..k], &rot, k_off);
                    for (&rot) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
                    for (0..n) |n_idx| {
                        var acc: f64 = 0.0;
                        const w_row = wt.w_dec[n_idx * k ..][0..k];
                        for (0..k) |j| acc += @as(f64, rot[j]) * @as(f64, @floatFromInt(w_row[j]));
                        ref[row * n + n_idx] = roundToDtypeF32(@floatCast(acc * @as(f64, wt.ws_row[n_idx])), .bfloat16);
                    }
                }
                try testing.expect(cpuRelL2(got, ref) < 8e-3);
            }
        }
    }
}
