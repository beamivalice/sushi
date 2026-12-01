//! Step-5-Preview KV-cache quantization, ring-write, and dequantization kernels.
//!
//! Supports:
//! - BF16 dense KV (`kv_quant.Scheme.off`)
//! - Affine `kv8`, `kv6`, `kv4` at `group_size = 64` (exact for Step-5 `head_dim = 192 = 3 * 64`).
//! Fast custom Cooler kernels handle BF16 ring writes and fused kv8 quantize-append / dequantize;
//! kv6 and kv4 reuse MLX/Cooler's stock `kv_quant.{quantize,dequantize}Affine` cleanly.
const std = @import("std");
const mlx = @import("../mlx.zig");
const kv_quant = @import("../kv_quant.zig");
const Arr = mlx.mlx_array;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const group_size: u32 = 64;

/// Packed uint32 words per row of `hkv * head_dim` values at `bits` (`head_dim = 192`, `bits in {4, 6, 8}`).
pub fn packedWordsPerRow(hkv: usize, head_dim: usize, bits: u8) usize {
    return (hkv * head_dim * @as(usize, bits)) / 32;
}

/// Affine scale/bias groups per row (`head_dim = 192` -> `3 * hkv`).
pub fn groupsPerRow(hkv: usize, head_dim: usize) usize {
    return (hkv * head_dim) / group_size;
}

// ── 1. BF16 Sliding Ring Write (`sushi_step5_ring_write`) ────────────────────────────────────────

/// Writes `k [T, HKV * D]` and `v [T, HKV * D]` BF16 directly into `[W, HKV * D]` ring buffers at `(start + t) % W`.
pub const ring_write_source: [:0]const u8 =
    \\const uint col = thread_position_in_grid.x;
    \\const uint r = thread_position_in_grid.y;
    \\const uint start = uint(meta[0]);
    \\const uint ring = uint(meta[1]);
    \\const uint dst_row = ring > 0u ? ((start + r) % ring) : (start + r);
    \\const size_t s_off = size_t(r) * size_t(COLS) + size_t(col);
    \\const size_t d_off = size_t(dst_row) * size_t(COLS) + size_t(col);
    \\k_dst[d_off] = k_src[s_off];
    \\v_dst[d_off] = v_src[s_off];
;

var ring_write_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getRingWriteKernel() !mlx.mlx_fast_metal_kernel {
    if (ring_write_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "k_src", "v_src", "meta" };
    const outs = [_][*:0]const u8{ "k_dst", "v_dst" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_ring_write", iv, ov, ring_write_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    ring_write_kernel = k;
    return k;
}

const RingWriteKey = struct { engine: bool, rows: c_int, cols: c_int };
var ring_write_cfgs: Kcfg.Cache(RingWriteKey) = .{};

fn buildRingWrite(k: RingWriteKey) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.cols }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.cols }, 2, .bfloat16));
    const tgx = @min(k.cols, 256);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.cols, k.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tgx, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "COLS", k.cols));
    return cfg;
}

pub fn ringWriteInPlace(s: mlx.mlx_stream, k_src: Arr, v_src: Arr, k_dst: Arr, v_dst: Arr, start_row: c_int, ring_len: c_int) !bool {
    if (!mlx.engine.isStream(s)) return false;
    const sh = mlx.getShape(k_src);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return false;
    const cfg = try ring_write_cfgs.get(.{ .engine = mlx.engine.enabled, .rows = sh[0], .cols = sh[1] }, buildRingWrite);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try mlx.newData(&mv, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const ins = [_]Arr{ k_src, v_src, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    const dsts = [_]Arr{ k_dst, v_dst };
    try mlx.check(mlx.kernelApplyInPlace(try getRingWriteKernel(), iv, cfg, s, &dsts) orelse return false);
    return true;
}

// ── 2. Fused KV8 Quantize & Append (`sushi_step5_kv_append_q8`) ──────────────────────────────────

/// Quantizes BF16 `k [T, GROUPS * 64]` and `v [T, GROUPS * 64]` at `bits=8, group_size=64` (exact MLX affine
/// rounding) and writes directly into linear (`ring_len == 0`) or ring (`ring_len > 0`) destination buffers.
pub const kv_append_q8_source: [:0]const u8 =
    \\constexpr float eps = 1e-7f;
    \\constexpr float n_bins = 255.0f;
    \\const uint tid = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint g_all = tid >> 5;
    \\const bool is_v = g_all >= uint(GROUPS);
    \\const uint g = is_v ? (g_all - uint(GROUPS)) : g_all;
    \\const uint start_row = uint(meta[0]);
    \\const uint ring_len = uint(meta[1]);
    \\const uint dst_row = ring_len > 0u ? ((start_row + row) % ring_len) : (start_row + row);
    \\const device bfloat16_t* src = is_v ? v_src : k_src;
    \\const size_t in_idx = (size_t(row) * size_t(GROUPS) + size_t(g)) * 64u + size_t(lane) * 2u;
    \\const float w0 = float(src[in_idx]);
    \\const float w1 = float(src[in_idx + 1u]);
    \\float w_min = metal::min(metal::min(metal::numeric_limits<float>::infinity(), w0), w1);
    \\float w_max = metal::max(metal::max(0.0f, w0), w1);
    \\w_min = metal::simd_min(w_min);
    \\w_max = metal::simd_max(w_max);
    \\float scale = metal::max((w_max - w_min) / n_bins, eps);
    \\const bool side = metal::abs(w_min) > metal::abs(w_max);
    \\scale = side ? scale : -scale;
    \\const float edge = side ? w_min : w_max;
    \\const float q0 = metal::round(edge / scale);
    \\const bool at_zero = q0 == 0.0f;
    \\scale = at_zero ? scale : (edge / q0);
    \\const float bias = at_zero ? 0.0f : edge;
    \\device uint32_t* q_dst = is_v ? vq_dst : kq_dst;
    \\device bfloat16_t* s_dst = is_v ? vs_dst : ks_dst;
    \\device bfloat16_t* b_dst = is_v ? vb_dst : kb_dst;
    \\if (lane == 0u) {
    \\  const size_t g_out = size_t(dst_row) * size_t(GROUPS) + size_t(g);
    \\  s_dst[g_out] = static_cast<bfloat16_t>(scale);
    \\  b_dst[g_out] = static_cast<bfloat16_t>(bias);
    \\}
    \\const uint8_t u0 = uint8_t(metal::min(metal::round((w0 - bias) / scale), n_bins));
    \\const uint8_t u1 = uint8_t(metal::min(metal::round((w1 - bias) / scale), n_bins));
    \\const uint32_t lo = uint32_t(u0) | (uint32_t(u1) << 8);
    \\const uint32_t hi = metal::simd_shuffle_down(lo, 1);
    \\if ((lane & 1u) == 0u) {
    \\  q_dst[size_t(dst_row) * size_t(GROUPS * 16) + size_t(g * 16u + (lane >> 1))] = lo | (hi << 16);
    \\}
;

var kv_append_q8_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getKvAppendQ8Kernel() !mlx.mlx_fast_metal_kernel {
    if (kv_append_q8_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "k_src", "v_src", "meta" };
    const outs = [_][*:0]const u8{ "kq_dst", "ks_dst", "kb_dst", "vq_dst", "vs_dst", "vb_dst" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_kv_append_q8", iv, ov, kv_append_q8_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kv_append_q8_kernel = k;
    return k;
}

const KvAppendQ8Key = struct { engine: bool, rows: c_int, groups: c_int };
var kv_append_q8_cfgs: Kcfg.Cache(KvAppendQ8Key) = .{};

fn buildKvAppendQ8(k: KvAppendQ8Key) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const gx = 2 * k.groups * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups * 16 }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups * 16 }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, k.groups }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, k.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(gx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUPS", k.groups));
    return cfg;
}

pub fn appendQ8InPlace(s: mlx.mlx_stream, k_src: Arr, v_src: Arr, dsts: [6]Arr, start_row: c_int, ring_len: c_int) !bool {
    if (!mlx.engine.isStream(s)) return false;
    const sh = mlx.getShape(k_src);
    if (sh.len != 2 or sh[0] <= 0 or @rem(sh[1], 64) != 0) return false;
    const groups = @divExact(sh[1], 64);
    const cfg = try kv_append_q8_cfgs.get(.{ .engine = mlx.engine.enabled, .rows = sh[0], .groups = groups }, buildKvAppendQ8);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try mlx.newData(&mv, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const ins = [_]Arr{ k_src, v_src, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.kernelApplyInPlace(try getKvAppendQ8Kernel(), iv, cfg, s, &dsts) orelse return false);
    return true;
}

// ── 3. Fused KV8 Dequantize (`sushi_step5_kv_dequant_q8`) ────────────────────────────────────────

/// Dequantizes a linear or ring-reordered slice of `[N, WORDS]` U32 + `[N, GROUPS]` BF16 scales/biases
/// (`bits=8, group_size=64`) to `[N, WORDS * 4]` BF16.
/// `meta = { start_row, ring_len }`: if `ring_len > 0`, output row `r` reads `(start_row + r) % ring_len`.
pub const kv_dequant_q8_source: [:0]const u8 =
    \\const uint col_w = thread_position_in_grid.x;
    \\const uint out_row = thread_position_in_grid.y;
    \\const uint start_row = uint(meta[0]);
    \\const uint ring_len = uint(meta[1]);
    \\const uint src_row = ring_len > 0u ? ((start_row + out_row) % ring_len) : (start_row + out_row);
    \\const uint32_t word = q[size_t(src_row) * size_t(WORDS) + size_t(col_w)];
    \\const uint g = col_w >> 4;
    \\const bfloat16_t scale = scales[size_t(src_row) * size_t(GROUPS) + size_t(g)];
    \\const bfloat16_t bias = biases[size_t(src_row) * size_t(GROUPS) + size_t(g)];
    \\device bfloat16_t* dst = out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u;
    \\dst[0] = scale * uint8_t(word & 0xffu) + bias;
    \\dst[1] = scale * uint8_t((word >> 8) & 0xffu) + bias;
    \\dst[2] = scale * uint8_t((word >> 16) & 0xffu) + bias;
    \\dst[3] = scale * uint8_t((word >> 24) & 0xffu) + bias;
;

var kv_dequant_q8_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getKvDequantQ8Kernel() !mlx.mlx_fast_metal_kernel {
    if (kv_dequant_q8_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "scales", "biases", "meta" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_kv_dequant_q8", iv, ov, kv_dequant_q8_source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kv_dequant_q8_kernel = k;
    return k;
}

const KvDequantQ8Key = struct { engine: bool, rows: c_int, words: c_int, groups: c_int };
var kv_dequant_q8_cfgs: Kcfg.Cache(KvDequantQ8Key) = .{};

fn buildKvDequantQ8(k: KvDequantQ8Key) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const tg_x = @min(k.words, 128);
    const tg_y = @min(k.rows, @divTrunc(256, tg_x));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ k.rows, k.words * 4 }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, k.words, k.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, tg_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WORDS", k.words));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUPS", k.groups));
    return cfg;
}

pub fn dequantQ8(s: mlx.mlx_stream, q: Arr, scales: Arr, biases: Arr, rows: c_int, start_row: c_int, ring_len: c_int) !Arr {
    const words = mlx.getShape(q)[1];
    const groups = mlx.getShape(scales)[1];
    const cfg = try kv_dequant_q8_cfgs.get(.{ .engine = mlx.engine.enabled, .rows = rows, .words = words, .groups = groups }, buildKvDequantQ8);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try mlx.newData(&mv, &.{2}, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const ins = [_]Arr{ q, scales, biases, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getKvDequantQ8Kernel(), iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── Generic Quantize/Dequantize Helpers (kv8 / kv6 / kv4) ────────────────────────────────────────

pub fn quantizeRows(s: mlx.mlx_stream, x: Arr, cfg: kv_quant.KVQuantConfig) !kv_quant.QuantizedKV {
    return kv_quant.quantizeAffine(s, x, cfg.group_size, cfg.bits);
}

pub fn dequantizeRows(s: mlx.mlx_stream, q: Arr, scales: Arr, biases: Arr, cfg: kv_quant.KVQuantConfig) !Arr {
    return kv_quant.dequantizeAffine(s, q, scales, biases, cfg.group_size, cfg.bits);
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 kv: dequantQ8 matches stock kv_quant.dequantizeAffine byte-for-byte at head_dim=192" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const t: usize = 6;
    const cols: usize = 4 * 192;
    var prng = std.Random.DefaultPrng.init(314);
    const host = try testing.allocator.alloc(f32, t * cols);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.0);
    const xf = try mlx.newData(host.ptr, &.{ @intCast(t), @intCast(cols) }, .float32);
    defer _ = mlx.mlx_array_free(xf);
    var xb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xb);
    try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, s));

    var qkv = try quantizeRows(s, xb, kv_quant.KVQuantConfig.affine(8));
    defer qkv.deinit();
    const want = try dequantizeRows(s, qkv.q, qkv.scales, qkv.biases, kv_quant.KVQuantConfig.affine(8));
    defer _ = mlx.mlx_array_free(want);
    const got = try dequantQ8(s, qkv.q, qkv.scales, qkv.biases, @intCast(t), 0, 0);
    defer _ = mlx.mlx_array_free(got);

    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    const wb = (mlx.mlx_array_data_bfloat16(want) orelse return error.HostRead)[0 .. t * cols];
    const gb = (mlx.mlx_array_data_bfloat16(got) orelse return error.HostRead)[0 .. t * cols];
    try testing.expectEqualSlices(u16, wb, gb);
}
