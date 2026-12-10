//! Step-5-Preview KV-cache quantization, ring-write, and dequantization kernels.
//!
//! Supports:
//! - BF16 dense KV (`kv_quant.Scheme.off`)
//! - Affine `kv8`, `kv6`, `kv4` at `group_size = 64` (exact for Step-5 `head_dim = 192 = 3 * 64`).
//! Fast custom Cooler kernels handle BF16 ring writes and fused kv8 quantize-append / dequantize;
//! kv6 and kv4 reuse MLX/Cooler's stock `kv_quant.{quantize,dequantize}Affine` cleanly.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_quant = @import("../kv_quant.zig");
const Arr = api.Arr;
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

var ring_write_kernel: ?api.Kernel = null;

fn getRingWriteKernel() !api.Kernel {
    if (ring_write_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_ring_write", &.{ "k_src", "v_src", "meta" }, &.{ "k_dst", "v_dst" }, ring_write_source, "", true, false);
    ring_write_kernel = k;
    return k;
}

const RingWriteKey = struct { rows: c_int, cols: c_int };
var ring_write_cfgs: Kcfg.Cache(RingWriteKey) = .{};

fn buildRingWrite(k: RingWriteKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ 1, k.cols }, .bfloat16);
    try cfg.addOutput(&.{ 1, k.cols }, .bfloat16);
    const tgx = @min(k.cols, 256);
    cfg.grid = .{ k.cols, k.rows, 1 };
    cfg.group = .{ tgx, 1, 1 };
    try cfg.addTemplate("COLS", .{ .int = k.cols });
    return cfg;
}

pub fn ringWriteInPlace(s: api.Stream, k_src: Arr, v_src: Arr, k_dst: Arr, v_dst: Arr, start_row: c_int, ring_len: c_int) !bool {
    if (!api.isStream(s)) return false;
    const sh = api.getShape(k_src);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return false;
    const cfg = try ring_write_cfgs.get(.{ .rows = sh[0], .cols = sh[1] }, buildRingWrite);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    try api.launchInPlace(try getRingWriteKernel(), &.{ k_src, v_src, meta }, cfg, &.{ k_dst, v_dst });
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

var kv_append_q8_kernel: ?api.Kernel = null;

fn getKvAppendQ8Kernel() !api.Kernel {
    if (kv_append_q8_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_kv_append_q8", &.{ "k_src", "v_src", "meta" }, &.{ "kq_dst", "ks_dst", "kb_dst", "vq_dst", "vs_dst", "vb_dst" }, kv_append_q8_source, "", true, false);
    kv_append_q8_kernel = k;
    return k;
}

const KvAppendQ8Key = struct { rows: c_int, groups: c_int };
var kv_append_q8_cfgs: Kcfg.Cache(KvAppendQ8Key) = .{};

fn buildKvAppendQ8(k: KvAppendQ8Key) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const gx = 2 * k.groups * 32;
    try cfg.addOutput(&.{ 1, k.groups * 16 }, .uint32);
    try cfg.addOutput(&.{ 1, k.groups }, .bfloat16);
    try cfg.addOutput(&.{ 1, k.groups }, .bfloat16);
    try cfg.addOutput(&.{ 1, k.groups * 16 }, .uint32);
    try cfg.addOutput(&.{ 1, k.groups }, .bfloat16);
    try cfg.addOutput(&.{ 1, k.groups }, .bfloat16);
    cfg.grid = .{ gx, k.rows, 1 };
    cfg.group = .{ @min(gx, 256), 1, 1 };
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    return cfg;
}

pub fn appendQ8InPlace(s: api.Stream, k_src: Arr, v_src: Arr, dsts: [6]Arr, start_row: c_int, ring_len: c_int) !bool {
    if (!api.isStream(s)) return false;
    const sh = api.getShape(k_src);
    if (sh.len != 2 or sh[0] <= 0 or @rem(sh[1], 64) != 0) return false;
    const groups = @divExact(sh[1], 64);
    const cfg = try kv_append_q8_cfgs.get(.{ .rows = sh[0], .groups = groups }, buildKvAppendQ8);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    try api.launchInPlace(try getKvAppendQ8Kernel(), &.{ k_src, v_src, meta }, cfg, &dsts);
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

var kv_dequant_q8_kernel: ?api.Kernel = null;

fn getKvDequantQ8Kernel() !api.Kernel {
    if (kv_dequant_q8_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_kv_dequant_q8", &.{ "q", "scales", "biases", "meta" }, &.{"out"}, kv_dequant_q8_source, "", true, false);
    kv_dequant_q8_kernel = k;
    return k;
}

const KvDequantQ8Key = struct { rows: c_int, words: c_int, groups: c_int };
var kv_dequant_q8_cfgs: Kcfg.Cache(KvDequantQ8Key) = .{};

fn buildKvDequantQ8(k: KvDequantQ8Key) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg_x = @min(k.words, 128);
    const tg_y = @min(k.rows, @divTrunc(256, tg_x));
    try cfg.addOutput(&.{ k.rows, k.words * 4 }, .bfloat16);
    cfg.grid = .{ k.words, k.rows, 1 };
    cfg.group = .{ tg_x, tg_y, 1 };
    try cfg.addTemplate("WORDS", .{ .int = k.words });
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    return cfg;
}

pub fn dequantQ8(_: api.Stream, q: Arr, scales: Arr, biases: Arr, rows: c_int, start_row: c_int, ring_len: c_int) !Arr {
    const words = api.getShape(q)[1];
    const groups = api.getShape(scales)[1];
    const cfg = try kv_dequant_q8_cfgs.get(.{ .rows = rows, .words = words, .groups = groups }, buildKvDequantQ8);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    return api.launch1(try getKvDequantQ8Kernel(), &.{ q, scales, biases, meta }, cfg);
}

// ── Generic Quantize/Dequantize Helpers (kv8 / kv6 / kv4) ────────────────────────────────────────

pub fn quantizeRows(s: api.Stream, x: Arr, cfg: kv_quant.KVQuantConfig) !kv_quant.QuantizedKV {
    return kv_quant.quantizeAffine(s, x, cfg.group_size, cfg.bits);
}

pub fn dequantizeRows(s: api.Stream, q: Arr, scales: Arr, biases: Arr, cfg: kv_quant.KVQuantConfig) !Arr {
    return kv_quant.dequantizeAffine(s, q, scales, biases, cfg.group_size, cfg.bits);
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 kv: dequantQ8 matches stock kv_quant.dequantizeAffine byte-for-byte at head_dim=192" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const t: usize = 6;
    const cols: usize = 4 * 192;
    var prng = std.Random.DefaultPrng.init(314);
    const host = try testing.allocator.alloc(f32, t * cols);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.0);
    const xf = try api.newData(host.ptr, &.{ @intCast(t), @intCast(cols) }, .float32);
    defer api.free(xf);
    const xb = try api.astype(xf, .bfloat16);
    defer api.free(xb);

    var qkv = try quantizeRows(s, xb, kv_quant.KVQuantConfig.affine(8));
    defer qkv.deinit();
    const want = try dequantizeRows(s, qkv.q, qkv.scales, qkv.biases, kv_quant.KVQuantConfig.affine(8));
    defer api.free(want);
    const got = try dequantQ8(s, qkv.q, qkv.scales, qkv.biases, @intCast(t), 0, 0);
    defer api.free(got);

    try api.eval(want);
    try api.eval(got);
    const wb = (try api.data(u16, want))[0 .. t * cols];
    const gb = (try api.data(u16, got))[0 .. t * cols];
    try testing.expectEqualSlices(u16, wb, gb);
}
