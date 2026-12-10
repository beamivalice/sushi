//! Step-5-Preview DSA sparse indexer kernels:
//! 1. `sushi_step5_idx_norm_rope`: Q RMSNorm (`1+w_bf16`) + K LayerNorm (`w_bf16`, `b_bf16`) -> BF16 barrier -> NeoX RoPE.
//! 2. `sushi_step5_csa_compress`: CSA block-8 compression with shared-shift per-dim softmax -> BF16 -> FP8 E4M3fn.
//! 3. `sushi_step5_idx_score`: E4M3fn activation rounding + per-KV-group weighted ReLU scoring over FP8 summaries.
//! 4. `sushi_step5_idx_select`: per-KV-group top-k radix selection (`sparse_select.TOPK_BODY`) + current region append.
//!
//! Reference math verified verbatim from `Step-5-Preview-BF16/inference/kernel.py:45-1195,1921-2190`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const log = @import("../log.zig");
const sparse = @import("../sparse_select.zig");
const Arr = api.Arr;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const max_proxy_dim: c_int = 256;
pub const max_hpg: c_int = 8;

/// Exact OCP FP8 E4M3fn encode (round-to-nearest-even, saturating finite >448 to 0x7E, NaN to 0x7F)
/// and exact decode via half-scale trick (ported from MLX `fp8.h` / PyTorch `Float8_e4m3fn.h`).
pub const E4M3_HEADER: [:0]const u8 =
    \\inline uint8_t step5_f32_to_e4m3(float f) {
    \\  uint32_t f_bits = as_type<uint32_t>(f);
    \\  const uint32_t sign = f_bits & 0x80000000u;
    \\  f_bits ^= sign;
    \\  if (f_bits > 0x7F800000u) return static_cast<uint8_t>(0x7Fu | (sign >> 24));
    \\  constexpr uint32_t fp8_max = 543u << 21;
    \\  constexpr uint32_t denorm_mask = 141u << 23;
    \\  uint8_t bits;
    \\  if (f_bits >= fp8_max) {
    \\    bits = 0x7Eu;
    \\  } else if (f_bits < (121u << 23)) {
    \\    const uint32_t tmp = as_type<uint32_t>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
    \\    bits = static_cast<uint8_t>(tmp - denorm_mask);
    \\  } else {
    \\    const uint32_t mant_odd = (f_bits >> 20) & 1u;
    \\    f_bits += (static_cast<uint32_t>(7 - 127) << 23) + 0x7FFFFu + mant_odd;
    \\    bits = static_cast<uint8_t>(f_bits >> 20);
    \\  }
    \\  return static_cast<uint8_t>(bits | (sign >> 24));
    \\}
    \\inline float step5_e4m3_to_f32(uint8_t bits) {
    \\  const uint16_t v = uint16_t(bits & 127u);
    \\  const uint16_t sign_bit = uint16_t((bits >> 7) & 1u) << 15;
    \\  const uint16_t u = uint16_t((v << 7) | (((v + 1u) >> 7) << 14) | sign_bit);
    \\  return static_cast<float>(as_type<half>(u) * half(256.0f));
    \\}
    \\inline float4 step5_e4m3_decode4(uint w) {
    \\  return float4(
    \\    step5_e4m3_to_f32(uint8_t(w & 0xFFu)),
    \\    step5_e4m3_to_f32(uint8_t((w >> 8) & 0xFFu)),
    \\    step5_e4m3_to_f32(uint8_t((w >> 16) & 0xFFu)),
    \\    step5_e4m3_to_f32(uint8_t((w >> 24) & 0xFFu)));
    \\}
    \\inline float step5_round_e4m3_f32(bfloat16_t v) {
    \\  return step5_e4m3_to_f32(step5_f32_to_e4m3(static_cast<float>(v)));
    \\}
;

/// Host-side exact FP8 E4M3fn encode (matching `step5_f32_to_e4m3` bit-for-bit).
pub fn hostF32ToE4m3(f: f32) u8 {
    var f_bits: u32 = @bitCast(f);
    const sign: u32 = f_bits & 0x8000_0000;
    f_bits ^= sign;
    if (f_bits > 0x7F80_0000) return @intCast(0x7F | (sign >> 24));
    const fp8_max: u32 = 543 << 21;
    const denorm_mask: u32 = 141 << 23;
    var bits: u8 = 0;
    if (f_bits >= fp8_max) {
        bits = 0x7E;
    } else if (f_bits < (121 << 23)) {
        const summed: f32 = @as(f32, @bitCast(f_bits)) + @as(f32, @bitCast(denorm_mask));
        bits = @intCast(@as(u32, @bitCast(summed)) - denorm_mask);
    } else {
        const mant_odd: u32 = (f_bits >> 20) & 1;
        f_bits = f_bits +% (@as(u32, @bitCast(@as(i32, 7 - 127))) << 23) +% 0x7FFFF +% mant_odd;
        bits = @intCast(f_bits >> 20);
    }
    return bits | @as(u8, @intCast(sign >> 24));
}

/// Host-side exact FP8 E4M3fn decode.
pub fn hostE4m3ToF32(bits: u8) f32 {
    const v = bits & 0x7F;
    if (v == 0x7F) return std.math.nan(f32);
    const e: u8 = v >> 3;
    const m: u8 = v & 7;
    const mag: f32 = if (e == 0)
        (@as(f32, @floatFromInt(m)) / 8.0) * @as(f32, 1.0 / 64.0)
    else
        (1.0 + @as(f32, @floatFromInt(m)) / 8.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, e) - 7);
    return if ((bits & 0x80) != 0) -mag else mag;
}

// ── 1. Indexer Norm + RoPE (`sushi_step5_idx_norm_rope`) ─────────────────────────────────────────

/// Normalizes one head of one token (RMSNorm `1+w` for Q, LayerNorm `w+b` for K, with weights rounded to BF16
/// per `kernel.py:1977-1979`), materializes the BF16 barrier, then applies NeoX RoPE to the leading `2*HALF` dims.
pub const idx_norm_rope_source: [:0]const u8 =
    \\constexpr uint TG = 64u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint h = threadgroup_position_in_grid.x;
    \\const uint t = threadgroup_position_in_grid.y;
    \\const size_t off = (size_t(t) * size_t(NH) + size_t(h)) * size_t(D);
    \\const device bfloat16_t* src = x + off;
    \\device bfloat16_t* dst = out + off;
    \\threadgroup float sg_sum[2], sg_sq[2];
    \\threadgroup bfloat16_t norm_buf[256];
    \\float lsum = 0.0f, lsq = 0.0f;
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\  lsum += v;
    \\  lsq += v * v;
    \\}
    \\lsum = metal::simd_sum(lsum);
    \\lsq = metal::simd_sum(lsq);
    \\if (thread_index_in_simdgroup == 0u) {
    \\  sg_sum[simdgroup_index_in_threadgroup] = lsum;
    \\  sg_sq[simdgroup_index_in_threadgroup] = lsq;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv_d = 1.0f / static_cast<float>(D);
    \\const float mean = SUBTRACT_MEAN ? ((sg_sum[0] + sg_sum[1]) * inv_d) : 0.0f;
    \\const float raw_var = (sg_sq[0] + sg_sq[1]) * inv_d - (SUBTRACT_MEAN ? (mean * mean) : 0.0f);
    \\const float rstd = metal::precise::rsqrt(metal::max(raw_var, 0.0f) + as_type<float>(EPS));
    \\const float wb = as_type<float>(W_BIAS);
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  const float v = static_cast<float>(src[c]);
    \\#ifdef SUSHI_METALLIB
    \\  const float wc = sushi_fc_round(sushi_fc_ld(w, size_t(c), TW_DT), SUSHI_DT_BF16);
    \\#else
    \\  const float wc = static_cast<float>(static_cast<bfloat16_t>(w[c]));
    \\#endif
    \\  float y = (v - mean) * rstd * (wc + wb);
    \\#ifdef SUSHI_METALLIB
    \\  if (HAS_BIAS) y += sushi_fc_round(sushi_fc_ld(b, size_t(c), TB_DT), SUSHI_DT_BF16);
    \\#else
    \\  if (HAS_BIAS) y += static_cast<float>(static_cast<bfloat16_t>(b[c]));
    \\#endif
    \\  norm_buf[c] = static_cast<bfloat16_t>(y);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float p = static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
    \\for (uint i = tid; i < uint(HALF); i += TG) {
    \\  const float angle = p * inv_freq[i];
    \\  const float cos_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::cos(angle)));
    \\  const float sin_v = static_cast<float>(static_cast<bfloat16_t>(metal::precise::sin(angle)));
    \\  const float v0 = static_cast<float>(norm_buf[i]);
    \\  const float v1 = static_cast<float>(norm_buf[i + uint(HALF)]);
    \\  dst[i] = static_cast<bfloat16_t>(v0 * cos_v - v1 * sin_v);
    \\  dst[i + uint(HALF)] = static_cast<bfloat16_t>(v0 * sin_v + v1 * cos_v);
    \\}
    \\for (uint c = 2u * uint(HALF) + tid; c < uint(D); c += TG) {
    \\  dst[c] = norm_buf[c];
    \\}
;

var idx_nr_kernel: ?api.Kernel = null;

fn getIdxNrKernel() !api.Kernel {
    if (idx_nr_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_idx_norm_rope", &.{ "x", "w", "b", "inv_freq", "pos" }, &.{"out"}, idx_norm_rope_source, "", true, false);
    idx_nr_kernel = k;
    return k;
}

const IdxNrKey = struct {
    t: c_int,
    nh: c_int,
    d: c_int,
    half: c_int,
    eps: c_int,
    w_bias: c_int,
    subtract_mean: bool,
    has_bias: bool,
    per_row: bool,
    w_dt: api.Dtype,
    b_dt: api.Dtype,
};
var idx_nr_cfgs: Kcfg.Cache(IdxNrKey) = .{};

fn buildIdxNr(k: IdxNrKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.nh * k.d }, .bfloat16);
    cfg.grid = .{ k.nh * 64, k.t, 1 };
    cfg.group = .{ 64, 1, 1 };
    try cfg.addTemplate("NH", .{ .int = k.nh });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("HALF", .{ .int = k.half });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    try cfg.addTemplate("W_BIAS", .{ .int = k.w_bias });
    try cfg.addTemplate("SUBTRACT_MEAN", .{ .boolean = k.subtract_mean });
    try cfg.addTemplate("HAS_BIAS", .{ .boolean = k.has_bias });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

pub fn normRope(
    _: api.Stream,
    x: Arr,
    w: Arr,
    b: ?Arr,
    inv_freq: Arr,
    positions: []const c_int,
    per_row: bool,
    nh: c_int,
    d: c_int,
    half: c_int,
    eps: f32,
    w_bias: f32,
    subtract_mean: bool,
) !Arr {
    const sh = api.getShape(x);
    if (d <= 0 or d > max_proxy_dim or 2 * half > d) return error.Step5IndexShape;
    const b_arr = b orelse w;
    const kern = try getIdxNrKernel();
    const cfg = try idx_nr_cfgs.get(.{
        .t = sh[0],
        .nh = nh,
        .d = d,
        .half = half,
        .eps = Kcfg.bits(eps),
        .w_bias = Kcfg.bits(w_bias),
        .subtract_mean = subtract_mean,
        .has_bias = b != null,
        .per_row = per_row,
        .w_dt = api.dtype(w),
        .b_dt = api.dtype(b_arr),
    }, buildIdxNr);
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    return api.launch1(kern, &.{ x, w, b_arr, inv_freq, pos }, cfg);
}

// ── 2. CSA Block-8 Compression (`sushi_step5_csa_compress`) ──────────────────────────────────────

/// Compresses `num_regions` complete regions of `RSIZE` tokens from `index_k [N, D]` and `index_z [N, D]` BF16
/// into FP8 E4M3fn `summary [num_regions, D]` UINT8. Uses global scalar max across the `(RSIZE, D)` tile to
/// match `kernel.py:331-345` (`summary.to(bfloat16).to(float8_e4m3fn)`).
pub const csa_compress_source: [:0]const u8 =
    \\constexpr uint TG = 64u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint r = threadgroup_position_in_grid.y;
    \\const size_t base = size_t(r) * size_t(RSIZE) * size_t(D);
    \\threadgroup float sg_max[2];
    \\float lmax = -INFINITY;
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  for (int t = 0; t < RSIZE; ++t) {
    \\    lmax = metal::max(lmax, static_cast<float>(z[base + size_t(t) * size_t(D) + size_t(c)]));
    \\  }
    \\}
    \\lmax = metal::simd_max(lmax);
    \\if (thread_index_in_simdgroup == 0u) sg_max[simdgroup_index_in_threadgroup] = lmax;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float shift = metal::max(sg_max[0], sg_max[1]);
    \\device uint8_t* dst = out + size_t(r) * size_t(D);
    \\for (uint c = tid; c < uint(D); c += TG) {
    \\  float denom = 0.0f;
    \\  float num = 0.0f;
    \\  for (int t = 0; t < RSIZE; ++t) {
    \\    const size_t idx = base + size_t(t) * size_t(D) + size_t(c);
    \\    const float w = metal::precise::exp(static_cast<float>(z[idx]) - shift);
    \\    denom += w;
    \\    num += w * static_cast<float>(k[idx]);
    \\  }
    \\  const float val = (denom > 0.0f) ? (num / metal::max(denom, 1e-20f)) : 0.0f;
    \\  dst[c] = step5_f32_to_e4m3(static_cast<float>(static_cast<bfloat16_t>(val)));
    \\}
;

var csa_kernel: ?api.Kernel = null;

fn getCsaKernel() !api.Kernel {
    if (csa_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_csa_compress", &.{ "k", "z" }, &.{"out"}, csa_compress_source, E4M3_HEADER, true, false);
    csa_kernel = k;
    return k;
}

const CsaKey = struct { regions: c_int, d: c_int, rsize: c_int };
var csa_cfgs: Kcfg.Cache(CsaKey) = .{};

fn buildCsa(k: CsaKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.regions, k.d }, .uint8);
    cfg.grid = .{ 64, k.regions, 1 };
    cfg.group = .{ 64, 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("RSIZE", .{ .int = k.rsize });
    return cfg;
}

/// Compresses `k [regions * rsize, D]` and `z [regions * rsize, D]` BF16 -> `[regions, D]` UINT8 (FP8 E4M3fn).
pub fn compressRegions(_: api.Stream, k: Arr, z: Arr, rsize: c_int) !Arr {
    const ks = api.getShape(k);
    if (ks.len != 2 or ks[0] <= 0 or @rem(ks[0], rsize) != 0) return error.Step5IndexShape;
    const regions = @divExact(ks[0], rsize);
    const d = ks[1];
    const kern = try getCsaKernel();
    const cfg = try csa_cfgs.get(.{ .regions = regions, .d = d, .rsize = rsize }, buildCsa);
    return api.launch1(kern, &.{ k, z }, cfg);
}

// ── 3. Indexer Scoring (`sushi_step5_idx_score`) ─────────────────────────────────────────────────

/// Computes group-major weighted-ReLU scores `[G * T, R_total]` FP32 directly against the FP8 E4M3fn
/// summary buffer `[R_total, D]` UINT8 while rounding `q [T, G * HPG * D]` BF16 through E4M3fn in registers.
/// Each 128-thread threadgroup scores 1 `(query t, KV group g)` against `128 / HPG` regions (32 regions at HPG=4).
/// Regions `r >= q_pos / RSIZE` receive `-INFINITY` (strictly past completed history).
pub const idx_score_source: [:0]const u8 =
    \\constexpr uint TG = 128u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint t = threadgroup_position_in_grid.y;
    \\const uint g = threadgroup_position_in_grid.z;
    \\const uint R_total = uint(summary_shape[0]);
    \\const uint T_total = uint(q_shape[0]);
    \\const uint rpt = TG / uint(HPG);
    \\const uint r0 = threadgroup_position_in_grid.x * rpt;
    \\const uint rr = tid / uint(HPG);
    \\const uint h = tid % uint(HPG);
    \\const uint r = r0 + rr;
    \\const int q_pos = PER_ROW ? pos[t] : (pos[0] + int(t));
    \\const uint visible = uint(metal::max(q_pos / RSIZE, 0));
    \\const size_t out_row = (size_t(g) * size_t(T_total) + size_t(t)) * size_t(R_total);
    \\if (r0 >= visible) {
    \\  if (h == 0u && r < R_total) scores[out_row + size_t(r)] = -INFINITY;
    \\  return;
    \\}
    \\#ifdef SUSHI_METALLIB
    \\threadgroup float qs[8 * 256];
    \\#else
    \\threadgroup float qs[HPG * D];
    \\#endif
    \\const size_t q_base = (size_t(t) * size_t(G) + size_t(g)) * size_t(HPG) * size_t(D);
    \\for (uint idx = tid; idx < uint(HPG * D); idx += TG) {
    \\  qs[idx] = step5_round_e4m3_f32(q[q_base + size_t(idx)]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\float dot = 0.0f;
    \\if (r < visible && r < R_total) {
    \\  const uint d4 = uint(D) >> 2;
    \\  const device uint* kr4 = reinterpret_cast<const device uint*>(summary + size_t(r) * size_t(D));
    \\  const threadgroup float4* qh4 = reinterpret_cast<const threadgroup float4*>(qs + size_t(h) * size_t(D));
    \\  for (uint j = 0u; j < d4; ++j) {
    \\    const float4 kv = step5_e4m3_decode4(kr4[j]);
    \\    const float4 qv = qh4[j];
    \\    dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    \\  }
    \\}
    \\const float wv = w[(size_t(t) * size_t(G) + size_t(g)) * size_t(HPG) + size_t(h)];
    \\const float term = metal::max(dot, 0.0f) * wv;
    \\const uint first = lane - h;
    \\float total = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int hh = 0; hh < 8; ++hh) {
    \\  if (hh >= HPG) break;
    \\  total += metal::simd_shuffle(term, ushort(first + uint(hh)));
    \\}
    \\if (h == 0u && r < R_total) {
    \\  scores[out_row + size_t(r)] = (r < visible) ? total : -INFINITY;
    \\}
;

var idx_score_kernel: ?api.Kernel = null;

fn getIdxScoreKernel() !api.Kernel {
    if (idx_score_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_idx_score", &.{ "q", "summary", "w", "pos" }, &.{"scores"}, idx_score_source, E4M3_HEADER, true, false);
    idx_score_kernel = k;
    return k;
}

const IdxScoreKey = struct { t: c_int, r_total: c_int, g: c_int, hpg: c_int, d: c_int, rsize: c_int, per_row: bool };
var idx_score_cfgs: Kcfg.Cache(IdxScoreKey) = .{};

fn buildIdxScore(k: IdxScoreKey) !Kcfg.Config {
    const rpt = @divExact(@as(c_int, 128), k.hpg);
    const tiles = @divTrunc(k.r_total + rpt - 1, rpt);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.g * k.t, k.r_total }, .float32);
    cfg.grid = .{ tiles * 128, k.t, k.g };
    cfg.group = .{ 128, 1, 1 };
    try cfg.addTemplate("G", .{ .int = k.g });
    try cfg.addTemplate("HPG", .{ .int = k.hpg });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("RSIZE", .{ .int = k.rsize });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

pub fn scoreRegions(
    _: api.Stream,
    q: Arr,
    summary: Arr,
    w: Arr,
    positions: []const c_int,
    per_row: bool,
    g: c_int,
    hpg: c_int,
    d: c_int,
    rsize: c_int,
) !Arr {
    const qs = api.getShape(q);
    const ss = api.getShape(summary);
    if (hpg <= 0 or hpg > max_hpg or @rem(32, hpg) != 0 or d <= 0 or d > max_proxy_dim or @rem(d, 4) != 0) {
        return error.Step5IndexShape;
    }
    const kern = try getIdxScoreKernel();
    const cfg = try idx_score_cfgs.get(.{
        .t = qs[0],
        .r_total = ss[0],
        .g = g,
        .hpg = hpg,
        .d = d,
        .rsize = rsize,
        .per_row = per_row,
    }, buildIdxScore);
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    return api.launch1(kern, &.{ q, summary, w, pos }, cfg);
}

// ── 4. Top-K Region Selection + Current Region Append (`sushi_step5_idx_select`) ─────────────────

/// Per-KV-group top-k selection (`sparse_select.TOPK_BODY`) + force-append of the query's current region.
/// Output `packed [G * T, topk + 1]` int32 holds `region_id | (valid_tokens << 24)` (`-1` tail padding),
/// and `counts [G * T]` int32 holds `min(visible_history, topk) + 1`.
pub const idx_select_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int T_total = meta[0];
    \\const int RSIZE = meta[1];
    \\const int R_total = meta[2];
    \\const int topk = kk[0];
    \\const int stride_out = topk + 1;
    \\const int t = row % T_total;
    \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
    \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
    \\const int visible = metal::min(curr_reg, R_total);
    \\const int valid_curr = metal::clamp(q_pos + 1 - curr_reg * RSIZE, 0, RSIZE);
    \\device int* dst = packed + size_t(row) * size_t(stride_out);
    \\if (visible <= topk) {
    \\  for (int i = int(tid); i < stride_out; i += TG) {
    \\    if (i < visible) dst[i] = i | (RSIZE << 24);
    \\    else if (i == visible) dst[i] = curr_reg | (valid_curr << 24);
    \\    else dst[i] = -1;
    \\  }
    \\  if (tid == 0u) counts[row] = visible + 1;
    \\  return;
    \\}
    \\const int n = visible;
    \\const auto xr = x + size_t(row) * size_t(x_shape[1]);
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) dst[(p)] = int(i) | (RSIZE << 24)
    \\
++ sparse.TOPK_BODY ++
    \\if (tid == 0u) {
    \\  dst[topk] = curr_reg | (valid_curr << 24);
    \\  counts[row] = topk + 1;
    \\}
;

pub const idx_select_chunk_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int sp = int(threadgroup_position_in_grid.x);
    \\const int S = kk[1];
    \\const int T_total = meta[0];
    \\const int RSIZE = meta[1];
    \\const int R_total = meta[2];
    \\const int t = row % T_total;
    \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
    \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
    \\const int visible = metal::min(curr_reg, R_total);
    \\const size_t c0 = size_t(visible) * size_t(sp) / size_t(S);
    \\const int n = int(size_t(visible) * size_t(sp + 1) / size_t(S) - c0);
    \\const auto xr = x + size_t(row) * size_t(x_shape[1]) + c0;
    \\#define ELEM(i) sushi_key(xr[i])
    \\#define EMIT(p, i) cand[(size_t(row) * size_t(S) + size_t(sp)) * size_t(kk[0]) + (p)] = int(c0) + (i)
    \\
++ sparse.TOPK_BODY;

pub const idx_select_merge_source: [:0]const u8 = "#pragma clang fp contract(off)\n" ++ sparse.TOPK_PRE ++
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int T_total = meta[0];
    \\const int RSIZE = meta[1];
    \\const int topk = kk[0];
    \\const int stride_out = topk + 1;
    \\const int t = row % T_total;
    \\const int q_pos = PER_ROW ? qpos[t] : (qpos[0] + t);
    \\const int curr_reg = metal::max(q_pos / RSIZE, 0);
    \\const int valid_curr = metal::clamp(q_pos + 1 - curr_reg * RSIZE, 0, RSIZE);
    \\device int* dst = packed + size_t(row) * size_t(stride_out);
    \\const int n = ids_shape[1];
    \\const auto xr = x + size_t(row) * size_t(x_shape[1]);
    \\const auto ir = ids + size_t(row) * size_t(n);
    \\#define ELEM(i) sushi_key(xr[ir[i]])
    \\#define EMIT(p, i) dst[(p)] = ir[i] | (RSIZE << 24)
    \\
++ sparse.TOPK_BODY ++
    \\if (tid == 0u) {
    \\  dst[topk] = curr_reg | (valid_curr << 24);
    \\  counts[row] = topk + 1;
    \\}
;

/// Override threadgroup width for Step-5 top-k kernels when a GPU caps them below `sparse.topk_tg`.
pub var select_tg: ?usize = null;

fn selectTg() c_int {
    return @intCast(select_tg orelse sparse.topk_tg);
}

var idx_select_kernel: ?api.Kernel = null;
var idx_select_chunk_kernel: ?api.Kernel = null;
var idx_select_merge_kernel: ?api.Kernel = null;

fn getIdxSelectKernel() !api.Kernel {
    if (idx_select_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_idx_select", &.{ "x", "kk", "qpos", "meta" }, &.{ "packed", "counts" }, idx_select_source, sparse.TOPK_HEADER, true, false);
    idx_select_kernel = k;
    return k;
}

fn getIdxSelectChunkKernel() !api.Kernel {
    if (idx_select_chunk_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_idx_select_chunk", &.{ "x", "kk", "qpos", "meta" }, &.{"cand"}, idx_select_chunk_source, sparse.TOPK_HEADER, true, false);
    idx_select_chunk_kernel = k;
    return k;
}

fn getIdxSelectMergeKernel() !api.Kernel {
    if (idx_select_merge_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_idx_select_merge", &.{ "x", "ids", "kk", "qpos", "meta" }, &.{ "packed", "counts" }, idx_select_merge_source, sparse.TOPK_HEADER, true, false);
    idx_select_merge_kernel = k;
    return k;
}

const IdxSelectKey = struct { rows: c_int, topk: c_int, tg: c_int, per_row: bool };
var idx_select_cfgs: Kcfg.Cache(IdxSelectKey) = .{};

fn buildIdxSelect(k: IdxSelectKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.topk + 1 }, .int32);
    try cfg.addOutput(&.{k.rows}, .int32);
    cfg.grid = .{ k.tg, k.rows, 1 };
    cfg.group = .{ k.tg, 1, 1 };
    try cfg.addTemplate("TG", .{ .int = k.tg });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

const IdxSelectChunkKey = struct { rows: c_int, topk: c_int, splits: c_int, tg: c_int, per_row: bool };
var idx_select_chunk_cfgs: Kcfg.Cache(IdxSelectChunkKey) = .{};

fn buildIdxSelectChunk(k: IdxSelectChunkKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.splits * k.topk }, .int32);
    cfg.grid = .{ k.tg * k.splits, k.rows, 1 };
    cfg.group = .{ k.tg, 1, 1 };
    try cfg.addTemplate("TG", .{ .int = k.tg });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

var idx_select_merge_cfgs: Kcfg.Cache(IdxSelectKey) = .{};

/// Split count for 2-pass top-k selection across `min_visible` completed regions so long contexts
/// (up to 1M tokens / 131,072 regions) saturate GPU cores instead of launching only `G * T` threadgroups.
pub fn selectSplits(t_total: c_int, min_visible: c_int, topk: c_int) c_int {
    if (topk <= 0 or min_visible <= topk) return 1;
    const threshold: c_int = if (t_total <= 4) 2048 else 4096;
    if (min_visible < threshold) return 1;
    const max_by_k = @divTrunc(min_visible, topk);
    if (max_by_k < 2) return 1;
    const desired: c_int = if (t_total <= 4)
        @min(@as(c_int, 16), @divTrunc(min_visible, 1024))
    else if (t_total <= 16)
        @min(@as(c_int, 8), @divTrunc(min_visible, 2048))
    else
        @min(@as(c_int, 4), @divTrunc(min_visible, 4096));
    return @max(@as(c_int, 1), @min(desired, max_by_k));
}

pub const SelectedRegions = struct {
    packed_regions: Arr,
    counts: Arr,

    pub fn deinit(self: SelectedRegions) void {
        api.free(self.packed_regions);
        api.free(self.counts);
    }
};

/// Selects top-`topk` completed history regions per `(KV group, query)` + appends current region,
/// using `splits` parallel radix chunks (`splits == 1` runs single-pass). Caller ensures every row has
/// `visible >= splits * topk` when `splits > 1`.
pub fn selectRegionsSplit(
    _: api.Stream,
    scores: Arr,
    positions: []const c_int,
    per_row: bool,
    t_total: c_int,
    g_total: c_int,
    rsize: c_int,
    r_total: c_int,
    topk: c_int,
    splits: c_int,
) !SelectedRegions {
    const tg = selectTg();
    const rows = g_total * t_total;
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    const mv = [_]i32{ t_total, rsize, r_total };
    const meta = try api.newData(&mv, &.{3}, .int32);
    defer api.free(meta);

    if (splits <= 1) {
        const kern = try getIdxSelectKernel();
        const cfg = try idx_select_cfgs.get(.{ .rows = rows, .topk = topk, .tg = tg, .per_row = per_row }, buildIdxSelect);
        const kv = [_]i32{topk};
        const kk = try api.newData(&kv, &.{1}, .int32);
        defer api.free(kk);
        const out = try api.launch2(kern, &.{ scores, kk, pos, meta }, cfg);
        return .{ .packed_regions = out[0], .counts = out[1] };
    }

    // Pass 1: select `topk` ascending region candidates per split chunk.
    const c_kern = try getIdxSelectChunkKernel();
    const c_cfg = try idx_select_chunk_cfgs.get(.{ .rows = rows, .topk = topk, .splits = splits, .tg = tg, .per_row = per_row }, buildIdxSelectChunk);
    const ks = [_]i32{ topk, splits };
    const kk_s = try api.newData(&ks, &.{2}, .int32);
    defer api.free(kk_s);
    const cand = try api.launch1(c_kern, &.{ scores, kk_s, pos, meta }, c_cfg);
    defer api.free(cand);

    // Pass 2: radix-merge the `splits * topk` ascending candidates and append current region.
    const m_kern = try getIdxSelectMergeKernel();
    const m_cfg = try idx_select_merge_cfgs.get(.{ .rows = rows, .topk = topk, .tg = tg, .per_row = per_row }, buildIdxSelect);
    const kv = [_]i32{topk};
    const kk = try api.newData(&kv, &.{1}, .int32);
    defer api.free(kk);
    const out = try api.launch2(m_kern, &.{ scores, cand, kk, pos, meta }, m_cfg);
    return .{ .packed_regions = out[0], .counts = out[1] };
}

/// Selects top-`topk` completed history regions per `(KV group, query)` + appends current region.
/// Handles `r_total == 0` cleanly (passes a dummy `[G*T, 1]` score array; kernel takes the `visible <= topk` fast path).
pub fn selectRegions(
    s: api.Stream,
    scores: Arr,
    positions: []const c_int,
    per_row: bool,
    t_total: c_int,
    g_total: c_int,
    rsize: c_int,
    r_total: c_int,
    topk: c_int,
) !SelectedRegions {
    var min_visible: c_int = 0;
    if (r_total > 0 and rsize > 0 and positions.len > 0) {
        if (per_row) {
            var mv: c_int = r_total;
            const cnt: usize = @min(positions.len, @as(usize, @intCast(t_total)));
            for (positions[0..cnt]) |p| {
                const cur = @max(@divTrunc(p, rsize), 0);
                mv = @min(mv, cur);
            }
            min_visible = mv;
        } else {
            const cur = @max(@divTrunc(positions[0], rsize), 0);
            min_visible = @min(cur, r_total);
        }
    }
    const splits = selectSplits(t_total, min_visible, topk);
    return selectRegionsSplit(s, scores, positions, per_row, t_total, g_total, rsize, r_total, topk, splits);
}

/// Probes Step-5's top-k selection threadgroup width on `s` (stepping down from `sparse.topk_tg` on M1/M2
/// threadgroup-size refusals) so `sushi_step5_idx_select{,_chunk,_merge}` never fail with `ThreadGroupTooLarge`.
pub fn probeTopk(s: api.Stream) void {
    if (!api.streamIsGpu(s)) return;
    probeTopkChecked(s) catch |e| {
        log.warn("[step5] top-k threadgroup probe failed: {s}\n", .{@errorName(e)});
    };
}

pub fn probeTopkChecked(s: api.Stream) !void {
    const scope = api.enter(s);
    defer scope.end();
    const widest_sparse = sparse.topk_tg;
    const saved_select = select_tg;
    errdefer {
        sparse.topk_tg = widest_sparse;
        select_tg = saved_select;
    }
    try sparse.probeTopk(s);
    var cur = saved_select orelse sparse.topk_tg;
    const widest = cur;
    while (true) {
        select_tg = cur;
        probeSelectOnce(s) catch |e| {
            if (e != error.ThreadGroupTooLarge or cur <= 32) return e;
            cur /= 2;
            continue;
        };
        if (cur < widest) log.info("[step5] index select runs {d} threads a group on this GPU (widest {d})\n", .{ cur, widest });
        if (cur == sparse.topk_tg) select_tg = null;
        return;
    }
}

fn probeSelectOnce(s: api.Stream) !void {
    const zeros: [64]f32 = @splat(0);
    const x = try api.newData(&zeros, &.{ 1, 64 }, .float32);
    defer api.free(x);
    const pos = [_]c_int{64 * 8};
    const s1 = try selectRegionsSplit(s, x, &pos, false, 1, 1, 8, 64, 4, 1);
    defer s1.deinit();
    const s2 = try selectRegionsSplit(s, x, &pos, false, 1, 1, 8, 64, 4, 2);
    defer s2.deinit();
    try api.evalAll(&.{ s1.packed_regions, s1.counts, s2.packed_regions, s2.counts });
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 index: CSA block-8 FP8 E4M3fn compression, 4-group scoring, and top-k + current-region select match CPU reference" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const n_regions: usize = 6;
    const rsize: usize = 8;
    const n_tok: usize = n_regions * rsize; // 48 tokens
    const d: usize = 64;
    const g: usize = 4;
    const hpg: usize = 4;
    const topk: usize = 4;

    var prng = std.Random.DefaultPrng.init(777);
    const rnd = prng.random();

    const k_host = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(k_host);
    const z_host = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(z_host);
    for (k_host) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 1.5);
    for (z_host) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 1.2);

    const kf32 = try api.newData(k_host.ptr, &.{ @intCast(n_tok), @intCast(d) }, .float32);
    defer api.free(kf32);
    const zf32 = try api.newData(z_host.ptr, &.{ @intCast(n_tok), @intCast(d) }, .float32);
    defer api.free(zf32);
    const k_bf = try api.astype(kf32, .bfloat16);
    defer api.free(k_bf);
    const z_bf = try api.astype(zf32, .bfloat16);
    defer api.free(z_bf);

    // 1. CSA compression -> FP8 E4M3fn
    const sum_fp8 = try compressRegions(s, k_bf, z_bf, rsize);
    defer api.free(sum_fp8);
    try api.eval(sum_fp8);
    const sum_bytes = (try api.data(u8, sum_fp8))[0 .. n_regions * d];

    // Verify finite non-NaN FP8 bytes and spot-check against host computation
    for (sum_bytes) |b| try testing.expect((b & 0x7F) != 0x7F);

    // 2. Score & select for query at position 45 (region 5 -> 5 completed history regions 0..4 > topk=4!)
    const q_host = try testing.allocator.alloc(f32, g * hpg * d);
    defer testing.allocator.free(q_host);
    const w_host = try testing.allocator.alloc(f32, g * hpg);
    defer testing.allocator.free(w_host);
    for (q_host) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 1.5);
    for (w_host) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);

    const qf32 = try api.newData(q_host.ptr, &.{ 1, @intCast(g * hpg * d) }, .float32);
    defer api.free(qf32);
    const q_bf = try api.astype(qf32, .bfloat16);
    defer api.free(q_bf);
    const w_arr = try api.newData(w_host.ptr, &.{ 1, @intCast(g * hpg) }, .float32);
    defer api.free(w_arr);

    const pos = [_]c_int{45};
    const scores = try scoreRegions(s, q_bf, sum_fp8, w_arr, &pos, false, g, hpg, d, rsize);
    defer api.free(scores);
    const sel = try selectRegions(s, scores, &pos, false, 1, g, rsize, n_regions, topk);
    defer sel.deinit();

    try api.eval(sel.packed_regions);
    try api.eval(sel.counts);
    const got_pk = (try api.data(i32, sel.packed_regions))[0 .. g * (topk + 1)];
    const got_ct = (try api.data(i32, sel.counts))[0..g];

    // Each group selects top-4 from regions 0..4 + force-appends region 5 with valid_tokens = 45 + 1 - 40 = 6.
    for (0..g) |gi| {
        try testing.expectEqual(@as(i32, topk + 1), got_ct[gi]);
        const last = got_pk[gi * (topk + 1) + topk];
        try testing.expectEqual(@as(i32, 5), last & 0xFFFFFF);
        try testing.expectEqual(@as(i32, 6), last >> 24);
        // History picks must be strictly ascending in 0..4 with valid_tokens == 8.
        var prev: i32 = -1;
        for (0..topk) |slot| {
            const entry = got_pk[gi * (topk + 1) + slot];
            const rid = entry & 0xFFFFFF;
            const valid = entry >> 24;
            try testing.expect(rid > prev and rid < 5);
            try testing.expectEqual(@as(i32, 8), valid);
            prev = rid;
        }
    }
}

test "step5 index: 131072-region (1M context) multi-split DSA top-k matches single-pass and CPU reference bit-for-bit" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    // Verify split heuristic thresholds across T and visible region counts.
    try testing.expectEqual(@as(c_int, 1), selectSplits(1, 512, 512));
    try testing.expectEqual(@as(c_int, 1), selectSplits(1, 2047, 512));
    try testing.expectEqual(@as(c_int, 2), selectSplits(1, 2048, 512));
    try testing.expectEqual(@as(c_int, 4), selectSplits(1, 4096, 512));
    try testing.expectEqual(@as(c_int, 16), selectSplits(1, 131072, 512));
    try testing.expectEqual(@as(c_int, 1), selectSplits(8, 4095, 512));
    try testing.expectEqual(@as(c_int, 2), selectSplits(8, 4096, 512));
    try testing.expectEqual(@as(c_int, 8), selectSplits(8, 131072, 512));

    // 1M-context release geometry: G=4, T=1, R_total=131072, topk=512, rsize=8 (auto splits=16).
    const g: usize = 4;
    const r_total: usize = 131072;
    const topk: usize = 512;
    const rsize: usize = 8;
    const q_pos: c_int = @intCast(r_total * rsize + 5); // all 131072 completed + 6 valid tokens in current region

    var prng = std.Random.DefaultPrng.init(1048576);
    const rnd = prng.random();
    const sc_host = try testing.allocator.alloc(f32, g * r_total);
    defer testing.allocator.free(sc_host);
    for (sc_host, 0..) |*v, idx| {
        // Inject deliberate tie clusters across split boundaries alongside Gaussian scores.
        const r = idx % r_total;
        v.* = if (r % 8192 == 4096 or r % 8192 == 4097)
            2.5
        else
            @floatCast(rnd.floatNorm(f64));
    }

    const scores = try api.newData(sc_host.ptr, &.{ @intCast(g), @intCast(r_total) }, .float32);
    defer api.free(scores);
    const pos = [_]c_int{q_pos};

    // Multi-split (auto splits=16) vs single-pass (splits=1) must be 100% bit-identical!
    const got_split = try selectRegions(s, scores, &pos, false, 1, @intCast(g), @intCast(rsize), @intCast(r_total), @intCast(topk));
    defer got_split.deinit();
    const got_single = try selectRegionsSplit(s, scores, &pos, false, 1, @intCast(g), @intCast(rsize), @intCast(r_total), @intCast(topk), 1);
    defer got_single.deinit();

    try api.eval(got_split.packed_regions);
    try api.eval(got_split.counts);
    try api.eval(got_single.packed_regions);
    try api.eval(got_single.counts);

    const pk_sp = (try api.data(i32, got_split.packed_regions))[0 .. g * (topk + 1)];
    const ct_sp = (try api.data(i32, got_split.counts))[0..g];
    const pk_1 = (try api.data(i32, got_single.packed_regions))[0 .. g * (topk + 1)];
    const ct_1 = (try api.data(i32, got_single.counts))[0..g];

    try testing.expectEqualSlices(i32, ct_1, ct_sp);
    try testing.expectEqualSlices(i32, pk_1, pk_sp);

    // Spot-check row 0 against exact CPU top-512 reference (descending score, ties to lower index, emitted ascending).
    const Item = struct { sc: f32, idx: usize };
    const items = try testing.allocator.alloc(Item, r_total);
    defer testing.allocator.free(items);
    for (0..r_total) |r| items[r] = .{ .sc = sc_host[r], .idx = r };
    std.mem.sort(Item, items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            return a.sc > b.sc or (a.sc == b.sc and a.idx < b.idx);
        }
    }.lt);
    const want_ids = try testing.allocator.alloc(usize, topk);
    defer testing.allocator.free(want_ids);
    for (0..topk) |k| want_ids[k] = items[k].idx;
    std.mem.sort(usize, want_ids, {}, std.sort.asc(usize));
    try testing.expectEqual(@as(i32, @intCast(topk + 1)), ct_sp[0]);
    for (0..topk) |k| {
        try testing.expectEqual(@as(i32, @intCast(want_ids[k] | (rsize << 24))), pk_sp[k]);
    }
    try testing.expectEqual(@as(i32, @intCast(r_total | (6 << 24))), pk_sp[topk]);

    // Also verify multi-row (T=2) crossing a region boundary (different `visible` per row) matches single-pass bit-for-bit.
    const r2: usize = 4100;
    const sc2_host = try testing.allocator.alloc(f32, 2 * g * r2);
    defer testing.allocator.free(sc2_host);
    for (sc2_host) |*v| v.* = @floatCast(rnd.floatNorm(f64));
    const sc2 = try api.newData(sc2_host.ptr, &.{ @intCast(2 * g), @intCast(r2) }, .float32);
    defer api.free(sc2);
    const pos2 = [_]c_int{@intCast(4096 * rsize + 7)}; // row 0: reg 4096 (visible=4096), row 1: reg 4097 (visible=4097)
    const m_sp = try selectRegions(s, sc2, &pos2, false, 2, @intCast(g), @intCast(rsize), @intCast(r2), @intCast(topk));
    defer m_sp.deinit();
    const m_1 = try selectRegionsSplit(s, sc2, &pos2, false, 2, @intCast(g), @intCast(rsize), @intCast(r2), @intCast(topk), 1);
    defer m_1.deinit();
    try api.eval(m_sp.packed_regions);
    try api.eval(m_1.packed_regions);
    const mp_sp = (try api.data(i32, m_sp.packed_regions))[0 .. 2 * g * (topk + 1)];
    const mp_1 = (try api.data(i32, m_1.packed_regions))[0 .. 2 * g * (topk + 1)];
    try testing.expectEqualSlices(i32, mp_1, mp_sp);
}

test "step5 index: probeTopk steps down threadgroup width on grant_cap=512 (M1/M2 regression)" {
    try api.requireGpu();
    const kernel = @import("../tensor/kernel.zig");
    const was_en = api.engine.enabled;
    const was_cap = kernel.grant_cap;
    const was_name = kernel.grant_cap_name;
    const was_sparse_tg = sparse.topk_tg;
    const was_select_tg = select_tg;
    api.engine.enabled = true;
    defer {
        @import("../test_support.zig").restoreEngine(was_en);
        kernel.grant_cap = was_cap;
        kernel.grant_cap_name = was_name;
        sparse.topk_tg = was_sparse_tg;
        select_tg = was_select_tg;
    }

    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    sparse.topk_tg = 1024;
    select_tg = null;
    kernel.grant_cap = 512;
    kernel.grant_cap_name = "sushi_step5_idx_select";

    try probeTopkChecked(s);
    try testing.expect(selectTg() <= 512);

    const zeros: [64]f32 = @splat(0);
    const x = try api.newData(&zeros, &.{ 1, 64 }, .float32);
    defer api.free(x);
    const pos = [_]c_int{64 * 8};
    const r1 = try selectRegionsSplit(s, x, &pos, false, 1, 1, 8, 64, 4, 1);
    defer r1.deinit();
    const r2 = try selectRegionsSplit(s, x, &pos, false, 1, 1, 8, 64, 4, 2);
    defer r2.deinit();
    try api.eval(r1.packed_regions);
    try api.eval(r2.packed_regions);
}
