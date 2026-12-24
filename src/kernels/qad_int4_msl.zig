//! Pure MSL kernel sources and `metallib_specs` for Meta QAD INT4 (`fractional_q4_gs256`).
//! Imports ONLY `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
//!
//! Wire format (`fractional_q4`, `gs=256`, `4.125 bpw` exact):
//! - `w_pk`:  `uint8   [N, K/2]`   unsigned `uint4 [0..15]`, low nibble = even col, high nibble = odd col
//! - `w_sc`:  `float16 [N, K/256]` per-group FP16 scale
//! - `w_off`: `float16 [N, K/256]` per-group FP16 fractional zero-point
//! - Dequant: `w = (float(q) + float(w_off)) * float(w_sc)`
//! - W4A8 act: dynamic per-token symmetric INT8 `scale = fp16(max(amax / 127.0, 2^-24))`,
//!   `xq = clamp(rint(x / scale), -127, 127)` + per-256 `xsum[rpad, K/256]`.

const custom = @import("../tensor/metallib_custom.zig");

const qad_floats = [_]custom.Dtype{ .bfloat16, .float16, .float32 };
const qad_f16s = [_]custom.Dtype{ .bfloat16, .float16 };
const qad_i32_u32 = [_]custom.Dtype{ .uint32, .int32 };

// ── Shared Metal Headers ──

pub const QAD_COMMON_HEADER: [:0]const u8 =
    \\__attribute__((always_inline)) static inline uint2 qad_unpack_u4x8_to_i8x8(uint u) {
    \\  const uchar4 ev = as_type<uchar4>(u & 0x0F0F0F0Fu);
    \\  const uchar4 od = as_type<uchar4>((u >> 4u) & 0x0F0F0F0Fu);
    \\  return uint2(
    \\      as_type<uint>(uchar4(ev.x, od.x, ev.y, od.y)),
    \\      as_type<uint>(uchar4(ev.z, od.z, ev.w, od.w)));
    \\}
    \\
    \\__attribute__((always_inline)) static inline char4 qad_unpack_u4x4_to_c4(ushort p) {
    \\  const uchar b0 = uchar(p & 0xFFu);
    \\  const uchar b1 = uchar(p >> 8u);
    \\  return char4(b0 & 0xFu, b0 >> 4u, b1 & 0xFu, b1 >> 4u);
    \\}
    \\
    \\__attribute__((always_inline)) static inline float4 qad_unpack_u4x4_f4(ushort p) {
    \\  const uchar b0 = uchar(p & 0xFFu);
    \\  const uchar b1 = uchar(p >> 8u);
    \\  return float4(float(b0 & 0xFu), float(b0 >> 4u), float(b1 & 0xFu), float(b1 >> 4u));
    \\}
    \\
    \\__attribute__((always_inline)) static inline half4 qad_unpack_u4x4_h4(ushort p) {
    \\  const uchar b0 = uchar(p & 0xFFu);
    \\  const uchar b1 = uchar(p >> 8u);
    \\  return half4(half(b0 & 0xFu), half(b0 >> 4u), half(b1 & 0xFu), half(b1 >> 4u));
    \\}
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline void qad_load8_h4(
    \\    const device T* ptr, thread half4& lo, thread half4& hi) {
    \\  const uint4 raw = *(const device uint4*)ptr;
    \\  if constexpr (is_same_v<T, half>) {
    \\    lo = as_type<half4>(raw.xy);
    \\    hi = as_type<half4>(raw.zw);
    \\  } else {
    \\    const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\    const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\    lo = half4(clamp(float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])),
    \\                     float4(-65504.0f), float4(65504.0f)));
    \\    hi = half4(clamp(float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])),
    \\                     float4(-65504.0f), float4(65504.0f)));
    \\  }
    \\}
    \\
    \\__attribute__((always_inline)) static inline void qad_st4(
    \\    device uint8_t* y, size_t row_off, uint col, uint N, float4 v, int dt) {
    \\  if (((N & 3u) == 0u) && (col + 3u < N)) {
    \\    sushi_fc_st4(y, row_off + col, v, dt);
    \\  } else {
    \\    if (col + 0u < N) sushi_fc_st(y, row_off + col + 0u, v.x, dt);
    \\    if (col + 1u < N) sushi_fc_st(y, row_off + col + 1u, v.y, dt);
    \\    if (col + 2u < N) sushi_fc_st(y, row_off + col + 2u, v.z, dt);
    \\    if (col + 3u < N) sushi_fc_st(y, row_off + col + 3u, v.w, dt);
    \\  }
    \\}
;

pub const QAD_NAX_HEADER: [:0]const u8 = QAD_COMMON_HEADER ++
    \\
    \\using namespace mpp::tensor_ops;
    \\
    \\__attribute__((always_inline)) static inline short2 qad_nax_origin(uint lane) {
    \\  const short qid = short(lane >> 2u);
    \\  return short2(short(((qid & 2) | short(lane & 1u)) * 4), short((qid & 4) | short((lane >> 1u) & 3u)));
    \\}
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline vec<T, 4> qad_dequant4(ushort pk, float s, float o) {
    \\  const float4 v = (qad_unpack_u4x4_f4(pk) + float4(o)) * s;
    \\  if constexpr (is_same_v<T, half>) {
    \\    return half4(v);
    \\  } else {
    \\    return vec<T, 4>(static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z), static_cast<T>(v.w));
    \\  }
    \\}
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline vec<T, 4> qad_dequant4_fma(ushort pk, float s, float so) {
    \\  const float4 v = fma(qad_unpack_u4x4_f4(pk), float4(s), float4(so));
    \\  if constexpr (is_same_v<T, half>) {
    \\    return half4(v);
    \\  } else {
    \\    return vec<T, 4>(static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z), static_cast<T>(v.w));
    \\  }
    \\}
;

// ── 1. Activation Prep: Dynamic per-token symmetric INT8 + per-256 xsum (32 B TG, ~25 GPR) ──

pub const QUANT_A8_PER_TOK_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\if (row >= M) {
    \\  for (uint k = tid * 8u; k < K; k += 256u * 8u)
    \\    *(device uint2*)(xq + (size_t)row * K + k) = uint2(0u);
    \\  for (uint g = tid; g < KG; g += 256u)
    \\    xsum[(size_t)row * KG + g] = 0.0f;
    \\  if (tid == 0u) xs[row] = half(0.0h);
    \\  return;
    \\}
    \\const device T* xr = x + (size_t)row * K;
    \\device int8_t* xqr = xq + (size_t)row * K;
    \\device float* xsr = xsum + (size_t)row * KG;
    \\
    \\threadgroup uint sg_max[8];
    \\uint local_max_bits = 0u;
    \\for (uint g = sg; g < KG; g += 8u) {
    \\  const uint k = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const uint4 ab = max(as_type<uint4>(f0) & 0x7FFFFFFFu, as_type<uint4>(f1) & 0x7FFFFFFFu);
    \\  local_max_bits = max(local_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\}
    \\const uint sm = simd_max(local_max_bits);
    \\if (lane == 0u) sg_max[sg] = sm;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint amax_bits = max(
    \\    max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
    \\    max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
    \\if (amax_bits > 0x7F800000u) {
    \\  for (uint k = tid * 8u; k < K; k += 256u * 8u)
    \\    *(device uint2*)(xqr + k) = uint2(0u);
    \\  for (uint g = tid; g < KG; g += 256u)
    \\    xsr[g] = 0.0f;
    \\  if (tid == 0u) xs[row] = as_type<half>(ushort(0x7E00u));
    \\  return;
    \\}
    \\const float amax = as_type<float>(amax_bits);
    \\const half scale_h = half(clamp(amax / 127.0f, 0x1p-24f, 65504.0f));
    \\const float inv_s = 1.0f / float(scale_h);
    \\if (tid == 0u) xs[row] = scale_h;
    \\
    \\for (uint g = sg; g < KG; g += 8u) {
    \\  const uint k = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])) * inv_s;
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])) * inv_s;
    \\  const int4 q0 = int4(clamp(rint(f0), float4(-127.0f), float4(127.0f)));
    \\  const int4 q1 = int4(clamp(rint(f1), float4(-127.0f), float4(127.0f)));
    \\  const char4 c0 = char4(q0);
    \\  const char4 c1 = char4(q1);
    \\  *(device uint2*)(xqr + k) = uint2(as_type<uint>(c0), as_type<uint>(c1));
    \\  const int lsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    \\  const int gsum = simd_sum(lsum);
    \\  if (lane == 0u) xsr[g] = float(gsum);
    \\}
;

// ── 2. M=1 (and multi-row via tgid.y) W4A16 GEMV NR=2 (0 B TG, 0 barriers) ──

pub const GEMV_M1_NR2_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (threadgroup_position_in_grid.x * 4u + sg) * 2u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (n0 >= N || row >= M) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint n1 = min(n0 + 1u, N - 1u);
    \\const device uint* w0 = (const device uint*)(w_pk + (size_t)n0 * k_half);
    \\const device uint* w1 = (const device uint*)(w_pk + (size_t)n1 * k_half);
    \\const device half* sc0 = w_sc + (size_t)n0 * KG;
    \\const device half* sc1 = w_sc + (size_t)n1 * KG;
    \\const device half* of0 = w_off + (size_t)n0 * KG;
    \\const device half* of1 = w_off + (size_t)n1 * KG;
    \\const device T* xr = x + (size_t)row * K;
    \\
    \\float a0 = 0.0f, a1 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k_off);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const float xs_l = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    \\  const uint idx = g * 32u + lane;
    \\  {
    \\    const uint pk = w0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a0 = fma(fma(float(of0[g]), xs_l, d), float(sc0[g]), a0);
    \\  }
    \\  {
    \\    const uint pk = w1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a1 = fma(fma(float(of1[g]), xs_l, d), float(sc1[g]), a1);
    \\  }
    \\}
    \\const float y0 = simd_sum(a0);
    \\const float y1 = simd_sum(a1);
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  sushi_fc_st(y, y_off + n0, y0, OT_DT);
    \\  if (n0 + 1u < N) sushi_fc_st(y, y_off + n0 + 1u, y1, OT_DT);
    \\}
;

// ── 2b. M=2..4 (and non-NAX multi-row) W4A16 Multi-Row GEMV NR=1, 16B uint4 (0 B TG, 0 barriers, ~63 GPR) ──

pub const GEMV_MR4_U4_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 4u + sg;
    \\const uint m0 = threadgroup_position_in_grid.y * 4u;
    \\if (n0 >= N || m0 >= M) return;
    \\const uint ml = min(4u, M - m0);
    \\
    \\const size_t k_half = K >> 1u;
    \\const device uint4* w0 = (const device uint4*)(w_pk + (size_t)n0 * k_half);
    \\const device half* sc0 = w_sc + (size_t)n0 * KG;
    \\const device half* of0 = w_off + (size_t)n0 * KG;
    \\const uint g_off = lane >> 3u;
    \\const uint sub = lane & 7u;
    \\
    \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint gb = 0u; gb < KG; gb += 4u) {
    \\  const uint g = gb + g_off;
    \\  if (g < KG) {
    \\    const uint idx = g * 8u + sub;
    \\    const uint4 pk = w0[idx];
    \\    const uint k_base = idx * 32u;
    \\    const float sv = float(sc0[g]);
    \\    const float ov = float(of0[g]);
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      const uint p = (i < 2u) ? ((i == 0u) ? pk.x : pk.y) : ((i == 2u) ? pk.z : pk.w);
    \\      const float4 wq0 = (qad_unpack_u4x4_f4(ushort(p & 0xFFFFu)) + float4(ov)) * sv;
    \\      const float4 wq1 = (qad_unpack_u4x4_f4(ushort(p >> 16u)) + float4(ov)) * sv;
    \\      const uint k_off = k_base + i * 8u;
    \\      {
    \\        const uint4 raw = *(const device uint4*)(x + (size_t)m0 * K + k_off);
    \\        const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\        const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\        a0 += dot(float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])), wq0) +
    \\              dot(float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])), wq1);
    \\      }
    \\      if (ml > 1u) {
    \\        const uint4 raw = *(const device uint4*)(x + (size_t)(m0 + 1u) * K + k_off);
    \\        const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\        const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\        a1 += dot(float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])), wq0) +
    \\              dot(float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])), wq1);
    \\      }
    \\      if (ml > 2u) {
    \\        const uint4 raw = *(const device uint4*)(x + (size_t)(m0 + 2u) * K + k_off);
    \\        const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\        const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\        a2 += dot(float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])), wq0) +
    \\              dot(float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])), wq1);
    \\      }
    \\      if (ml > 3u) {
    \\        const uint4 raw = *(const device uint4*)(x + (size_t)(m0 + 3u) * K + k_off);
    \\        const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\        const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\        a3 += dot(float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])), wq0) +
    \\              dot(float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])), wq1);
    \\      }
    \\    }
    \\  }
    \\}
    \\const float y0 = simd_sum(a0);
    \\const float y1 = (ml > 1u) ? simd_sum(a1) : 0.0f;
    \\const float y2 = (ml > 2u) ? simd_sum(a2) : 0.0f;
    \\const float y3 = (ml > 3u) ? simd_sum(a3) : 0.0f;
    \\if (lane == 0u) {
    \\  sushi_fc_st(y, (size_t)(m0 + 0u) * N + n0, y0, OT_DT);
    \\  if (ml > 1u) sushi_fc_st(y, (size_t)(m0 + 1u) * N + n0, y1, OT_DT);
    \\  if (ml > 2u) sushi_fc_st(y, (size_t)(m0 + 2u) * N + n0, y2, OT_DT);
    \\  if (ml > 3u) sushi_fc_st(y, (size_t)(m0 + 3u) * N + n0, y3, OT_DT);
    \\}
;

// ── 2c. Fused 2-way & 4-way Shared-Input M=1 W4A16 GEMV NR=2 (0 B TG, 0 barriers, ~42 GPR) ──

pub const GEMV_M1_NR2_SHARED2_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (row >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint tg0 = (n0_a + 7u) >> 3u;
    \\const uint tg1 = tg0 + ((n1_a + 7u) >> 3u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg1) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0) { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else           { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (local_tgx * 4u + sg) * 2u;
    \\if (n0 >= N) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint n1 = min(n0 + 1u, N - 1u);
    \\const device uint* r0 = (const device uint*)(w_pk + (size_t)n0 * k_half);
    \\const device uint* r1 = (const device uint*)(w_pk + (size_t)n1 * k_half);
    \\const device half* sc0 = w_sc + (size_t)n0 * KG;
    \\const device half* sc1 = w_sc + (size_t)n1 * KG;
    \\const device half* of0 = w_off + (size_t)n0 * KG;
    \\const device half* of1 = w_off + (size_t)n1 * KG;
    \\const device T* xr = x + (size_t)row * K;
    \\
    \\float a0 = 0.0f, a1 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k_off);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const float xs_l = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    \\  const uint idx = g * 32u + lane;
    \\  {
    \\    const uint pk = r0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a0 = fma(fma(float(of0[g]), xs_l, d), float(sc0[g]), a0);
    \\  }
    \\  {
    \\    const uint pk = r1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a1 = fma(fma(float(of1[g]), xs_l, d), float(sc1[g]), a1);
    \\  }
    \\}
    \\const float s0 = simd_sum(a0);
    \\const float s1 = simd_sum(a1);
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  sushi_fc_st(y_out, y_off + n0, s0, OT_DT);
    \\  if (n0 + 1u < N) sushi_fc_st(y_out, y_off + n0 + 1u, s1, OT_DT);
    \\}
;

pub const GEMV_M1_NR2_SHARED3_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (row >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint tg0 = (n0_a + 7u) >> 3u;
    \\const uint tg1 = tg0 + ((n1_a + 7u) >> 3u);
    \\const uint tg2 = tg1 + ((n2_a + 7u) >> 3u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg2) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else                { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (local_tgx * 4u + sg) * 2u;
    \\if (n0 >= N) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint n1 = min(n0 + 1u, N - 1u);
    \\const device uint* r0 = (const device uint*)(w_pk + (size_t)n0 * k_half);
    \\const device uint* r1 = (const device uint*)(w_pk + (size_t)n1 * k_half);
    \\const device half* sc0 = w_sc + (size_t)n0 * KG;
    \\const device half* sc1 = w_sc + (size_t)n1 * KG;
    \\const device half* of0 = w_off + (size_t)n0 * KG;
    \\const device half* of1 = w_off + (size_t)n1 * KG;
    \\const device T* xr = x + (size_t)row * K;
    \\
    \\float a0 = 0.0f, a1 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k_off);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const float xs_l = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    \\  const uint idx = g * 32u + lane;
    \\  {
    \\    const uint pk = r0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a0 = fma(fma(float(of0[g]), xs_l, d), float(sc0[g]), a0);
    \\  }
    \\  {
    \\    const uint pk = r1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a1 = fma(fma(float(of1[g]), xs_l, d), float(sc1[g]), a1);
    \\  }
    \\}
    \\const float s0 = simd_sum(a0);
    \\const float s1 = simd_sum(a1);
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  sushi_fc_st(y_out, y_off + n0, s0, OT_DT);
    \\  if (n0 + 1u < N) sushi_fc_st(y_out, y_off + n0 + 1u, s1, OT_DT);
    \\}
;

pub const GEMV_M1_NR2_SWIGLU_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(wg_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (threadgroup_position_in_grid.x * 4u + sg) * 2u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (n0 >= N || row >= M) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint n1 = min(n0 + 1u, N - 1u);
    \\const device uint* g0 = (const device uint*)(wg_pk + (size_t)n0 * k_half);
    \\const device uint* g1 = (const device uint*)(wg_pk + (size_t)n1 * k_half);
    \\const device half* gsc0 = wg_sc + (size_t)n0 * KG;
    \\const device half* gsc1 = wg_sc + (size_t)n1 * KG;
    \\const device half* gof0 = wg_off + (size_t)n0 * KG;
    \\const device half* gof1 = wg_off + (size_t)n1 * KG;
    \\const device uint* u0 = (const device uint*)(wu_pk + (size_t)n0 * k_half);
    \\const device uint* u1 = (const device uint*)(wu_pk + (size_t)n1 * k_half);
    \\const device half* usc0 = wu_sc + (size_t)n0 * KG;
    \\const device half* usc1 = wu_sc + (size_t)n1 * KG;
    \\const device half* uof0 = wu_off + (size_t)n0 * KG;
    \\const device half* uof1 = wu_off + (size_t)n1 * KG;
    \\const device T* xr = x + (size_t)row * K;
    \\
    \\float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k_off);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const float xs_l = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    \\  const uint idx = g * 32u + lane;
    \\  {
    \\    const uint pk = g0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    ag0 = fma(fma(float(gof0[g]), xs_l, d), float(gsc0[g]), ag0);
    \\  }
    \\  {
    \\    const uint pk = u0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    au0 = fma(fma(float(uof0[g]), xs_l, d), float(usc0[g]), au0);
    \\  }
    \\  {
    \\    const uint pk = g1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    ag1 = fma(fma(float(gof1[g]), xs_l, d), float(gsc1[g]), ag1);
    \\  }
    \\  {
    \\    const uint pk = u1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    au1 = fma(fma(float(uof1[g]), xs_l, d), float(usc1[g]), au1);
    \\  }
    \\}
    \\const float sg0 = simd_sum(ag0);
    \\const float su0 = simd_sum(au0);
    \\const float sg1 = simd_sum(ag1);
    \\const float su1 = simd_sum(au1);
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  const float y0 = (sg0 / (1.0f + precise::exp(-sg0))) * su0;
    \\  sushi_fc_st(y, y_off + n0, y0, OT_DT);
    \\  if (n0 + 1u < N) {
    \\    const float y1 = (sg1 / (1.0f + precise::exp(-sg1))) * su1;
    \\    sushi_fc_st(y, y_off + n0 + 1u, y1, OT_DT);
    \\  }
    \\}
;

pub const GEMV_M1_NR2_SHARED4_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (row >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint n3_a = uint(w3_pk_shape[0]);
    \\const uint tg0 = (n0_a + 7u) >> 3u;
    \\const uint tg1 = tg0 + ((n1_a + 7u) >> 3u);
    \\const uint tg2 = tg1 + ((n2_a + 7u) >> 3u);
    \\const uint tg3 = tg2 + ((n3_a + 7u) >> 3u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg3) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else if (tgx < tg2) { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\else                { w_pk = w3_pk; w_sc = w3_sc; w_off = w3_off; y_out = y3; N = n3_a; local_tgx = tgx - tg2; }
    \\
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (local_tgx * 4u + sg) * 2u;
    \\if (n0 >= N) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint n1 = min(n0 + 1u, N - 1u);
    \\const device uint* r0 = (const device uint*)(w_pk + (size_t)n0 * k_half);
    \\const device uint* r1 = (const device uint*)(w_pk + (size_t)n1 * k_half);
    \\const device half* sc0 = w_sc + (size_t)n0 * KG;
    \\const device half* sc1 = w_sc + (size_t)n1 * KG;
    \\const device half* of0 = w_off + (size_t)n0 * KG;
    \\const device half* of1 = w_off + (size_t)n1 * KG;
    \\const device T* xr = x + (size_t)row * K;
    \\
    \\float a0 = 0.0f, a1 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + lane * 8u;
    \\  const uint4 raw = *(const device uint4*)(xr + k_off);
    \\  const vec<T, 4> h0 = as_type<vec<T, 4>>(raw.xy);
    \\  const vec<T, 4> h1 = as_type<vec<T, 4>>(raw.zw);
    \\  const float4 f0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
    \\  const float4 f1 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
    \\  const float xs_l = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    \\  const uint idx = g * 32u + lane;
    \\  {
    \\    const uint pk = r0[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a0 = fma(fma(float(of0[g]), xs_l, d), float(sc0[g]), a0);
    \\  }
    \\  {
    \\    const uint pk = r1[idx];
    \\    const float d = dot(f0, qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu))) +
    \\                    dot(f1, qad_unpack_u4x4_f4(ushort(pk >> 16u)));
    \\    a1 = fma(fma(float(of1[g]), xs_l, d), float(sc1[g]), a1);
    \\  }
    \\}
    \\const float s0 = simd_sum(a0);
    \\const float s1 = simd_sum(a1);
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  sushi_fc_st(y_out, y_off + n0, s0, OT_DT);
    \\  if (n0 + 1u < N) sushi_fc_st(y_out, y_off + n0 + 1u, s1, OT_DT);
    \\}
;

// ── 3. Strict W4A8 M=1 (and multi-row non-NAX) GEMV NR=4 (0 B TG, 0 barriers) ──

pub const GEMV_W4A8_M1_NR4_SOURCE: [:0]const u8 =
    \\const uint M = uint(M_size);
    \\const uint K = uint(xq_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (n0 >= N || row >= M) return;
    \\
    \\const size_t k_half = K >> 1u;
    \\const uint r0 = n0;
    \\const uint r1 = min(n0 + 1u, N - 1u);
    \\const uint r2 = min(n0 + 2u, N - 1u);
    \\const uint r3 = min(n0 + 3u, N - 1u);
    \\const device uint* w0 = (const device uint*)(w_pk + (size_t)r0 * k_half);
    \\const device uint* w1 = (const device uint*)(w_pk + (size_t)r1 * k_half);
    \\const device uint* w2 = (const device uint*)(w_pk + (size_t)r2 * k_half);
    \\const device uint* w3 = (const device uint*)(w_pk + (size_t)r3 * k_half);
    \\const device int8_t* xqr = xq + (size_t)row * K;
    \\
    \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint2 xraw = *(const device uint2*)(xqr + g * 256u + lane * 8u);
    \\  const char4 x0 = as_type<char4>(xraw.x);
    \\  const char4 x1 = as_type<char4>(xraw.y);
    \\  const float xs_l = float(int(x0.x) + int(x0.y) + int(x0.z) + int(x0.w) +
    \\                           int(x1.x) + int(x1.y) + int(x1.z) + int(x1.w));
    \\  const uint idx = g * 32u + lane;
    \\  auto dot8 = [&](uint pk) __attribute__((always_inline)) -> float {
    \\    const char4 q0 = qad_unpack_u4x4_to_c4(ushort(pk & 0xFFFFu));
    \\    const char4 q1 = qad_unpack_u4x4_to_c4(ushort(pk >> 16u));
    \\    const int d = int(q0.x)*int(x0.x) + int(q0.y)*int(x0.y) + int(q0.z)*int(x0.z) + int(q0.w)*int(x0.w) +
    \\                  int(q1.x)*int(x1.x) + int(q1.y)*int(x1.y) + int(q1.z)*int(x1.z) + int(q1.w)*int(x1.w);
    \\    return float(d);
    \\  };
    \\  a0 = fma(fma(float(w_off[(size_t)r0 * KG + g]), xs_l, dot8(w0[idx])), float(w_sc[(size_t)r0 * KG + g]), a0);
    \\  a1 = fma(fma(float(w_off[(size_t)r1 * KG + g]), xs_l, dot8(w1[idx])), float(w_sc[(size_t)r1 * KG + g]), a1);
    \\  a2 = fma(fma(float(w_off[(size_t)r2 * KG + g]), xs_l, dot8(w2[idx])), float(w_sc[(size_t)r2 * KG + g]), a2);
    \\  a3 = fma(fma(float(w_off[(size_t)r3 * KG + g]), xs_l, dot8(w3[idx])), float(w_sc[(size_t)r3 * KG + g]), a3);
    \\}
    \\const float ts = float(xs[row]);
    \\const float y0 = simd_sum(a0) * ts;
    \\const float y1 = simd_sum(a1) * ts;
    \\const float y2 = simd_sum(a2) * ts;
    \\const float y3 = simd_sum(a3) * ts;
    \\if (lane == 0u) {
    \\  const size_t y_off = (size_t)row * N;
    \\  if (n0 + 0u < N) sushi_fc_st(y, y_off + n0 + 0u, y0, OT_DT);
    \\  if (n0 + 1u < N) sushi_fc_st(y, y_off + n0 + 1u, y1, OT_DT);
    \\  if (n0 + 2u < N) sushi_fc_st(y, y_off + n0 + 2u, y2, OT_DT);
    \\  if (n0 + 3u < N) sushi_fc_st(y, y_off + n0 + 3u, y3, OT_DT);
    \\}
;

// ── 4. M=2..32 NAX-KPar W4A16 (4-SG, BM=16, BN=32, 4 KiB TG, hoisted fma dequant) ──

const NAX_KPAR_F16_BN32_BODY: [:0]const u8 =
    \\const uint m_live = min(16u, M - m_block);
    \\const uint last_row = M - 1u;
    \\
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto right = op.template get_right_input_cooperative_tensor<T, T, float>();
    \\auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint s = 0u; s < d.get_capacity(); ++s) d[s] = 0.0f;
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const size_t xr0 = (size_t)min(m_base + uint(origin.y), last_row) * K + uint(origin.x);
    \\const size_t xr1 = (size_t)min(m_base + uint(origin.y) + 8u, last_row) * K + uint(origin.x);
    \\const size_t k_half = K >> 1u;
    \\const uint k_u16_off = uint(origin.x) >> 2u;
    \\const uint gn[4] = {
    \\  min(n0 + uint(origin.y) + 0u, N - 1u),
    \\  min(n0 + uint(origin.y) + 8u, N - 1u),
    \\  min(n0 + uint(origin.y) + 16u, N - 1u),
    \\  min(n0 + uint(origin.y) + 24u, N - 1u)
    \\};
    \\
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  float sv[4], sov[4];
    \\  #pragma clang loop unroll(full)
    \\  for (uint r = 0u; r < 4u; ++r) {
    \\    const size_t go = (size_t)gn[r] * KG + g;
    \\    sv[r] = float(w_sc[go]);
    \\    sov[r] = float(w_off[go]) * sv[r];
    \\  }
    \\  const uint g_k = g * 256u;
    \\  const uint g_u16 = g * 64u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; ++u) {
    \\    const uint sub = sg + u * 4u;
    \\    const uint wb = g_u16 + sub * 8u + k_u16_off;
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0u; r < 4u; ++r) {
    \\      const device ushort* wp = (const device ushort*)(w_pk + (size_t)gn[r] * k_half);
    \\      const vec<T, 4> vlo = qad_dequant4_fma<T>(wp[wb], sv[r], sov[r]);
    \\      const vec<T, 4> vhi = qad_dequant4_fma<T>(wp[wb + 4u], sv[r], sov[r]);
    \\      right[r * 4u + 0u] = vlo[0]; right[r * 4u + 1u] = vlo[1]; right[r * 4u + 2u] = vlo[2]; right[r * 4u + 3u] = vlo[3];
    \\      right[16u + r * 4u + 0u] = vhi[0]; right[16u + r * 4u + 1u] = vhi[1]; right[16u + r * 4u + 2u] = vhi[2]; right[16u + r * 4u + 3u] = vhi[3];
    \\    }
    \\    const uint kbase = g_k + sub * 32u;
    \\    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + xr0 + kbase);
    \\    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x + xr1 + kbase);
    \\    const vec<T, 4> a2 = *(const device vec<T, 4>*)(x + xr0 + kbase + 16u);
    \\    const vec<T, 4> a3 = *(const device vec<T, 4>*)(x + xr1 + kbase + 16u);
    \\    left[0] = a0[0]; left[1] = a0[1]; left[2] = a0[2]; left[3] = a0[3];
    \\    left[4] = a1[0]; left[5] = a1[1]; left[6] = a1[2]; left[7] = a1[3];
    \\    left[8] = a2[0]; left[9] = a2[1]; left[10] = a2[2]; left[11] = a2[3];
    \\    left[12] = a3[0]; left[13] = a3[1]; left[14] = a3[2]; left[15] = a3[3];
    \\    op.run(left, right, d);
    \\  }
    \\}
    \\
    \\const uint sbase = lane;
    \\if (sg >= 2u) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 0u; j < 4u; ++j)
    \\    scratch[(sg - 2u) * 128u + j * 32u + sbase] = float4(d[4u * j], d[4u * j + 1u], d[4u * j + 2u], d[4u * j + 3u]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg < 2u) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 0u; j < 4u; ++j) {
    \\    const float4 v = scratch[sg * 128u + j * 32u + sbase];
    \\    d[4u * j] += v.x; d[4u * j + 1u] += v.y; d[4u * j + 2u] += v.z; d[4u * j + 3u] += v.w;
    \\  }
    \\  if (sg == 1u) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j)
    \\      scratch[128u + j * 32u + sbase] = float4(d[4u * j], d[4u * j + 1u], d[4u * j + 2u], d[4u * j + 3u]);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 0u; j < 4u; ++j) {
    \\    const float4 v = scratch[128u + j * 32u + sbase];
    \\    d[4u * j] += v.x; d[4u * j + 1u] += v.y; d[4u * j + 2u] += v.z; d[4u * j + 3u] += v.w;
    \\  }
    \\  const size_t o0_off = (size_t)(m_base + uint(origin.y)) * N;
    \\  const size_t o1_off = o0_off + 8u * (size_t)N;
    \\  const bool l0 = uint(origin.y) < m_live;
    \\  const bool l1 = uint(origin.y) + 8u < m_live;
    \\  #pragma clang loop unroll(full)
    \\  for (uint ct = 0u; ct < 2u; ++ct) {
    \\    const uint col0 = n0 + ct * 16u + uint(origin.x);
    \\    if (l0) qad_st4(y_out, o0_off, col0, N, float4(d[ct * 8u], d[ct * 8u + 1u], d[ct * 8u + 2u], d[ct * 8u + 3u]), OT_DT);
    \\    if (l1) qad_st4(y_out, o1_off, col0, N, float4(d[ct * 8u + 4u], d[ct * 8u + 5u], d[ct * 8u + 6u], d[ct * 8u + 7u]), OT_DT);
    \\  }
    \\}
;

pub const NAX_KPAR_F16_BN32_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[256];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 32u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m_block >= M) return;
    \\const uint m_base = m_block;
    \\device uint8_t* y_out = y;
    \\
++ NAX_KPAR_F16_BN32_BODY;

pub const NAX_KPAR_F16_BN32_SHARED2_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[256];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint tg0 = (n0_a + 31u) >> 5u;
    \\const uint tg1 = tg0 + ((n1_a + 31u) >> 5u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg1) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0) { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else           { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 32u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN32_BODY;

pub const NAX_KPAR_F16_BN32_SHARED3_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[256];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint tg0 = (n0_a + 31u) >> 5u;
    \\const uint tg1 = tg0 + ((n1_a + 31u) >> 5u);
    \\const uint tg2 = tg1 + ((n2_a + 31u) >> 5u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg2) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else                { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 32u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN32_BODY;

// ── 4b. M=2..8 (and small-N M<=32) NAX-KPar W4A16 BN=16 (4-SG, 2 KiB TG, ~54 GPR < 64 cliff!) ──

const NAX_KPAR_F16_BN16_BODY: [:0]const u8 =
    \\const uint m_live = min(16u, M - m_block);
    \\const uint last_row = M - 1u;
    \\
    \\constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto right = op.template get_right_input_cooperative_tensor<T, T, float>();
    \\auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint s = 0u; s < d.get_capacity(); ++s) d[s] = 0.0f;
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const size_t xr0 = (size_t)min(m_base + uint(origin.y), last_row) * K + uint(origin.x);
    \\const size_t xr1 = (size_t)min(m_base + uint(origin.y) + 8u, last_row) * K + uint(origin.x);
    \\const size_t k_half = K >> 1u;
    \\const uint k_u16_off = uint(origin.x) >> 2u;
    \\const uint gn0 = min(n0 + uint(origin.y) + 0u, N - 1u);
    \\const uint gn1 = min(n0 + uint(origin.y) + 8u, N - 1u);
    \\const device ushort* wp0 = (const device ushort*)(w_pk + (size_t)gn0 * k_half);
    \\const device ushort* wp1 = (const device ushort*)(w_pk + (size_t)gn1 * k_half);
    \\const device half* sc0 = w_sc + (size_t)gn0 * KG;
    \\const device half* sc1 = w_sc + (size_t)gn1 * KG;
    \\const device half* of0 = w_off + (size_t)gn0 * KG;
    \\const device half* of1 = w_off + (size_t)gn1 * KG;
    \\
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const float sv0 = float(sc0[g]), sov0 = float(of0[g]) * sv0;
    \\  const float sv1 = float(sc1[g]), sov1 = float(of1[g]) * sv1;
    \\  const uint g_k = g * 256u;
    \\  const uint g_u16 = g * 64u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; ++u) {
    \\    const uint sub = sg + u * 4u;
    \\    const uint wb = g_u16 + sub * 8u + k_u16_off;
    \\    const vec<T, 4> vlo0 = qad_dequant4_fma<T>(wp0[wb], sv0, sov0);
    \\    const vec<T, 4> vhi0 = qad_dequant4_fma<T>(wp0[wb + 4u], sv0, sov0);
    \\    const vec<T, 4> vlo1 = qad_dequant4_fma<T>(wp1[wb], sv1, sov1);
    \\    const vec<T, 4> vhi1 = qad_dequant4_fma<T>(wp1[wb + 4u], sv1, sov1);
    \\    right[0] = vlo0[0]; right[1] = vlo0[1]; right[2] = vlo0[2]; right[3] = vlo0[3];
    \\    right[4] = vlo1[0]; right[5] = vlo1[1]; right[6] = vlo1[2]; right[7] = vlo1[3];
    \\    right[8] = vhi0[0]; right[9] = vhi0[1]; right[10] = vhi0[2]; right[11] = vhi0[3];
    \\    right[12] = vhi1[0]; right[13] = vhi1[1]; right[14] = vhi1[2]; right[15] = vhi1[3];
    \\    const uint kbase = g_k + sub * 32u;
    \\    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + xr0 + kbase);
    \\    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x + xr1 + kbase);
    \\    const vec<T, 4> a2 = *(const device vec<T, 4>*)(x + xr0 + kbase + 16u);
    \\    const vec<T, 4> a3 = *(const device vec<T, 4>*)(x + xr1 + kbase + 16u);
    \\    left[0] = a0[0]; left[1] = a0[1]; left[2] = a0[2]; left[3] = a0[3];
    \\    left[4] = a1[0]; left[5] = a1[1]; left[6] = a1[2]; left[7] = a1[3];
    \\    left[8] = a2[0]; left[9] = a2[1]; left[10] = a2[2]; left[11] = a2[3];
    \\    left[12] = a3[0]; left[13] = a3[1]; left[14] = a3[2]; left[15] = a3[3];
    \\    op.run(left, right, d);
    \\  }
    \\}
    \\
    \\const uint sbase = lane;
    \\if (sg >= 2u) {
    \\  scratch[(sg - 2u) * 64u + sbase] = float4(d[0], d[1], d[2], d[3]);
    \\  scratch[(sg - 2u) * 64u + 32u + sbase] = float4(d[4], d[5], d[6], d[7]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg < 2u) {
    \\  const float4 v0 = scratch[sg * 64u + sbase];
    \\  const float4 v1 = scratch[sg * 64u + 32u + sbase];
    \\  d[0] += v0.x; d[1] += v0.y; d[2] += v0.z; d[3] += v0.w;
    \\  d[4] += v1.x; d[5] += v1.y; d[6] += v1.z; d[7] += v1.w;
    \\  if (sg == 1u) {
    \\    scratch[64u + sbase] = float4(d[0], d[1], d[2], d[3]);
    \\    scratch[96u + sbase] = float4(d[4], d[5], d[6], d[7]);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float4 v0 = scratch[64u + sbase];
    \\  const float4 v1 = scratch[96u + sbase];
    \\  d[0] += v0.x; d[1] += v0.y; d[2] += v0.z; d[3] += v0.w;
    \\  d[4] += v1.x; d[5] += v1.y; d[6] += v1.z; d[7] += v1.w;
    \\  const size_t o0_off = (size_t)(m_base + uint(origin.y)) * N;
    \\  const size_t o1_off = o0_off + 8u * (size_t)N;
    \\  const uint col0 = n0 + uint(origin.x);
    \\  if (uint(origin.y) < m_live) qad_st4(y_out, o0_off, col0, N, float4(d[0], d[1], d[2], d[3]), OT_DT);
    \\  if (uint(origin.y) + 8u < m_live) qad_st4(y_out, o1_off, col0, N, float4(d[4], d[5], d[6], d[7]), OT_DT);
    \\}
;

pub const NAX_KPAR_F16_BN16_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[128];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m_block >= M) return;
    \\const uint m_base = m_block;
    \\device uint8_t* y_out = y;
    \\
++ NAX_KPAR_F16_BN16_BODY;

pub const NAX_KPAR_F16_BN16_SHARED2_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[128];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg1) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0) { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else           { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN16_BODY;

pub const NAX_KPAR_F16_BN16_SHARED3_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[128];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg2) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else                { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN16_BODY;

pub const NAX_KPAR_F16_BN16_SHARED4_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[128];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint n3_a = uint(w3_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tg3 = tg2 + ((n3_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg3) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else if (tgx < tg2) { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\else                { w_pk = w3_pk; w_sc = w3_sc; w_off = w3_off; y_out = y3; N = n3_a; local_tgx = tgx - tg2; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN16_BODY;

pub const NAX_KPAR_F16_BN16_SWIGLU_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[256];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(wg_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m_block >= M) return;
    \\const uint m_base = m_block;
    \\const uint m_live = min(16u, M - m_block);
    \\const uint last_row = M - 1u;
    \\
    \\constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto right = op.template get_right_input_cooperative_tensor<T, T, float>();
    \\auto dg = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\auto du = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint s = 0u; s < dg.get_capacity(); ++s) { dg[s] = 0.0f; du[s] = 0.0f; }
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const size_t xr0 = (size_t)min(m_base + uint(origin.y), last_row) * K + uint(origin.x);
    \\const size_t xr1 = (size_t)min(m_base + uint(origin.y) + 8u, last_row) * K + uint(origin.x);
    \\const size_t k_half = K >> 1u;
    \\const uint k_u16_off = uint(origin.x) >> 2u;
    \\const uint gn0 = min(n0 + uint(origin.y) + 0u, N - 1u);
    \\const uint gn1 = min(n0 + uint(origin.y) + 8u, N - 1u);
    \\const device ushort* gwp0 = (const device ushort*)(wg_pk + (size_t)gn0 * k_half);
    \\const device ushort* gwp1 = (const device ushort*)(wg_pk + (size_t)gn1 * k_half);
    \\const device half* gsc0 = wg_sc + (size_t)gn0 * KG;
    \\const device half* gsc1 = wg_sc + (size_t)gn1 * KG;
    \\const device half* gof0 = wg_off + (size_t)gn0 * KG;
    \\const device half* gof1 = wg_off + (size_t)gn1 * KG;
    \\const device ushort* uwp0 = (const device ushort*)(wu_pk + (size_t)gn0 * k_half);
    \\const device ushort* uwp1 = (const device ushort*)(wu_pk + (size_t)gn1 * k_half);
    \\const device half* usc0 = wu_sc + (size_t)gn0 * KG;
    \\const device half* usc1 = wu_sc + (size_t)gn1 * KG;
    \\const device half* uof0 = wu_off + (size_t)gn0 * KG;
    \\const device half* uof1 = wu_off + (size_t)gn1 * KG;
    \\
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const float gs0 = float(gsc0[g]), gso0 = float(gof0[g]) * gs0;
    \\  const float gs1 = float(gsc1[g]), gso1 = float(gof1[g]) * gs1;
    \\  const float us0 = float(usc0[g]), uso0 = float(uof0[g]) * us0;
    \\  const float us1 = float(usc1[g]), uso1 = float(uof1[g]) * us1;
    \\  const uint g_k = g * 256u;
    \\  const uint g_u16 = g * 64u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; ++u) {
    \\    const uint sub = sg + u * 4u;
    \\    const uint kbase = g_k + sub * 32u;
    \\    const vec<T, 4> a0 = *(const device vec<T, 4>*)(x + xr0 + kbase);
    \\    const vec<T, 4> a1 = *(const device vec<T, 4>*)(x + xr1 + kbase);
    \\    const vec<T, 4> a2 = *(const device vec<T, 4>*)(x + xr0 + kbase + 16u);
    \\    const vec<T, 4> a3 = *(const device vec<T, 4>*)(x + xr1 + kbase + 16u);
    \\    left[0] = a0[0]; left[1] = a0[1]; left[2] = a0[2]; left[3] = a0[3];
    \\    left[4] = a1[0]; left[5] = a1[1]; left[6] = a1[2]; left[7] = a1[3];
    \\    left[8] = a2[0]; left[9] = a2[1]; left[10] = a2[2]; left[11] = a2[3];
    \\    left[12] = a3[0]; left[13] = a3[1]; left[14] = a3[2]; left[15] = a3[3];
    \\    const uint wb = g_u16 + sub * 8u + k_u16_off;
    \\    {
    \\      const vec<T, 4> vlo0 = qad_dequant4_fma<T>(gwp0[wb], gs0, gso0);
    \\      const vec<T, 4> vhi0 = qad_dequant4_fma<T>(gwp0[wb + 4u], gs0, gso0);
    \\      const vec<T, 4> vlo1 = qad_dequant4_fma<T>(gwp1[wb], gs1, gso1);
    \\      const vec<T, 4> vhi1 = qad_dequant4_fma<T>(gwp1[wb + 4u], gs1, gso1);
    \\      right[0] = vlo0[0]; right[1] = vlo0[1]; right[2] = vlo0[2]; right[3] = vlo0[3];
    \\      right[4] = vlo1[0]; right[5] = vlo1[1]; right[6] = vlo1[2]; right[7] = vlo1[3];
    \\      right[8] = vhi0[0]; right[9] = vhi0[1]; right[10] = vhi0[2]; right[11] = vhi0[3];
    \\      right[12] = vhi1[0]; right[13] = vhi1[1]; right[14] = vhi1[2]; right[15] = vhi1[3];
    \\      op.run(left, right, dg);
    \\    }
    \\    {
    \\      const vec<T, 4> vlo0 = qad_dequant4_fma<T>(uwp0[wb], us0, uso0);
    \\      const vec<T, 4> vhi0 = qad_dequant4_fma<T>(uwp0[wb + 4u], us0, uso0);
    \\      const vec<T, 4> vlo1 = qad_dequant4_fma<T>(uwp1[wb], us1, uso1);
    \\      const vec<T, 4> vhi1 = qad_dequant4_fma<T>(uwp1[wb + 4u], us1, uso1);
    \\      right[0] = vlo0[0]; right[1] = vlo0[1]; right[2] = vlo0[2]; right[3] = vlo0[3];
    \\      right[4] = vlo1[0]; right[5] = vlo1[1]; right[6] = vlo1[2]; right[7] = vlo1[3];
    \\      right[8] = vhi0[0]; right[9] = vhi0[1]; right[10] = vhi0[2]; right[11] = vhi0[3];
    \\      right[12] = vhi1[0]; right[13] = vhi1[1]; right[14] = vhi1[2]; right[15] = vhi1[3];
    \\      op.run(left, right, du);
    \\    }
    \\  }
    \\}
    \\
    \\const uint sbase = lane;
    \\if (sg >= 2u) {
    \\  scratch[(sg - 2u) * 128u + 0u + sbase] = float4(dg[0], dg[1], dg[2], dg[3]);
    \\  scratch[(sg - 2u) * 128u + 32u + sbase] = float4(dg[4], dg[5], dg[6], dg[7]);
    \\  scratch[(sg - 2u) * 128u + 64u + sbase] = float4(du[0], du[1], du[2], du[3]);
    \\  scratch[(sg - 2u) * 128u + 96u + sbase] = float4(du[4], du[5], du[6], du[7]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg < 2u) {
    \\  const float4 vg0 = scratch[sg * 128u + 0u + sbase];
    \\  const float4 vg1 = scratch[sg * 128u + 32u + sbase];
    \\  const float4 vu0 = scratch[sg * 128u + 64u + sbase];
    \\  const float4 vu1 = scratch[sg * 128u + 96u + sbase];
    \\  dg[0] += vg0.x; dg[1] += vg0.y; dg[2] += vg0.z; dg[3] += vg0.w;
    \\  dg[4] += vg1.x; dg[5] += vg1.y; dg[6] += vg1.z; dg[7] += vg1.w;
    \\  du[0] += vu0.x; du[1] += vu0.y; du[2] += vu0.z; du[3] += vu0.w;
    \\  du[4] += vu1.x; du[5] += vu1.y; du[6] += vu1.z; du[7] += vu1.w;
    \\  if (sg == 1u) {
    \\    scratch[128u + 0u + sbase] = float4(dg[0], dg[1], dg[2], dg[3]);
    \\    scratch[128u + 32u + sbase] = float4(dg[4], dg[5], dg[6], dg[7]);
    \\    scratch[128u + 64u + sbase] = float4(du[0], du[1], du[2], du[3]);
    \\    scratch[128u + 96u + sbase] = float4(du[4], du[5], du[6], du[7]);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float4 vg0 = scratch[128u + 0u + sbase];
    \\  const float4 vg1 = scratch[128u + 32u + sbase];
    \\  const float4 vu0 = scratch[128u + 64u + sbase];
    \\  const float4 vu1 = scratch[128u + 96u + sbase];
    \\  dg[0] += vg0.x; dg[1] += vg0.y; dg[2] += vg0.z; dg[3] += vg0.w;
    \\  dg[4] += vg1.x; dg[5] += vg1.y; dg[6] += vg1.z; dg[7] += vg1.w;
    \\  du[0] += vu0.x; du[1] += vu0.y; du[2] += vu0.z; du[3] += vu0.w;
    \\  du[4] += vu1.x; du[5] += vu1.y; du[6] += vu1.z; du[7] += vu1.w;
    \\  const size_t o0_off = (size_t)(m_base + uint(origin.y)) * N;
    \\  const size_t o1_off = o0_off + 8u * (size_t)N;
    \\  const uint col0 = n0 + uint(origin.x);
    \\  if (uint(origin.y) < m_live) {
    \\    const float4 gv = float4(dg[0], dg[1], dg[2], dg[3]);
    \\    const float4 uv = float4(du[0], du[1], du[2], du[3]);
    \\    qad_st4(y, o0_off, col0, N, (gv / (1.0f + precise::exp(-gv))) * uv, OT_DT);
    \\  }
    \\  if (uint(origin.y) + 8u < m_live) {
    \\    const float4 gv = float4(dg[4], dg[5], dg[6], dg[7]);
    \\    const float4 uv = float4(du[4], du[5], du[6], du[7]);
    \\    qad_st4(y, o1_off, col0, N, (gv / (1.0f + precise::exp(-gv))) * uv, OT_DT);
    \\  }
    \\}
;

pub const NAX_KPAR_F16_BN32_SHARED4_SOURCE: [:0]const u8 =
    \\threadgroup float4 scratch[256];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (m_block >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint n3_a = uint(w3_pk_shape[0]);
    \\const uint tg0 = (n0_a + 31u) >> 5u;
    \\const uint tg1 = tg0 + ((n1_a + 31u) >> 5u);
    \\const uint tg2 = tg1 + ((n2_a + 31u) >> 5u);
    \\const uint tg3 = tg2 + ((n3_a + 31u) >> 5u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg3) return;
    \\
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else if (tgx < tg2) { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\else                { w_pk = w3_pk; w_sc = w3_sc; w_off = w3_off; y_out = y3; N = n3_a; local_tgx = tgx - tg2; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 32u;
    \\if (n0 >= N) return;
    \\const uint m_base = m_block;
    \\
++ NAX_KPAR_F16_BN32_BODY;

// ── 5. M=2..32 NAX-KPar W4A8 (int8 x int8 -> int32, 4-SG, BM=16, BN=32, 4 KiB TG, single op_acc) ──

pub const NAX_KPAR_I8_BN32_SOURCE: [:0]const u8 =
    \\constexpr uint BN = 32u;
    \\const uint M = uint(M_size);
    \\const uint RPAD = uint(xq_shape[0]);
    \\const uint K = uint(xq_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * BN;
    \\const uint m_block = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m_block >= M) return;
    \\
    \\const uint m_live = min(16u, M - m_block);
    \\const uint last_row = M - 1u;
    \\
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\using ext_a = extents<int, 32, 16>;
    \\using at_t = tensor<device int8_t, ext_a, tensor_inline>;
    \\auto right = op_acc.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\auto ct = op_acc.get_destination_cooperative_tensor<at_t, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const uint r0_idx = min(m_block + uint(origin.y), last_row);
    \\const uint r1_idx = min(m_block + uint(origin.y) + 8u, last_row);
    \\const device int8_t* xq_base = xq + (size_t)min(m_block, RPAD - 16u) * K;
    \\
    \\auto o0 = right.get_multidimensional_index(short(0));
    \\auto o1 = right.get_multidimensional_index(short(1));
    \\const bool k_is_dim0 = (o1[0] != o0[0]);
    \\const size_t k_half = K >> 1u;
    \\
    \\const uint c_col0 = n0 + uint(origin.x);
    \\const uint c_col1 = c_col0 + 16u;
    \\float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    \\
    \\#pragma clang loop unroll(disable)
    \\for (uint g = sg; g < KG; g += 4u) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0u; i < 16u; ++i) ct[i] = 0;
    \\  const uint g_k = g * 256u;
    \\  const uint g_u16 = g * 64u;
    \\  #pragma clang loop unroll(disable)
    \\  for (uint sub = 0u; sub < 8u; ++sub) {
    \\    const uint wbase = g_u16 + sub * 8u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint ci = 0u; ci < 8u; ++ci) {
    \\      auto z = right.get_multidimensional_index(short(ci * 4u));
    \\      const uint rn = min(n0 + uint(k_is_dim0 ? z[1] : z[0]), N - 1u);
    \\      const uint koff = uint(k_is_dim0 ? z[0] : z[1]) >> 2u;
    \\      const device ushort* wp = (const device ushort*)(w_pk + (size_t)rn * k_half);
    \\      const char4 q4 = qad_unpack_u4x4_to_c4(wp[wbase + koff]);
    \\      right[ci * 4u + 0u] = q4.x;
    \\      right[ci * 4u + 1u] = q4.y;
    \\      right[ci * 4u + 2u] = q4.z;
    \\      right[ci * 4u + 3u] = q4.w;
    \\    }
    \\    at_t tA((device int8_t*)(xq_base + g_k + sub * 32u), ext_a(), array<int, 2>{1, int(K)});
    \\    op_acc.run(tA, right, ct);
    \\  }
    \\  const float xs0 = xsum[(size_t)r0_idx * KG + g];
    \\  const float xs1 = xsum[(size_t)r1_idx * KG + g];
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 0u; j < 4u; ++j) {
    \\    const size_t go_a = (size_t)min(c_col0 + j, N - 1u) * KG + g;
    \\    const float sa = float(w_sc[go_a]), oa = float(w_off[go_a]);
    \\    a0[j] = fma(fma(oa, xs0, float(ct[j])), sa, a0[j]);
    \\    a1[j] = fma(fma(oa, xs1, float(ct[4u + j])), sa, a1[j]);
    \\    const size_t go_b = (size_t)min(c_col1 + j, N - 1u) * KG + g;
    \\    const float sb = float(w_sc[go_b]), ob = float(w_off[go_b]);
    \\    a2[j] = fma(fma(ob, xs0, float(ct[8u + j])), sb, a2[j]);
    \\    a3[j] = fma(fma(ob, xs1, float(ct[12u + j])), sb, a3[j]);
    \\  }
    \\}
    \\
    \\threadgroup float4 scratch[256];
    \\const uint sbase = lane;
    \\if (sg >= 2u) {
    \\  scratch[(sg - 2u) * 128u + sbase] = a0;
    \\  scratch[(sg - 2u) * 128u + 32u + sbase] = a1;
    \\  scratch[(sg - 2u) * 128u + 64u + sbase] = a2;
    \\  scratch[(sg - 2u) * 128u + 96u + sbase] = a3;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg < 2u) {
    \\  a0 += scratch[sg * 128u + sbase];
    \\  a1 += scratch[sg * 128u + 32u + sbase];
    \\  a2 += scratch[sg * 128u + 64u + sbase];
    \\  a3 += scratch[sg * 128u + 96u + sbase];
    \\  if (sg == 1u) {
    \\    scratch[128u + sbase] = a0;
    \\    scratch[128u + 32u + sbase] = a1;
    \\    scratch[128u + 64u + sbase] = a2;
    \\    scratch[128u + 96u + sbase] = a3;
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  a0 += scratch[128u + sbase];
    \\  a1 += scratch[128u + 32u + sbase];
    \\  a2 += scratch[128u + 64u + sbase];
    \\  a3 += scratch[128u + 96u + sbase];
    \\  const float tok_s0 = float(xs[r0_idx]);
    \\  const float tok_s1 = float(xs[r1_idx]);
    \\  const size_t y0 = (size_t)(m_block + uint(origin.y)) * N;
    \\  const size_t y1 = y0 + 8u * (size_t)N;
    \\  const bool l0 = uint(origin.y) < m_live;
    \\  const bool l1 = uint(origin.y) + 8u < m_live;
    \\  if (l0) qad_st4(y, y0, c_col0, N, a0 * tok_s0, OT_DT);
    \\  if (l1) qad_st4(y, y1, c_col0, N, a1 * tok_s1, OT_DT);
    \\  if (l0) qad_st4(y, y0, c_col1, N, a2 * tok_s0, OT_DT);
    \\  if (l1) qad_st4(y, y1, c_col1, N, a3 * tok_s1, OT_DT);
    \\}
;

// ── 6. M>=32 NAX W4A8 Prefill (BM=128, BN=64, BK=32, 8 SGs of 16x64x32, 4-sub uint4 16B eager unpack, adaptive SW=4/8/12, 2 barriers/group, 16,896 B TG) ──

pub const PREFILL_W4A8_64X64_16X64_SOURCE: [:0]const u8 =
    \\constexpr uint BM = 128u, BN = 64u, BKP = 32u;
    \\const uint M = uint(M_size);
    \\const uint RPAD = uint(xq_shape[0]);
    \\const uint K = uint(xq_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint SW = (N <= 4096u) ? 12u : ((N <= 8192u) ? 8u : 4u);
    \\const uint bid = threadgroup_position_in_grid.y * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    \\const uint group_id = bid / (SW * threadgroups_per_grid.y);
    \\const uint first_x = group_id * SW;
    \\const uint gs_x = min(threadgroups_per_grid.x - first_x, SW);
    \\const uint in_grp = bid % (SW * threadgroups_per_grid.y);
    \\const uint y_col = (first_x + (in_grp % gs_x)) * BN;
    \\const uint y_row = (in_grp / gs_x) * BM;
    \\if (y_row >= M || y_col >= N) return;
    \\
    \\threadgroup uint4 ws_raw[8u * BN * (BKP / 16u)];
    \\threadgroup int8_t* Ws = (threadgroup int8_t*)ws_raw;
    \\threadgroup half Sb[2u * BN] __attribute__((aligned(16)));
    \\threadgroup half Ob[2u * BN] __attribute__((aligned(16)));
    \\
    \\const uint wr = tid >> 2u;
    \\const uint sub_off = tid & 3u;
    \\const uint wn = min(y_col + wr, N - 1u);
    \\const device uint4* w_src = (const device uint4*)(w_pk + (size_t)wn * (K >> 1u)) + sub_off;
    \\const device half* sc_src = w_sc + (size_t)wn * KG;
    \\const device half* off_src = w_off + (size_t)wn * KG;
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const uint row0 = y_row + sg * 16u;
    \\const uint rows = (row0 < M) ? min(16u, M - row0) : 0u;
    \\const uint r0 = min(row0 + uint(origin.y), RPAD - 1u);
    \\const uint r1 = min(row0 + uint(origin.y) + 8u, RPAD - 1u);
    \\const device int8_t* xq_base = xq + (size_t)min(row0, RPAD - 16u) * K;
    \\const device float* xsum0 = xsum + (size_t)r0 * KG;
    \\const device float* xsum1 = xsum + (size_t)r1 * KG;
    \\
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\using ext_a = extents<int, 32, 16>;
    \\using ext_b = extents<int, 32, 64>;
    \\using at_t = tensor<device int8_t, ext_a, tensor_inline>;
    \\using bt_t = tensor<threadgroup int8_t, ext_b, tensor_inline>;
    \\auto ct = op_mul.get_destination_cooperative_tensor<at_t, bt_t, int32_t>();
    \\
    \\float4 d0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    \\float4 d1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    \\
    \\{
    \\  const uint4 raw = w_src[0];
    \\  const uint2 a0 = qad_unpack_u4x8_to_i8x8(raw.x);
    \\  const uint2 a1 = qad_unpack_u4x8_to_i8x8(raw.y);
    \\  const uint2 a2 = qad_unpack_u4x8_to_i8x8(raw.z);
    \\  const uint2 a3 = qad_unpack_u4x8_to_i8x8(raw.w);
    \\  threadgroup uint4* dst = (threadgroup uint4*)(Ws + sub_off * (BN * BKP) + wr * BKP);
    \\  dst[0] = uint4(a0.x, a0.y, a1.x, a1.y);
    \\  dst[1] = uint4(a2.x, a2.y, a3.x, a3.y);
    \\  if (sub_off == 0u) {
    \\    Sb[wr] = sc_src[0];
    \\    Ob[wr] = off_src[0];
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint g_k = g * 256u;
    \\  const uint g_u4 = g * 8u;
    \\  const bool more_g = (g + 1u) < KG;
    \\  const uint sb_cur = (g & 1u) * BN;
    \\  const uint sb_nxt = ((g + 1u) & 1u) * BN;
    \\  #pragma clang loop unroll(full)
    \\  for (uint half_g = 0u; half_g < 2u; ++half_g) {
    \\    const bool more = (half_g == 0u) || more_g;
    \\    uint4 dec0 = uint4(0u), dec1 = uint4(0u);
    \\    half nxt_sc = half(0.0h), nxt_off = half(0.0h);
    \\    if (more) {
    \\      const uint4 raw = w_src[(half_g == 0u) ? (g_u4 + 4u) : ((g + 1u) * 8u)];
    \\      const uint2 a0 = qad_unpack_u4x8_to_i8x8(raw.x);
    \\      const uint2 a1 = qad_unpack_u4x8_to_i8x8(raw.y);
    \\      const uint2 a2 = qad_unpack_u4x8_to_i8x8(raw.z);
    \\      const uint2 a3 = qad_unpack_u4x8_to_i8x8(raw.w);
    \\      dec0 = uint4(a0.x, a0.y, a1.x, a1.y);
    \\      dec1 = uint4(a2.x, a2.y, a3.x, a3.y);
    \\      if (half_g == 1u && sub_off == 0u) {
    \\        nxt_sc = sc_src[g + 1u];
    \\        nxt_off = off_src[g + 1u];
    \\      }
    \\    }
    \\    if (rows > 0u) {
    \\      const uint slot = half_g * 4u;
    \\      #pragma clang loop unroll(disable)
    \\      for (uint s = 0u; s < 4u; ++s) {
    \\        at_t tA((device int8_t*)(xq_base + g_k + (half_g * 4u + s) * 32u), ext_a(), array<int, 2>{1, int(K)});
    \\        bt_t tB(Ws + (slot + s) * (BN * BKP), ext_b(), array<int, 2>{1, int(BKP)});
    \\        if (half_g == 0u && s == 0u) op_mul.run(tA, tB, ct);
    \\        else op_acc.run(tA, tB, ct);
    \\      }
    \\    }
    \\    if (more) {
    \\      const uint nslot = (1u - half_g) * 4u + sub_off;
    \\      threadgroup uint4* dst = (threadgroup uint4*)(Ws + nslot * (BN * BKP) + wr * BKP);
    \\      dst[0] = dec0;
    \\      dst[1] = dec1;
    \\      if (half_g == 1u && sub_off == 0u) {
    \\        Sb[sb_nxt + wr] = nxt_sc;
    \\        Ob[sb_nxt + wr] = nxt_off;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  if (rows > 0u) {
    \\    const float xs0 = xsum0[g];
    \\    const float xs1 = xsum1[g];
    \\    #pragma clang loop unroll(full)
    \\    for (uint n = 0u; n < 4u; ++n) {
    \\      const uint off_c = n * 16u + uint(origin.x);
    \\      const float4 sw = float4(*(const threadgroup half4*)(Sb + sb_cur + off_c));
    \\      const float4 ow = float4(*(const threadgroup half4*)(Ob + sb_cur + off_c));
    \\      const float4 c0 = float4(ct[8u * n + 0u], ct[8u * n + 1u], ct[8u * n + 2u], ct[8u * n + 3u]);
    \\      const float4 c1 = float4(ct[8u * n + 4u], ct[8u * n + 5u], ct[8u * n + 6u], ct[8u * n + 7u]);
    \\      d0[n] = fma(fma(ow, float4(xs0), c0), sw, d0[n]);
    \\      d1[n] = fma(fma(ow, float4(xs1), c1), sw, d1[n]);
    \\    }
    \\  }
    \\}
    \\
    \\if (rows > 0u) {
    \\  const float ts0 = float(xs[r0]), ts1 = float(xs[r1]);
    \\  const size_t y0 = (size_t)(row0 + uint(origin.y)) * N;
    \\  const size_t y1 = y0 + 8u * (size_t)N;
    \\  const bool l0 = uint(origin.y) < rows;
    \\  const bool l1 = uint(origin.y) + 8u < rows;
    \\  #pragma clang loop unroll(full)
    \\  for (uint n = 0u; n < 4u; ++n) {
    \\    const uint col = y_col + n * 16u + uint(origin.x);
    \\    if (l0) qad_st4(y, y0, col, N, d0[n] * ts0, OT_DT);
    \\    if (l1) qad_st4(y, y1, col, N, d1[n] * ts1, OT_DT);
    \\  }
    \\}
;

// ── 7. M>=32 NAX W4A16 Prefill (BM=128, BN=64, BK=32, 8 SGs of 32x32x32, 5,120 B TG, <64 GPR) ──

pub const PREFILL_W4A16_F16_128X64_SOURCE: [:0]const u8 =
    \\constexpr uint BM = 128u, BN = 64u, BKP = 40u;
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint sg_m = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const uint y_row = threadgroup_position_in_grid.y * BM;
    \\const uint y_col = threadgroup_position_in_grid.x * BN;
    \\if (y_row >= M || y_col >= N) return;
    \\
    \\threadgroup T Ws[BN * BKP] __attribute__((aligned(16)));
    \\
    \\const uint wr = tid >> 2u;
    \\const uint wc = (tid & 3u) * 8u;
    \\const uint wn = min(y_col + wr, N - 1u);
    \\const device uint* w_src = (const device uint*)(w_pk + (size_t)wn * (K >> 1u)) + (tid & 3u);
    \\const device half* sc_src = w_sc + (size_t)wn * KG;
    \\const device half* off_src = w_off + (size_t)wn * KG;
    \\
    \\const short2 origin = qad_nax_origin(lane);
    \\const uint row0 = y_row + sg_m * 32u;
    \\const uint rows = (row0 < M) ? min(32u, M - row0) : 0u;
    \\const device T* x_base = x + (size_t)min(row0, M - 1u) * K;
    \\
    \\constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\using ext_a = extents<int, 32, dynamic_extent>;
    \\using ext_b = extents<int, 32, 32>;
    \\using at_t = tensor<device T, ext_a, tensor_inline>;
    \\using bt_t = tensor<threadgroup T, ext_b, tensor_inline>;
    \\auto ct = op.template get_destination_cooperative_tensor<at_t, bt_t, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint i = 0u; i < 32u; ++i) ct[i] = 0.0f;
    \\
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const float s = float(sc_src[g]);
    \\  const float o = float(off_src[g]);
    \\  const uint g_k = g * 256u;
    \\  const uint g_u32 = g * 32u;
    \\  #pragma clang loop unroll(disable)
    \\  for (uint sub = 0u; sub < 8u; ++sub) {
    \\    const uint pk = w_src[g_u32 + sub * 4u];
    \\    const vec<T, 4> w0 = qad_dequant4<T>(ushort(pk & 0xFFFFu), s, o);
    \\    const vec<T, 4> w1 = qad_dequant4<T>(ushort(pk >> 16u), s, o);
    \\    *(threadgroup uint4*)(Ws + wr * BKP + wc) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (rows > 0u) {
    \\      at_t tA((device T*)(x_base + g_k + sub * 32u), ext_a(int(rows)), array<int, 2>{1, int(K)});
    \\      bt_t tB(Ws + sg_n * 32u * BKP, ext_b(), array<int, 2>{1, int(BKP)});
    \\      op.run(tA, tB, ct);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\if (rows > 0u) {
    \\  const uint col0 = y_col + sg_n * 32u + uint(origin.x);
    \\  const uint col1 = col0 + 16u;
    \\  const uint fm = uint(origin.y);
    \\  if (fm + 0u  < rows) qad_st4(y, (size_t)(row0 + fm + 0u)  * N, col0, N, float4(ct[0],  ct[1],  ct[2],  ct[3]),  OT_DT);
    \\  if (fm + 8u  < rows) qad_st4(y, (size_t)(row0 + fm + 8u)  * N, col0, N, float4(ct[4],  ct[5],  ct[6],  ct[7]),  OT_DT);
    \\  if (fm + 16u < rows) qad_st4(y, (size_t)(row0 + fm + 16u) * N, col0, N, float4(ct[16], ct[17], ct[18], ct[19]), OT_DT);
    \\  if (fm + 24u < rows) qad_st4(y, (size_t)(row0 + fm + 24u) * N, col0, N, float4(ct[20], ct[21], ct[22], ct[23]), OT_DT);
    \\  if (fm + 0u  < rows) qad_st4(y, (size_t)(row0 + fm + 0u)  * N, col1, N, float4(ct[8],  ct[9],  ct[10], ct[11]), OT_DT);
    \\  if (fm + 8u  < rows) qad_st4(y, (size_t)(row0 + fm + 8u)  * N, col1, N, float4(ct[12], ct[13], ct[14], ct[15]), OT_DT);
    \\  if (fm + 16u < rows) qad_st4(y, (size_t)(row0 + fm + 16u) * N, col1, N, float4(ct[24], ct[25], ct[26], ct[27]), OT_DT);
    \\  if (fm + 24u < rows) qad_st4(y, (size_t)(row0 + fm + 24u) * N, col1, N, float4(ct[28], ct[29], ct[30], ct[31]), OT_DT);
    \\}
;

// ── 8. Non-NAX M1-M4 SIMD Fallback: Double-Buffered simdgroup_half8x8 -> float8x8 (BM=64, BN=64, BK=32, 20,480 B TG <= 32 KiB) ──

pub const SMAT_W4A16_SOURCE: [:0]const u8 =
    \\constexpr uint BM = 64u, BN = 64u, BK = 32u, STRIDE = 40u;
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint sg_m = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const uint SW = (N <= 4096u) ? 12u : ((N <= 8192u) ? 8u : 4u);
    \\const uint bid = threadgroup_position_in_grid.y * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    \\const uint group_id = bid / (SW * threadgroups_per_grid.y);
    \\const uint first_x = group_id * SW;
    \\const uint gs_x = min(threadgroups_per_grid.x - first_x, SW);
    \\const uint in_grp = bid % (SW * threadgroups_per_grid.y);
    \\const uint tg_n = (first_x + (in_grp % gs_x)) * BN;
    \\const uint tg_m = (in_grp / gs_x) * BM;
    \\if (tg_m >= M || tg_n >= N) return;
    \\
    \\// Double-buffered 2 * (64*40*2 + 64*40*2) = 20,480 B (<= 32 KiB Metal 3); epilogue out[8][8][20] = 5,120 B overlaid.
    \\threadgroup union {
    \\  struct {
    \\    half X[2][BM][STRIDE];
    \\    half W[2][BN][STRIDE];
    \\  } s;
    \\  float out[8][8][20];
    \\} tg __attribute__((aligned(16)));
    \\
    \\simdgroup_float8x8 acc[2][4];
    \\#pragma clang loop unroll(full)
    \\for (uint im = 0u; im < 2u; ++im)
    \\  for (uint in = 0u; in < 4u; ++in)
    \\    acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\const uint row_idx = tid >> 2u;
    \\const uint col_idx = (tid & 3u) * 8u;
    \\const uint gm = tg_m + row_idx;
    \\const bool valid_m = gm < M;
    \\const uint wn = min(tg_n + row_idx, N - 1u);
    \\const device uint* w_src = (const device uint*)(w_pk + (size_t)wn * (K >> 1u)) + (tid & 3u);
    \\const device half* sc_src = w_sc + (size_t)wn * KG;
    \\const device half* off_src = w_off + (size_t)wn * KG;
    \\
    \\// Prologue load into slot 0
    \\{
    \\  const half sf0 = sc_src[0];
    \\  const half of0 = off_src[0];
    \\  threadgroup half4* xd = (threadgroup half4*)(&tg.s.X[0][row_idx][col_idx]);
    \\  if (valid_m) {
    \\    half4 x0, x1;
    \\    qad_load8_h4<T>(x + (size_t)gm * K + col_idx, x0, x1);
    \\    xd[0] = x0;
    \\    xd[1] = x1;
    \\  } else {
    \\    xd[0] = half4(0.0h);
    \\    xd[1] = half4(0.0h);
    \\  }
    \\  const uint pk = w_src[0];
    \\  threadgroup half4* wd = (threadgroup half4*)(&tg.s.W[0][row_idx][col_idx]);
    \\  wd[0] = (qad_unpack_u4x4_h4(ushort(pk & 0xFFFFu)) + of0) * sf0;
    \\  wd[1] = (qad_unpack_u4x4_h4(ushort(pk >> 16u)) + of0) * sf0;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\const uint total_subs = KG * 8u;
    \\half sf = sc_src[0];
    \\half of = off_src[0];
    \\#pragma clang loop unroll(disable)
    \\for (uint t = 0u; t < total_subs; ++t) {
    \\  const uint cur = t & 1u;
    \\  const uint nxt = cur ^ 1u;
    \\  const bool has_next = (t + 1u) < total_subs;
    \\  if (has_next) {
    \\    const uint nt = t + 1u;
    \\    if ((nt & 7u) == 0u) {
    \\      const uint ng = nt >> 3u;
    \\      sf = sc_src[ng];
    \\      of = off_src[ng];
    \\    }
    \\    const uint k_off = nt * BK + col_idx;
    \\    threadgroup half4* xd = (threadgroup half4*)(&tg.s.X[nxt][row_idx][col_idx]);
    \\    if (valid_m) {
    \\      half4 x0, x1;
    \\      qad_load8_h4<T>(x + (size_t)gm * K + k_off, x0, x1);
    \\      xd[0] = x0;
    \\      xd[1] = x1;
    \\    } else {
    \\      xd[0] = half4(0.0h);
    \\      xd[1] = half4(0.0h);
    \\    }
    \\    const uint pk = w_src[nt * 4u];
    \\    threadgroup half4* wd = (threadgroup half4*)(&tg.s.W[nxt][row_idx][col_idx]);
    \\    wd[0] = (qad_unpack_u4x4_h4(ushort(pk & 0xFFFFu)) + of) * sf;
    \\    wd[1] = (qad_unpack_u4x4_h4(ushort(pk >> 16u)) + of) * sf;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint kk = 0u; kk < BK; kk += 8u) {
    \\    simdgroup_half8x8 a[2], bm[4];
    \\    simdgroup_load(a[0], &tg.s.X[cur][sg_m * 16u + 0u][kk], STRIDE);
    \\    simdgroup_load(a[1], &tg.s.X[cur][sg_m * 16u + 8u][kk], STRIDE);
    \\    #pragma clang loop unroll(full)
    \\    for (uint in = 0u; in < 4u; ++in)
    \\      simdgroup_load(bm[in], &tg.s.W[cur][sg_n * 32u + in * 8u][kk], STRIDE, ulong2(0, 0), true);
    \\    #pragma clang loop unroll(full)
    \\    for (uint im = 0u; im < 2u; ++im)
    \\      for (uint in = 0u; in < 4u; ++in)
    \\        simdgroup_multiply_accumulate(acc[im][in], a[im], bm[in], acc[im][in]);
    \\  }
    \\  if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\threadgroup float* sg_buf = &tg.out[sg][0][0];
    \\const uint lane_r = lane >> 4u;
    \\const uint lane_c = lane & 15u;
    \\#pragma clang loop unroll(full)
    \\for (uint im = 0u; im < 2u; ++im) {
    \\  const uint row0 = tg_m + sg_m * 16u + im * 8u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint hn = 0u; hn < 2u; ++hn) {
    \\    simdgroup_store(acc[im][hn * 2u + 0u], sg_buf + 0u, 20);
    \\    simdgroup_store(acc[im][hn * 2u + 1u], sg_buf + 8u, 20);
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint col = tg_n + sg_n * 32u + hn * 16u + lane_c;
    \\    if (col < N) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint r = lane_r; r < 8u; r += 2u) {
    \\        if (row0 + r < M) sushi_fc_st(y, (size_t)(row0 + r) * N + col, sg_buf[r * 20u + lane_c], OT_DT);
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
;

// ── 8b. Non-NAX M1-M4 K-Parallel Skinny-M (M = 2..32): Register-direct simdgroup_half8x8 -> float8x8 ──
// Zero TG staging for X/W, K_perm(t, i) = t*8 + i -> coalesced uint4 X + uint2 W (128 B/group across 4 SGs),
// exact (half4(q) + off) * sc dequant, and 1 single threadgroup_barrier at the very end!

const SMAT_KPAR_F16_M8_N16_BODY: [:0]const u8 =
    \\const uint m_live = min(8u, M - m0);
    \\const uint last_m = M - 1u;
    \\const uint row_i = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    \\const uint col_j = ((lane >> 1u) & 4u) + 2u * (lane & 1u);
    \\const uint xm0a = min(m0 + col_j, last_m);
    \\const uint xm0b = min(m0 + col_j + 1u, last_m);
    \\const size_t k_half = K >> 1u;
    \\const uint sn0 = min(n0 + row_i, N - 1u);
    \\const uint sn1 = min(n0 + 8u + row_i, N - 1u);
    \\const device uint8_t* wp0 = w_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* wp1 = w_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device half* sc0 = w_sc + (size_t)sn0 * KG;
    \\const device half* sc1 = w_sc + (size_t)sn1 * KG;
    \\const device half* of0 = w_off + (size_t)sn0 * KG;
    \\const device half* of1 = w_off + (size_t)sn1 * KG;
    \\const device T* xa0 = x + (size_t)xm0a * K + row_i * 8u;
    \\const device T* xb0 = x + (size_t)xm0b * K + row_i * 8u;
    \\
    \\simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + sg * 64u;
    \\  const uint b_off = g * 128u + sg * 32u;
    \\  half4 a0l, a0h, b0l, b0h;
    \\  qad_load8_h4<T>(xa0 + k_off, a0l, a0h);
    \\  qad_load8_h4<T>(xb0 + k_off, b0l, b0h);
    \\  const uint2 pk0 = *(const device uint2*)(wp0 + b_off);
    \\  const uint2 pk1 = *(const device uint2*)(wp1 + b_off);
    \\  const half s0 = sc0[g], o0 = of0[g], s1 = sc1[g], o1 = of1[g];
    \\  {
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort(pk0.x & 0xFFFFu)) + o0) * s0;
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort(pk0.x >> 16u)) + o0) * s0;
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort(pk0.y & 0xFFFFu)) + o0) * s0;
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort(pk0.y >> 16u)) + o0) * s0;
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am;
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i];
    \\      am.thread_elements()[0] = a0l[i]; am.thread_elements()[1] = b0l[i];
    \\      simdgroup_multiply_accumulate(a0, wm, am, a0);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am;
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i];
    \\      am.thread_elements()[0] = a0h[i]; am.thread_elements()[1] = b0h[i];
    \\      simdgroup_multiply_accumulate(a0, wm, am, a0);
    \\    }
    \\  }
    \\  {
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort(pk1.x & 0xFFFFu)) + o1) * s1;
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort(pk1.x >> 16u)) + o1) * s1;
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort(pk1.y & 0xFFFFu)) + o1) * s1;
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort(pk1.y >> 16u)) + o1) * s1;
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am;
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i];
    \\      am.thread_elements()[0] = a0l[i]; am.thread_elements()[1] = b0l[i];
    \\      simdgroup_multiply_accumulate(a1, wm, am, a1);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am;
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i];
    \\      am.thread_elements()[0] = a0h[i]; am.thread_elements()[1] = b0h[i];
    \\      simdgroup_multiply_accumulate(a1, wm, am, a1);
    \\    }
    \\  }
    \\}
    \\if (sg > 0u) {
    \\  const uint base = (sg - 1u) * 64u + lane;
    \\  red[base +  0u] = float2(a0.thread_elements()[0], a0.thread_elements()[1]);
    \\  red[base + 32u] = float2(a1.thread_elements()[0], a1.thread_elements()[1]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float2 s0 = float2(a0.thread_elements()[0], a0.thread_elements()[1]);
    \\  float2 s1 = float2(a1.thread_elements()[0], a1.thread_elements()[1]);
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 0u; k < 3u; ++k) {
    \\    s0 += red[k * 64u + lane];
    \\    s1 += red[k * 64u + 32u + lane];
    \\  }
    \\  const size_t o0_off = (size_t)(m0 + col_j) * N;
    \\  const size_t o1_off = (size_t)(m0 + col_j + 1u) * N;
    \\  const uint c0 = n0 + row_i;
    \\  const uint c1 = n0 + 8u + row_i;
    \\  if (c0 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y_out, o0_off + c0, s0.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y_out, o1_off + c0, s0.y, OT_DT);
    \\  }
    \\  if (c1 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y_out, o0_off + c1, s1.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y_out, o1_off + c1, s1.y, OT_DT);
    \\  }
    \\}
;

const SMAT_KPAR_F16_N16_BODY: [:0]const u8 =
    \\const uint m_live = min(16u, M - m0);
    \\const uint last_m = M - 1u;
    \\const uint row_i = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    \\const uint col_j = ((lane >> 1u) & 4u) + 2u * (lane & 1u);
    \\const uint xm0a = min(m0 + col_j, last_m);
    \\const uint xm0b = min(m0 + col_j + 1u, last_m);
    \\const uint xm1a = min(m0 + 8u + col_j, last_m);
    \\const uint xm1b = min(m0 + 8u + col_j + 1u, last_m);
    \\const size_t k_half = K >> 1u;
    \\const uint sn0 = min(n0 + row_i, N - 1u);
    \\const uint sn1 = min(n0 + 8u + row_i, N - 1u);
    \\const device uint8_t* wp0 = w_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* wp1 = w_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device half* sc0 = w_sc + (size_t)sn0 * KG;
    \\const device half* sc1 = w_sc + (size_t)sn1 * KG;
    \\const device half* of0 = w_off + (size_t)sn0 * KG;
    \\const device half* of1 = w_off + (size_t)sn1 * KG;
    \\const device T* xa0 = x + (size_t)xm0a * K + row_i * 8u;
    \\const device T* xb0 = x + (size_t)xm0b * K + row_i * 8u;
    \\const device T* xa1 = x + (size_t)xm1a * K + row_i * 8u;
    \\const device T* xb1 = x + (size_t)xm1b * K + row_i * 8u;
    \\
    \\simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + sg * 64u;
    \\  const uint b_off = g * 128u + sg * 32u;
    \\  half4 a0l, a0h, b0l, b0h, a1l, a1h, b1l, b1h;
    \\  qad_load8_h4<T>(xa0 + k_off, a0l, a0h);
    \\  qad_load8_h4<T>(xb0 + k_off, b0l, b0h);
    \\  qad_load8_h4<T>(xa1 + k_off, a1l, a1h);
    \\  qad_load8_h4<T>(xb1 + k_off, b1l, b1h);
    \\  const uint2 pk0 = *(const device uint2*)(wp0 + b_off);
    \\  const uint2 pk1 = *(const device uint2*)(wp1 + b_off);
    \\  const half s0 = sc0[g], o0 = of0[g], s1 = sc1[g], o1 = of1[g];
    \\  {
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort(pk0.x & 0xFFFFu)) + o0) * s0;
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort(pk0.x >> 16u)) + o0) * s0;
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort(pk0.y & 0xFFFFu)) + o0) * s0;
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort(pk0.y >> 16u)) + o0) * s0;
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am0, am1;
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i];
    \\      am0.thread_elements()[0] = a0l[i]; am0.thread_elements()[1] = b0l[i];
    \\      am1.thread_elements()[0] = a1l[i]; am1.thread_elements()[1] = b1l[i];
    \\      simdgroup_multiply_accumulate(a00, wm, am0, a00);
    \\      simdgroup_multiply_accumulate(a01, wm, am1, a01);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am0, am1;
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i];
    \\      am0.thread_elements()[0] = a0h[i]; am0.thread_elements()[1] = b0h[i];
    \\      am1.thread_elements()[0] = a1h[i]; am1.thread_elements()[1] = b1h[i];
    \\      simdgroup_multiply_accumulate(a00, wm, am0, a00);
    \\      simdgroup_multiply_accumulate(a01, wm, am1, a01);
    \\    }
    \\  }
    \\  {
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort(pk1.x & 0xFFFFu)) + o1) * s1;
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort(pk1.x >> 16u)) + o1) * s1;
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort(pk1.y & 0xFFFFu)) + o1) * s1;
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort(pk1.y >> 16u)) + o1) * s1;
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am0, am1;
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i];
    \\      am0.thread_elements()[0] = a0l[i]; am0.thread_elements()[1] = b0l[i];
    \\      am1.thread_elements()[0] = a1l[i]; am1.thread_elements()[1] = b1l[i];
    \\      simdgroup_multiply_accumulate(a10, wm, am0, a10);
    \\      simdgroup_multiply_accumulate(a11, wm, am1, a11);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      simdgroup_half8x8 wm, am0, am1;
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i];
    \\      am0.thread_elements()[0] = a0h[i]; am0.thread_elements()[1] = b0h[i];
    \\      am1.thread_elements()[0] = a1h[i]; am1.thread_elements()[1] = b1h[i];
    \\      simdgroup_multiply_accumulate(a10, wm, am0, a10);
    \\      simdgroup_multiply_accumulate(a11, wm, am1, a11);
    \\    }
    \\  }
    \\}
    \\if (sg > 0u) {
    \\  const uint base = (sg - 1u) * 128u + lane;
    \\  red[base +  0u] = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
    \\  red[base + 32u] = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
    \\  red[base + 64u] = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
    \\  red[base + 96u] = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float2 s00 = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
    \\  float2 s01 = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
    \\  float2 s10 = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
    \\  float2 s11 = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 0u; k < 3u; ++k) {
    \\    const uint base = k * 128u + lane;
    \\    s00 += red[base +  0u]; s01 += red[base + 32u];
    \\    s10 += red[base + 64u]; s11 += red[base + 96u];
    \\  }
    \\  const size_t o0_off = (size_t)(m0 + col_j) * N;
    \\  const size_t o1_off = (size_t)(m0 + col_j + 1u) * N;
    \\  const size_t o2_off = (size_t)(m0 + 8u + col_j) * N;
    \\  const size_t o3_off = (size_t)(m0 + 8u + col_j + 1u) * N;
    \\  const uint c0 = n0 + row_i;
    \\  const uint c1 = n0 + 8u + row_i;
    \\  if (c0 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y_out, o0_off + c0, s00.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y_out, o1_off + c0, s00.y, OT_DT);
    \\    if (8u + col_j < m_live) sushi_fc_st(y_out, o2_off + c0, s01.x, OT_DT);
    \\    if (8u + col_j + 1u < m_live) sushi_fc_st(y_out, o3_off + c0, s01.y, OT_DT);
    \\  }
    \\  if (c1 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y_out, o0_off + c1, s10.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y_out, o1_off + c1, s10.y, OT_DT);
    \\    if (8u + col_j < m_live) sushi_fc_st(y_out, o2_off + c1, s11.x, OT_DT);
    \\    if (8u + col_j + 1u < m_live) sushi_fc_st(y_out, o3_off + c1, s11.y, OT_DT);
    \\  }
    \\}
;

pub const SMAT_KPAR_F16_M8_N16_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[192];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m0 = threadgroup_position_in_grid.y * 8u;
    \\if (n0 >= N || m0 >= M) return;
    \\device uint8_t* y_out = y;
    \\
++ SMAT_KPAR_F16_M8_N16_BODY;

pub const SMAT_KPAR_F16_M8_N16_SHARED2_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[192];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 8u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg1) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0) { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else           { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_M8_N16_BODY;

pub const SMAT_KPAR_F16_M8_N16_SHARED3_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[192];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 8u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg2) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else                { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_M8_N16_BODY;

pub const SMAT_KPAR_F16_M8_N16_SHARED4_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[192];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 8u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint n3_a = uint(w3_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tg3 = tg2 + ((n3_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg3) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else if (tgx < tg2) { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\else                { w_pk = w3_pk; w_sc = w3_sc; w_off = w3_off; y_out = y3; N = n3_a; local_tgx = tgx - tg2; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_M8_N16_BODY;

pub const SMAT_KPAR_F16_M8_N16_SWIGLU_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[384];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(wg_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m0 = threadgroup_position_in_grid.y * 8u;
    \\if (n0 >= N || m0 >= M) return;
    \\const uint m_live = min(8u, M - m0);
    \\const uint last_m = M - 1u;
    \\const uint row_i = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    \\const uint col_j = ((lane >> 1u) & 4u) + 2u * (lane & 1u);
    \\const uint xm0a = min(m0 + col_j, last_m);
    \\const uint xm0b = min(m0 + col_j + 1u, last_m);
    \\const size_t k_half = K >> 1u;
    \\const uint sn0 = min(n0 + row_i, N - 1u);
    \\const uint sn1 = min(n0 + 8u + row_i, N - 1u);
    \\const device uint8_t* gwp0 = wg_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* gwp1 = wg_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device uint8_t* uwp0 = wu_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* uwp1 = wu_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device half* gsc0 = wg_sc + (size_t)sn0 * KG;
    \\const device half* gsc1 = wg_sc + (size_t)sn1 * KG;
    \\const device half* gof0 = wg_off + (size_t)sn0 * KG;
    \\const device half* gof1 = wg_off + (size_t)sn1 * KG;
    \\const device half* usc0 = wu_sc + (size_t)sn0 * KG;
    \\const device half* usc1 = wu_sc + (size_t)sn1 * KG;
    \\const device half* uof0 = wu_off + (size_t)sn0 * KG;
    \\const device half* uof1 = wu_off + (size_t)sn1 * KG;
    \\const device T* xa0 = x + (size_t)xm0a * K + row_i * 8u;
    \\const device T* xb0 = x + (size_t)xm0b * K + row_i * 8u;
    \\
    \\simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + sg * 64u;
    \\  const uint b_off = g * 128u + sg * 32u;
    \\  half4 a0l, a0h, b0l, b0h;
    \\  qad_load8_h4<T>(xa0 + k_off, a0l, a0h);
    \\  qad_load8_h4<T>(xb0 + k_off, b0l, b0h);
    \\  const uint2 gp0 = *(const device uint2*)(gwp0 + b_off);
    \\  const uint2 gp1 = *(const device uint2*)(gwp1 + b_off);
    \\  const uint2 up0 = *(const device uint2*)(uwp0 + b_off);
    \\  const uint2 up1 = *(const device uint2*)(uwp1 + b_off);
    \\  #define QAD_M8_STEP(PK, SC, OF, ACC) do { \
    \\    const half _s = (SC), _o = (OF); \
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort((PK).x & 0xFFFFu)) + _o) * _s; \
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort((PK).x >> 16u)) + _o) * _s; \
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort((PK).y & 0xFFFFu)) + _o) * _s; \
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort((PK).y >> 16u)) + _o) * _s; \
    \\    for (uint i = 0u; i < 4u; ++i) { \
    \\      simdgroup_half8x8 wm, am; \
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i]; \
    \\      am.thread_elements()[0] = a0l[i]; am.thread_elements()[1] = b0l[i]; \
    \\      simdgroup_multiply_accumulate((ACC), wm, am, (ACC)); \
    \\    } \
    \\    for (uint i = 0u; i < 4u; ++i) { \
    \\      simdgroup_half8x8 wm, am; \
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i]; \
    \\      am.thread_elements()[0] = a0h[i]; am.thread_elements()[1] = b0h[i]; \
    \\      simdgroup_multiply_accumulate((ACC), wm, am, (ACC)); \
    \\    } \
    \\  } while (0)
    \\  QAD_M8_STEP(gp0, gsc0[g], gof0[g], g0);
    \\  QAD_M8_STEP(up0, usc0[g], uof0[g], u0);
    \\  QAD_M8_STEP(gp1, gsc1[g], gof1[g], g1);
    \\  QAD_M8_STEP(up1, usc1[g], uof1[g], u1);
    \\  #undef QAD_M8_STEP
    \\}
    \\if (sg > 0u) {
    \\  const uint base = (sg - 1u) * 128u + lane;
    \\  red[base +  0u] = float2(g0.thread_elements()[0], g0.thread_elements()[1]);
    \\  red[base + 32u] = float2(g1.thread_elements()[0], g1.thread_elements()[1]);
    \\  red[base + 64u] = float2(u0.thread_elements()[0], u0.thread_elements()[1]);
    \\  red[base + 96u] = float2(u1.thread_elements()[0], u1.thread_elements()[1]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float2 sg0 = float2(g0.thread_elements()[0], g0.thread_elements()[1]);
    \\  float2 sg1 = float2(g1.thread_elements()[0], g1.thread_elements()[1]);
    \\  float2 su0 = float2(u0.thread_elements()[0], u0.thread_elements()[1]);
    \\  float2 su1 = float2(u1.thread_elements()[0], u1.thread_elements()[1]);
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 0u; k < 3u; ++k) {
    \\    const uint base = k * 128u + lane;
    \\    sg0 += red[base +  0u]; sg1 += red[base + 32u];
    \\    su0 += red[base + 64u]; su1 += red[base + 96u];
    \\  }
    \\  const float2 o0 = (sg0 / (1.0f + precise::exp(-sg0))) * su0;
    \\  const float2 o1 = (sg1 / (1.0f + precise::exp(-sg1))) * su1;
    \\  const size_t o0_off = (size_t)(m0 + col_j) * N;
    \\  const size_t o1_off = (size_t)(m0 + col_j + 1u) * N;
    \\  const uint c0 = n0 + row_i;
    \\  const uint c1 = n0 + 8u + row_i;
    \\  if (c0 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y, o0_off + c0, o0.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y, o1_off + c0, o0.y, OT_DT);
    \\  }
    \\  if (c1 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y, o0_off + c1, o1.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y, o1_off + c1, o1.y, OT_DT);
    \\  }
    \\}
;

pub const SMAT_KPAR_F16_N16_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[384];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m0 >= M) return;
    \\device uint8_t* y_out = y;
    \\
++ SMAT_KPAR_F16_N16_BODY;

pub const SMAT_KPAR_F16_N16_SHARED2_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[384];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg1) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0) { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else           { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_N16_BODY;

pub const SMAT_KPAR_F16_N16_SHARED3_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[384];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg2) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else                { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_N16_BODY;

pub const SMAT_KPAR_F16_N16_SHARED4_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[384];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (m0 >= M) return;
    \\const uint n0_a = uint(w0_pk_shape[0]);
    \\const uint n1_a = uint(w1_pk_shape[0]);
    \\const uint n2_a = uint(w2_pk_shape[0]);
    \\const uint n3_a = uint(w3_pk_shape[0]);
    \\const uint tg0 = (n0_a + 15u) >> 4u;
    \\const uint tg1 = tg0 + ((n1_a + 15u) >> 4u);
    \\const uint tg2 = tg1 + ((n2_a + 15u) >> 4u);
    \\const uint tg3 = tg2 + ((n3_a + 15u) >> 4u);
    \\const uint tgx = threadgroup_position_in_grid.x;
    \\if (tgx >= tg3) return;
    \\const device uint8_t* w_pk;
    \\const device half* w_sc;
    \\const device half* w_off;
    \\device uint8_t* y_out;
    \\uint N, local_tgx;
    \\if (tgx < tg0)      { w_pk = w0_pk; w_sc = w0_sc; w_off = w0_off; y_out = y0; N = n0_a; local_tgx = tgx; }
    \\else if (tgx < tg1) { w_pk = w1_pk; w_sc = w1_sc; w_off = w1_off; y_out = y1; N = n1_a; local_tgx = tgx - tg0; }
    \\else if (tgx < tg2) { w_pk = w2_pk; w_sc = w2_sc; w_off = w2_off; y_out = y2; N = n2_a; local_tgx = tgx - tg1; }
    \\else                { w_pk = w3_pk; w_sc = w3_sc; w_off = w3_off; y_out = y3; N = n3_a; local_tgx = tgx - tg2; }
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = local_tgx * 16u;
    \\if (n0 >= N) return;
    \\
++ SMAT_KPAR_F16_N16_BODY;

pub const SMAT_KPAR_F16_N16_SWIGLU_SOURCE: [:0]const u8 =
    \\threadgroup float2 red[768];
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(wg_pk_shape[0]);
    \\const uint KG = K >> 8u;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = threadgroup_position_in_grid.x * 16u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m0 >= M) return;
    \\const uint m_live = min(16u, M - m0);
    \\const uint last_m = M - 1u;
    \\const uint row_i = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    \\const uint col_j = ((lane >> 1u) & 4u) + 2u * (lane & 1u);
    \\const uint xm0a = min(m0 + col_j, last_m);
    \\const uint xm0b = min(m0 + col_j + 1u, last_m);
    \\const uint xm1a = min(m0 + 8u + col_j, last_m);
    \\const uint xm1b = min(m0 + 8u + col_j + 1u, last_m);
    \\const size_t k_half = K >> 1u;
    \\const uint sn0 = min(n0 + row_i, N - 1u);
    \\const uint sn1 = min(n0 + 8u + row_i, N - 1u);
    \\const device uint8_t* gwp0 = wg_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* gwp1 = wg_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device uint8_t* uwp0 = wu_pk + (size_t)sn0 * k_half + col_j * 4u;
    \\const device uint8_t* uwp1 = wu_pk + (size_t)sn1 * k_half + col_j * 4u;
    \\const device half* gsc0 = wg_sc + (size_t)sn0 * KG;
    \\const device half* gsc1 = wg_sc + (size_t)sn1 * KG;
    \\const device half* gof0 = wg_off + (size_t)sn0 * KG;
    \\const device half* gof1 = wg_off + (size_t)sn1 * KG;
    \\const device half* usc0 = wu_sc + (size_t)sn0 * KG;
    \\const device half* usc1 = wu_sc + (size_t)sn1 * KG;
    \\const device half* uof0 = wu_off + (size_t)sn0 * KG;
    \\const device half* uof1 = wu_off + (size_t)sn1 * KG;
    \\const device T* xa0 = x + (size_t)xm0a * K + row_i * 8u;
    \\const device T* xb0 = x + (size_t)xm0b * K + row_i * 8u;
    \\const device T* xa1 = x + (size_t)xm1a * K + row_i * 8u;
    \\const device T* xb1 = x + (size_t)xm1b * K + row_i * 8u;
    \\
    \\simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\#pragma clang loop unroll(disable)
    \\for (uint g = 0u; g < KG; ++g) {
    \\  const uint k_off = g * 256u + sg * 64u;
    \\  const uint b_off = g * 128u + sg * 32u;
    \\  half4 a0l, a0h, b0l, b0h, a1l, a1h, b1l, b1h;
    \\  qad_load8_h4<T>(xa0 + k_off, a0l, a0h);
    \\  qad_load8_h4<T>(xb0 + k_off, b0l, b0h);
    \\  qad_load8_h4<T>(xa1 + k_off, a1l, a1h);
    \\  qad_load8_h4<T>(xb1 + k_off, b1l, b1h);
    \\  const uint2 gp0 = *(const device uint2*)(gwp0 + b_off);
    \\  const uint2 gp1 = *(const device uint2*)(gwp1 + b_off);
    \\  const uint2 up0 = *(const device uint2*)(uwp0 + b_off);
    \\  const uint2 up1 = *(const device uint2*)(uwp1 + b_off);
    \\  #define QAD_M16_STEP(PK, SC, OF, ACC0, ACC1) do { \
    \\    const half _s = (SC), _o = (OF); \
    \\    const half4 ql0 = (qad_unpack_u4x4_h4(ushort((PK).x & 0xFFFFu)) + _o) * _s; \
    \\    const half4 ql1 = (qad_unpack_u4x4_h4(ushort((PK).x >> 16u)) + _o) * _s; \
    \\    const half4 qh0 = (qad_unpack_u4x4_h4(ushort((PK).y & 0xFFFFu)) + _o) * _s; \
    \\    const half4 qh1 = (qad_unpack_u4x4_h4(ushort((PK).y >> 16u)) + _o) * _s; \
    \\    for (uint i = 0u; i < 4u; ++i) { \
    \\      simdgroup_half8x8 wm, am0, am1; \
    \\      wm.thread_elements()[0] = ql0[i]; wm.thread_elements()[1] = qh0[i]; \
    \\      am0.thread_elements()[0] = a0l[i]; am0.thread_elements()[1] = b0l[i]; \
    \\      am1.thread_elements()[0] = a1l[i]; am1.thread_elements()[1] = b1l[i]; \
    \\      simdgroup_multiply_accumulate((ACC0), wm, am0, (ACC0)); \
    \\      simdgroup_multiply_accumulate((ACC1), wm, am1, (ACC1)); \
    \\    } \
    \\    for (uint i = 0u; i < 4u; ++i) { \
    \\      simdgroup_half8x8 wm, am0, am1; \
    \\      wm.thread_elements()[0] = ql1[i]; wm.thread_elements()[1] = qh1[i]; \
    \\      am0.thread_elements()[0] = a0h[i]; am0.thread_elements()[1] = b0h[i]; \
    \\      am1.thread_elements()[0] = a1h[i]; am1.thread_elements()[1] = b1h[i]; \
    \\      simdgroup_multiply_accumulate((ACC0), wm, am0, (ACC0)); \
    \\      simdgroup_multiply_accumulate((ACC1), wm, am1, (ACC1)); \
    \\    } \
    \\  } while (0)
    \\  QAD_M16_STEP(gp0, gsc0[g], gof0[g], g00, g01);
    \\  QAD_M16_STEP(up0, usc0[g], uof0[g], u00, u01);
    \\  QAD_M16_STEP(gp1, gsc1[g], gof1[g], g10, g11);
    \\  QAD_M16_STEP(up1, usc1[g], uof1[g], u10, u11);
    \\  #undef QAD_M16_STEP
    \\}
    \\if (sg > 0u) {
    \\  const uint base = (sg - 1u) * 256u + lane;
    \\  red[base +   0u] = float2(g00.thread_elements()[0], g00.thread_elements()[1]);
    \\  red[base +  32u] = float2(g01.thread_elements()[0], g01.thread_elements()[1]);
    \\  red[base +  64u] = float2(g10.thread_elements()[0], g10.thread_elements()[1]);
    \\  red[base +  96u] = float2(g11.thread_elements()[0], g11.thread_elements()[1]);
    \\  red[base + 128u] = float2(u00.thread_elements()[0], u00.thread_elements()[1]);
    \\  red[base + 160u] = float2(u01.thread_elements()[0], u01.thread_elements()[1]);
    \\  red[base + 192u] = float2(u10.thread_elements()[0], u10.thread_elements()[1]);
    \\  red[base + 224u] = float2(u11.thread_elements()[0], u11.thread_elements()[1]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float2 sg00 = float2(g00.thread_elements()[0], g00.thread_elements()[1]);
    \\  float2 sg01 = float2(g01.thread_elements()[0], g01.thread_elements()[1]);
    \\  float2 sg10 = float2(g10.thread_elements()[0], g10.thread_elements()[1]);
    \\  float2 sg11 = float2(g11.thread_elements()[0], g11.thread_elements()[1]);
    \\  float2 su00 = float2(u00.thread_elements()[0], u00.thread_elements()[1]);
    \\  float2 su01 = float2(u01.thread_elements()[0], u01.thread_elements()[1]);
    \\  float2 su10 = float2(u10.thread_elements()[0], u10.thread_elements()[1]);
    \\  float2 su11 = float2(u11.thread_elements()[0], u11.thread_elements()[1]);
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 0u; k < 3u; ++k) {
    \\    const uint base = k * 256u + lane;
    \\    sg00 += red[base +   0u]; sg01 += red[base +  32u];
    \\    sg10 += red[base +  64u]; sg11 += red[base +  96u];
    \\    su00 += red[base + 128u]; su01 += red[base + 160u];
    \\    su10 += red[base + 192u]; su11 += red[base + 224u];
    \\  }
    \\  const float2 o00 = (sg00 / (1.0f + precise::exp(-sg00))) * su00;
    \\  const float2 o01 = (sg01 / (1.0f + precise::exp(-sg01))) * su01;
    \\  const float2 o10 = (sg10 / (1.0f + precise::exp(-sg10))) * su10;
    \\  const float2 o11 = (sg11 / (1.0f + precise::exp(-sg11))) * su11;
    \\  const size_t o0_off = (size_t)(m0 + col_j) * N;
    \\  const size_t o1_off = (size_t)(m0 + col_j + 1u) * N;
    \\  const size_t o2_off = (size_t)(m0 + 8u + col_j) * N;
    \\  const size_t o3_off = (size_t)(m0 + 8u + col_j + 1u) * N;
    \\  const uint c0 = n0 + row_i;
    \\  const uint c1 = n0 + 8u + row_i;
    \\  if (c0 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y, o0_off + c0, o00.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y, o1_off + c0, o00.y, OT_DT);
    \\    if (8u + col_j < m_live) sushi_fc_st(y, o2_off + c0, o01.x, OT_DT);
    \\    if (8u + col_j + 1u < m_live) sushi_fc_st(y, o3_off + c0, o01.y, OT_DT);
    \\  }
    \\  if (c1 < N) {
    \\    if (col_j < m_live) sushi_fc_st(y, o0_off + c1, o10.x, OT_DT);
    \\    if (col_j + 1u < m_live) sushi_fc_st(y, o1_off + c1, o10.y, OT_DT);
    \\    if (8u + col_j < m_live) sushi_fc_st(y, o2_off + c1, o11.x, OT_DT);
    \\    if (8u + col_j + 1u < m_live) sushi_fc_st(y, o3_off + c1, o11.y, OT_DT);
    \\  }
    \\}
;

// ── 9. Raw BF16 Embed Gather-Dequant (1-row / T-row, 0 B TG, 0 barriers) ──

pub const EMBED_GATHER_SOURCE: [:0]const u8 =
    \\const uint N = uint(w_pk_shape[0]);
    \\const uint K = uint(w_pk_shape[1]) << 1u;
    \\const uint KG = K >> 8u;
    \\const uint T = uint(ids_shape[0]);
    \\const uint col = thread_position_in_grid.x * 8u;
    \\const uint tok = thread_position_in_grid.y;
    \\if (col >= K || tok >= T) return;
    \\const int64_t vid = int64_t(ids[tok]);
    \\device uint4* dst = (device uint4*)(y + (size_t)tok * K + col);
    \\if (vid < 0 || vid >= int64_t(N)) {
    \\  *dst = uint4(0u);
    \\  return;
    \\}
    \\const uint g = col >> 8u;
    \\const uint pk = *(const device uint*)(w_pk + (size_t)vid * (K >> 1u) + (col >> 1u));
    \\const float s = float(w_sc[(size_t)vid * KG + g]);
    \\const float o = float(w_off[(size_t)vid * KG + g]);
    \\const float4 v0 = (qad_unpack_u4x4_f4(ushort(pk & 0xFFFFu)) + float4(o)) * s;
    \\const float4 v1 = (qad_unpack_u4x4_f4(ushort(pk >> 16u)) + float4(o)) * s;
    \\const vec<bfloat16_t, 4> b0(bfloat16_t(v0.x), bfloat16_t(v0.y), bfloat16_t(v0.z), bfloat16_t(v0.w));
    \\const vec<bfloat16_t, 4> b1(bfloat16_t(v1.x), bfloat16_t(v1.y), bfloat16_t(v1.z), bfloat16_t(v1.w));
    \\*dst = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
;

// ── Precompiled Metallib Specs (21 total functions across 12 lean kernels) ──

pub const metallib_specs_array = [_]custom.KernelSpec{
    .{
        .name = "sushi_qad_quant_a8_per_tok",
        .source = if (custom.is_codegen) QUANT_A8_PER_TOK_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
        },
        .outputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float16 } },
            .{ .name = "xsum", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
        },
    },
    .{
        .name = "sushi_qad_gemv_m1_nr2",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_M1_NR2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_mr4_u4",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_MR4_U4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_m1_nr2_shared2",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_M1_NR2_SHARED2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_m1_nr2_shared3",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_M1_NR2_SHARED3_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_m1_nr2_swiglu",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_M1_NR2_SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "wg_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wg_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wg_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wu_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_m1_nr2_shared4",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_M1_NR2_SHARED4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w3_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
            .{ .name = "y3", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_gemv_w4a8_m1_nr4",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) GEMV_W4A8_M1_NR4_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_bn32",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN32_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_bn32_shared2",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN32_SHARED2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_bn32_shared3",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN32_SHARED3_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_n16",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_n16_shared2",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN16_SHARED2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_n16_shared3",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN16_SHARED3_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_n16_shared4",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN16_SHARED4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w3_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
            .{ .name = "y3", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_n16_swiglu",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN16_SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "wg_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wg_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wg_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wu_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_f16_bn32_shared4",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_F16_BN32_SHARED4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w3_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
            .{ .name = "y3", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_nax_kpar_i8_bn32",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_KPAR_I8_BN32_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float16 } },
            .{ .name = "xsum", .ty = .{ .fixed = .float32 } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_prefill_w4a8_64x64_16x64",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) PREFILL_W4A8_64X64_16X64_SOURCE else "",
        .inputs = &.{
            .{ .name = "xq", .ty = .{ .fixed = .int8 } },
            .{ .name = "xs", .ty = .{ .fixed = .float16 } },
            .{ .name = "xsum", .ty = .{ .fixed = .float32 } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_prefill_w4a16_f16_128x64",
        .nax = true,
        .header = if (custom.is_codegen) QAD_NAX_HEADER else "",
        .source = if (custom.is_codegen) PREFILL_W4A16_F16_128X64_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_w4a16",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_W4A16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_m8_n16",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_M8_N16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_m8_n16_shared2",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_M8_N16_SHARED2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_m8_n16_shared3",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_M8_N16_SHARED3_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_m8_n16_shared4",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_M8_N16_SHARED4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w3_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
            .{ .name = "y3", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_m8_n16_swiglu",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_M8_N16_SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "wg_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wg_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wg_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wu_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_n16",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_N16_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_n16_shared2",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_N16_SHARED2_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_n16_shared3",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_N16_SHARED3_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_n16_shared4",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_N16_SHARED4_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w0_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w0_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w0_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w1_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w1_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w2_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w2_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w3_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w3_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{
            .{ .name = "y0", .ty = .{ .param = "OT" } },
            .{ .name = "y1", .ty = .{ .param = "OT" } },
            .{ .name = "y2", .ty = .{ .param = "OT" } },
            .{ .name = "y3", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_smat_kpar_f16_n16_swiglu",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SMAT_KPAR_F16_N16_SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "wg_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wg_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wg_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "wu_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "wu_off", .ty = .{ .fixed = .float16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &qad_f16s },
            .{ .name = "OT", .kind = .fc_io_dtype, .dtypes = &qad_floats },
        },
    },
    .{
        .name = "sushi_qad_embed_gather",
        .header = if (custom.is_codegen) QAD_COMMON_HEADER else "",
        .source = if (custom.is_codegen) EMBED_GATHER_SOURCE else "",
        .inputs = &.{
            .{ .name = "w_pk", .ty = .{ .fixed = .uint8 } },
            .{ .name = "w_sc", .ty = .{ .fixed = .float16 } },
            .{ .name = "w_off", .ty = .{ .fixed = .float16 } },
            .{ .name = "ids", .ty = .{ .param = "IT" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "IT", .kind = .ct_dtype, .dtypes = &qad_i32_u32 },
        },
    },
};

pub const metallib_specs: []const custom.KernelSpec = &metallib_specs_array;
