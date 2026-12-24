//! Pure MSL kernel sources and `metallib_specs` for Muse-Glimmer-1.5 ViT-G/14 Vision + Video.
//! Imports ONLY `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
//!
//! All 6 precompiled kernels obey <= 8,192 B threadgroup SRAM (5 at 0 B TG, 1 SIMD fallback at 7,680 B TG):
//! 1. `sushi_glimmer_vision_pos_add`:      Bilinear 32x32 pos_embed lookup (align_corners=false, zero-pad) + add (0 B TG)
//! 2. `sushi_glimmer_vision_rope2d`:       Fused Q/K bias-add + 1-indexed axial 2D RoPE (D=96, FP32 cos/sin) (0 B TG)
//! 3. `sushi_glimmer_vision_attn_nax`:     Varlen cu_seqlens bidirectional BD=96 Flash Attention on M5 NAX (0 B TG)
//! 4. `sushi_glimmer_vision_attn_simd`:    Varlen cu_seqlens bidirectional BD=96 Flash Attention M1-M4 SIMD (7,680 B TG)
//! 5. `sushi_glimmer_vision_gelu_bias`:    Fused optional bias-add + exact erf GELU (MLP + Adapter) (0 B TG)
//! 6. `sushi_glimmer_vision_pool_shuffle`: Fused optional FP32 2x2 video avg-pool + 2x2 channel-outer pixel_shuffle (0 B TG)

const custom = @import("../tensor/metallib_custom.zig");

const vis_dtypes = [_]custom.Dtype{.bfloat16};

// ── Shared Headers ──

pub const GLIMMER_VIS_ERF_HEADER: [:0]const u8 =
    \\static inline float glimmer_vis_expm1f(float a) {
    \\  float r = metal::exp(a) - 1.0f;
    \\  if (metal::abs(a) < 1.0e-4f) {
    \\    r = metal::fma(0.5f * a, a, a);
    \\  }
    \\  return r;
    \\}
    \\
    \\// MLX / CUDA minimax erf (max abs err < 1.5e-7, 0 ULP in BF16).
    \\static inline float glimmer_vis_erf(float a) {
    \\  float r, s, t, u;
    \\  t = metal::abs(a);
    \\  s = a * a;
    \\  if (t > 0.927734375f) {
    \\    r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    \\    u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    \\    r = metal::fma(r, s, u);
    \\    r = metal::fma(r, t, -1.06777877e-1f);
    \\    r = metal::fma(r, t, -6.34846687e-1f);
    \\    r = metal::fma(r, t, -1.28717512e-1f);
    \\    r = metal::fma(r, t, -t);
    \\    r = -glimmer_vis_expm1f(r);
    \\    r = metal::copysign(r, a);
    \\  } else {
    \\    r = -5.96761703e-4f;
    \\    r = metal::fma(r, s, 4.99119423e-3f);
    \\    r = metal::fma(r, s, -2.67681349e-2f);
    \\    r = metal::fma(r, s, 1.12819925e-1f);
    \\    r = metal::fma(r, s, -3.76125336e-1f);
    \\    r = metal::fma(r, s, 1.28379166e-1f);
    \\    r = metal::fma(r, a, a);
    \\  }
    \\  return r;
    \\}
;

pub const GLIMMER_VIS_NAX_HEADER: [:0]const u8 =
    \\struct GlimmerVisNax {
    \\__attribute__((always_inline)) static inline short2 coord() {
    \\    ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    \\    short qid = lane >> 2;
    \\    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
    \\  }
    \\  template <typename CT, typename AT, typename BT, bool TA, bool TB>
    \\  __attribute__((always_inline)) static inline void mma(thread metal::vec<CT, 8>& c0, thread metal::vec<CT, 8>& c1,
    \\                         thread const metal::vec<AT, 8>& a,
    \\                         thread const metal::vec<BT, 8>& b0, thread const metal::vec<BT, 8>& b1) {
    \\    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, TA, TB, true,
    \\        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
    \\    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
    \\    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
    \\                                                            metal::remove_addrspace_t<decltype(cb)>, CT>();
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 8; i++) ca[i] = a[i];
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 8; i++) { cb[i] = b0[i]; cb[8 + i] = b1[i]; }
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 8; i++) { cc[i] = c0[i]; cc[8 + i] = c1[i]; }
    \\    op.run(ca, cb, cc);
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
    \\  }
    \\  template <typename T>
    \\  __attribute__((always_inline)) static inline void load2(thread metal::vec<T, 8>& d, const device T* p0, const device T* p1) {
    \\    const metal::vec<T, 4> a = *(const device metal::vec<T, 4>*)p0;
    \\    const metal::vec<T, 4> b = *(const device metal::vec<T, 4>*)p1;
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 4; j++) { d[j] = a[j]; d[4 + j] = b[j]; }
    \\  }
    \\};
;

pub const GLIMMER_VIS_SIMD_HEADER: [:0]const u8 =
    \\static inline short2 glimmer_vis_simd_coord(ushort lane) {
    \\  const short qid = lane / 4;
    \\  const short fm = (qid & 4) + ((lane / 2) % 4);
    \\  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    \\  return short2(fn, fm);
    \\}
    \\
    \\static inline void glimmer_vis_simd_mma(thread float2& d, float2 a, float2 b) {
    \\  metal::simdgroup_float8x8 D, A, B, C;
    \\  A.thread_elements()[0] = a.x;
    \\  A.thread_elements()[1] = a.y;
    \\  B.thread_elements()[0] = b.x;
    \\  B.thread_elements()[1] = b.y;
    \\  C.thread_elements()[0] = d.x;
    \\  C.thread_elements()[1] = d.y;
    \\  simdgroup_multiply_accumulate(D, A, B, C);
    \\  d.x = D.thread_elements()[0];
    \\  d.y = D.thread_elements()[1];
    \\}
    \\
    \\static inline float glimmer_vis_row_max(float2 v) {
    \\  float t = metal::max(v.x, v.y);
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
    \\  return t;
    \\}
    \\
    \\static inline float glimmer_vis_row_sum(float2 v) {
    \\  float t = v.x + v.y;
    \\  t += metal::simd_shuffle_xor(t, ushort(1));
    \\  t += metal::simd_shuffle_xor(t, ushort(8));
    \\  return t;
    \\}
;

// ── 1. Bilinear Position Embedding Gather + Add (0 B TG) ──

pub const POS_ADD_SOURCE: [:0]const u8 =
    \\const uint N = uint(x_shape[0]);
    \\const uint D = uint(x_shape[1]);
    \\const uint c4 = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint col = c4 * 4u;
    \\if (row >= N || col >= D) return;
    \\
    \\const uint4 idx = *(const device uint4*)(indices + (size_t)row * 4u);
    \\const float4 w = *(const device float4*)(weights + (size_t)row * 4u);
    \\
    \\const metal::vec<T, 4> x4 = *(const device metal::vec<T, 4>*)(x + (size_t)row * D + col);
    \\const metal::vec<T, 4> p0 = *(const device metal::vec<T, 4>*)(pos_table + (size_t)idx.x * D + col);
    \\const metal::vec<T, 4> p1 = *(const device metal::vec<T, 4>*)(pos_table + (size_t)idx.y * D + col);
    \\const metal::vec<T, 4> p2 = *(const device metal::vec<T, 4>*)(pos_table + (size_t)idx.z * D + col);
    \\const metal::vec<T, 4> p3 = *(const device metal::vec<T, 4>*)(pos_table + (size_t)idx.w * D + col);
    \\
    \\metal::vec<T, 4> out4;
    \\#pragma clang loop unroll(full)
    \\for (uint j = 0u; j < 4u; ++j) {
    \\  const float pe = float(p0[j]) * w.x + float(p1[j]) * w.y + float(p2[j]) * w.z + float(p3[j]) * w.w;
    \\  out4[j] = T(float(x4[j]) + float(T(pe)));
    \\}
    \\*(device metal::vec<T, 4>*)(y + (size_t)row * D + col) = out4;
;

// ── 2. Fused Q/K Bias-Add + 1-Indexed Axial 2D RoPE (D=96, 0 B TG) ──

pub const ROPE2D_SOURCE: [:0]const u8 =
    \\const uint N = uint(q_in_shape[0]);
    \\const uint tid = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\constexpr uint H = 16u;
    \\constexpr uint D = 96u;
    \\constexpr uint HALF_D = 48u;
    \\if (row >= N || tid >= H * HALF_D) return;
    \\
    \\const uint h = tid / HALF_D;
    \\const uint d = tid - h * HALF_D;
    \\const size_t base = (size_t)row * (H * D) + h * D;
    \\const uint b_off = h * D;
    \\
    \\const float c = cos_half[(size_t)row * HALF_D + d];
    \\const float s = sin_half[(size_t)row * HALF_D + d];
    \\
    \\// Match nn.Linear(bias=True) BF16 rounding before FP32 rotary application.
    \\const float q0 = float(T(float(q_in[base + d]) + float(q_bias[b_off + d])));
    \\const float q1 = float(T(float(q_in[base + d + HALF_D]) + float(q_bias[b_off + d + HALF_D])));
    \\q_out[base + d] = T(q0 * c - q1 * s);
    \\q_out[base + d + HALF_D] = T(q1 * c + q0 * s);
    \\
    \\const float k0 = float(T(float(k_in[base + d]) + float(k_bias[b_off + d])));
    \\const float k1 = float(T(float(k_in[base + d + HALF_D]) + float(k_bias[b_off + d + HALF_D])));
    \\k_out[base + d] = T(k0 * c - k1 * s);
    \\k_out[base + d + HALF_D] = T(k1 * c + k0 * s);
;

// ── 3. Varlen Bidirectional BD=96 Flash Attention — M5 NAX (0 B TG) ──

pub const ATTN_NAX_SOURCE: [:0]const u8 =
    \\constexpr int H = 16;
    \\constexpr int BD = 96;
    \\constexpr int HD_STRIDE = H * BD;
    \\constexpr int TD = BD / 16; // 6
    \\constexpr int BK = 32;
    \\constexpr int TK = BK / 16; // 2
    \\typedef metal::vec<float, 8> ffrag;
    \\typedef metal::vec<T, 8> tfrag;
    \\
    \\const uint num_tiles = uint(tile_desc_shape[0]);
    \\const uint tqx = threadgroup_position_in_grid.x;
    \\const int hq = int(threadgroup_position_in_grid.y);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\if (tqx >= num_tiles || hq >= H) return;
    \\
    \\const int q_start = int(tile_desc[(size_t)tqx * 3u + 0u]);
    \\const int seg_start = int(tile_desc[(size_t)tqx * 3u + 1u]);
    \\const int seg_end = int(tile_desc[(size_t)tqx * 3u + 2u]);
    \\const int seg_len = seg_end - seg_start;
    \\const int row0 = q_start + int(warp) * 16;
    \\const int q_rows = metal::min(16, seg_end - row0);
    \\if (q_rows <= 0 || seg_len <= 0) return;
    \\
    \\// 1 / sqrt(96) * log2(e)
    \\constexpr float scale_log2e = 0.14724444606020815f;
    \\const short2 cc = GlimmerVisNax::coord();
    \\
    \\const device T* Q0 = q + (size_t)metal::min(row0 + cc.y, seg_end - 1) * HD_STRIDE + hq * BD + cc.x;
    \\const device T* Q1 = q + (size_t)metal::min(row0 + cc.y + 8, seg_end - 1) * HD_STRIDE + hq * BD + cc.x;
    \\const device T* Kp = k + (size_t)seg_start * HD_STRIDE + hq * BD;
    \\const device T* Vp = v + (size_t)seg_start * HD_STRIDE + hq * BD;
    \\
    \\ffrag O[TD];
    \\#pragma clang loop unroll(full)
    \\for (short d = 0; d < TD; ++d) O[d] = ffrag(0.0f);
    \\float2 mx_s = float2(-3.0e38f);
    \\float2 sm_s = float2(0.0f);
    \\
    \\const int nk = (seg_len + BK - 1) / BK;
    \\const int nk_full = seg_len / BK;
    \\
    \\for (int kb = 0; kb < nk; ++kb) {
    \\  const int c0 = kb * BK;
    \\  const bool full_k = kb < nk_full;
    \\  ffrag S[TK];
    \\  S[0] = ffrag(0.0f);
    \\  S[1] = ffrag(0.0f);
    \\
    \\  const int kr0 = c0 + cc.y;
    \\  const device T* K0 = Kp + (size_t)(full_k ? kr0 : metal::min(kr0, seg_len - 1)) * HD_STRIDE + cc.x;
    \\  const device T* K1 = Kp + (size_t)(full_k ? (kr0 + 8) : metal::min(kr0 + 8, seg_len - 1)) * HD_STRIDE + cc.x;
    \\  const device T* K2 = Kp + (size_t)(full_k ? (kr0 + 16) : metal::min(kr0 + 16, seg_len - 1)) * HD_STRIDE + cc.x;
    \\  const device T* K3 = Kp + (size_t)(full_k ? (kr0 + 24) : metal::min(kr0 + 24, seg_len - 1)) * HD_STRIDE + cc.x;
    \\  #pragma clang loop unroll_count(2)
    \\  for (short d = 0; d < TD; ++d) {
    \\    tfrag qf, k0f, k1f;
    \\    GlimmerVisNax::load2(qf, Q0 + d * 16, Q1 + d * 16);
    \\    GlimmerVisNax::load2(k0f, K0 + d * 16, K1 + d * 16);
    \\    GlimmerVisNax::load2(k1f, K2 + d * 16, K3 + d * 16);
    \\    GlimmerVisNax::mma<float, T, T, false, true>(S[0], S[1], qf, k0f, k1f);
    \\  }
    \\
    \\  S[0] *= scale_log2e;
    \\  S[1] *= scale_log2e;
    \\  if (!full_k) {
    \\    #pragma clang loop unroll(full)
    \\    for (short ik = 0; ik < TK; ++ik) {
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 8; ++j) {
    \\        const int col = c0 + ik * 16 + cc.x + (j & 3);
    \\        if (col >= seg_len) S[ik][j] = -INFINITY;
    \\      }
    \\    }
    \\  }
    \\
    \\  float2 nm = mx_s;
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < 2; ++r) {
    \\    const float t0 = metal::max(metal::max(S[0][r * 4], S[0][r * 4 + 1]),
    \\                                metal::max(S[0][r * 4 + 2], S[0][r * 4 + 3]));
    \\    const float t1 = metal::max(metal::max(S[1][r * 4], S[1][r * 4 + 1]),
    \\                                metal::max(S[1][r * 4 + 2], S[1][r * 4 + 3]));
    \\    float t = metal::max(t0, t1);
    \\    t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
    \\    t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
    \\    nm[r] = metal::max(nm[r], t);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short ik = 0; ik < TK; ++ik) {
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; ++j) S[ik][j] = metal::exp2(S[ik][j] - nm[j >> 2]);
    \\  }
    \\  float2 rs = float2(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < 2; ++r) {
    \\    const float t0 = (S[0][r * 4] + S[0][r * 4 + 1]) + (S[0][r * 4 + 2] + S[0][r * 4 + 3]);
    \\    const float t1 = (S[1][r * 4] + S[1][r * 4 + 1]) + (S[1][r * 4 + 2] + S[1][r * 4 + 3]);
    \\    float t = t0 + t1;
    \\    t += metal::simd_shuffle_xor(t, ushort(1));
    \\    t += metal::simd_shuffle_xor(t, ushort(8));
    \\    rs[r] = t;
    \\  }
    \\  const float2 fac = metal::exp2(mx_s - nm);
    \\  mx_s = nm;
    \\  sm_s = sm_s * fac + rs;
    \\  #pragma clang loop unroll_count(2)
    \\  for (short d = 0; d < TD; ++d) {
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; ++j) O[d][j] *= fac[j >> 2];
    \\  }
    \\  metal::vec<half, 8> ph[TK];
    \\  #pragma clang loop unroll(full)
    \\  for (short ik = 0; ik < TK; ++ik) {
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; ++j) ph[ik][j] = half(S[ik][j]);
    \\  }
    \\  metal::simdgroup_barrier(metal::mem_flags::mem_none);
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (short d = 0; d < TD; d += 2) {
    \\    #pragma clang loop unroll(full)
    \\    for (short ik = 0; ik < TK; ++ik) {
    \\      const int vr = c0 + ik * 16 + cc.y;
    \\      const device T* V0 = Vp + (size_t)(full_k ? vr : metal::min(vr, seg_len - 1)) * HD_STRIDE + cc.x + d * 16;
    \\      const device T* V1 = Vp + (size_t)(full_k ? (vr + 8) : metal::min(vr + 8, seg_len - 1)) * HD_STRIDE + cc.x + d * 16;
    \\      tfrag v0f, v1f;
    \\      GlimmerVisNax::load2(v0f, V0, V1);
    \\      GlimmerVisNax::load2(v1f, V0 + 16, V1 + 16);
    \\      GlimmerVisNax::mma<float, half, T, false, false>(O[d], O[d + 1], ph[ik], v0f, v1f);
    \\    }
    \\  }
    \\}
    \\
    \\const float2 inv_l = float2(1.0f) / sm_s;
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < 2; ++r) {
    \\  const int qr = cc.y + r * 8;
    \\  if (qr < q_rows) {
    \\    device T* out_row = out + (size_t)(row0 + qr) * HD_STRIDE + hq * BD + cc.x;
    \\    const float sc = inv_l[r];
    \\    #pragma clang loop unroll(full)
    \\    for (short d = 0; d < TD; ++d) {
    \\      metal::vec<T, 4> res;
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 4; ++j) res[j] = T(O[d][r * 4 + j] * sc);
    \\      *(device metal::vec<T, 4>*)(out_row + d * 16) = res;
    \\    }
    \\  }
    \\}
;

// ── 4. Varlen Bidirectional BD=96 Flash Attention — M1-M4 SIMD Fallback (7,680 B TG) ──

pub const ATTN_SIMD_SOURCE: [:0]const u8 =
    \\constexpr int H = 16;
    \\constexpr int BD = 96;
    \\constexpr int HD_STRIDE = H * BD;
    \\constexpr int BQ = 64;
    \\constexpr int BK = 32;
    \\constexpr int LDK = BK + 8; // 40
    \\constexpr int LDV = BD + 8; // 104
    \\constexpr int NT = 256;
    \\constexpr int NW = BD / 8; // 12
    \\// SMEM = max(96*40=3840, 32*104=3328) = 3840 bf16 = 7,680 B <= 8,192 B!
    \\constexpr int SMEM = (LDK * BD > BK * LDV) ? (LDK * BD) : (BK * LDV);
    \\
    \\const uint num_tiles = uint(tile_desc_shape[0]);
    \\const uint tqx = threadgroup_position_in_grid.x;
    \\const int hq = int(threadgroup_position_in_grid.y);
    \\if (tqx >= num_tiles || hq >= H) return;
    \\
    \\const int q_start = int(tile_desc[(size_t)tqx * 3u + 0u]);
    \\const int seg_start = int(tile_desc[(size_t)tqx * 3u + 1u]);
    \\const int seg_end = int(tile_desc[(size_t)tqx * 3u + 2u]);
    \\const int seg_len = seg_end - seg_start;
    \\if (seg_len <= 0) return;
    \\
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
    \\const int q_rows = metal::min(BQ, seg_end - q_start);
    \\constexpr float scale_log2e = 0.14724444606020815f;
    \\
    \\const device T* Kp = k + (size_t)seg_start * HD_STRIDE + hq * BD;
    \\const device T* Vp = v + (size_t)seg_start * HD_STRIDE + hq * BD;
    \\
    \\alignas(16) threadgroup T KVs[SMEM];
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\
    \\const short2 sc = glimmer_vis_simd_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const short tm = 8 * short(warp);
    \\const int Ks_off = sm * LDK + sn;
    \\const int Vs_off = sm * LDV + sn;
    \\
    \\float2 Qfrag[NW];
    \\{
    \\  const int qr = tm + sm;
    \\  if (qr < q_rows) {
    \\    const device T* Qrow = q + (size_t)(q_start + qr) * HD_STRIDE + hq * BD;
    \\    for (int dd = 0; dd < NW; ++dd) {
    \\      const metal::vec<T, 2> p = *(const device metal::vec<T, 2>*)(Qrow + dd * 8 + sn);
    \\      Qfrag[dd] = float2(float(p.x), float(p.y));
    \\    }
    \\  } else {
    \\    for (int dd = 0; dd < NW; ++dd) Qfrag[dd] = float2(0.0f);
    \\  }
    \\}
    \\
    \\float2 Ofrag[NW];
    \\for (int i = 0; i < NW; ++i) Ofrag[i] = float2(0.0f);
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\const int nk = (seg_len + BK - 1) / BK;
    \\for (int kb = 0; kb < nk; ++kb) {
    \\  const int c0 = kb * BK;
    \\  const int rows_k = metal::min(BK, seg_len - c0);
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * NW; i += NT) {
    \\    const int r = i % BK;
    \\    const int c8 = i / BK;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      w = *((const device uint4*)(Kp + (size_t)(c0 + r) * HD_STRIDE) + c8);
    \\    }
    \\    thread T* e = (thread T*)&w;
    \\    const int cb = c8 * 8;
    \\    Ks[(cb + 0) * LDK + r] = e[0];
    \\    Ks[(cb + 1) * LDK + r] = e[1];
    \\    Ks[(cb + 2) * LDK + r] = e[2];
    \\    Ks[(cb + 3) * LDK + r] = e[3];
    \\    Ks[(cb + 4) * LDK + r] = e[4];
    \\    Ks[(cb + 5) * LDK + r] = e[5];
    \\    Ks[(cb + 6) * LDK + r] = e[6];
    \\    Ks[(cb + 7) * LDK + r] = e[7];
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  float2 Sfrag[BK / 8];
    \\  for (int i = 0; i < BK / 8; ++i) Sfrag[i] = float2(0.0f);
    \\  for (int dd = 0; dd < NW; ++dd) {
    \\    const float2 qf = Qfrag[dd];
    \\    const int kbase = Ks_off + dd * 8 * LDK;
    \\    glimmer_vis_simd_mma(Sfrag[0], qf, float2(float(Ks[kbase + 0]), float(Ks[kbase + 1])));
    \\    glimmer_vis_simd_mma(Sfrag[1], qf, float2(float(Ks[kbase + 8]), float(Ks[kbase + 9])));
    \\    glimmer_vis_simd_mma(Sfrag[2], qf, float2(float(Ks[kbase + 16]), float(Ks[kbase + 17])));
    \\    glimmer_vis_simd_mma(Sfrag[3], qf, float2(float(Ks[kbase + 24]), float(Ks[kbase + 25])));
    \\  }
    \\  for (int i = 0; i < BK / 8; ++i) Sfrag[i] *= scale_log2e;
    \\
    \\  if (rows_k < BK) {
    \\    for (int kt = 0; kt < BK / 8; ++kt) {
    \\      for (int jj = 0; jj < 2; ++jj) {
    \\        if (c0 + kt * 8 + sn + jj >= seg_len) Sfrag[kt][jj] = -INFINITY;
    \\      }
    \\    }
    \\  }
    \\
    \\  float block_max = max_score;
    \\  for (int kt = 0; kt < BK / 8; ++kt) block_max = metal::max(block_max, glimmer_vis_row_max(Sfrag[kt]));
    \\  const float fac = metal::exp2(max_score - block_max);
    \\  max_score = block_max;
    \\  float block_sum = 0.0f;
    \\  for (int kt = 0; kt < BK / 8; ++kt) {
    \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - block_max);
    \\    block_sum += glimmer_vis_row_sum(Sfrag[kt]);
    \\  }
    \\  sum_score = sum_score * fac + block_sum;
    \\  for (int dd = 0; dd < NW; ++dd) Ofrag[dd] *= fac;
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * NW; i += NT) {
    \\    const int r = i / NW;
    \\    const int c8 = i % NW;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      w = *((const device uint4*)(Vp + (size_t)(c0 + r) * HD_STRIDE) + c8);
    \\    }
    \\    *(threadgroup uint4*)(Vs + r * LDV + c8 * 8) = w;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  for (int dd = 0; dd < NW; ++dd) {
    \\    for (int kt = 0; kt < BK / 8; ++kt) {
    \\      const int vbase = Vs_off + kt * 8 * LDV + dd * 8;
    \\      glimmer_vis_simd_mma(Ofrag[dd], Sfrag[kt], float2(float(Vs[vbase]), float(Vs[vbase + 1])));
    \\    }
    \\  }
    \\}
    \\
    \\const int qr = tm + sm;
    \\if (qr < q_rows) {
    \\  const float inv_l = 1.0f / sum_score;
    \\  device T* out_row = out + (size_t)(q_start + qr) * HD_STRIDE + hq * BD;
    \\  for (int dd = 0; dd < NW; ++dd) {
    \\    const float2 ov = Ofrag[dd] * inv_l;
    \\    *(device metal::vec<T, 2>*)(out_row + dd * 8 + sn) = metal::vec<T, 2>(T(ov.x), T(ov.y));
    \\  }
    \\}
;

// ── 5. Fused Optional Bias-Add + Exact Erf GELU (0 B TG) ──

pub const GELU_BIAS_SOURCE: [:0]const u8 =
    \\const uint N = uint(x_shape[0]);
    \\const uint D = uint(x_shape[1]);
    \\const uint c4 = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint col = c4 * 4u;
    \\if (row >= N || col >= D) return;
    \\
    \\const metal::vec<T, 4> x4 = *(const device metal::vec<T, 4>*)(x + (size_t)row * D + col);
    \\metal::vec<T, 4> b4;
    \\if (HAS_BIAS) {
    \\  b4 = *(const device metal::vec<T, 4>*)(bias + col);
    \\}
    \\constexpr float inv_sqrt2 = 0.70710678118654752440f;
    \\metal::vec<T, 4> out4;
    \\#pragma clang loop unroll(full)
    \\for (uint j = 0u; j < 4u; ++j) {
    \\  float v = float(x4[j]);
    \\  if (HAS_BIAS) v = float(T(v + float(b4[j])));
    \\  out4[j] = T(0.5f * v * (1.0f + glimmer_vis_erf(v * inv_sqrt2)));
    \\}
    \\*(device metal::vec<T, 4>*)(y + (size_t)row * D + col) = out4;
;

// ── 6. Fused Optional FP32 2x2 Video Avg-Pool + 2x2 Channel-Outer Pixel-Shuffle (0 B TG) ──

pub const POOL_SHUFFLE_SOURCE: [:0]const u8 =
    \\constexpr uint D = 1536u;
    \\const uint c = thread_position_in_grid.x;
    \\const uint out_tok = thread_position_in_grid.y;
    \\const uint grid_t = uint(dims[0]);
    \\const uint grid_h = uint(dims[1]);
    \\const uint grid_w = uint(dims[2]);
    \\const uint pf = uint(dims[3]); // 1 (image) or 2 (video vcr=4)
    \\if (pf == 0u) return;
    \\
    \\const uint ph = grid_h / pf;
    \\const uint pw = grid_w / pf;
    \\const uint oh = ph >> 1u;
    \\const uint ow = pw >> 1u;
    \\const uint out_per_frame = oh * ow;
    \\const uint total_out = grid_t * out_per_frame;
    \\if (c >= D || out_tok >= total_out) return;
    \\
    \\const uint t = out_tok / out_per_frame;
    \\const uint rem = out_tok - t * out_per_frame;
    \\const uint oy = rem / ow;
    \\const uint ox = rem - oy * ow;
    \\const size_t frame_base = (size_t)t * grid_h * grid_w;
    \\
    \\metal::vec<T, 4> out4;
    \\if (pf == 1u) {
    \\  const uint y0 = oy * 2u;
    \\  const uint x0 = ox * 2u;
    \\  out4[0] = x[(frame_base + (size_t)(y0 + 0u) * grid_w + (x0 + 0u)) * D + c];
    \\  out4[1] = x[(frame_base + (size_t)(y0 + 0u) * grid_w + (x0 + 1u)) * D + c];
    \\  out4[2] = x[(frame_base + (size_t)(y0 + 1u) * grid_w + (x0 + 0u)) * D + c];
    \\  out4[3] = x[(frame_base + (size_t)(y0 + 1u) * grid_w + (x0 + 1u)) * D + c];
    \\} else {
    \\  // Video compression ratio = 4 (pf = 2): FP32 2x2 avg-pool -> BF16 -> 2x2 channel-outer pixel_shuffle.
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < 4u; ++s) {
    \\    const uint ry = s >> 1u;
    \\    const uint rx = s & 1u;
    \\    const uint py0 = (oy * 2u + ry) * pf;
    \\    const uint px0 = (ox * 2u + rx) * pf;
    \\    float sum = 0.0f;
    \\    for (uint dy = 0u; dy < pf; ++dy) {
    \\      for (uint dx = 0u; dx < pf; ++dx) {
    \\        sum += float(x[(frame_base + (size_t)(py0 + dy) * grid_w + (px0 + dx)) * D + c]);
    \\      }
    \\    }
    \\    out4[s] = T(sum / float(pf * pf));
    \\  }
    \\}
    \\*(device metal::vec<T, 4>*)(y + (size_t)out_tok * (4u * D) + (size_t)c * 4u) = out4;
;

// ── Precompiled Metallib Specs (6 total functions, 0 runtime MSL compilation) ──

pub const metallib_specs_array = [_]custom.KernelSpec{
    .{
        .name = "sushi_glimmer_vision_pos_add",
        .source = if (custom.is_codegen) POS_ADD_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "pos_table", .ty = .{ .param = "T" } },
            .{ .name = "indices", .ty = .{ .fixed = .uint32 } },
            .{ .name = "weights", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
        },
    },
    .{
        .name = "sushi_glimmer_vision_rope2d",
        .source = if (custom.is_codegen) ROPE2D_SOURCE else "",
        .inputs = &.{
            .{ .name = "q_in", .ty = .{ .param = "T" } },
            .{ .name = "k_in", .ty = .{ .param = "T" } },
            .{ .name = "q_bias", .ty = .{ .param = "T" } },
            .{ .name = "k_bias", .ty = .{ .param = "T" } },
            .{ .name = "cos_half", .ty = .{ .fixed = .float32 } },
            .{ .name = "sin_half", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = .{ .param = "T" } },
            .{ .name = "k_out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
        },
    },
    .{
        .name = "sushi_glimmer_vision_attn_nax",
        .nax = true,
        .header = if (custom.is_codegen) GLIMMER_VIS_NAX_HEADER else "",
        .source = if (custom.is_codegen) ATTN_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .param = "T" } },
            .{ .name = "k", .ty = .{ .param = "T" } },
            .{ .name = "v", .ty = .{ .param = "T" } },
            .{ .name = "tile_desc", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
        },
    },
    .{
        .name = "sushi_glimmer_vision_attn_simd",
        .header = if (custom.is_codegen) GLIMMER_VIS_SIMD_HEADER else "",
        .source = if (custom.is_codegen) ATTN_SIMD_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .param = "T" } },
            .{ .name = "k", .ty = .{ .param = "T" } },
            .{ .name = "v", .ty = .{ .param = "T" } },
            .{ .name = "tile_desc", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
        },
    },
    .{
        .name = "sushi_glimmer_vision_gelu_bias",
        .header = if (custom.is_codegen) GLIMMER_VIS_ERF_HEADER else "",
        .source = if (custom.is_codegen) GELU_BIAS_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "bias", .ty = .{ .param = "T" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
            .{ .name = "HAS_BIAS", .kind = .fc_bool },
        },
    },
    .{
        .name = "sushi_glimmer_vision_pool_shuffle",
        .source = if (custom.is_codegen) POOL_SHUFFLE_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "dims", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &vis_dtypes },
        },
    },
};

pub const metallib_specs: []const custom.KernelSpec = &metallib_specs_array;
