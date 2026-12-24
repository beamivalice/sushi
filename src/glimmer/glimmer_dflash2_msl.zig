//! Pure MSL kernel sources and `metallib_specs` for Muse-Glimmer-1.5 DFlash-2 speculative drafter.
//! Imports ONLY `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
//!
//! All 14 custom kernels are precompiled into `sushi.metallib` (zero runtime MSL compilation),
//! stay strictly <= 8 KiB TG SRAM on main hot paths (zero Apple10 occupancy cliff), and have zero `alloca`.
//!
//! Kernels:
//! 1.  `sushi_dflash2_dyn_conv`:           Vectorized dynamic grouped causal convolution (`k=2, g=16`) + optional residual add (0 B TG).
//! 2.  `sushi_dflash2_qknorm_rope`:        Fused per-head RMSNorm + half-split RoPE in `[L, H*D]` layout (0 B TG).
//! 3.  `sushi_dflash2_qknorm_rope_pair`:   Fused `(Q, K)` per-head RMSNorm + half-split RoPE in one launch (0 B TG).
//! 4.  `sushi_dflash2_kv_ring_write`:      Fused `k_norm` + half-split RoPE + BF16/F32 ring scatter for `(K, V)` (0 B TG).
//! 5.  `sushi_dflash2_swa_attn`:           Single-pass bidirectional SWA-2048 attention (2,080 B TG; F32 / D != 128 / GQA > 8).
//! 6.  `sushi_dflash2_swa_attn_nax`:       Metal 4 NAX native-BF16 `matmul2d` bidirectional SWA-2048 (`D=128, GQA<=16`, 5,184 B TG).
//! 7.  `sushi_dflash2_swa_attn_simd16`:    Metal 3.2 FA2 split-Q `simdgroup_half8x8` bidirectional SWA-2048 (`D=128, GQA<=8`, 6,400 B TG).
//! 8.  `sushi_dflash2_swa_attn_reduce`:    Split-K attention merge for `swa_attn_nax` & `swa_attn_simd16` (`splits <= 32`, 0 B TG).
//! 9.  `sushi_dflash2_swiglu`:             Fused `silu(gate) * up` (0 B TG).
//! 10. `sushi_dflash2_topk_part` /
//!     `sushi_dflash2_topk_merge`:         Exact deterministic 1-pass top-K (`K <= 32`) over `[m, V]` logits (4,108 B TG).
//! 11. `sushi_dflash2_selector_edges`:     Fused bigram transition edge scores `<pred(a) * H(h_t), succ(b)>` (2,048 B TG).
//! 12. `sushi_dflash2_bf16_skinny_mm_nax`: Metal 4 NAX native-BF16 skinny-M (`M<=32`) matmul with interleaved K-split (8 KiB TG @ KS=8).
//! 13. `sushi_dflash2_bf16_skinny_mm`:     Metal 3.2 `simdgroup_half8x8` K-parallel (`BM=16, BN=8, KS=4, BK=32`, 6,144 B TG) + scalar fallback (`M=1` / F32 / odd-K).

const custom = @import("../tensor/metallib_custom.zig");

const dflash_floats = [_]custom.Dtype{ .bfloat16, .float32 };

// ── Shared Metal Headers ──

pub const DFLASH2_COMMON_HEADER: [:0]const u8 =
    \\static constexpr constant float DFLASH2_LOG2E = 1.4426950408889634f;
    \\
    \\template <typename T, size_t Bytes = sizeof(T)>
    \\struct Dflash2Io;
    \\
    \\template <typename T>
    \\struct Dflash2Io<T, 2> {
    \\  __attribute__((always_inline)) static inline float4 ld4(const device T* ptr) {
    \\    const vec<T, 4> v = *(const device vec<T, 4>*)ptr;
    \\    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    \\  }
    \\  __attribute__((always_inline)) static inline void st4(device T* ptr, float4 v) {
    \\    *(device vec<T, 4>*)ptr = vec<T, 4>(T(v.x), T(v.y), T(v.z), T(v.w));
    \\  }
    \\};
    \\
    \\template <typename T>
    \\struct Dflash2Io<T, 4> {
    \\  __attribute__((always_inline)) static inline float4 ld4(const device T* ptr) {
    \\    return *(const device float4*)ptr;
    \\  }
    \\  __attribute__((always_inline)) static inline void st4(device T* ptr, float4 v) {
    \\    *(device float4*)ptr = v;
    \\  }
    \\};
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline float4 dflash2_ld4(const device T* ptr) {
    \\  return Dflash2Io<T>::ld4(ptr);
    \\}
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline void dflash2_st4(device T* ptr, float4 v) {
    \\  Dflash2Io<T>::st4(ptr, v);
    \\}
    \\
    \\__attribute__((always_inline)) static inline half4 dflash2_bf16x4_to_h4(uint2 u) {
    \\  const float4 f = as_type<float4>(uint4(
    \\      (u.x & 0xFFFFu) << 16, u.x & 0xFFFF0000u,
    \\      (u.y & 0xFFFFu) << 16, u.y & 0xFFFF0000u));
    \\  return half4(clamp(f, -65504.0f, 65504.0f));
    \\}
;

pub const DFLASH2_NAX_HEADER: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\static constexpr constant float DFLASH2_LOG2E = 1.4426950408889634f;
;

pub const DFLASH2_TOPK_HEADER: [:0]const u8 =
    \\__attribute__((always_inline)) static inline bool dflash2_better(float va, uint ia, float vb, uint ib) {
    \\  return (va > vb) || (va == vb && ia < ib);
    \\}
    \\
    \\static inline void dflash2_bitonic_sort_512(
    \\    threadgroup float* bv,
    \\    threadgroup uint* bi,
    \\    uint tid) {
    \\  for (uint k = 2u; k <= 512u; k <<= 1u) {
    \\    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
    \\      const uint p = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
    \\      const uint q = p | j;
    \\      const bool desc = ((p & k) == 0u);
    \\      const float vp = bv[p];
    \\      const float vq = bv[q];
    \\      const uint ip = bi[p];
    \\      const uint iq = bi[q];
    \\      const bool p_better = dflash2_better(vp, ip, vq, iq);
    \\      if (desc ? (!p_better) : p_better) {
    \\        bv[p] = vq;
    \\        bv[q] = vp;
    \\        bi[p] = iq;
    \\        bi[q] = ip;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
;

// ── 1. Dynamic Grouped Causal Convolution (0 B TG SRAM, zero alloca) ──
//
// x:    [L, H]
// dyn:  [L, 2 * KSIZE * groups]  (logical [L, 2, KSIZE, groups], groups = H / GSIZE)
// base: [2, KSIZE, H]
// res:  [L, H] (only read when ADD_RESIDUAL is true)
// y:    [L, H]
//
// out[row, col] = sum_{tap=0..KSIZE-1} (base[HALF, tap, col] + dyn[row, HALF, tap, col / GSIZE]) * x[row - tap, col]
//                 (+ res[row, col] if ADD_RESIDUAL)
// Positions with row < tap read 0 (self-contained block).

pub const DYN_CONV_SOURCE: [:0]const u8 =
    \\const uint L = uint(x_shape[0]);
    \\const uint H = uint(x_shape[1]);
    \\const uint ks = uint(KSIZE);
    \\const uint gs = uint(GSIZE);
    \\const uint groups = H / gs;
    \\const uint half_idx = uint(HALF);
    \\const uint row = threadgroup_position_in_grid.y;
    \\if (row >= L) return;
    \\const size_t base_half = (size_t)half_idx * ks * H;
    \\const size_t dyn_row_half = ((size_t)row * 2u + half_idx) * (ks * groups);
    \\const uint col0 = thread_position_in_grid.x * 4u;
    \\if (col0 >= H) return;
    \\if ((gs % 4u) == 0u && col0 + 3u < H) {
    \\  const uint grp = col0 / gs;
    \\  float4 acc = float4(0.0f);
    \\  for (uint tap = 0u; tap < ks; ++tap) {
    \\    const float4 val = (row >= tap) ? dflash2_ld4<T>(x + (size_t)(row - tap) * H + col0) : float4(0.0f);
    \\    const float4 bk = dflash2_ld4<T>(base + base_half + (size_t)tap * H + col0);
    \\    const float dk = float(dyn[dyn_row_half + (size_t)tap * groups + grp]);
    \\    acc = fma(bk + dk, val, acc);
    \\  }
    \\  if (ADD_RESIDUAL) {
    \\    acc += dflash2_ld4<T>(res + (size_t)row * H + col0);
    \\  }
    \\  dflash2_st4<T>(y + (size_t)row * H + col0, acc);
    \\  return;
    \\}
    \\for (uint off = 0u; off < 4u; ++off) {
    \\  const uint col = col0 + off;
    \\  if (col >= H) break;
    \\  const uint grp = col / gs;
    \\  float acc = 0.0f;
    \\  for (uint tap = 0u; tap < ks; ++tap) {
    \\    const float val = (row >= tap) ? float(x[(size_t)(row - tap) * H + col]) : 0.0f;
    \\    const float bk = float(base[base_half + (size_t)tap * H + col]);
    \\    const float dk = float(dyn[dyn_row_half + (size_t)tap * groups + grp]);
    \\    acc = fma(bk + dk, val, acc);
    \\  }
    \\  if (ADD_RESIDUAL) {
    \\    acc += float(res[(size_t)row * H + col]);
    \\  }
    \\  y[(size_t)row * H + col] = T(acc);
    \\}
;

// ── 2. Fused Per-Head RMSNorm + Half-Split RoPE (0 B TG SRAM, zero alloca) ──
//
// x: [L, N_HEADS * D]
// w: [D]
// y: [L, N_HEADS * D]
// Supports D <= 128, D % 2 == 0. Grid: (32, N_HEADS, L), Group: (32, 1, 1).

pub const QKNORM_ROPE_SOURCE: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint h = threadgroup_position_in_grid.y;
    \\const uint tok = threadgroup_position_in_grid.z;
    \\const uint dim = uint(D);
    \\const uint half_d = dim >> 1u;
    \\const size_t off = ((size_t)tok * uint(N_HEADS) + h) * dim;
    \\const device T* xr = x + off;
    \\device T* yr = y + off;
    \\const uint p0 = lane;
    \\const uint p1 = lane + 32u;
    \\const bool a0 = (p0 < half_d);
    \\const bool a1 = (p1 < half_d);
    \\const float x0_lo = a0 ? float(xr[p0]) : 0.0f;
    \\const float x0_hi = a0 ? float(xr[p0 + half_d]) : 0.0f;
    \\const float x1_lo = a1 ? float(xr[p1]) : 0.0f;
    \\const float x1_hi = a1 ? float(xr[p1 + half_d]) : 0.0f;
    \\const float ss = simd_sum(fma(x0_lo, x0_lo, fma(x0_hi, x0_hi, fma(x1_lo, x1_lo, x1_hi * x1_hi))));
    \\const float inv_rms = rsqrt(ss / float(dim) + eps);
    \\const float log_theta = log(theta);
    \\const float pos = float(start_pos + int(tok));
    \\const float inv_dim = -2.0f / float(dim);
    \\if (a0) {
    \\  const float k_lo = x0_lo * inv_rms * float(w[p0]);
    \\  const float k_hi = x0_hi * inv_rms * float(w[p0 + half_d]);
    \\  const float ang = pos * exp(float(p0) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  yr[p0] = T(fma(k_lo, cs, -k_hi * sn));
    \\  yr[p0 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\}
    \\if (a1) {
    \\  const float k_lo = x1_lo * inv_rms * float(w[p1]);
    \\  const float k_hi = x1_hi * inv_rms * float(w[p1 + half_d]);
    \\  const float ang = pos * exp(float(p1) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  yr[p1] = T(fma(k_lo, cs, -k_hi * sn));
    \\  yr[p1 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\}
;

// ── 2b. Fused (Q, K) Per-Head RMSNorm + Half-Split RoPE (0 B TG SRAM, zero alloca) ──
//
// q: [L, N_Q * D], qw: [D], q_out: [L, N_Q * D]
// k: [L, N_KV * D], kw: [D], k_out: [L, N_KV * D]
// Supports D <= 128, D % 2 == 0. Grid: (32, N_Q + N_KV, L), Group: (32, 1, 1).

pub const QKNORM_ROPE_PAIR_SOURCE: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint h_all = threadgroup_position_in_grid.y;
    \\const uint tok = threadgroup_position_in_grid.z;
    \\const uint n_q = uint(N_Q);
    \\const bool is_k = (h_all >= n_q);
    \\const uint h = is_k ? (h_all - n_q) : h_all;
    \\const uint nh = is_k ? uint(N_KV) : n_q;
    \\const uint dim = uint(D);
    \\const uint half_d = dim >> 1u;
    \\const size_t off = ((size_t)tok * nh + h) * dim;
    \\const device T* xr = (is_k ? k : q) + off;
    \\const device T* wr = is_k ? kw : qw;
    \\device T* yr = (is_k ? k_out : q_out) + off;
    \\const uint p0 = lane;
    \\const uint p1 = lane + 32u;
    \\const bool a0 = (p0 < half_d);
    \\const bool a1 = (p1 < half_d);
    \\const float x0_lo = a0 ? float(xr[p0]) : 0.0f;
    \\const float x0_hi = a0 ? float(xr[p0 + half_d]) : 0.0f;
    \\const float x1_lo = a1 ? float(xr[p1]) : 0.0f;
    \\const float x1_hi = a1 ? float(xr[p1 + half_d]) : 0.0f;
    \\const float ss = simd_sum(fma(x0_lo, x0_lo, fma(x0_hi, x0_hi, fma(x1_lo, x1_lo, x1_hi * x1_hi))));
    \\const float inv_rms = rsqrt(ss / float(dim) + eps);
    \\const float log_theta = log(theta);
    \\const float pos = float(start_pos + int(tok));
    \\const float inv_dim = -2.0f / float(dim);
    \\if (a0) {
    \\  const float k_lo = x0_lo * inv_rms * float(wr[p0]);
    \\  const float k_hi = x0_hi * inv_rms * float(wr[p0 + half_d]);
    \\  const float ang = pos * exp(float(p0) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  yr[p0] = T(fma(k_lo, cs, -k_hi * sn));
    \\  yr[p0 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\}
    \\if (a1) {
    \\  const float k_lo = x1_lo * inv_rms * float(wr[p1]);
    \\  const float k_hi = x1_hi * inv_rms * float(wr[p1 + half_d]);
    \\  const float ang = pos * exp(float(p1) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  yr[p1] = T(fma(k_lo, cs, -k_hi * sn));
    \\  yr[p1 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\}
;

// ── 3. Fused k_norm + Half-Split RoPE + Ring KV Scatter (0 B TG SRAM, zero alloca) ──
//
// k_in:   [T, N_KV * D]
// v_in:   [T, N_KV * D]
// k_norm: [D]
// k_ring: [N_KV, RING_CAP, D] (written in place)
// v_ring: [N_KV, RING_CAP, D] (written in place)
// Grid: (32, N_KV, T), Group: (32, 1, 1).

pub const KV_RING_WRITE_SOURCE: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint h = threadgroup_position_in_grid.y;
    \\const uint tok = threadgroup_position_in_grid.z;
    \\const uint dim = uint(D);
    \\const uint half_d = dim >> 1u;
    \\const size_t src_off = ((size_t)tok * uint(N_KV) + h) * dim;
    \\const uint pos_u = uint(start_pos + int(tok));
    \\const uint slot = pos_u % uint(RING_CAP);
    \\const size_t dst_off = ((size_t)h * uint(RING_CAP) + slot) * dim;
    \\const device T* kr = k_in + src_off;
    \\const device T* vr = v_in + src_off;
    \\device T* kd = k_ring + dst_off;
    \\device T* vd = v_ring + dst_off;
    \\const uint p0 = lane;
    \\const uint p1 = lane + 32u;
    \\const bool a0 = (p0 < half_d);
    \\const bool a1 = (p1 < half_d);
    \\const float x0_lo = a0 ? float(kr[p0]) : 0.0f;
    \\const float x0_hi = a0 ? float(kr[p0 + half_d]) : 0.0f;
    \\const float x1_lo = a1 ? float(kr[p1]) : 0.0f;
    \\const float x1_hi = a1 ? float(kr[p1 + half_d]) : 0.0f;
    \\const float ss = simd_sum(fma(x0_lo, x0_lo, fma(x0_hi, x0_hi, fma(x1_lo, x1_lo, x1_hi * x1_hi))));
    \\const float inv_rms = rsqrt(ss / float(dim) + eps);
    \\const float log_theta = log(theta);
    \\const float pos = float(pos_u);
    \\const float inv_dim = -2.0f / float(dim);
    \\if (a0) {
    \\  const float k_lo = x0_lo * inv_rms * float(k_norm[p0]);
    \\  const float k_hi = x0_hi * inv_rms * float(k_norm[p0 + half_d]);
    \\  const float ang = pos * exp(float(p0) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  kd[p0] = T(fma(k_lo, cs, -k_hi * sn));
    \\  kd[p0 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\  vd[p0] = vr[p0];
    \\  vd[p0 + half_d] = vr[p0 + half_d];
    \\}
    \\if (a1) {
    \\  const float k_lo = x1_lo * inv_rms * float(k_norm[p1]);
    \\  const float k_hi = x1_hi * inv_rms * float(k_norm[p1 + half_d]);
    \\  const float ang = pos * exp(float(p1) * inv_dim * log_theta);
    \\  const float cs = cos(ang);
    \\  const float sn = sin(ang);
    \\  kd[p1] = T(fma(k_lo, cs, -k_hi * sn));
    \\  kd[p1 + half_d] = T(fma(k_hi, cs, k_lo * sn));
    \\  vd[p1] = vr[p1];
    \\  vd[p1 + half_d] = vr[p1 + half_d];
    \\}
;

// ── 4. Bidirectional SWA-2048 Attention over [ring_kv, block_kv] (2,080 B TG SRAM, zero alloca) ──
//
// q:      [L, N_Q * D]
// k_ring: [N_KV, RING_CAP, D]
// v_ring: [N_KV, RING_CAP, D]
// k_blk:  [L, N_KV * D]
// v_blk:  [L, N_KV * D]
// out:    [L, N_Q * D]
//
// Grid: (128, L, N_Q), Group: (128, 1, 1) — 4 simdgroups split keys per (q_idx, q_head).
// Supports D <= 128, D % 4 == 0, WINDOW == 0 (full) or WINDOW > 0 (sliding window).

pub const SWA_ATTN_SOURCE: [:0]const u8 =
    \\const uint L = uint(q_shape[0]);
    \\const uint q_idx = threadgroup_position_in_grid.y;
    \\const uint q_h = threadgroup_position_in_grid.z;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint dim = uint(D);
    \\const uint d0 = lane * 4u;
    \\const bool active = (d0 < dim);
    \\const uint gqa = uint(N_Q) / uint(N_KV);
    \\const uint kv_h = q_h / gqa;
    \\
    \\const int q_pos = anchor_pos + int(q_idx);
    \\const int win_lo = (WINDOW > 0) ? (q_pos - WINDOW + 1) : ctx_start;
    \\const int eff_start = max(ctx_start, win_lo);
    \\const int ctx_cnt = max(0, ctx_end - eff_start);
    \\const int total_k = ctx_cnt + int(L);
    \\
    \\const size_t q_off = ((size_t)q_idx * uint(N_Q) + q_h) * dim + d0;
    \\const float4 qv = active ? dflash2_ld4<T>(q + q_off) : float4(0.0f);
    \\
    \\float m_sg = -INFINITY;
    \\float l_sg = 0.0f;
    \\float4 acc_sg = float4(0.0f);
    \\
    \\const size_t ring_head_base = (size_t)kv_h * uint(RING_CAP) * dim + d0;
    \\const uint ring_cap_u = uint(RING_CAP);
    \\const uint n_kv_u = uint(N_KV);
    \\const float scale_log2 = scale * DFLASH2_LOG2E;
    \\
    \\uint slot = (int(sg) < ctx_cnt) ? (uint(eff_start + int(sg)) % ring_cap_u) : 0u;
    \\const int ring_hi = min(total_k, ctx_cnt);
    \\int ki = int(sg);
    \\for (; ki < ring_hi; ki += 4) {
    \\  float4 kv = float4(0.0f);
    \\  float4 vv = float4(0.0f);
    \\  if (active) {
    \\    const size_t koff = ring_head_base + (size_t)slot * dim;
    \\    kv = dflash2_ld4<T>(k_ring + koff);
    \\    vv = dflash2_ld4<T>(v_ring + koff);
    \\  }
    \\  const float score = simd_sum(dot(qv, kv)) * scale_log2;
    \\  const float m_new = max(m_sg, score);
    \\  const float alpha = (m_sg == -INFINITY) ? 0.0f : exp2(m_sg - m_new);
    \\  const float p = (score == -INFINITY) ? 0.0f : exp2(score - m_new);
    \\  acc_sg = fma(acc_sg, float4(alpha), vv * p);
    \\  l_sg = fma(l_sg, alpha, p);
    \\  m_sg = m_new;
    \\  if (ring_cap_u > 4u) {
    \\    slot += 4u;
    \\    if (slot >= ring_cap_u) slot -= ring_cap_u;
    \\  } else {
    \\    slot = (slot + 4u) % ring_cap_u;
    \\  }
    \\}
    \\for (; ki < total_k; ki += 4) {
    \\  float4 kv = float4(0.0f);
    \\  float4 vv = float4(0.0f);
    \\  if (active) {
    \\    const uint j = uint(ki - ctx_cnt);
    \\    const size_t boff = ((size_t)j * n_kv_u + kv_h) * dim + d0;
    \\    kv = dflash2_ld4<T>(k_blk + boff);
    \\    vv = dflash2_ld4<T>(v_blk + boff);
    \\  }
    \\  const float score = simd_sum(dot(qv, kv)) * scale_log2;
    \\  const float m_new = max(m_sg, score);
    \\  const float alpha = (m_sg == -INFINITY) ? 0.0f : exp2(m_sg - m_new);
    \\  const float p = (score == -INFINITY) ? 0.0f : exp2(score - m_new);
    \\  acc_sg = fma(acc_sg, float4(alpha), vv * p);
    \\  l_sg = fma(l_sg, alpha, p);
    \\  m_sg = m_new;
    \\}
    \\
    \\threadgroup float sg_m[4];
    \\threadgroup float sg_l[4];
    \\threadgroup float4 sg_o[4 * 32];
    \\if (lane == 0u) {
    \\  sg_m[sg] = m_sg;
    \\  sg_l[sg] = l_sg;
    \\}
    \\sg_o[sg * 32u + lane] = acc_sg;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0u) {
    \\  const float m0 = sg_m[0];
    \\  const float m1 = sg_m[1];
    \\  const float m2 = sg_m[2];
    \\  const float m3 = sg_m[3];
    \\  const float m_all = max(max(m0, m1), max(m2, m3));
    \\  const float w0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - m_all);
    \\  const float w1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - m_all);
    \\  const float w2 = (m2 == -INFINITY) ? 0.0f : exp2(m2 - m_all);
    \\  const float w3 = (m3 == -INFINITY) ? 0.0f : exp2(m3 - m_all);
    \\  const float l_all = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
    \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    \\  if (active) {
    \\    const float4 o = (sg_o[0u * 32u + lane] * w0 + sg_o[1u * 32u + lane] * w1 +
    \\                      sg_o[2u * 32u + lane] * w2 + sg_o[3u * 32u + lane] * w3) * inv_l;
    \\    dflash2_st4<T>(out + q_off, o);
    \\  }
    \\}
;

// ── 4b. Metal 4 NAX Bidirectional SWA-2048 Attention (BF16, D=128, GQA<=16, 5,248 B TG SRAM) ──
//
// Packs `Q_PER_TG = 16 / GQA` query positions x `GQA` heads sharing `kv_h` into one 16x128 NAX tile
// (for Glimmer DFlash-2: `N_Q=32, N_KV=8 -> GQA=4, Q_PER_TG=4`, so 4x4=16 rows per TG!).
// Dispatches `q_blk` fastest (`tg_x = (kv_h * num_splits + sp) * n_qblk + qb`) so sibling `q_blk`
// TGs reading the exact same `(kv_h, sp)` KV slice share L2/SLC cache lines.
//
// q:        [L, N_Q * 128]        (bfloat16)
// k_ring:   [N_KV, RING_CAP, 128] (bfloat16)
// v_ring:   [N_KV, RING_CAP, 128] (bfloat16)
// k_blk:    [L, N_KV * 128]       (bfloat16)
// v_blk:    [L, N_KV * 128]       (bfloat16)
// meta:     [4] int32             { ctx_start, ctx_end, anchor_pos, num_splits }
// scale:    float32 scalar
// out_buf:  [L, N_Q * 128]        (bfloat16, when !SPLIT_K)
// part_out: [L, N_Q, splits, 128] (float32, when SPLIT_K)
// part_ml:  [L, N_Q, splits, 2]   (float32 `{peak_log2, z}`, when SPLIT_K)
//
// Grid: (N_KV * splits * ceil(L / Q_PER_TG) * 128, 1, 1), Group: (128, 1, 1).

pub const SWA_ATTN_NAX_SOURCE: [:0]const u8 =
    \\constexpr uint BD = 128u;
    \\const uint GQA = uint(N_Q) / uint(N_KV);
    \\const uint Q_PER_TG = 16u / GQA;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\const uint r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    \\const uint c = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    \\const uint d = sg * 32u;
    \\const uint h = tid >> 3u;
    \\const uint sub = tid & 7u;
    \\
    \\const uint L = uint(q_shape[0]);
    \\const int ctx_start = meta[0];
    \\const int ctx_end = meta[1];
    \\const int anchor_pos = meta[2];
    \\const uint num_splits = SPLIT_K ? uint(meta[3]) : 1u;
    \\const uint n_qblk = (L + Q_PER_TG - 1u) / Q_PER_TG;
    \\const uint tg_x = threadgroup_position_in_grid.x;
    \\const uint qb = tg_x % n_qblk;
    \\const uint ks = tg_x / n_qblk;
    \\const uint kv_h = SPLIT_K ? (ks / num_splits) : ks;
    \\const uint sp = SPLIT_K ? (ks % num_splits) : 0u;
    \\const uint q_base = qb * Q_PER_TG;
    \\const uint q_count = min(Q_PER_TG, L - q_base);
    \\const uint used_rows = q_count * GQA;
    \\
    \\const int q0_pos = anchor_pos + int(q_base);
    \\const int tg_win_lo = (WINDOW > 0) ? (q0_pos - WINDOW + 1) : ctx_start;
    \\const int tg_eff_start = max(ctx_start, tg_win_lo);
    \\const int ctx_cnt_tg = max(0, ctx_end - tg_eff_start);
    \\const int total_k_tg = ctx_cnt_tg + int(L);
    \\const uint chunk = SPLIT_K ? ((uint(total_k_tg) + num_splits - 1u) / num_splits) : uint(total_k_tg);
    \\const uint lo_rel = SPLIT_K ? (sp * chunk) : 0u;
    \\const uint hi_rel = SPLIT_K ? min(uint(total_k_tg), lo_rel + chunk) : uint(total_k_tg);
    \\const uint seg_len = (hi_rel > lo_rel) ? (hi_rel - lo_rel) : 0u;
    \\const uint ql_h = h / GQA;
    \\const uint qi_h = q_base + ql_h;
    \\const bool h_active = (h < used_rows);
    \\const int qh_pos = anchor_pos + int(qi_h);
    \\const int h_win_lo = (WINDOW > 0) ? (qh_pos - WINDOW + 1) : ctx_start;
    \\const int h_eff_start = max(ctx_start, h_win_lo);
    \\const uint h_min_rel = uint(max(0, h_eff_start - tg_eff_start));
    \\
    \\const device bfloat16_t* k_ring_h = k_ring + (size_t(kv_h) * uint(RING_CAP)) * BD;
    \\const device bfloat16_t* v_ring_h = v_ring + (size_t(kv_h) * uint(RING_CAP)) * BD;
    \\const device bfloat16_t* k_blk_h = k_blk + size_t(kv_h) * BD;
    \\const device bfloat16_t* v_blk_h = v_blk + size_t(kv_h) * BD;
    \\
    \\// Total TG SRAM: 4096 + 1024 + 64 = 5184 B (<= 8192 B, 4+ TG/slice on Apple10).
    \\// Native bfloat16_t matmul2d eliminates QSAFE qmax/barrier, FP16 clamping, and V_SHIFT.
    \\alignas(16) threadgroup float qk_scratch[1024];
    \\alignas(16) threadgroup bfloat16_t pv_h[512];
    \\threadgroup float alpha_tg[16];
    \\const float attn_scale = scale * DFLASH2_LOG2E;
    \\
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    \\auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint hi = 0u; hi < 2u; ++hi) {
    \\    const uint row16 = r + 8u * hi;
    \\    bfloat4 xh0 = as_type<bfloat4>(uint2(0u)), xh1 = as_type<bfloat4>(uint2(0u));
    \\    if (row16 < used_rows) {
    \\        const uint ql_r = row16 / GQA;
    \\        const uint gh_r = row16 - ql_r * GQA;
    \\        const uint qi_r = q_base + ql_r;
    \\        const uint qh_r = kv_h * GQA + gh_r;
    \\        const device bfloat16_t* qr = q + (size_t(qi_r) * uint(N_Q) + qh_r) * BD + d + c * 2u;
    \\        const uint4 qraw = *reinterpret_cast<const device uint4*>(qr);
    \\        xh0 = as_type<bfloat4>(qraw.xy);
    \\        xh1 = as_type<bfloat4>(qraw.zw);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        qa[hi * 4u + j] = xh0[j];
    \\        qa[8u + hi * 4u + j] = xh1[j];
    \\    }
    \\}
    \\
    \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    \\auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    \\auto vb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    \\auto acc = pv_op.template get_destination_cooperative_tensor<
    \\    metal::remove_addrspace_t<decltype(pa)>,
    \\    metal::remove_addrspace_t<decltype(vb)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;
    \\
    \\const uint blk_stride = uint(N_KV) * BD;
    \\const uint base_rel = lo_rel + r;
    \\const uint ring_cap_u = uint(RING_CAP);
    \\uint si_base = (ctx_cnt_tg > 0 && base_rel < uint(ctx_cnt_tg))
    \\    ? (uint(tg_eff_start + int(base_rel)) % ring_cap_u)
    \\    : 0u;
    \\float peak = -INFINITY, z = 0.0f;
    \\
    \\for (uint b = 0u; b < seg_len; b += 32u) {
    \\    auto st = qk_op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(qa)>,
    \\        metal::remove_addrspace_t<decltype(kb)>, float>();
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 16u; ++i) st[i] = 0.0f;
    \\    const bool all_ring = (lo_rel + b + 32u <= uint(ctx_cnt_tg));
    \\
    \\    uint si0 = si_base;
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\        bfloat4 x0 = as_type<bfloat4>(uint2(0u)), x1 = as_type<bfloat4>(uint2(0u));
    \\        if (all_ring || b + r + 8u * i < seg_len) {
    \\            const device bfloat16_t* kp;
    \\            if (all_ring) {
    \\                kp = k_ring_h + size_t(si0) * BD;
    \\            } else {
    \\                const uint gk = base_rel + b + 8u * i;
    \\                if (gk < uint(ctx_cnt_tg)) {
    \\                    const uint si = uint(tg_eff_start + int(gk)) % ring_cap_u;
    \\                    kp = k_ring_h + size_t(si) * BD;
    \\                } else {
    \\                    kp = k_blk_h + size_t(gk - uint(ctx_cnt_tg)) * blk_stride;
    \\                }
    \\            }
    \\            const uint4 kraw = *reinterpret_cast<const device uint4*>(kp + d + c * 2u);
    \\            x0 = as_type<bfloat4>(kraw.xy);
    \\            x1 = as_type<bfloat4>(kraw.zw);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\            kb[i * 4u + j] = x0[j];
    \\            kb[16u + i * 4u + j] = x1[j];
    \\        }
    \\        if (ring_cap_u > 8u) {
    \\            si0 += 8u;
    \\            if (si0 >= ring_cap_u) si0 -= ring_cap_u;
    \\        } else {
    \\            si0 = (si0 + 8u) % ring_cap_u;
    \\        }
    \\    }
    \\    qk_op.run(qa, kb, st);
    \\
    \\    float score[4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint aa = 0u; aa < 2u; ++aa) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint i = 0u; i < 2u; ++i) {
    \\            const uint u = aa * 8u + i * 4u;
    \\            *reinterpret_cast<threadgroup float4*>(qk_scratch + sg * 256u + (r + i * 8u) * 16u + c) =
    \\                float4(st[u], st[u + 1u], st[u + 2u], st[u + 3u]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for (uint k2 = 0u; k2 < 2u; ++k2) {
    \\            const uint idx = h * 16u + sub + k2 * 8u;
    \\            const float dot = (qk_scratch[idx] + qk_scratch[256u + idx])
    \\                            + (qk_scratch[512u + idx] + qk_scratch[768u + idx]);
    \\            const uint key_rel = b + aa * 16u + sub + k2 * 8u;
    \\            const uint gk = lo_rel + key_rel;
    \\            const bool valid_k = h_active && (key_rel < seg_len) && (gk >= uint(ctx_cnt_tg) || gk >= h_min_rel);
    \\            score[aa * 2u + k2] = valid_k ? (dot * attn_scale) : -INFINITY;
    \\        }
    \\        if (aa == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    float next = max(peak, max(max(score[0], score[1]), max(score[2], score[3])));
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) next = max(next, metal::simd_shuffle_xor(next, step));
    \\    const float alpha = (z > 0.0f && metal::isfinite(next)) ? exp2(peak - next) : 0.0f;
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const float pv = (score[j] > -INFINITY && metal::isfinite(next)) ? exp2(score[j] - next) : 0.0f;
    \\        pv_h[h * 32u + j * 8u + sub] = bfloat16_t(pv);
    \\        sum += pv;
    \\    }
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) sum += metal::simd_shuffle_xor(sum, step);
    \\    z = z * alpha + sum;
    \\    if (metal::isfinite(next)) peak = next;
    \\    if (sub == 0u) alpha_tg[h] = alpha;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const float a0 = alpha_tg[r];
    \\    const float a1 = alpha_tg[r + 8u];
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 16u; ++i) acc[i] *= ((i >> 2u) & 1u) ? a1 : a0;
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\        const bfloat4 ph = *reinterpret_cast<const threadgroup bfloat4*>(pv_h + (r + 8u * (i & 1u)) * 32u + (i >> 1u) * 16u + c);
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) pa[i * 4u + j] = ph[j];
    \\    }
    \\
    \\    uint si1 = si_base;
    \\    #pragma clang loop unroll(full)
    \\    for (uint rk = 0u; rk < 4u; ++rk) {
    \\        bfloat4 v0 = as_type<bfloat4>(uint2(0u)), v1 = as_type<bfloat4>(uint2(0u));
    \\        if (all_ring || b + r + 8u * rk < seg_len) {
    \\            const device bfloat16_t* vp;
    \\            if (all_ring) {
    \\                vp = v_ring_h + size_t(si1) * BD + d + c;
    \\            } else {
    \\                const uint gk = base_rel + b + 8u * rk;
    \\                if (gk < uint(ctx_cnt_tg)) {
    \\                    const uint si = uint(tg_eff_start + int(gk)) % ring_cap_u;
    \\                    vp = v_ring_h + size_t(si) * BD + d + c;
    \\                } else {
    \\                    vp = v_blk_h + size_t(gk - uint(ctx_cnt_tg)) * blk_stride + d + c;
    \\                }
    \\            }
    \\            v0 = *reinterpret_cast<const device bfloat4*>(vp);
    \\            v1 = *reinterpret_cast<const device bfloat4*>(vp + 16u);
    \\        }
    \\        const uint base_v = (rk >> 1u) * 16u + (rk & 1u) * 4u;
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\            vb[base_v + j] = v0[j];
    \\            vb[base_v + 8u + j] = v1[j];
    \\        }
    \\        if (ring_cap_u > 8u) {
    \\            si1 += 8u;
    \\            if (si1 >= ring_cap_u) si1 -= ring_cap_u;
    \\        } else {
    \\            si1 = (si1 + 8u) % ring_cap_u;
    \\        }
    \\    }
    \\    pv_op.run(pa, vb, acc);
    \\    if (all_ring) {
    \\        if (ring_cap_u > 32u) {
    \\            si_base += 32u;
    \\            if (si_base >= ring_cap_u) si_base -= ring_cap_u;
    \\        } else {
    \\            si_base = (si_base + 32u) % ring_cap_u;
    \\        }
    \\    }
    \\}
    \\
    \\if (sub == 0u) {
    \\    qk_scratch[h] = z;
    \\    qk_scratch[16u + h] = peak;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\// Recompute grid coordinates in epilogue so LLVM does not keep them live across the loop.
    \\const uint L_e = uint(q_shape[0]);
    \\const uint num_splits_e = SPLIT_K ? uint(meta[3]) : 1u;
    \\const uint n_qblk_e = (L_e + Q_PER_TG - 1u) / Q_PER_TG;
    \\const uint tg_x_e = threadgroup_position_in_grid.x;
    \\const uint qb_e = tg_x_e % n_qblk_e;
    \\const uint ks_e = tg_x_e / n_qblk_e;
    \\const uint kv_h_e = SPLIT_K ? (ks_e / num_splits_e) : ks_e;
    \\const uint sp_e = SPLIT_K ? (ks_e % num_splits_e) : 0u;
    \\const uint q_base_e = qb_e * Q_PER_TG;
    \\const uint q_count_e = min(Q_PER_TG, L_e - q_base_e);
    \\const uint used_e = q_count_e * GQA;
    \\
    \\if (!SPLIT_K) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const uint row16 = r + 8u * (g & 1u);
    \\        if (row16 < used_e) {
    \\            const uint ql = row16 / GQA;
    \\            const uint gh = row16 - ql * GQA;
    \\            const uint qi = q_base_e + ql;
    \\            const uint qh = kv_h_e * GQA + gh;
    \\            const float denom = qk_scratch[row16];
    \\            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    \\            const uint u = g * 4u;
    \\            const float4 ov = float4(acc[u], acc[u + 1u], acc[u + 2u], acc[u + 3u]) * inv;
    \\            const size_t o_off = (size_t(qi) * uint(N_Q) + qh) * BD + d + c + 16u * (g >> 1u);
    \\            *reinterpret_cast<device bfloat4*>(out_buf + o_off) = bfloat4(ov);
    \\        }
    \\    }
    \\} else {
    \\    if (tid < used_e) {
    \\        const uint ql = tid / GQA;
    \\        const uint gh = tid - ql * GQA;
    \\        const uint qi = q_base_e + ql;
    \\        const uint qh = kv_h_e * GQA + gh;
    \\        const size_t ml_row = (size_t(qi) * uint(N_Q) + qh) * size_t(num_splits_e) + size_t(sp_e);
    \\        part_ml[ml_row * 2u] = qk_scratch[16u + tid];
    \\        part_ml[ml_row * 2u + 1u] = qk_scratch[tid];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const uint row16 = r + 8u * (g & 1u);
    \\        if (row16 < used_e) {
    \\            const uint ql = row16 / GQA;
    \\            const uint gh = row16 - ql * GQA;
    \\            const uint qi = q_base_e + ql;
    \\            const uint qh = kv_h_e * GQA + gh;
    \\            const size_t p_row = (size_t(qi) * uint(N_Q) + qh) * size_t(num_splits_e) + size_t(sp_e);
    \\            const uint u = g * 4u;
    \\            *reinterpret_cast<device float4*>(part_out + p_row * BD + d + c + 16u * (g >> 1u)) =
    \\                float4(acc[u], acc[u + 1u], acc[u + 2u], acc[u + 3u]);
    \\        }
    \\    }
    \\}
;

// ── 4c. Metal 3.2 FA2 Split-Q Bidirectional SWA-2048 Attention (BF16, D=128, GQA<=8, 6,400 B TG SRAM) ──
//
// Each of 4 simdgroups owns the full D=128 for 8 Q-rows (`Q_PER_SG = 8 / GQA`, `Q_PER_TG = 4 * Q_PER_SG`).
// Zero cross-SG QK reduction, zero `qk_scratch`, zero `alpha_tg`; K and V are loaded ONCE per TG
// into shared `kv_tg[16 * 128]` (4,096 B). Uses `simdgroup_half8x8 -> simdgroup_float8x8` (M1-M4 safe).
//
// Grid: (N_KV * splits * ceil(L / Q_PER_TG) * 128, 1, 1), Group: (128, 1, 1).

pub const SWA_ATTN_SIMD16_SOURCE: [:0]const u8 =
    \\constexpr uint BD = 128u;
    \\constexpr uint BK = 16u;
    \\constexpr uint KT = 2u;
    \\const uint GQA = uint(N_Q) / uint(N_KV);
    \\const uint Q_PER_SG = 8u / GQA;
    \\const uint Q_PER_TG = 4u * Q_PER_SG;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\
    \\const uint L = uint(q_shape[0]);
    \\const int ctx_start = meta[0];
    \\const int ctx_end = meta[1];
    \\const int anchor_pos = meta[2];
    \\const uint num_splits = SPLIT_K ? uint(meta[3]) : 1u;
    \\const uint n_qblk = (L + Q_PER_TG - 1u) / Q_PER_TG;
    \\const uint tg_x = threadgroup_position_in_grid.x;
    \\const uint qb = tg_x % n_qblk;
    \\const uint ks = tg_x / n_qblk;
    \\const uint kv_h = SPLIT_K ? (ks / num_splits) : ks;
    \\const uint sp = SPLIT_K ? (ks % num_splits) : 0u;
    \\
    \\const uint tg_q_base = qb * Q_PER_TG;
    \\const uint sg_q_base = tg_q_base + sg * Q_PER_SG;
    \\const uint sg_q_cnt = (sg_q_base < L) ? min(Q_PER_SG, L - sg_q_base) : 0u;
    \\const uint sg_used_rows = sg_q_cnt * GQA;
    \\
    \\const int q0_pos = anchor_pos + int(tg_q_base);
    \\const int tg_win_lo = (WINDOW > 0) ? (q0_pos - WINDOW + 1) : ctx_start;
    \\const int tg_eff_start = max(ctx_start, tg_win_lo);
    \\const int ctx_cnt_tg = max(0, ctx_end - tg_eff_start);
    \\const int total_k_tg = ctx_cnt_tg + int(L);
    \\const uint chunk = SPLIT_K ? ((uint(total_k_tg) + num_splits - 1u) / num_splits) : uint(total_k_tg);
    \\const uint lo_rel = SPLIT_K ? (sp * chunk) : 0u;
    \\const uint hi_rel = SPLIT_K ? min(uint(total_k_tg), lo_rel + chunk) : uint(total_k_tg);
    \\const uint seg_len = (hi_rel > lo_rel) ? (hi_rel - lo_rel) : 0u;
    \\
    \\const device bfloat16_t* k_ring_h = k_ring + (size_t(kv_h) * uint(RING_CAP)) * BD;
    \\const device bfloat16_t* v_ring_h = v_ring + (size_t(kv_h) * uint(RING_CAP)) * BD;
    \\const device bfloat16_t* k_blk_h = k_blk + size_t(kv_h) * BD;
    \\const device bfloat16_t* v_blk_h = v_blk + size_t(kv_h) * BD;
    \\const uint blk_stride = uint(N_KV) * BD;
    \\
    \\// Total TG SRAM: 4,096 + 2,048 + 256 = 6,400 B (<= 8,192 B, high occupancy on M1-M4 & M5 fallback).
    \\alignas(16) threadgroup half kv_tg[BK * BD];
    \\alignas(16) threadgroup half p_tg[4u * 8u * 32u];
    \\threadgroup float row_tmp[4u * 16u];
    \\threadgroup half* my_p = p_tg + sg * (8u * 32u);
    \\
    \\const uint qr = lane >> 2u;
    \\const uint qc = (lane & 3u) * 8u;
    \\simdgroup_half8x8 qa[16];
    \\#pragma clang loop unroll(full)
    \\for (uint ch = 0u; ch < 4u; ++ch) {
    \\    uint4 qraw = uint4(0u);
    \\    if (qr < sg_used_rows) {
    \\        const uint ql = qr / GQA;
    \\        const uint gh = qr - ql * GQA;
    \\        qraw = *reinterpret_cast<const device uint4*>(
    \\            q + (size_t(sg_q_base + ql) * uint(N_Q) + kv_h * GQA + gh) * BD + ch * 32u + qc);
    \\    }
    \\    *reinterpret_cast<threadgroup half4*>(my_p + qr * 32u + qc) = dflash2_bf16x4_to_h4(qraw.xy);
    \\    *reinterpret_cast<threadgroup half4*>(my_p + qr * 32u + qc + 4u) = dflash2_bf16x4_to_h4(qraw.zw);
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (uint ik = 0u; ik < 4u; ++ik) {
    \\        simdgroup_load(qa[ch * 4u + ik], my_p + ik * 8u, 32u);
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
    \\simdgroup_float8x8 o_acc[16];
    \\#pragma clang loop unroll(full)
    \\for (uint id = 0u; id < 16u; ++id) {
    \\    o_acc[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\}
    \\
    \\const uint mat_r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    \\const uint mat_c = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    \\const uint ql_r = mat_r / GQA;
    \\const bool r_act = (mat_r < sg_used_rows);
    \\const int q_pos_r = anchor_pos + int(sg_q_base + ql_r);
    \\const int r_win_lo = (WINDOW > 0) ? (q_pos_r - WINDOW + 1) : ctx_start;
    \\const uint r_min_rel = uint(max(0, max(ctx_start, r_win_lo) - tg_eff_start));
    \\const float attn_scale = scale * DFLASH2_LOG2E;
    \\float peak = -INFINITY, z = 0.0f;
    \\
    \\const uint ld_r = tid >> 4u;
    \\const uint ld_c = (tid & 15u) * 8u;
    \\const uint ring_cap_u = uint(RING_CAP);
    \\uint si_base = (ctx_cnt_tg > 0 && lo_rel + ld_r < uint(ctx_cnt_tg))
    \\    ? (uint(tg_eff_start + int(lo_rel + ld_r)) % ring_cap_u)
    \\    : 0u;
    \\
    \\for (uint b = 0u; b < seg_len; b += BK) {
    \\    const bool all_ring = (lo_rel + b + BK <= uint(ctx_cnt_tg));
    \\    uint si = si_base;
    \\    #pragma clang loop unroll(full)
    \\    for (uint r0 = 0u; r0 < BK; r0 += 8u) {
    \\        uint4 kraw = uint4(0u);
    \\        if (all_ring) {
    \\            kraw = *reinterpret_cast<const device uint4*>(k_ring_h + size_t(si) * BD + ld_c);
    \\            if (ring_cap_u > 8u) {
    \\                si += 8u;
    \\                if (si >= ring_cap_u) si -= ring_cap_u;
    \\            } else {
    \\                si = (si + 8u) % ring_cap_u;
    \\            }
    \\        } else {
    \\            const uint key_r = b + r0 + ld_r;
    \\            if (key_r < seg_len) {
    \\                const uint gk = lo_rel + key_r;
    \\                if (gk < uint(ctx_cnt_tg)) {
    \\                    const uint slot = uint(tg_eff_start + int(gk)) % ring_cap_u;
    \\                    kraw = *reinterpret_cast<const device uint4*>(k_ring_h + size_t(slot) * BD + ld_c);
    \\                } else {
    \\                    kraw = *reinterpret_cast<const device uint4*>(k_blk_h + size_t(gk - uint(ctx_cnt_tg)) * blk_stride + ld_c);
    \\                }
    \\            }
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(kv_tg + (r0 + ld_r) * BD + ld_c) = dflash2_bf16x4_to_h4(kraw.xy);
    \\        *reinterpret_cast<threadgroup half4*>(kv_tg + (r0 + ld_r) * BD + ld_c + 4u) = dflash2_bf16x4_to_h4(kraw.zw);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    simdgroup_float8x8 st[KT];
    \\    #pragma clang loop unroll(full)
    \\    for (uint jk = 0u; jk < KT; ++jk) st[jk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    #pragma clang loop unroll(full)
    \\    for (uint ik = 0u; ik < 16u; ++ik) {
    \\        simdgroup_half8x8 kb_m[KT];
    \\        #pragma clang loop unroll(full)
    \\        for (uint jk = 0u; jk < KT; ++jk) {
    \\            simdgroup_load(kb_m[jk], kv_tg + (jk * 8u) * BD + ik * 8u, BD, ulong2(0), true);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint jk = 0u; jk < KT; ++jk) {
    \\            simdgroup_multiply_accumulate(st[jk], qa[ik], kb_m[jk], st[jk]);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    uint siv = si_base;
    \\    #pragma clang loop unroll(full)
    \\    for (uint r0 = 0u; r0 < BK; r0 += 8u) {
    \\        uint4 vraw = uint4(0u);
    \\        if (all_ring) {
    \\            vraw = *reinterpret_cast<const device uint4*>(v_ring_h + size_t(siv) * BD + ld_c);
    \\            if (ring_cap_u > 8u) {
    \\                siv += 8u;
    \\                if (siv >= ring_cap_u) siv -= ring_cap_u;
    \\            } else {
    \\                siv = (siv + 8u) % ring_cap_u;
    \\            }
    \\        } else {
    \\            const uint key_r = b + r0 + ld_r;
    \\            if (key_r < seg_len) {
    \\                const uint gk = lo_rel + key_r;
    \\                if (gk < uint(ctx_cnt_tg)) {
    \\                    const uint slot = uint(tg_eff_start + int(gk)) % ring_cap_u;
    \\                    vraw = *reinterpret_cast<const device uint4*>(v_ring_h + size_t(slot) * BD + ld_c);
    \\                } else {
    \\                    vraw = *reinterpret_cast<const device uint4*>(v_blk_h + size_t(gk - uint(ctx_cnt_tg)) * blk_stride + ld_c);
    \\                }
    \\            }
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(kv_tg + (r0 + ld_r) * BD + ld_c) = dflash2_bf16x4_to_h4(vraw.xy);
    \\        *reinterpret_cast<threadgroup half4*>(kv_tg + (r0 + ld_r) * BD + ld_c + 4u) = dflash2_bf16x4_to_h4(vraw.zw);
    \\    }
    \\
    \\    float mx = peak;
    \\    #pragma clang loop unroll(full)
    \\    for (uint jk = 0u; jk < KT; ++jk) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint e = 0u; e < 2u; ++e) {
    \\            const uint key_rel = b + jk * 8u + mat_c + e;
    \\            const uint gk = lo_rel + key_rel;
    \\            const bool ok = r_act && (key_rel < seg_len) && (gk >= uint(ctx_cnt_tg) || gk >= r_min_rel);
    \\            const float sc = ok ? (st[jk].thread_elements()[e] * attn_scale) : -INFINITY;
    \\            st[jk].thread_elements()[e] = sc;
    \\            mx = max(mx, sc);
    \\        }
    \\    }
    \\    mx = max(mx, simd_shuffle_xor(mx, 1));
    \\    mx = max(mx, simd_shuffle_xor(mx, 8));
    \\    const float alpha = (z > 0.0f && metal::isfinite(mx)) ? exp2(peak - mx) : 0.0f;
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint jk = 0u; jk < KT; ++jk) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint e = 0u; e < 2u; ++e) {
    \\            const float sc = st[jk].thread_elements()[e];
    \\            const float pv = (sc > -INFINITY && metal::isfinite(mx)) ? exp2(sc - mx) : 0.0f;
    \\            my_p[mat_r * BK + jk * 8u + mat_c + e] = half(clamp(pv, 0.0f, 65504.0f));
    \\            sum += pv;
    \\        }
    \\    }
    \\    sum += simd_shuffle_xor(sum, 1);
    \\    sum += simd_shuffle_xor(sum, 8);
    \\    z = z * alpha + sum;
    \\    if (metal::isfinite(mx)) peak = mx;
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint id = 0u; id < 16u; ++id) {
    \\        o_acc[id].thread_elements()[0] *= alpha;
    \\        o_acc[id].thread_elements()[1] *= alpha;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint jk = 0u; jk < KT; ++jk) {
    \\        simdgroup_half8x8 pa;
    \\        simdgroup_load(pa, my_p + jk * 8u, BK);
    \\        #pragma clang loop unroll(full)
    \\        for (uint id = 0u; id < 16u; ++id) {
    \\            simdgroup_half8x8 vb_m;
    \\            simdgroup_load(vb_m, kv_tg + (jk * 8u) * BD + id * 8u, BD);
    \\            simdgroup_multiply_accumulate(o_acc[id], pa, vb_m, o_acc[id]);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (all_ring) {
    \\        if (ring_cap_u > BK) {
    \\            si_base += BK;
    \\            if (si_base >= ring_cap_u) si_base -= ring_cap_u;
    \\        } else {
    \\            si_base = (si_base + BK) % ring_cap_u;
    \\        }
    \\    }
    \\}
    \\
    \\if (mat_c == 0u) {
    \\    row_tmp[sg * 16u + mat_r] = z;
    \\    row_tmp[sg * 16u + 8u + mat_r] = peak;
    \\}
    \\simdgroup_barrier(mem_flags::mem_threadgroup);
    \\threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(my_p);
    \\if (!SPLIT_K) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint id = 0u; id < 16u; ++id) {
    \\        simdgroup_store(o_acc[id], o_tmp, 8u);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint i = lane; i < 64u; i += 32u) {
    \\            const uint r = i >> 3u, c = i & 7u;
    \\            if (r < sg_used_rows) {
    \\                const uint ql = r / GQA;
    \\                const uint gh = r - ql * GQA;
    \\                const float denom = row_tmp[sg * 16u + r];
    \\                const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    \\                out_buf[(size_t(sg_q_base + ql) * uint(N_Q) + kv_h * GQA + gh) * BD + id * 8u + c] =
    \\                    bfloat16_t(o_tmp[i] * inv);
    \\            }
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\} else {
    \\    if (lane < sg_used_rows) {
    \\        const uint ql = lane / GQA;
    \\        const uint gh = lane - ql * GQA;
    \\        const size_t ml_row = (size_t(sg_q_base + ql) * uint(N_Q) + kv_h * GQA + gh) * size_t(num_splits) + size_t(sp);
    \\        part_ml[ml_row * 2u] = row_tmp[sg * 16u + 8u + lane];
    \\        part_ml[ml_row * 2u + 1u] = row_tmp[sg * 16u + lane];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint id = 0u; id < 16u; ++id) {
    \\        simdgroup_store(o_acc[id], o_tmp, 8u);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint i = lane; i < 64u; i += 32u) {
    \\            const uint r = i >> 3u, c = i & 7u;
    \\            if (r < sg_used_rows) {
    \\                const uint ql = r / GQA;
    \\                const uint gh = r - ql * GQA;
    \\                const size_t p_row = (size_t(sg_q_base + ql) * uint(N_Q) + kv_h * GQA + gh) * size_t(num_splits) + size_t(sp);
    \\                part_out[p_row * BD + id * 8u + c] = o_tmp[i];
    \\            }
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
;

// ── 4d. Split-K Attention Reduce (0 B TG SRAM, splits <= 32, base-2 log) ──
//
// part_out: [L, N_Q, splits, 128] (float32)
// part_ml:  [L, N_Q, splits, 2]   (float32 `{peak_log2, z}`)
// out_buf:  [L, N_Q * 128]        (bfloat16)
// Grid: (N_Q * 128, L, 1), Group: (128, 1, 1).

pub const SWA_ATTN_REDUCE_SOURCE: [:0]const u8 =
    \\const uint head = threadgroup_position_in_grid.x;
    \\const uint q_idx = threadgroup_position_in_grid.y;
    \\const uint d = thread_position_in_threadgroup.x;
    \\const uint lane = d & 31u;
    \\const uint hq = uint(part_out_shape[1]);
    \\const uint splits = uint(part_out_shape[2]);
    \\const size_t row = size_t(q_idx) * size_t(hq) + size_t(head);
    \\const float2 ml = (lane < splits)
    \\    ? reinterpret_cast<const device float2*>(part_ml)[row * size_t(splits) + size_t(lane)]
    \\    : float2(-INFINITY, 0.0f);
    \\const float peak = simd_max(ml.x);
    \\const float w = (lane < splits && ml.y > 0.0f && metal::isfinite(peak)) ? exp2(ml.x - peak) : 0.0f;
    \\const float total = simd_sum(w * ml.y);
    \\float val = 0.0f;
    \\const device float* po = part_out + row * size_t(splits) * 128u + d;
    \\for (uint i = 0u; i < splits; ++i) {
    \\    val += simd_broadcast(w, ushort(i)) * po[size_t(i) * 128u];
    \\}
    \\out_buf[row * 128u + d] = bfloat16_t(total > 0.0f ? (val / total) : 0.0f);
;

// ── 5. Fused SwiGLU `silu(gate) * up` (0 B TG SRAM, zero alloca) ──

pub const SWIGLU_SOURCE: [:0]const u8 =
    \\const size_t n = (size_t)gate_shape[0] * (size_t)gate_shape[1];
    \\const size_t i = (size_t)thread_position_in_grid.x;
    \\if (i >= n) return;
    \\const float g = float(gate[i]);
    \\const float u = float(up[i]);
    \\y[i] = T((g / (1.0f + exp(-g))) * u);
;

// ── 6a. Exact Deterministic 1-Pass Top-K Stage 1 (4,108 B TG SRAM, zero alloca) ──
//
// logits: [M, V]
// part_v: [M, N_CHUNKS, K] (float32)
// part_i: [M, N_CHUNKS, K] (uint32)
// Grid: (256, N_CHUNKS, M), Group: (256, 1, 1). Supports 1 <= K <= 32.

pub const TOPK_PART_SOURCE: [:0]const u8 =
    \\const uint V = uint(logits_shape[1]);
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint chunk = threadgroup_position_in_grid.y;
    \\const uint row = threadgroup_position_in_grid.z;
    \\const uint n_chunks = uint(N_CHUNKS);
    \\const uint k_out = uint(K);
    \\const uint chunk_size = (V + n_chunks - 1u) / n_chunks;
    \\const uint chunk_start = min(chunk * chunk_size, V);
    \\const uint chunk_end = min(chunk_start + chunk_size, V);
    \\const uint chunk_len = chunk_end - chunk_start;
    \\const size_t out_base = ((size_t)row * n_chunks + chunk) * k_out;
    \\if (chunk_len == 0u) {
    \\  if (tid < k_out) {
    \\    part_v[out_base + tid] = -INFINITY;
    \\    part_i[out_base + tid] = 0xFFFFFFFFu;
    \\  }
    \\  return;
    \\}
    \\threadgroup float bv[512];
    \\threadgroup uint bi[512];
    \\threadgroup atomic_uint buf_cnt;
    \\threadgroup float thresh;
    \\threadgroup uint thresh_i;
    \\if (tid == 0u) {
    \\  atomic_store_explicit(&buf_cnt, 0u, memory_order_relaxed);
    \\  thresh = -INFINITY;
    \\  thresh_i = 0xFFFFFFFFu;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\const device T* row_ptr = logits + (size_t)row * V;
    \\const uint n_steps = (chunk_len + 255u) >> 8u;
    \\for (uint step = 0u; step < n_steps; ++step) {
    \\  const uint idx = chunk_start + step * 256u + tid;
    \\  if (idx < chunk_end) {
    \\    float v = float(row_ptr[idx]);
    \\    if (isnan(v)) v = -INFINITY;
    \\    if (dflash2_better(v, idx, thresh, thresh_i)) {
    \\      const uint pos = atomic_fetch_add_explicit(&buf_cnt, 1u, memory_order_relaxed);
    \\      if (pos < 512u) {
    \\        bv[pos] = v;
    \\        bi[pos] = idx;
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint cur = atomic_load_explicit(&buf_cnt, memory_order_relaxed);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (cur > 256u || step + 1u == n_steps) {
    \\    if (tid >= cur) {
    \\      bv[tid] = -INFINITY;
    \\      bi[tid] = 0xFFFFFFFFu;
    \\    }
    \\    if (tid + 256u >= cur) {
    \\      bv[tid + 256u] = -INFINITY;
    \\      bi[tid + 256u] = 0xFFFFFFFFu;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    dflash2_bitonic_sort_512(bv, bi, tid);
    \\    if (tid == 0u) {
    \\      atomic_store_explicit(&buf_cnt, k_out, memory_order_relaxed);
    \\      thresh = bv[k_out - 1u];
    \\      thresh_i = bi[k_out - 1u];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (tid < k_out) {
    \\  part_v[out_base + tid] = bv[tid];
    \\  part_i[out_base + tid] = bi[tid];
    \\}
;

// ── 6b. Exact Deterministic Top-K Stage 2 Merge (4,096 B TG SRAM, zero alloca) ──
//
// part_v: [M, N_CHUNKS, K] (float32), N_CHUNKS * K <= 512
// part_i: [M, N_CHUNKS, K] (uint32)
// cand_v: [M, K] (float32)
// cand_i: [M, K] (uint32)
// Grid: (256, M, 1), Group: (256, 1, 1).

pub const TOPK_MERGE_SOURCE: [:0]const u8 =
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint total = uint(N_CHUNKS) * uint(K);
    \\const size_t in_base = (size_t)row * total;
    \\threadgroup float bv[512];
    \\threadgroup uint bi[512];
    \\if (tid < total) {
    \\  bv[tid] = part_v[in_base + tid];
    \\  bi[tid] = part_i[in_base + tid];
    \\} else {
    \\  bv[tid] = -INFINITY;
    \\  bi[tid] = 0xFFFFFFFFu;
    \\}
    \\const uint t2 = tid + 256u;
    \\if (t2 < total) {
    \\  bv[t2] = part_v[in_base + t2];
    \\  bi[t2] = part_i[in_base + t2];
    \\} else {
    \\  bv[t2] = -INFINITY;
    \\  bi[t2] = 0xFFFFFFFFu;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\dflash2_bitonic_sort_512(bv, bi, tid);
    \\if (tid < uint(K)) {
    \\  const size_t out_base = (size_t)row * uint(K);
    \\  cand_v[out_base + tid] = bv[tid];
    \\  cand_i[out_base + tid] = bi[tid];
    \\}
;

// ── 7. Bigram Candidate Selector Edge Scoring (2,048 B TG SRAM, zero alloca) ──
//
// hp:        [M_POS, RANK]        hidden_projection(hidden[1..])
// pred_cb:   [V, RANK]            candidate_selector.predecessor_codebook
// succ_cb:   [V, RANK]            candidate_selector.successor_codebook
// cand_ids:  [M_POS, K]           uint32 candidate token ids per draft position
// anchor_id: uint32 scalar
// edges:     [M_POS, K, K]        float32; edges[0, 0, b] uses anchor_id, edges[t>0, a, b] uses cand_ids[t-1, a]
//
// Grid: (128, M_POS, K), Group: (128, 1, 1) — 4 simdgroups, supports RANK <= 512.

pub const SELECTOR_EDGES_SOURCE: [:0]const u8 =
    \\const uint t = threadgroup_position_in_grid.y;
    \\if (t >= uint(hp_shape[0])) return;
    \\const uint a = threadgroup_position_in_grid.z;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint rank = uint(RANK);
    \\const uint k_top = uint(K);
    \\const size_t out_row = ((size_t)t * k_top + a) * k_top;
    \\if (t == 0u && a > 0u) {
    \\  if (tid < k_top) {
    \\    edges[out_row + tid] = 0.0f;
    \\  }
    \\  return;
    \\}
    \\const uint cb_vocab = uint(pred_cb_shape[0]);
    \\const uint pred_tok = (t == 0u) ? anchor_id : cand_ids[(size_t)(t - 1u) * k_top + a];
    \\const bool pred_ok = (pred_tok < cb_vocab);
    \\const device T* pred_row = pred_cb + (size_t)(pred_ok ? pred_tok : 0u) * rank;
    \\const device T* hp_row = hp + (size_t)t * rank;
    \\threadgroup float ph[512];
    \\for (uint r = tid; r < rank; r += 128u) {
    \\  ph[r] = pred_ok ? (float(pred_row[r]) * float(hp_row[r])) : 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint b = sg; b < k_top; b += 4u) {
    \\  const uint succ_tok = cand_ids[(size_t)t * k_top + b];
    \\  float dot_val = 0.0f;
    \\  if (succ_tok < cb_vocab) {
    \\    const device T* succ_row = succ_cb + (size_t)succ_tok * rank;
    \\    float acc = 0.0f;
    \\    for (uint r = lane; r < rank; r += 32u) {
    \\      acc = fma(ph[r], float(succ_row[r]), acc);
    \\    }
    \\    dot_val = simd_sum(acc);
    \\  }
    \\  if (lane == 0u) {
    \\    edges[out_row + b] = dot_val;
    \\  }
    \\}
;

// ── 8. Metal 4 NAX Native-BF16 Skinny-M Matmul (interleaved K-split, zero splitk_accum pass) ──
//
// x: [M, K] (bfloat16)
// w: [N, K] (bfloat16)
// y: [M, N] (bfloat16)
// Grid: (ceil(N / 32) * (KS * 32), ceil(M / 16), 1), Group: (KS * 32, 1, 1).
// Compile-time KS in {8, 16}: KS=8 uses BK=32 (8 KiB TG), KS=16 uses BK=64 (16 KiB TG).
// Supports arbitrary M >= 1 (16-row tiles), arbitrary N >= 1, K % 32 == 0.
// On M5 Max (40 cores, 614.4 GB/s):
//   M=16, N=1664, K=6656 (KS=8, BK=32): 41.9 us (534.6 GB/s = 87.0% peak DRAM BW, 8,192 B TG).
//   M=15, N=256,  K=6656 (KS=16, BK=64): 12.0 us (302.3 GB/s, 16,384 B TG).

pub const BF16_SKINNY_MM_NAX_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_shape[0]);
    \\const uint n0 = threadgroup_position_in_grid.x * 32u;
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (n0 >= N || m0 >= M) return;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint m_lim = min(16u, M - m0);
    \\const uint n_lim = min(32u, N - n0);
    \\constexpr uint BK = (KS == 16) ? 64u : 32u;
    \\
    \\auto tx = metal::tensor<device bfloat16_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
    \\    const_cast<device bfloat16_t*>(x + size_t(m0) * K), metal::dextents<int32_t, 2>(int(K), int(m_lim)));
    \\auto tw = metal::tensor<device bfloat16_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
    \\    const_cast<device bfloat16_t*>(w + size_t(n0) * K), metal::dextents<int32_t, 2>(int(K), int(n_lim)));
    \\constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\auto acc = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    \\#pragma clang loop unroll(full)
    \\for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;
    \\
    \\const uint k_stride = uint(KS) * BK;
    \\for (uint k = sg * BK; k < K; k += k_stride) {
    \\    auto sx = tx.slice(int(k), 0);
    \\    auto sw = tw.slice(int(k), 0);
    \\    op.run(sx, sw, acc);
    \\}
    \\
    \\// Tree reduction across KS SGs (KS in {8, 16}; 8 KiB / 16 KiB TG SRAM).
    \\// Indexed as [sg_slot * 512 + g * 128 + lane * 4] for bank-conflict-free float4 loads/stores.
    \\constexpr uint HALF_KS = uint(KS) / 2u;
    \\alignas(16) threadgroup float red[HALF_KS * 512u];
    \\if (sg >= HALF_KS) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        *reinterpret_cast<threadgroup float4*>(red + (sg - HALF_KS) * 512u + g * 128u + lane * 4u) =
    \\            float4(acc[g * 4u], acc[g * 4u + 1u], acc[g * 4u + 2u], acc[g * 4u + 3u]);
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg < HALF_KS) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const float4 v = *reinterpret_cast<const threadgroup float4*>(red + sg * 512u + g * 128u + lane * 4u);
    \\        acc[g * 4u + 0u] += v.x;
    \\        acc[g * 4u + 1u] += v.y;
    \\        acc[g * 4u + 2u] += v.z;
    \\        acc[g * 4u + 3u] += v.w;
    \\    }
    \\}
    \\for (uint half_s = HALF_KS >> 1u; half_s > 0u; half_s >>= 1u) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg >= half_s && sg < half_s * 2u) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint g = 0u; g < 4u; ++g) {
    \\            *reinterpret_cast<threadgroup float4*>(red + (sg - half_s) * 512u + g * 128u + lane * 4u) =
    \\                float4(acc[g * 4u], acc[g * 4u + 1u], acc[g * 4u + 2u], acc[g * 4u + 3u]);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg < half_s) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint g = 0u; g < 4u; ++g) {
    \\            const float4 v = *reinterpret_cast<const threadgroup float4*>(red + sg * 512u + g * 128u + lane * 4u);
    \\            acc[g * 4u + 0u] += v.x;
    \\            acc[g * 4u + 1u] += v.y;
    \\            acc[g * 4u + 2u] += v.z;
    \\            acc[g * 4u + 3u] += v.w;
    \\        }
    \\    }
    \\}
    \\if (sg == 0u) {
    \\    const uint r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    \\    const uint c = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const uint row = m0 + r + 8u * (g & 1u);
    \\        const uint col = n0 + c + 16u * (g >> 1u);
    \\        if (row < M && col < N) {
    \\            const uint u = g * 4u;
    \\            const float4 v = float4(acc[u], acc[u + 1u], acc[u + 2u], acc[u + 3u]);
    \\            if (col + 3u < N) {
    \\                *reinterpret_cast<device bfloat4*>(y + size_t(row) * N + col) = bfloat4(v);
    \\            } else {
    \\                for (uint j = 0u; j < 4u && col + j < N; ++j) {
    \\                    y[size_t(row) * N + col + j] = bfloat16_t(v[j]);
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
;

// ── 9. Non-NAX Metal 3.2 `simdgroup_half8x8` + SIMD Skinny-M Matmul (6,144 B TG SRAM, zero alloca) ──
//
// x: [M, K], w: [N, K], y: [M, N] (T = bfloat16 | float32).
// Fast path (`T == bfloat16`, `M >= 2`, `K % 32 == 0`):
//   BM=16, BN=8, KS=4, BK=32 K-parallel `simdgroup_half8x8 -> simdgroup_float8x8` with software-pipelined
//   `uint4` loads and ZERO `threadgroup_barrier` inside the K-loop (6,144 B TG SRAM).
//   Grid: (ceil(N / 8) * 128, ceil(M / 16), 1), Group: (128, 1, 1).
//   On M5 Max cold DRAM (`M=16, N=1664, K=6656`): 50.3 us (446.0 GB/s vs 285.9 us / 78.4 GB/s scalar, 5.69x).
// Fallback (`T == float32` or `M == 1` or `K % 32 != 0`):
//   Grid: (N * (KS * 32), ceil(M / 16), 1), Group: (KS * 32, 1, 1), KS in {4, 8}.

pub const BF16_SKINNY_MM_SOURCE: [:0]const u8 =
    \\const uint M = uint(x_shape[0]);
    \\const uint K = uint(x_shape[1]);
    \\const uint N = uint(w_shape[0]);
    \\const uint m0 = threadgroup_position_in_grid.y * 16u;
    \\if (m0 >= M) return;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint m_lim = min(16u, M - m0);
    \\alignas(16) threadgroup half smem[4u * 24u * 32u]; // 6,144 B (reused by both paths)
    \\
    \\if (sizeof(T) == 2 && M >= 2u && (K & 31u) == 0u) {
    \\    const uint n0 = threadgroup_position_in_grid.x * 8u;
    \\    if (n0 >= N) return;
    \\    const uint n_lim = min(8u, N - n0);
    \\    threadgroup half* xs = smem + sg * (16u * 32u);
    \\    threadgroup half* ws = smem + 4u * 16u * 32u + sg * (8u * 32u);
    \\    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    const uint lr = lane >> 2u;
    \\    const uint lc = (lane & 3u) * 8u;
    \\    const device uint8_t* xb = reinterpret_cast<const device uint8_t*>(x + size_t(m0) * K);
    \\    const device uint8_t* wb = reinterpret_cast<const device uint8_t*>(w + size_t(n0) * K);
    \\    const size_t k_bytes = size_t(K) * 2u;
    \\    const uint k_stride = 4u * 32u;
    \\    uint k = sg * 32u;
    \\    if (m_lim == 16u && n_lim == 8u && k < K) {
    \\        uint4 x0 = *reinterpret_cast<const device uint4*>(xb + size_t(lr) * k_bytes + (k + lc) * 2u);
    \\        uint4 x1 = *reinterpret_cast<const device uint4*>(xb + size_t(lr + 8u) * k_bytes + (k + lc) * 2u);
    \\        uint4 w0 = *reinterpret_cast<const device uint4*>(wb + size_t(lr) * k_bytes + (k + lc) * 2u);
    \\        for (; k + k_stride < K; k += k_stride) {
    \\            *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc) = dflash2_bf16x4_to_h4(x0.xy);
    \\            *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x0.zw);
    \\            *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc) = dflash2_bf16x4_to_h4(x1.xy);
    \\            *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x1.zw);
    \\            *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc) = dflash2_bf16x4_to_h4(w0.xy);
    \\            *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(w0.zw);
    \\            const uint kn = k + k_stride;
    \\            x0 = *reinterpret_cast<const device uint4*>(xb + size_t(lr) * k_bytes + (kn + lc) * 2u);
    \\            x1 = *reinterpret_cast<const device uint4*>(xb + size_t(lr + 8u) * k_bytes + (kn + lc) * 2u);
    \\            w0 = *reinterpret_cast<const device uint4*>(wb + size_t(lr) * k_bytes + (kn + lc) * 2u);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ik = 0u; ik < 4u; ++ik) {
    \\                simdgroup_half8x8 a0, a1, b0;
    \\                simdgroup_load(a0, xs + ik * 8u, 32u);
    \\                simdgroup_load(a1, xs + 8u * 32u + ik * 8u, 32u);
    \\                simdgroup_load(b0, ws + ik * 8u, 32u, ulong2(0), true);
    \\                simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
    \\                simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc) = dflash2_bf16x4_to_h4(x0.xy);
    \\        *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x0.zw);
    \\        *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc) = dflash2_bf16x4_to_h4(x1.xy);
    \\        *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x1.zw);
    \\        *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc) = dflash2_bf16x4_to_h4(w0.xy);
    \\        *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(w0.zw);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for (uint ik = 0u; ik < 4u; ++ik) {
    \\            simdgroup_half8x8 a0, a1, b0;
    \\            simdgroup_load(a0, xs + ik * 8u, 32u);
    \\            simdgroup_load(a1, xs + 8u * 32u + ik * 8u, 32u);
    \\            simdgroup_load(b0, ws + ik * 8u, 32u, ulong2(0), true);
    \\            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
    \\            simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
    \\        }
    \\    } else {
    \\        for (; k < K; k += k_stride) {
    \\            uint4 x0 = uint4(0u), x1 = uint4(0u), w0 = uint4(0u);
    \\            if (lr < m_lim) x0 = *reinterpret_cast<const device uint4*>(xb + size_t(lr) * k_bytes + (k + lc) * 2u);
    \\            if (lr + 8u < m_lim) x1 = *reinterpret_cast<const device uint4*>(xb + size_t(lr + 8u) * k_bytes + (k + lc) * 2u);
    \\            if (lr < n_lim) w0 = *reinterpret_cast<const device uint4*>(wb + size_t(lr) * k_bytes + (k + lc) * 2u);
    \\            *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc) = dflash2_bf16x4_to_h4(x0.xy);
    \\            *reinterpret_cast<threadgroup half4*>(xs + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x0.zw);
    \\            *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc) = dflash2_bf16x4_to_h4(x1.xy);
    \\            *reinterpret_cast<threadgroup half4*>(xs + (lr + 8u) * 32u + lc + 4u) = dflash2_bf16x4_to_h4(x1.zw);
    \\            *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc) = dflash2_bf16x4_to_h4(w0.xy);
    \\            *reinterpret_cast<threadgroup half4*>(ws + lr * 32u + lc + 4u) = dflash2_bf16x4_to_h4(w0.zw);
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\            #pragma clang loop unroll(full)
    \\            for (uint ik = 0u; ik < 4u; ++ik) {
    \\                simdgroup_half8x8 a0, a1, b0;
    \\                simdgroup_load(a0, xs + ik * 8u, 32u);
    \\                simdgroup_load(a1, xs + 8u * 32u + ik * 8u, 32u);
    \\                simdgroup_load(b0, ws + ik * 8u, 32u, ulong2(0), true);
    \\                simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
    \\                simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
    \\            }
    \\            simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
    \\    if (sg >= 2u) {
    \\        simdgroup_store(acc0, red + (sg - 2u) * 128u, 8u);
    \\        simdgroup_store(acc1, red + (sg - 2u) * 128u + 64u, 8u);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg < 2u) {
    \\        simdgroup_float8x8 t0, t1;
    \\        simdgroup_load(t0, red + sg * 128u, 8u);
    \\        simdgroup_load(t1, red + sg * 128u + 64u, 8u);
    \\        acc0.thread_elements()[0] += t0.thread_elements()[0];
    \\        acc0.thread_elements()[1] += t0.thread_elements()[1];
    \\        acc1.thread_elements()[0] += t1.thread_elements()[0];
    \\        acc1.thread_elements()[1] += t1.thread_elements()[1];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 1u) {
    \\        simdgroup_store(acc0, red, 8u);
    \\        simdgroup_store(acc1, red + 64u, 8u);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u) {
    \\        simdgroup_float8x8 t0, t1;
    \\        simdgroup_load(t0, red, 8u);
    \\        simdgroup_load(t1, red + 64u, 8u);
    \\        acc0.thread_elements()[0] += t0.thread_elements()[0];
    \\        acc0.thread_elements()[1] += t0.thread_elements()[1];
    \\        acc1.thread_elements()[0] += t1.thread_elements()[0];
    \\        acc1.thread_elements()[1] += t1.thread_elements()[1];
    \\        simdgroup_store(acc0, red, 8u);
    \\        simdgroup_store(acc1, red + 64u, 8u);
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint i = lane; i < 128u; i += 32u) {
    \\            const uint r = i >> 3u, c = i & 7u;
    \\            if (r < m_lim && c < n_lim) y[size_t(m0 + r) * N + n0 + c] = T(red[i]);
    \\        }
    \\    }
    \\    return;
    \\}
    \\
    \\const uint n0 = threadgroup_position_in_grid.x;
    \\if (n0 >= N) return;
    \\const uint ks = uint(KS);
    \\float acc[16];
    \\#pragma clang loop unroll(full)
    \\for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0f;
    \\const device T* w_row = w + size_t(n0) * K;
    \\const device T* xm_base = x + size_t(m0) * K;
    \\
    \\const uint kv = K >> 2u;
    \\const uint stride = ks * 32u;
    \\for (uint k4 = sg * 32u + lane; k4 < kv; k4 += stride) {
    \\    const uint k = k4 << 2u;
    \\    const float4 wf = dflash2_ld4<T>(w_row + k);
    \\    for (uint m = 0u; m < m_lim; ++m) {
    \\        const float4 xf = dflash2_ld4<T>(xm_base + size_t(m) * K + k);
    \\        acc[m] += dot(xf, wf);
    \\    }
    \\}
    \\const uint k_tail = kv << 2u;
    \\if (sg == 0u && k_tail + lane < K) {
    \\    const uint k = k_tail + lane;
    \\    const float wf = float(w_row[k]);
    \\    for (uint m = 0u; m < m_lim; ++m) {
    \\        acc[m] = fma(float(xm_base[size_t(m) * K + k]), wf, acc[m]);
    \\    }
    \\}
    \\
    \\threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
    \\for (uint m = 0u; m < m_lim; ++m) {
    \\    const float s = simd_sum(acc[m]);
    \\    if (lane == 0u) red[sg * 16u + m] = s;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < m_lim) {
    \\    float sum = 0.0f;
    \\    for (uint s = 0u; s < ks; ++s) sum += red[s * 16u + lane];
    \\    y[size_t(m0 + lane) * N + n0] = T(sum);
    \\}
;

// ── Runtime FC Filters ──

fn findIntTarg(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (ta.name.len == name.len and ta.name[0] == name[0] and blk: {
            for (ta.name, name) |a, b| if (a != b) break :blk false;
            break :blk true;
        }) {
            return switch (ta.value) {
                .int => |v| v,
                .boolean => |b| @intFromBool(b),
                .dtype => null,
            };
        }
    }
    return null;
}

fn dynConvFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ks = findIntTarg(targs, "KSIZE") orelse return false;
    const gs = findIntTarg(targs, "GSIZE") orelse return false;
    const half = findIntTarg(targs, "HALF") orelse return false;
    return ks >= 1 and ks <= 8 and gs >= 1 and (half == 0 or half == 1);
}

fn qkRopeFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nh = findIntTarg(targs, "N_HEADS") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    return nh >= 1 and d >= 2 and d <= 128 and @rem(d, 2) == 0;
}

fn qkRopePairFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nq = findIntTarg(targs, "N_Q") orelse return false;
    const nkv = findIntTarg(targs, "N_KV") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    return nq >= 1 and nkv >= 1 and d >= 2 and d <= 128 and @rem(d, 2) == 0;
}

const skinny_nax_ks = [_]i32{ 8, 16 };

fn skinnyMmFcFilter(targs: []const custom.RuntimeTarg) bool {
    const ks = findIntTarg(targs, "KS") orelse return false;
    return ks == 4 or ks == 8;
}

fn kvRingWriteFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nkv = findIntTarg(targs, "N_KV") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const cap = findIntTarg(targs, "RING_CAP") orelse return false;
    return nkv >= 1 and d >= 2 and d <= 128 and @rem(d, 2) == 0 and cap >= 1;
}

fn swaAttnFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nq = findIntTarg(targs, "N_Q") orelse return false;
    const nkv = findIntTarg(targs, "N_KV") orelse return false;
    const d = findIntTarg(targs, "D") orelse return false;
    const cap = findIntTarg(targs, "RING_CAP") orelse return false;
    const win = findIntTarg(targs, "WINDOW") orelse return false;
    return nq >= 1 and nkv >= 1 and @rem(nq, nkv) == 0 and d >= 4 and d <= 128 and @rem(d, 4) == 0 and cap >= 1 and win >= 0;
}

fn swaAttnNaxFcFilter(targs: []const custom.RuntimeTarg) bool {
    const nq = findIntTarg(targs, "N_Q") orelse return false;
    const nkv = findIntTarg(targs, "N_KV") orelse return false;
    const cap = findIntTarg(targs, "RING_CAP") orelse return false;
    const win = findIntTarg(targs, "WINDOW") orelse return false;
    return nq >= 1 and nkv >= 1 and @rem(nq, nkv) == 0 and @divExact(nq, nkv) <= 16 and cap >= 1 and win >= 0;
}

fn swaAttnSimd16FcFilter(targs: []const custom.RuntimeTarg) bool {
    const nq = findIntTarg(targs, "N_Q") orelse return false;
    const nkv = findIntTarg(targs, "N_KV") orelse return false;
    const cap = findIntTarg(targs, "RING_CAP") orelse return false;
    const win = findIntTarg(targs, "WINDOW") orelse return false;
    return nq >= 1 and nkv >= 1 and @rem(nq, nkv) == 0 and @divExact(nq, nkv) <= 8 and cap >= 1 and win >= 0;
}

fn topkFcFilter(targs: []const custom.RuntimeTarg) bool {
    const k = findIntTarg(targs, "K") orelse return false;
    const nc = findIntTarg(targs, "N_CHUNKS") orelse return false;
    return k >= 1 and k <= 32 and nc >= 1 and k * nc <= 512;
}

fn selectorEdgesFcFilter(targs: []const custom.RuntimeTarg) bool {
    const k = findIntTarg(targs, "K") orelse return false;
    const r = findIntTarg(targs, "RANK") orelse return false;
    return k >= 1 and k <= 64 and r >= 1 and r <= 512;
}

// ── Precompiled Metallib Specs (14 kernels) ──

pub const metallib_specs_array = [_]custom.KernelSpec{
    .{
        .name = "sushi_dflash2_dyn_conv",
        .header = if (custom.is_codegen) DFLASH2_COMMON_HEADER else "",
        .source = if (custom.is_codegen) DYN_CONV_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "dyn", .ty = .{ .param = "T" } },
            .{ .name = "base", .ty = .{ .param = "T" } },
            .{ .name = "res", .ty = .{ .param = "T" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "KSIZE", .kind = .fc_int },
            .{ .name = "GSIZE", .kind = .fc_int },
            .{ .name = "HALF", .kind = .fc_int },
            .{ .name = "ADD_RESIDUAL", .kind = .fc_bool },
        },
        .fc_filter = dynConvFcFilter,
    },
    .{
        .name = "sushi_dflash2_qknorm_rope",
        .source = if (custom.is_codegen) QKNORM_ROPE_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "T" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "theta", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "start_pos", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "N_HEADS", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
        },
        .fc_filter = qkRopeFcFilter,
    },
    .{
        .name = "sushi_dflash2_kv_ring_write",
        .source = if (custom.is_codegen) KV_RING_WRITE_SOURCE else "",
        .inputs = &.{
            .{ .name = "k_in", .ty = .{ .param = "T" } },
            .{ .name = "v_in", .ty = .{ .param = "T" } },
            .{ .name = "k_norm", .ty = .{ .param = "T" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "theta", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "start_pos", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "k_ring", .ty = .{ .param = "T" } },
            .{ .name = "v_ring", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "N_KV", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RING_CAP", .kind = .fc_int },
        },
        .fc_filter = kvRingWriteFcFilter,
    },
    .{
        .name = "sushi_dflash2_swa_attn",
        .header = if (custom.is_codegen) DFLASH2_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SWA_ATTN_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .param = "T" } },
            .{ .name = "k_ring", .ty = .{ .param = "T" } },
            .{ .name = "v_ring", .ty = .{ .param = "T" } },
            .{ .name = "k_blk", .ty = .{ .param = "T" } },
            .{ .name = "v_blk", .ty = .{ .param = "T" } },
            .{ .name = "ctx_start", .ty = .{ .fixed = .int32 }, .scalar = true },
            .{ .name = "ctx_end", .ty = .{ .fixed = .int32 }, .scalar = true },
            .{ .name = "anchor_pos", .ty = .{ .fixed = .int32 }, .scalar = true },
            .{ .name = "scale", .ty = .{ .fixed = .float32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "N_Q", .kind = .fc_int },
            .{ .name = "N_KV", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "RING_CAP", .kind = .fc_int },
            .{ .name = "WINDOW", .kind = .fc_int },
        },
        .fc_filter = swaAttnFcFilter,
    },
    .{
        .name = "sushi_dflash2_swa_attn_nax",
        .nax = true,
        .header = if (custom.is_codegen) DFLASH2_NAX_HEADER else "",
        .source = if (custom.is_codegen) SWA_ATTN_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_ring", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_ring", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_blk", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_blk", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "out_buf", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "part_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_ml", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "N_Q", .kind = .fc_int },
            .{ .name = "N_KV", .kind = .fc_int },
            .{ .name = "RING_CAP", .kind = .fc_int },
            .{ .name = "WINDOW", .kind = .fc_int },
            .{ .name = "SPLIT_K", .kind = .fc_bool },
        },
        .fc_filter = swaAttnNaxFcFilter,
    },
    .{
        .name = "sushi_dflash2_swa_attn_simd16",
        .header = if (custom.is_codegen) DFLASH2_COMMON_HEADER else "",
        .source = if (custom.is_codegen) SWA_ATTN_SIMD16_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_ring", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_ring", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "k_blk", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v_blk", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "scale", .ty = .{ .fixed = .float32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "out_buf", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "part_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_ml", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{
            .{ .name = "N_Q", .kind = .fc_int },
            .{ .name = "N_KV", .kind = .fc_int },
            .{ .name = "RING_CAP", .kind = .fc_int },
            .{ .name = "WINDOW", .kind = .fc_int },
            .{ .name = "SPLIT_K", .kind = .fc_bool },
        },
        .fc_filter = swaAttnSimd16FcFilter,
    },
    .{
        .name = "sushi_dflash2_swa_attn_reduce",
        .source = if (custom.is_codegen) SWA_ATTN_REDUCE_SOURCE else "",
        .inputs = &.{
            .{ .name = "part_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_ml", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out_buf", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_dflash2_swiglu",
        .source = if (custom.is_codegen) SWIGLU_SOURCE else "",
        .inputs = &.{
            .{ .name = "gate", .ty = .{ .param = "T" } },
            .{ .name = "up", .ty = .{ .param = "T" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
        },
    },
    .{
        .name = "sushi_dflash2_topk_part",
        .header = if (custom.is_codegen) DFLASH2_TOPK_HEADER else "",
        .source = if (custom.is_codegen) TOPK_PART_SOURCE else "",
        .inputs = &.{
            .{ .name = "logits", .ty = .{ .param = "T" } },
        },
        .outputs = &.{
            .{ .name = "part_v", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_i", .ty = .{ .fixed = .uint32 } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N_CHUNKS", .kind = .fc_int },
        },
        .fc_filter = topkFcFilter,
    },
    .{
        .name = "sushi_dflash2_topk_merge",
        .header = if (custom.is_codegen) DFLASH2_TOPK_HEADER else "",
        .source = if (custom.is_codegen) TOPK_MERGE_SOURCE else "",
        .inputs = &.{
            .{ .name = "part_v", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_i", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{
            .{ .name = "cand_v", .ty = .{ .fixed = .float32 } },
            .{ .name = "cand_i", .ty = .{ .fixed = .uint32 } },
        },
        .params = &.{
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "N_CHUNKS", .kind = .fc_int },
        },
        .fc_filter = topkFcFilter,
    },
    .{
        .name = "sushi_dflash2_selector_edges",
        .source = if (custom.is_codegen) SELECTOR_EDGES_SOURCE else "",
        .inputs = &.{
            .{ .name = "hp", .ty = .{ .param = "T" } },
            .{ .name = "pred_cb", .ty = .{ .param = "T" } },
            .{ .name = "succ_cb", .ty = .{ .param = "T" } },
            .{ .name = "cand_ids", .ty = .{ .fixed = .uint32 } },
            .{ .name = "anchor_id", .ty = .{ .fixed = .uint32 }, .scalar = true },
        },
        .outputs = &.{.{ .name = "edges", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "RANK", .kind = .fc_int },
        },
        .fc_filter = selectorEdgesFcFilter,
    },
    .{
        .name = "sushi_dflash2_qknorm_rope_pair",
        .source = if (custom.is_codegen) QKNORM_ROPE_PAIR_SOURCE else "",
        .inputs = &.{
            .{ .name = "q", .ty = .{ .param = "T" } },
            .{ .name = "k", .ty = .{ .param = "T" } },
            .{ .name = "qw", .ty = .{ .param = "T" } },
            .{ .name = "kw", .ty = .{ .param = "T" } },
            .{ .name = "eps", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "theta", .ty = .{ .fixed = .float32 }, .scalar = true },
            .{ .name = "start_pos", .ty = .{ .fixed = .int32 }, .scalar = true },
        },
        .outputs = &.{
            .{ .name = "q_out", .ty = .{ .param = "T" } },
            .{ .name = "k_out", .ty = .{ .param = "T" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "N_Q", .kind = .fc_int },
            .{ .name = "N_KV", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
        },
        .fc_filter = qkRopePairFcFilter,
    },
    .{
        .name = "sushi_dflash2_bf16_skinny_mm_nax",
        .nax = true,
        .header = if (custom.is_codegen) DFLASH2_NAX_HEADER else "",
        .source = if (custom.is_codegen) BF16_SKINNY_MM_NAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "KS", .kind = .ct_int, .ints = &skinny_nax_ks },
        },
    },
    .{
        .name = "sushi_dflash2_bf16_skinny_mm",
        .header = if (custom.is_codegen) DFLASH2_COMMON_HEADER else "",
        .source = if (custom.is_codegen) BF16_SKINNY_MM_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "w", .ty = .{ .param = "T" } },
        },
        .outputs = &.{.{ .name = "y", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .ct_dtype, .dtypes = &dflash_floats },
            .{ .name = "KS", .kind = .fc_int, .default_int = 8 },
        },
        .fc_filter = skinnyMmFcFilter,
    },
};

pub const metallib_specs: []const custom.KernelSpec = &metallib_specs_array;
