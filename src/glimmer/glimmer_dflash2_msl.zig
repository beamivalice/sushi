//! Pure MSL kernel sources and `metallib_specs` for Muse-Glimmer-1.5 DFlash-2 speculative drafter.
//! Imports ONLY `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
//!
//! All 7 custom kernels are precompiled into `sushi.metallib` (zero runtime MSL compilation),
//! stay strictly <= 4.1 KiB TG SRAM (zero Apple10 8 KiB occupancy cliff), and have zero `alloca`.
//!
//! Kernels:
//! 1. `sushi_dflash2_dyn_conv`:      Dynamic grouped causal convolution (`k=2, g=16`) + optional residual add (0 B TG).
//! 2. `sushi_dflash2_qknorm_rope`:   Fused per-head RMSNorm + half-split RoPE in `[L, H*D]` layout (0 B TG).
//! 3. `sushi_dflash2_kv_ring_write`: Fused `k_norm` + half-split RoPE + BF16/F32 ring scatter for `(K, V)` (0 B TG).
//! 4. `sushi_dflash2_swa_attn`:      Bidirectional SWA-2048 attention directly over `[ring_kv, block_kv]` (2,080 B TG).
//! 5. `sushi_dflash2_swiglu`:        Fused `silu(gate) * up` (0 B TG).
//! 6. `sushi_dflash2_topk_part` /
//!    `sushi_dflash2_topk_merge`:    Exact deterministic 1-pass top-K (`K <= 32`) over `[m, V]` logits (4,108 B TG).
//! 7. `sushi_dflash2_selector_edges`:Fused bigram transition edge scores `<pred(a) * H(h_t), succ(b)>` (2,048 B TG).

const custom = @import("../tensor/metallib_custom.zig");

const dflash_floats = [_]custom.Dtype{ .bfloat16, .float32 };

// ── Shared Metal Headers ──

pub const DFLASH2_COMMON_HEADER: [:0]const u8 =
    \\template <typename T>
    \\__attribute__((always_inline)) static inline float4 dflash2_ld4(const device T* ptr) {
    \\  if constexpr (sizeof(T) == 2) {
    \\    const vec<T, 4> v = *(const device vec<T, 4>*)ptr;
    \\    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    \\  } else {
    \\    return *(const device float4*)ptr;
    \\  }
    \\}
    \\
    \\template <typename T>
    \\__attribute__((always_inline)) static inline void dflash2_st4(device T* ptr, float4 v) {
    \\  if constexpr (sizeof(T) == 2) {
    \\    *(device vec<T, 4>*)ptr = vec<T, 4>(T(v.x), T(v.y), T(v.z), T(v.w));
    \\  } else {
    \\    *(device float4*)ptr = v;
    \\  }
    \\}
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
    \\const uint i = thread_position_in_grid.x;
    \\if (i >= L * H) return;
    \\const uint row = i / H;
    \\const uint col = i - row * H;
    \\const uint ks = uint(KSIZE);
    \\const uint gs = uint(GSIZE);
    \\const uint groups = H / gs;
    \\const uint grp = col / gs;
    \\const uint half_idx = uint(HALF);
    \\const size_t base_half = (size_t)half_idx * ks * H;
    \\const size_t dyn_row_half = ((size_t)row * 2u + half_idx) * (ks * groups);
    \\float acc = 0.0f;
    \\for (uint tap = 0u; tap < ks; ++tap) {
    \\  const float val = (row >= tap) ? float(x[(size_t)(row - tap) * H + col]) : 0.0f;
    \\  const float bk = float(base[base_half + (size_t)tap * H + col]);
    \\  const float dk = float(dyn[dyn_row_half + (size_t)tap * groups + grp]);
    \\  acc = fma(bk + dk, val, acc);
    \\}
    \\if (ADD_RESIDUAL) {
    \\  acc += float(res[(size_t)row * H + col]);
    \\}
    \\y[i] = T(acc);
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
    \\
    \\for (int ki = int(sg); ki < total_k; ki += 4) {
    \\  float4 kv = float4(0.0f);
    \\  float4 vv = float4(0.0f);
    \\  if (active) {
    \\    if (ki < ctx_cnt) {
    \\      const uint slot = uint(eff_start + ki) % ring_cap_u;
    \\      const size_t koff = ring_head_base + (size_t)slot * dim;
    \\      kv = dflash2_ld4<T>(k_ring + koff);
    \\      vv = dflash2_ld4<T>(v_ring + koff);
    \\    } else {
    \\      const uint j = uint(ki - ctx_cnt);
    \\      const size_t boff = ((size_t)j * n_kv_u + kv_h) * dim + d0;
    \\      kv = dflash2_ld4<T>(k_blk + boff);
    \\      vv = dflash2_ld4<T>(v_blk + boff);
    \\    }
    \\  }
    \\  const float score = simd_sum(dot(qv, kv)) * scale;
    \\  const float m_new = max(m_sg, score);
    \\  const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
    \\  const float p = exp(score - m_new);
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
    \\  const float w0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - m_all);
    \\  const float w1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - m_all);
    \\  const float w2 = (m2 == -INFINITY) ? 0.0f : exp(m2 - m_all);
    \\  const float w3 = (m3 == -INFINITY) ? 0.0f : exp(m3 - m_all);
    \\  const float l_all = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
    \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    \\  if (active) {
    \\    const float4 o = (sg_o[0u * 32u + lane] * w0 + sg_o[1u * 32u + lane] * w1 +
    \\                      sg_o[2u * 32u + lane] * w2 + sg_o[3u * 32u + lane] * w3) * inv_l;
    \\    dflash2_st4<T>(out + q_off, o);
    \\  }
    \\}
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

fn topkFcFilter(targs: []const custom.RuntimeTarg) bool {
    const k = findIntTarg(targs, "K") orelse return false;
    const nc = findIntTarg(targs, "N_CHUNKS") orelse return false;
    return k >= 1 and k <= 32 and nc >= 1 and k * nc <= 512;
}

fn selectorEdgesFcFilter(targs: []const custom.RuntimeTarg) bool {
    const m = findIntTarg(targs, "M_POS") orelse return false;
    const k = findIntTarg(targs, "K") orelse return false;
    const r = findIntTarg(targs, "RANK") orelse return false;
    return m >= 1 and k >= 1 and k <= 64 and r >= 1 and r <= 512;
}

// ── Precompiled Metallib Specs (13 total compiled functions across 7 kernels) ──

pub const metallib_specs_array = [_]custom.KernelSpec{
    .{
        .name = "sushi_dflash2_dyn_conv",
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
            .{ .name = "M_POS", .kind = .fc_int },
            .{ .name = "K", .kind = .fc_int },
            .{ .name = "RANK", .kind = .fc_int },
        },
        .fc_filter = selectorEdgesFcFilter,
    },
};

pub const metallib_specs: []const custom.KernelSpec = &metallib_specs_array;
