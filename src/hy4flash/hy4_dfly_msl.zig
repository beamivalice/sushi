//! Custom Metal MSL kernels and `metallib_custom.KernelSpec` catalog for Hy4.1-flash's DFly2.1 drafter.
//! Pure Zig — imports ONLY `std` and `../tensor/metallib_custom.zig` so `gen-metallib` compiles it
//! with zero runtime/MLX/Metal dependencies.
//!
//! Exported catalog contract (called by `src/hy4flash/metallib.zig`):
//!   - `pub const specs: []const custom.KernelSpec`
//!   - `pub fn registerSpecs() []const custom.KernelSpec`
//!
//! Every kernel keeps threadgroup SRAM <= 512 B, zero stack allocas,
//! and erases float32/bfloat16 buffers through `fc_dtype` (`uint8_t*`) to avoid variant duplication.
const custom = @import("../tensor/metallib_custom.zig");

const KernelSpec = custom.KernelSpec;
const Dtype = custom.Dtype;

const f32_bf16 = [_]Dtype{ .float32, .bfloat16 };

// ── Shared inline helpers (self-contained; avoids header-order dependencies in sushi.metallib) ──

pub const HEADER: [:0]const u8 =
    \\static inline float dfly21_ld(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(reinterpret_cast<const device bfloat16_t*>(p)[idx]);
    \\  if (dt == SUSHI_DT_F16) return float(reinterpret_cast<const device float16_t*>(p)[idx]);
    \\  return reinterpret_cast<const device float*>(p)[idx];
    \\}
    \\static inline float4 dfly21_ld4(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    const metal::vec<bfloat16_t, 4> v = *reinterpret_cast<const device metal::vec<bfloat16_t, 4>*>(reinterpret_cast<const device bfloat16_t*>(p) + idx);
    \\    return float4(v);
    \\  }
    \\  if (dt == SUSHI_DT_F16) {
    \\    const metal::vec<float16_t, 4> v = *reinterpret_cast<const device metal::vec<float16_t, 4>*>(reinterpret_cast<const device float16_t*>(p) + idx);
    \\    return float4(v);
    \\  }
    \\  return *reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(p) + idx);
    \\}
    \\static inline bool dfly21_aligned4(const device uint8_t* p, int dt) {
    \\  const size_t mask = (dt == SUSHI_DT_F32) ? 15u : 7u;
    \\  return (reinterpret_cast<size_t>(p) & mask) == 0u;
    \\}
    \\static inline void dfly21_st(device uint8_t* p, size_t idx, float v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v);
    \\  } else if (dt == SUSHI_DT_F16) {
    \\    reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v);
    \\  } else {
    \\    reinterpret_cast<device float*>(p)[idx] = v;
    \\  }
    \\}
    \\static inline void dfly21_st4(device uint8_t* p, size_t idx, float4 v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    *reinterpret_cast<device metal::vec<bfloat16_t, 4>*>(reinterpret_cast<device bfloat16_t*>(p) + idx) = metal::vec<bfloat16_t, 4>(v);
    \\  } else if (dt == SUSHI_DT_F16) {
    \\    *reinterpret_cast<device metal::vec<float16_t, 4>*>(reinterpret_cast<device float16_t*>(p) + idx) = metal::vec<float16_t, 4>(v);
    \\  } else {
    \\    *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(p) + idx) = v;
    \\  }
    \\}
    \\static inline float dfly21_sigmoid(float x) {
    \\  const float y = 1.0f / (1.0f + metal::exp(metal::fabs(x)));
    \\  return (x < 0.0f) ? y : (1.0f - y);
    \\}
    \\static inline float dfly21_silu(float x) {
    \\  return x * dfly21_sigmoid(x);
    \\}
    \\static inline float4 dfly21_sigmoid4(float4 x) {
    \\  const float4 y = 1.0f / (1.0f + metal::exp(metal::fabs(x)));
    \\  return metal::select(1.0f - y, y, x < 0.0f);
    \\}
    \\static inline float4 dfly21_silu4(float4 x) {
    \\  return x * dfly21_sigmoid4(x);
    \\}
    \\static inline float dfly21_dot_row(const device uint8_t* w_row, const device uint8_t* x_row, uint r, uint lane, int tw_dt, int tx_dt) {
    \\  float acc = 0.0f;
    \\  const uint r4 = r & ~3u;
    \\  if (((reinterpret_cast<size_t>(w_row) & 7u) == 0u) && ((reinterpret_cast<size_t>(x_row) & 7u) == 0u) &&
    \\      ((tw_dt != SUSHI_DT_F32) || ((reinterpret_cast<size_t>(w_row) & 15u) == 0u)) &&
    \\      ((tx_dt != SUSHI_DT_F32) || ((reinterpret_cast<size_t>(x_row) & 15u) == 0u))) {
    \\    for (uint c = lane * 4u; c < r4; c += 128u) {
    \\      const float4 wv = dfly21_ld4(w_row, c, tw_dt);
    \\      const float4 xv = dfly21_ld4(x_row, c, tx_dt);
    \\      acc += metal::dot(wv, xv);
    \\    }
    \\    for (uint c = r4 + lane; c < r; c += 32u) {
    \\      acc += dfly21_ld(w_row, c, tw_dt) * dfly21_ld(x_row, c, tx_dt);
    \\    }
    \\  } else {
    \\    for (uint c = lane; c < r; c += 32u) {
    \\      acc += dfly21_ld(w_row, c, tw_dt) * dfly21_ld(x_row, c, tx_dt);
    \\    }
    \\  }
    \\  return metal::simd_sum(acc);
    \\}
    \\static inline bool dfly21_better(float val, uint idx, float cur_val, uint cur_idx) {
    \\  return (val > cur_val) || (val == cur_val && idx < cur_idx);
    \\}
    \\
;

// ── 1. hy4_dfly21_fuse012 ──
// Fused mtp_fusion injection into slots 0, 1, 2 (and identity copy on slots 3..Q-1) in one dispatch.
// Supports both B=1 ([Q, D]) and batched B>1 ([B*Q, D]) where `f` has shape [B, D].
//   H0[b, 0, d] = E[b, 0, d] + gate[d]  * f[b, d]
//   H0[b, 1, d] = E[b, 1, d] + gate1[d] * f[b, d]
//   H0[b, 2, d] = E[b, 2, d] + gate2[d] * f[b, d]
//   H0[b, s, d] = E[b, s, d]                       for s >= 3
// Grid: (ceil(D / 4), B * Q, 1), TG: (min(ceil(D / 4), 256), 1, 1).
pub const FUSE012_SOURCE: [:0]const u8 =
    \\const uint d0 = thread_position_in_grid.x * 4u;
    \\const uint row = thread_position_in_grid.y;
    \\const uint dim = uint(D);
    \\if (d0 >= dim) return;
    \\const uint q = uint(Q);
    \\const uint slot = row % q;
    \\const uint b = row / q;
    \\const uint erow = MASK_ROW == 0 ? row : (slot == 0u ? b : uint(MASK_ROW));
    \\if (d0 + 4u <= dim && (dim & 3u) == 0u && dfly21_aligned4(e, T_DT) && dfly21_aligned4(out, OT_DT) &&
    \\    (slot >= 3u || (dfly21_aligned4(f, TF_DT) && dfly21_aligned4(gate, TG_DT) && dfly21_aligned4(gate1, TG_DT) && dfly21_aligned4(gate2, TG_DT)))) {
    \\  float4 val = dfly21_ld4(e, size_t(erow) * size_t(dim) + size_t(d0), T_DT);
    \\  if (slot < 3u) {
    \\    const float4 fv = dfly21_ld4(f, size_t(b) * size_t(dim) + size_t(d0), TF_DT);
    \\    const float4 g = (slot == 0u) ? dfly21_ld4(gate, d0, TG_DT)
    \\                   : (slot == 1u) ? dfly21_ld4(gate1, d0, TG_DT)
    \\                                  : dfly21_ld4(gate2, d0, TG_DT);
    \\    val += g * fv;
    \\  }
    \\  dfly21_st4(out, size_t(row) * size_t(dim) + size_t(d0), val, OT_DT);
    \\} else {
    \\  const uint end = metal::min(d0 + 4u, dim);
    \\  for (uint d = d0; d < end; ++d) {
    \\    float val = dfly21_ld(e, size_t(erow) * size_t(dim) + size_t(d), T_DT);
    \\    if (slot < 3u) {
    \\      const float fv = dfly21_ld(f, size_t(b) * size_t(dim) + size_t(d), TF_DT);
    \\      const float g = (slot == 0u) ? dfly21_ld(gate, d, TG_DT)
    \\                    : (slot == 1u) ? dfly21_ld(gate1, d, TG_DT)
    \\                                   : dfly21_ld(gate2, d, TG_DT);
    \\      val += g * fv;
    \\    }
    \\    dfly21_st(out, size_t(row) * size_t(dim) + size_t(d), val, OT_DT);
    \\  }
    \\}
    \\
;

// ── 2. hy4_dfly21_lc_prep ──
// Fused RMSNorm(H_draft[s], h_norm) || RMSNorm(embed(t_prev), e_norm) -> [B, 2*D] in one dispatch.
// Exact SGLang PR #61121 concat order: hidden_norm FIRST [0..D), embed_norm SECOND [D..2*D).
// Grid: (512, B, 1) -> tg_x=0 normalizes h -> out[:, 0..D), tg_x=1 normalizes e -> out[:, D..2*D).
// TG: (256, 1, 1). TG SRAM: float sg_sum[8] (32 B). Single barrier, register-cached float4 for D <= 4096.
pub const LC_PREP_SOURCE: [:0]const u8 =
    \\threadgroup float sg_sum[8];
    \\const uint lid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint which = threadgroup_position_in_grid.x;
    \\const uint b = threadgroup_position_in_grid.y;
    \\const uint dim = uint(D);
    \\const float eps = as_type<float>(EPS_BITS);
    \\const device uint8_t* src = (which == 0u) ? h : e;
    \\const device uint8_t* wt = (which == 0u) ? h_norm : e_norm;
    \\const int src_dt = (which == 0u) ? TH_DT : TE_DT;
    \\const size_t src_base = size_t(b) * size_t(dim);
    \\const size_t dst_base = size_t(b) * size_t(dim) * 2u + (which == 0u ? 0u : size_t(dim));
    \\if (dim <= 4096u && (dim & 3u) == 0u && dfly21_aligned4(src, src_dt) && dfly21_aligned4(wt, TW_DT) && dfly21_aligned4(out, OT_DT)) {
    \\  const uint n4 = dim >> 2u;
    \\  float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    \\  float sum = 0.0f;
    \\  if (lid < n4) { c0 = dfly21_ld4(src, src_base + lid * 4u, src_dt); sum += metal::dot(c0, c0); }
    \\  if (lid + 256u < n4) { c1 = dfly21_ld4(src, src_base + (lid + 256u) * 4u, src_dt); sum += metal::dot(c1, c1); }
    \\  if (lid + 512u < n4) { c2 = dfly21_ld4(src, src_base + (lid + 512u) * 4u, src_dt); sum += metal::dot(c2, c2); }
    \\  if (lid + 768u < n4) { c3 = dfly21_ld4(src, src_base + (lid + 768u) * 4u, src_dt); sum += metal::dot(c3, c3); }
    \\  sum = metal::simd_sum(sum);
    \\  if (lane == 0u) sg_sum[sg] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float tot = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
    \\  const float rrms = metal::precise::rsqrt(tot / float(dim) + eps);
    \\  if (lid < n4) dfly21_st4(out, dst_base + lid * 4u, (c0 * rrms) * dfly21_ld4(wt, lid * 4u, TW_DT), OT_DT);
    \\  if (lid + 256u < n4) dfly21_st4(out, dst_base + (lid + 256u) * 4u, (c1 * rrms) * dfly21_ld4(wt, (lid + 256u) * 4u, TW_DT), OT_DT);
    \\  if (lid + 512u < n4) dfly21_st4(out, dst_base + (lid + 512u) * 4u, (c2 * rrms) * dfly21_ld4(wt, (lid + 512u) * 4u, TW_DT), OT_DT);
    \\  if (lid + 768u < n4) dfly21_st4(out, dst_base + (lid + 768u) * 4u, (c3 * rrms) * dfly21_ld4(wt, (lid + 768u) * 4u, TW_DT), OT_DT);
    \\  return;
    \\}
    \\float sum = 0.0f;
    \\for (uint d = lid; d < dim; d += 256u) {
    \\  const float v = dfly21_ld(src, src_base + d, src_dt);
    \\  sum += v * v;
    \\}
    \\sum = metal::simd_sum(sum);
    \\if (lane == 0u) sg_sum[sg] = sum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float tot = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
    \\const float rrms = metal::precise::rsqrt(tot / float(dim) + eps);
    \\for (uint d = lid; d < dim; d += 256u) {
    \\  const float v = dfly21_ld(src, src_base + d, src_dt);
    \\  const float w = dfly21_ld(wt, d, TW_DT);
    \\  dfly21_st(out, dst_base + d, (v * rrms) * w, OT_DT);
    \\}
    \\
;

// ── 2b. hy4_dfly21_add_rms ──
// Fused residual add + RMSNorm across [M, D]:
//   sum_out[row, :]  = x[row, :] + y[row, :]              (when WRITE_SUM != 0)
//   norm_out[orow,:] = RMSNorm(x[row, :] + y[row, :], w)  (with optional [N, T, D] -> [T, N, D] transpose)
// Grid: (256, M, 1), TG: (256, 1, 1). TG SRAM: float sg_sum[8] (32 B). Single barrier, register-cached float4.
pub const ADD_RMS_SOURCE: [:0]const u8 =
    \\threadgroup float sg_sum[8];
    \\const uint lid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint dim = uint(D);
    \\const float eps = as_type<float>(EPS_BITS);
    \\const size_t row_off = size_t(row) * size_t(dim);
    \\const uint orow = (TRANSPOSE_N > 0) ? ((row % uint(TRANSPOSE_T)) * uint(TRANSPOSE_N) + (row / uint(TRANSPOSE_T))) : row;
    \\const size_t out_off = size_t(orow) * size_t(dim);
    \\if (dim <= 4096u && (dim & 3u) == 0u && dfly21_aligned4(x, T_DT) && dfly21_aligned4(y, TY_DT) && dfly21_aligned4(w, TW_DT) &&
    \\    dfly21_aligned4(norm_out, OT_DT) && (WRITE_SUM == 0 || (reinterpret_cast<size_t>(sum_out) & 15u) == 0u)) {
    \\  const uint n4 = dim >> 2u;
    \\  float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    \\  float sum = 0.0f;
    \\  if (lid < n4) {
    \\    c0 = dfly21_ld4(x, row_off + lid * 4u, T_DT) + dfly21_ld4(y, row_off + lid * 4u, TY_DT);
    \\    sum += metal::dot(c0, c0);
    \\    if (WRITE_SUM != 0) *reinterpret_cast<device float4*>(sum_out + row_off + lid * 4u) = c0;
    \\  }
    \\  if (lid + 256u < n4) {
    \\    c1 = dfly21_ld4(x, row_off + (lid + 256u) * 4u, T_DT) + dfly21_ld4(y, row_off + (lid + 256u) * 4u, TY_DT);
    \\    sum += metal::dot(c1, c1);
    \\    if (WRITE_SUM != 0) *reinterpret_cast<device float4*>(sum_out + row_off + (lid + 256u) * 4u) = c1;
    \\  }
    \\  if (lid + 512u < n4) {
    \\    c2 = dfly21_ld4(x, row_off + (lid + 512u) * 4u, T_DT) + dfly21_ld4(y, row_off + (lid + 512u) * 4u, TY_DT);
    \\    sum += metal::dot(c2, c2);
    \\    if (WRITE_SUM != 0) *reinterpret_cast<device float4*>(sum_out + row_off + (lid + 512u) * 4u) = c2;
    \\  }
    \\  if (lid + 768u < n4) {
    \\    c3 = dfly21_ld4(x, row_off + (lid + 768u) * 4u, T_DT) + dfly21_ld4(y, row_off + (lid + 768u) * 4u, TY_DT);
    \\    sum += metal::dot(c3, c3);
    \\    if (WRITE_SUM != 0) *reinterpret_cast<device float4*>(sum_out + row_off + (lid + 768u) * 4u) = c3;
    \\  }
    \\  sum = metal::simd_sum(sum);
    \\  if (lane == 0u) sg_sum[sg] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float tot = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
    \\  const float rrms = metal::precise::rsqrt(tot / float(dim) + eps);
    \\  if (lid < n4) dfly21_st4(norm_out, out_off + lid * 4u, (c0 * rrms) * dfly21_ld4(w, lid * 4u, TW_DT), OT_DT);
    \\  if (lid + 256u < n4) dfly21_st4(norm_out, out_off + (lid + 256u) * 4u, (c1 * rrms) * dfly21_ld4(w, (lid + 256u) * 4u, TW_DT), OT_DT);
    \\  if (lid + 512u < n4) dfly21_st4(norm_out, out_off + (lid + 512u) * 4u, (c2 * rrms) * dfly21_ld4(w, (lid + 512u) * 4u, TW_DT), OT_DT);
    \\  if (lid + 768u < n4) dfly21_st4(norm_out, out_off + (lid + 768u) * 4u, (c3 * rrms) * dfly21_ld4(w, (lid + 768u) * 4u, TW_DT), OT_DT);
    \\  return;
    \\}
    \\float sum = 0.0f;
    \\for (uint d = lid; d < dim; d += 256u) {
    \\  const float v = dfly21_ld(x, row_off + d, T_DT) + dfly21_ld(y, row_off + d, TY_DT);
    \\  sum += v * v;
    \\  if (WRITE_SUM != 0) sum_out[row_off + d] = v;
    \\}
    \\sum = metal::simd_sum(sum);
    \\if (lane == 0u) sg_sum[sg] = sum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float tot = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
    \\const float rrms = metal::precise::rsqrt(tot / float(dim) + eps);
    \\for (uint d = lid; d < dim; d += 256u) {
    \\  const float v = (WRITE_SUM != 0) ? sum_out[row_off + d] : (dfly21_ld(x, row_off + d, T_DT) + dfly21_ld(y, row_off + d, TY_DT));
    \\  const float wt = dfly21_ld(w, d, TW_DT);
    \\  dfly21_st(norm_out, out_off + d, (v * rrms) * wt, OT_DT);
    \\}
    \\
;

// ── 3. hy4_dfly21_lc_swiglu_scale ──
// Fused SwiGLU activation and slot_scale multiplication for logit_correction:
//   MODE == 0: out[i] = silu(a[i]) * b[i]                        ([B, INTER])
//   MODE == 1: out[i] = a[i] * slot_scale[SLOT]                  ([B, RANK] after down_proj)
//   MODE == 2: out[i] = silu(a[i]) * b[i] * slot_scale[SLOT]     ([B, INTER] fused pre-down scaling)
// Grid: (ceil(N / 4), 1, 1), TG: (min(ceil(N / 4), 256), 1, 1). Zero TG SRAM.
pub const LC_SWIGLU_SCALE_SOURCE: [:0]const u8 =
    \\const uint i0 = thread_position_in_grid.x * 4u;
    \\const uint n = uint(N);
    \\if (i0 >= n) return;
    \\const float sc = (MODE != 0) ? dfly21_ld(slot_scale, uint(SLOT), TS_DT) : 1.0f;
    \\if (i0 + 4u <= n && dfly21_aligned4(a, TA_DT) && dfly21_aligned4(out, OT_DT) && (MODE == 1 || dfly21_aligned4(b, TB_DT))) {
    \\  const float4 av = dfly21_ld4(a, i0, TA_DT);
    \\  float4 res;
    \\  if (MODE == 1) {
    \\    res = av * sc;
    \\  } else {
    \\    const float4 bv = dfly21_ld4(b, i0, TB_DT);
    \\    res = dfly21_silu4(av) * bv;
    \\    if (MODE == 2) res *= sc;
    \\  }
    \\  dfly21_st4(out, i0, res, OT_DT);
    \\} else {
    \\  const uint end = metal::min(i0 + 4u, n);
    \\  for (uint i = i0; i < end; ++i) {
    \\    const float av = dfly21_ld(a, i, TA_DT);
    \\    float res;
    \\    if (MODE == 1) {
    \\      res = av * sc;
    \\    } else {
    \\      const float bv = dfly21_ld(b, i, TB_DT);
    \\      res = dfly21_silu(av) * bv;
    \\      if (MODE == 2) res *= sc;
    \\    }
    \\    dfly21_st(out, i, res, OT_DT);
    \\  }
    \\}
    \\
;

// ── 4. hy4_dfly21_lc_add_logits ──
// Rank-R vocab correction: out[b, v] = base[b, v] + dot(out_proj[v, 0..R], lc_low[b, 0..R]).
// One simdgroup (32 lanes) per vocab row v; loads out_proj[v, :] once for all B rows in batch.
// Grid: (32 * V, 1, 1), TG: (256, 1, 1) (8 vocab rows per TG). Zero TG SRAM.
pub const LC_ADD_LOGITS_SOURCE: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint v = threadgroup_position_in_grid.x * 8u + sg;
    \\const uint vocab = uint(V);
    \\if (v >= vocab) return;
    \\const uint r = uint(R);
    \\const uint bs = uint(B);
    \\const device uint8_t* w_row = out_proj + size_t(v) * size_t(r) * size_t(TW_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\for (uint b = 0u; b < bs; ++b) {
    \\  const device uint8_t* x_row = lc_low + size_t(b) * size_t(r) * size_t(TX_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\  const float delta = dfly21_dot_row(w_row, x_row, r, lane, TW_DT, TX_DT);
    \\  if (lane == 0u) {
    \\    const size_t loff = size_t(b) * size_t(vocab) + size_t(v);
    \\    dfly21_st(out, loff, dfly21_ld(base, loff, TL_DT) + delta, OT_DT);
    \\  }
    \\}
    \\
;

// ── 5a. hy4_dfly21_lc_add_argmax (Stage 1: fused rank-R correction + partial argmax) ──
// Avoids materializing/re-reading full [B, V] corrected logits buffers during greedy drafting.
// Grid: (PARTS * 256, B, 1), TG: (256, 1, 1) (8 simdgroups per TG).
// TG SRAM: float sg_val[8] + uint sg_idx[8] = 64 B.
pub const LC_ADD_ARGMAX_SOURCE: [:0]const u8 =
    \\threadgroup float sg_val[8];
    \\threadgroup uint sg_idx[8];
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint part = threadgroup_position_in_grid.x;
    \\const uint b = threadgroup_position_in_grid.y;
    \\const uint parts = uint(PARTS);
    \\const uint vocab = uint(V);
    \\const uint r = uint(R);
    \\const size_t base_off = size_t(b) * size_t(vocab);
    \\const size_t w_elem_bytes = size_t(TW_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\const device uint8_t* x_row = lc_low + size_t(b) * size_t(r) * size_t(TX_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\float best_v = -INFINITY;
    \\uint best_i = 0xFFFFFFFFu;
    \\const uint stride = parts * 8u;
    \\if (r <= 128u && (r & 3u) == 0u && dfly21_aligned4(x_row, TX_DT) && dfly21_aligned4(out_proj, TW_DT)) {
    \\  const bool active = (lane * 4u) < r;
    \\  const float4 xv = active ? dfly21_ld4(x_row, lane * 4u, TX_DT) : float4(0.0f);
    \\  for (uint v = part * 8u + sg; v < vocab; v += stride) {
    \\    const device uint8_t* w_row = out_proj + size_t(v) * size_t(r) * w_elem_bytes;
    \\    const float prod = active ? metal::dot(dfly21_ld4(w_row, lane * 4u, TW_DT), xv) : 0.0f;
    \\    const float delta = metal::simd_sum(prod);
    \\    if (lane == 0u) {
    \\      const float val = dfly21_ld(base, base_off + v, TL_DT) + delta;
    \\      if (dfly21_better(val, v, best_v, best_i)) {
    \\        best_v = val;
    \\        best_i = v;
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  for (uint v = part * 8u + sg; v < vocab; v += stride) {
    \\    const device uint8_t* w_row = out_proj + size_t(v) * size_t(r) * w_elem_bytes;
    \\    const float delta = dfly21_dot_row(w_row, x_row, r, lane, TW_DT, TX_DT);
    \\    if (lane == 0u) {
    \\      const float val = dfly21_ld(base, base_off + v, TL_DT) + delta;
    \\      if (dfly21_better(val, v, best_v, best_i)) {
    \\        best_v = val;
    \\        best_i = v;
    \\      }
    \\    }
    \\  }
    \\}
    \\if (lane == 0u) {
    \\  sg_val[sg] = best_v;
    \\  sg_idx[sg] = best_i;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float sv = (lane < 8u) ? sg_val[lane] : -INFINITY;
    \\  const uint si = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
    \\  const float bv = metal::simd_max(sv);
    \\  const uint bi = metal::simd_min((si != 0xFFFFFFFFu && sv == bv) ? si : 0xFFFFFFFFu);
    \\  if (lane == 0u) {
    \\    const size_t po = size_t(b) * size_t(parts) + size_t(part);
    \\    part_val[po] = bv;
    \\    part_idx[po] = bi;
    \\  }
    \\}
    \\
;

// Each partition scans a disjoint stripe and carries the original vocabulary id.
const ADD_ARGMAX_SOURCE: [:0]const u8 =
    \\threadgroup float values[4];
    \\threadgroup uint indices[4];
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint b = threadgroup_position_in_grid.y;
    \\const uint part = threadgroup_position_in_grid.x;
    \\const uint parts = threadgroups_per_grid.x;
    \\const uint vlen = uint(V);
    \\const size_t row = size_t(b) * size_t(vlen);
    \\const device uint8_t* brow = base + row * size_t(TL_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\const device uint8_t* drow = delta + row * size_t(TW_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\float bv = -INFINITY;
    \\uint bi = 0xFFFFFFFFu;
    \\if (((reinterpret_cast<size_t>(brow) & 7u) == 0u) && ((reinterpret_cast<size_t>(drow) & 7u) == 0u) &&
    \\    ((TL_DT != SUSHI_DT_F32) || ((reinterpret_cast<size_t>(brow) & 15u) == 0u)) &&
    \\    ((TW_DT != SUSHI_DT_F32) || ((reinterpret_cast<size_t>(drow) & 15u) == 0u))) {
    \\  const uint v4 = vlen & ~3u;
    \\  const uint stride4 = parts * 512u;
    \\  for (uint i = (part * 128u + tid) * 4u; i < v4; i += stride4) {
    \\    const float4 sv = dfly21_ld4(brow, i, TL_DT) + dfly21_ld4(drow, i, TW_DT);
    \\    if (dfly21_better(sv.x, i + 0u, bv, bi)) { bv = sv.x; bi = i + 0u; }
    \\    if (dfly21_better(sv.y, i + 1u, bv, bi)) { bv = sv.y; bi = i + 1u; }
    \\    if (dfly21_better(sv.z, i + 2u, bv, bi)) { bv = sv.z; bi = i + 2u; }
    \\    if (dfly21_better(sv.w, i + 3u, bv, bi)) { bv = sv.w; bi = i + 3u; }
    \\  }
    \\  for (uint i = v4 + part * 128u + tid; i < vlen; i += parts * 128u) {
    \\    const float v = dfly21_ld(brow, i, TL_DT) + dfly21_ld(drow, i, TW_DT);
    \\    if (dfly21_better(v, i, bv, bi)) {
    \\      bv = v;
    \\      bi = i;
    \\    }
    \\  }
    \\} else {
    \\  for (uint i = part * 128u + tid; i < vlen; i += parts * 128u) {
    \\    const float v = dfly21_ld(brow, i, TL_DT) + dfly21_ld(drow, i, TW_DT);
    \\    if (dfly21_better(v, i, bv, bi)) {
    \\      bv = v;
    \\      bi = i;
    \\    }
    \\  }
    \\}
    \\const float mx = metal::simd_max(bv);
    \\const uint idx = metal::simd_min(bv == mx ? bi : 0xFFFFFFFFu);
    \\if (lane == 0u) {
    \\  values[sg] = mx;
    \\  indices[sg] = idx;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float score = lane < 4 ? values[lane] : -INFINITY;
    \\  const float top = metal::simd_max(score);
    \\  const uint id = metal::simd_min(lane < 4 && score == top ? indices[lane] : 0xFFFFFFFFu);
    \\  if (lane == 0u) {
    \\    part_val[b * parts + part] = top;
    \\    part_idx[b * parts + part] = id;
    \\  }
    \\}
    \\
;

// ── 5b. hy4_dfly21_lc_argmax_reduce (Stage 2: partial argmax -> final token id) ──
// Grid: (256, B, 1), TG: (256, 1, 1). TG SRAM: 64 B.
pub const LC_ARGMAX_REDUCE_SOURCE: [:0]const u8 =
    \\threadgroup float sg_val[8];
    \\threadgroup uint sg_idx[8];
    \\const uint lid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint b = threadgroup_position_in_grid.y;
    \\const uint parts = uint(PARTS);
    \\const size_t base_off = size_t(b) * size_t(parts);
    \\float bv = -INFINITY;
    \\uint bi = 0xFFFFFFFFu;
    \\for (uint i = lid; i < parts; i += 256u) {
    \\  const uint idx = part_idx[base_off + i];
    \\  if (idx != 0xFFFFFFFFu) {
    \\    const float v = part_val[base_off + i];
    \\    if (dfly21_better(v, idx, bv, bi)) {
    \\      bv = v;
    \\      bi = idx;
    \\    }
    \\  }
    \\}
    \\const float mx = metal::simd_max(bv);
    \\const uint idx = metal::simd_min((bi != 0xFFFFFFFFu && bv == mx) ? bi : 0xFFFFFFFFu);
    \\if (lane == 0u) {
    \\  sg_val[sg] = mx;
    \\  sg_idx[sg] = idx;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float sv = (lane < 8u) ? sg_val[lane] : -INFINITY;
    \\  const uint si = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
    \\  const float fv = metal::simd_max(sv);
    \\  const uint fi = metal::simd_min((si != 0xFFFFFFFFu && sv == fv) ? si : 0xFFFFFFFFu);
    \\  if (lane == 0u) {
    \\    best_id[b] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    \\  }
    \\}
    \\
;

// ── 6. hy4_dfly21_confidence ──
// Fused raw confidence logit: dot(w_conf[0..D], H_draft[b]) + dot(w_conf[D..D+R], lc_low[b]) + b_conf -> f32.
// Grid: (256, B, 1), TG: (256, 1, 1). TG SRAM: float sg_sum[8] (32 B).
pub const CONFIDENCE_SOURCE: [:0]const u8 =
    \\threadgroup float sg_sum[8];
    \\const uint lid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint b = threadgroup_position_in_grid.y;
    \\const uint dim = uint(D);
    \\const uint r = uint(R);
    \\const device uint8_t* h_row = h + size_t(b) * size_t(dim) * size_t(TH_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\const device uint8_t* x_row = lc_low + size_t(b) * size_t(r) * size_t(TX_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\const device uint8_t* w_x = w_conf + size_t(dim) * size_t(TW_DT == SUSHI_DT_F32 ? 4u : 2u);
    \\float acc = 0.0f;
    \\if ((dim & 3u) == 0u && dfly21_aligned4(w_conf, TW_DT) && dfly21_aligned4(h_row, TH_DT)) {
    \\  for (uint i = lid * 4u; i < dim; i += 1024u) {
    \\    acc += metal::dot(dfly21_ld4(w_conf, i, TW_DT), dfly21_ld4(h_row, i, TH_DT));
    \\  }
    \\} else {
    \\  for (uint i = lid; i < dim; i += 256u) {
    \\    acc += dfly21_ld(w_conf, i, TW_DT) * dfly21_ld(h_row, i, TH_DT);
    \\  }
    \\}
    \\if ((r & 3u) == 0u && dfly21_aligned4(w_x, TW_DT) && dfly21_aligned4(x_row, TX_DT)) {
    \\  for (uint i = lid * 4u; i < r; i += 1024u) {
    \\    acc += metal::dot(dfly21_ld4(w_x, i, TW_DT), dfly21_ld4(x_row, i, TX_DT));
    \\  }
    \\} else {
    \\  for (uint i = lid; i < r; i += 256u) {
    \\    acc += dfly21_ld(w_x, i, TW_DT) * dfly21_ld(x_row, i, TX_DT);
    \\  }
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (lane == 0u) sg_sum[sg] = acc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float t = (lane < 8u) ? sg_sum[lane] : 0.0f;
    \\  const float tot = metal::simd_sum(t);
    \\  if (lane == 0u) {
    \\    const float bias = dfly21_ld(b_conf, 0, TB_DT);
    \\    out[b] = tot + bias;
    \\  }
    \\}
    \\
;

// Same accumulation order as Trellis ROW_FROM_ID_SOURCE, one decoded 128-row block per id.
const EMBED_ROWS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint ch = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint id = ids[row];
    \\const uint col = id % 128u;
    \\constexpr float HSCALE = 0.08838834764831845f;
    \\threadgroup float tmp[128];
    \\{
    \\  const uint k = tid;
    \\  float acc = 0.0f;
    \\  const device half *col_ptr = dense + size_t(row) * 128u * uint(DIM) + ch * 128u + k;
    \\  for (uint o = 0u; o < 128u; ++o) {
    \\    const float h = ((metal::popcount(o & col) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * float(col_ptr[size_t(o) * uint(DIM)]);
    \\  }
    \\  tmp[k] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\{
    \\  const uint c = tid;
    \\  float acc = 0.0f;
    \\  for (uint k = 0u; k < 128u; ++k) {
    \\    const float h = ((metal::popcount(k & c) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * tmp[k];
    \\  }
    \\  const uint i = ch * 128u + c;
    \\  e[size_t(row) * uint(DIM) + i] = acc * (float(suh[i]) * float(svh[id]));
    \\}
;

// Fixed buffer signature keeps the pipeline independent of slot count and prefix lengths.
pub const key_inputs = [_][*:0]const u8{
    "c0", "s0", "r0", "c1", "s1", "r1", "c2", "s2", "r2", "c3", "s3", "r3",
    "c4", "s4", "r4", "c5", "s5", "r5", "c6", "s6", "r6", "c7", "s7", "r7",
    "fresh", "rot", "meta", "picks",
};

const key_slots = blk: {
    var slots: [key_inputs.len]custom.InputSlot = undefined;
    for (key_inputs, 0..) |name, i| {
        slots[i] = .{ .name = @import("std").mem.span(name), .ty = switch (i) {
            24 => .{ .fixed = .float32 },
            25 => .{ .param = "TR" },
            26 => .{ .fixed = .int32 },
            27 => .{ .fixed = .uint32 },
            else => .{ .fixed = switch (i % 3) {
                0 => .uint8,
                1 => .float16,
                else => .bfloat16,
            } },
        } };
    }
    break :blk slots;
};

const SHORT_KEYS: [:0]const u8 =
    \\const uint x = thread_position_in_grid.x, row0 = threadgroup_position_in_grid.y * 4u, b = thread_position_in_grid.z;
    \\const uint t = uint(meta[0]), width = uint(meta[1]), prefix = uint(meta[4 + b]);
    \\const uint offset = uint(meta[12 + b]);
    \\const device uchar* codes = c0;
    \\const device half* scales = s0;
    \\const device bfloat* ropes = r0;
    \\switch (b) {
    \\  case 1: codes = c1; scales = s1; ropes = r1; break;
    \\  case 2: codes = c2; scales = s2; ropes = r2; break;
    \\  case 3: codes = c3; scales = s3; ropes = r3; break;
    \\  case 4: codes = c4; scales = s4; ropes = r4; break;
    \\  case 5: codes = c5; scales = s5; ropes = r5; break;
    \\  case 6: codes = c6; scales = s6; ropes = r6; break;
    \\  case 7: codes = c7; scales = s7; ropes = r7; break;
    \\}
    \\const uint row_end = metal::min(row0 + 4u, width);
    \\for (uint row = row0; row < row_end; ++row) {
    \\  const uint dst = b * width + row;
    \\  float4 v = 0.0f;
    \\  float4 r4 = 0.0f;
    \\  if (row < prefix) {
    \\    const uint src = offset ? picks[offset - 1 + row] : row;
    \\    const char4 q = reinterpret_cast<const device char4*>(codes)[src * 128 + x];
    \\    v = float4(q) * float(scales[src * 32 + x / 4]);
    \\    if (x < 16u) r4 = float4(reinterpret_cast<const device metal::vec<bfloat16_t, 4>*>(ropes)[src * 16u + x]);
    \\  } else if (row < prefix + t) {
    \\    const uint src = b * t + row - prefix;
    \\    v = reinterpret_cast<const device float4*>(fresh)[src * 128 + x];
    \\    if (x < 16u) {
    \\      const uint roff = src * 64u + x * 4u;
    \\      r4 = float4(float(rot[roff + 0u]), float(rot[roff + 1u]), float(rot[roff + 2u]), float(rot[roff + 3u]));
    \\    }
    \\  }
    \\  reinterpret_cast<device float4*>(kc)[dst * 128 + x] = v;
    \\  if (x < 16u) reinterpret_cast<device float4*>(kr)[dst * 16u + x] = r4;
    \\}
;

// Match sink_softmax_mask's four adjacent columns per lane and two-stage SIMD reductions.
// The learned sink stays at the unpadded end of each request and has no value row.
const SHORT_PROBS: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint gid = threadgroup_position_in_grid.x, lid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const uint t = uint(meta[0]), width = uint(meta[1]), query = gid / 32;
    \\const uint b = query / t, prefix = uint(meta[4 + b]), end = prefix + t;
    \\const uint offset = uint(meta[12 + b]), split = uint(meta[3]);
    \\const uint last = prefix + query % t;
    \\const uint half_stride = t * 32 * width;
    \\const uint base = gid * width + b * half_stride;
    \\const uint col0 = lid * 4u;
    \\const float sink_val = float(sinks[gid % 32]);
    \\float v0, v1, v2, v3;
    \\const bool vec_in = (width >= 256u) && ((width & 3u) == 0u) && (col0 + 3u <= last);
    \\if (vec_in && (col0 >= prefix || !offset)) {
    \\  const uint idx0 = gid * width + col0;
    \\  const float4 s4 = *reinterpret_cast<const device float4*>(parts + idx0);
    \\  const float4 r4 = *reinterpret_cast<const device float4*>(rope + idx0);
    \\  v0 = (s4.x + r4.x) * 0.0625f;
    \\  v1 = (s4.y + r4.y) * 0.0625f;
    \\  v2 = (s4.z + r4.z) * 0.0625f;
    \\  v3 = (s4.w + r4.w) * 0.0625f;
    \\} else if (vec_in) {
    \\  const uint idx0 = gid * width + col0;
    \\  const float4 s4 = *reinterpret_cast<const device float4*>(parts + idx0);
    \\  const float4 r4 = *reinterpret_cast<const device float4*>(rope + idx0);
    \\  v0 = (col0 + 0u >= prefix || keep[offset - 1 + col0 + 0u]) ? (s4.x + r4.x) * 0.0625f : -INFINITY;
    \\  v1 = (col0 + 1u >= prefix || keep[offset - 1 + col0 + 1u]) ? (s4.y + r4.y) * 0.0625f : -INFINITY;
    \\  v2 = (col0 + 2u >= prefix || keep[offset - 1 + col0 + 2u]) ? (s4.z + r4.z) * 0.0625f : -INFINITY;
    \\  v3 = (col0 + 3u >= prefix || keep[offset - 1 + col0 + 3u]) ? (s4.w + r4.w) * 0.0625f : -INFINITY;
    \\} else {
    \\  const uint c0 = col0 + 0u, c1 = col0 + 1u, c2 = col0 + 2u, c3 = col0 + 3u;
    \\  const uint i0 = gid * width + c0;
    \\  const bool ok0 = c0 <= last && (c0 >= prefix || !offset || keep[offset - 1 + c0]);
    \\  const bool ok1 = c1 <= last && (c1 >= prefix || !offset || keep[offset - 1 + c1]);
    \\  const bool ok2 = c2 <= last && (c2 >= prefix || !offset || keep[offset - 1 + c2]);
    \\  const bool ok3 = c3 <= last && (c3 >= prefix || !offset || keep[offset - 1 + c3]);
    \\  v0 = ok0 ? ((width < 256 ? parts[base + c0] + parts[base + half_stride + c0] : parts[i0]) + rope[i0]) * 0.0625f : (c0 == end ? sink_val : -INFINITY);
    \\  v1 = ok1 ? ((width < 256 ? parts[base + c1] + parts[base + half_stride + c1] : parts[i0 + 1u]) + rope[i0 + 1u]) * 0.0625f : (c1 == end ? sink_val : -INFINITY);
    \\  v2 = ok2 ? ((width < 256 ? parts[base + c2] + parts[base + half_stride + c2] : parts[i0 + 2u]) + rope[i0 + 2u]) * 0.0625f : (c2 == end ? sink_val : -INFINITY);
    \\  v3 = ok3 ? ((width < 256 ? parts[base + c3] + parts[base + half_stride + c3] : parts[i0 + 3u]) + rope[i0 + 3u]) * 0.0625f : (c3 == end ? sink_val : -INFINITY);
    \\}
    \\float mx = -metal::numeric_limits<float>::max();
    \\mx = mx < v0 ? v0 : mx;
    \\mx = mx < v1 ? v1 : mx;
    \\mx = mx < v2 ? v2 : mx;
    \\mx = mx < v3 ? v3 : mx;
    \\const uint groups = width / 128 + 1;
    \\threadgroup float maxima[32], sums[32];
    \\mx = simd_max(mx);
    \\if (lane == 0) maxima[sg] = mx;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\mx = simd_max(lane < groups ? maxima[lane] : -INFINITY);
    \\v0 = fast::exp(v0 - mx);
    \\v1 = fast::exp(v1 - mx);
    \\v2 = fast::exp(v2 - mx);
    \\v3 = fast::exp(v3 - mx);
    \\float sum = ((v0 + v1) + v2) + v3;
    \\sum = simd_sum(sum);
    \\if (lane == 0) sums[sg] = sum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float inv = 1.0f / simd_sum(lane < groups ? sums[lane] : 0.0f);
    \\if (split == width && ((width & 3u) == 0u) && col0 + 3u < width) {
    \\  float4 o4;
    \\  o4.x = col0 + 0u < end ? v0 * inv : 0.0f;
    \\  o4.y = col0 + 1u < end ? v1 * inv : 0.0f;
    \\  o4.z = col0 + 2u < end ? v2 * inv : 0.0f;
    \\  o4.w = col0 + 3u < end ? v3 * inv : 0.0f;
    \\  *reinterpret_cast<device float4*>(prob + gid * width + col0) = o4;
    \\} else {
    \\  const uint m = t * 32;
    \\  const uint c0 = col0 + 0u, c1 = col0 + 1u, c2 = col0 + 2u, c3 = col0 + 3u;
    \\  if (c0 < width) prob[split == width ? gid * width + c0 : b * m * width + ((c0 / split) * m + gid % m) * split + c0 % split] = c0 < end ? v0 * inv : 0.0f;
    \\  if (c1 < width) prob[split == width ? gid * width + c1 : b * m * width + ((c1 / split) * m + gid % m) * split + c1 % split] = c1 < end ? v1 * inv : 0.0f;
    \\  if (c2 < width) prob[split == width ? gid * width + c2 : b * m * width + ((c2 / split) * m + gid % m) * split + c2 % split] = c2 < end ? v2 * inv : 0.0f;
    \\  if (c3 < width) prob[split == width ? gid * width + c3 : b * m * width + ((c3 / split) * m + gid % m) * split + c3 % split] = c3 < end ? v3 * inv : 0.0f;
    \\}
;

const specs_array = [_]KernelSpec{
    .{
        .name = "hy4_dfly21_short_keys",
        .source = if (custom.is_codegen) SHORT_KEYS else "",
        .inputs = &key_slots,
        .outputs = &.{
            .{ .name = "kc", .ty = .{ .fixed = .float32 } },
            .{ .name = "kr", .ty = .{ .fixed = .float32 } },
        },
        .params = &.{.{ .name = "TR", .kind = .io_dtype, .dtypes = &f32_bf16 }},
    },
    .{
        .name = "hy4_dfly21_short_probs",
        .source = if (custom.is_codegen) SHORT_PROBS else "",
        .inputs = &.{
            .{ .name = "parts", .ty = .{ .fixed = .float32 } },
            .{ .name = "rope", .ty = .{ .fixed = .float32 } },
            .{ .name = "sinks", .ty = .{ .param = "TS" } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
            .{ .name = "keep", .ty = .{ .fixed = .bool_ } },
        },
        .outputs = &.{.{ .name = "prob", .ty = .{ .fixed = .float32 } }},
        .params = &.{.{ .name = "TS", .kind = .io_dtype, .dtypes = &f32_bf16 }},
    },
    .{
        .name = "hy4_dfly21_value_sum",
        .source = if (custom.is_codegen)
            \\const uint m = uint(meta[0]) * 32u, count = uint(meta[2]);
            \\const uint b = thread_position_in_grid.z;
            \\const uint idx4 = thread_position_in_grid.y * 128u + thread_position_in_grid.x;
            \\const size_t stride4 = size_t(m) * 128u;
            \\const size_t base4 = size_t(b) * stride4 + idx4;
            \\device float4* out4 = reinterpret_cast<device float4*>(out);
            \\const device float4* p4 = reinterpret_cast<const device float4*>(partial);
            \\if (count == 2u) {
            \\  const device float4* t4 = reinterpret_cast<const device float4*>(tail);
            \\  out4[base4] = p4[base4] + t4[base4];
            \\  return;
            \\}
            \\float4 sum = float4(0.0f);
            \\for (uint p = 0u; p < count; ++p) sum += p4[(size_t(b) * count + p) * stride4 + idx4];
            \\out4[base4] = sum;
        else
            "",
        .inputs = &.{
            .{ .name = "partial", .ty = .{ .fixed = .float32 } },
            .{ .name = "tail", .ty = .{ .fixed = .float32 } },
            .{ .name = "meta", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
    },
    .{
        .name = "hy4_dfly21_embed_tiles",
        .source = if (custom.is_codegen)
            \\const uint i = thread_position_in_grid.x;
            \\tiles[i] = int((ids[i / 8u] / 128u) * 8u + i % 8u);
        else
            "",
        .inputs = &.{.{ .name = "ids", .ty = .{ .fixed = .uint32 } }},
        .outputs = &.{.{ .name = "tiles", .ty = .{ .fixed = .int32 } }},
    },
    .{
        .name = "hy4_dfly21_embed_rows",
        .source = if (custom.is_codegen) EMBED_ROWS_SOURCE else "",
        .inputs = &.{
            .{ .name = "dense", .ty = .{ .fixed = .float16 } },
            .{ .name = "suh", .ty = .{ .fixed = .float16 } },
            .{ .name = "svh", .ty = .{ .fixed = .float16 } },
            .{ .name = "ids", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "e", .ty = .{ .fixed = .float32 } }},
        .params = &.{.{ .name = "DIM", .kind = .fc_int }},
    },
    .{
        .name = "hy4_dfly21_fuse012",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) FUSE012_SOURCE else "",
        .inputs = &.{
            .{ .name = "e", .ty = .{ .param = "T" } },
            .{ .name = "f", .ty = .{ .param = "TF" } },
            .{ .name = "gate", .ty = .{ .param = "TG" } },
            .{ .name = "gate1", .ty = .{ .param = "TG" } },
            .{ .name = "gate2", .ty = .{ .param = "TG" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TF", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TG", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "Q", .kind = .fc_int },
            .{ .name = "MASK_ROW", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_lc_prep",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) LC_PREP_SOURCE else "",
        .inputs = &.{
            .{ .name = "h", .ty = .{ .param = "TH" } },
            .{ .name = "e", .ty = .{ .param = "TE" } },
            .{ .name = "h_norm", .ty = .{ .param = "TW" } },
            .{ .name = "e_norm", .ty = .{ .param = "TW" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "TH", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TE", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS_BITS", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_add_rms",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) ADD_RMS_SOURCE else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "y", .ty = .{ .param = "TY" } },
            .{ .name = "w", .ty = .{ .param = "TW" } },
        },
        .outputs = &.{
            .{ .name = "sum_out", .ty = .{ .fixed = .float32 } },
            .{ .name = "norm_out", .ty = .{ .param = "OT" } },
        },
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TY", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS_BITS", .kind = .fc_int },
            .{ .name = "WRITE_SUM", .kind = .fc_int },
            .{ .name = "TRANSPOSE_N", .kind = .fc_int },
            .{ .name = "TRANSPOSE_T", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_lc_swiglu_scale",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) LC_SWIGLU_SCALE_SOURCE else "",
        .inputs = &.{
            .{ .name = "a", .ty = .{ .param = "TA" } },
            .{ .name = "b", .ty = .{ .param = "TB" } },
            .{ .name = "slot_scale", .ty = .{ .param = "TS" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "TA", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TB", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TS", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "N", .kind = .fc_int },
            .{ .name = "SLOT", .kind = .fc_int },
            .{ .name = "MODE", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_lc_add_logits",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) LC_ADD_LOGITS_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = .{ .param = "TL" } },
            .{ .name = "out_proj", .ty = .{ .param = "TW" } },
            .{ .name = "lc_low", .ty = .{ .param = "TX" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "OT" } }},
        .params = &.{
            .{ .name = "TL", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TX", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "OT", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "B", .kind = .fc_int },
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_lc_add_argmax",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) LC_ADD_ARGMAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = .{ .param = "TL" } },
            .{ .name = "out_proj", .ty = .{ .param = "TW" } },
            .{ .name = "lc_low", .ty = .{ .param = "TX" } },
        },
        .outputs = &.{
            .{ .name = "part_val", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_idx", .ty = .{ .fixed = .uint32 } },
        },
        .params = &.{
            .{ .name = "TL", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TX", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "V", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "PARTS", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_add_argmax",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) ADD_ARGMAX_SOURCE else "",
        .inputs = &.{
            .{ .name = "base", .ty = .{ .param = "TL" } },
            .{ .name = "delta", .ty = .{ .param = "TW" } },
        },
        .outputs = &.{
            .{ .name = "part_val", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_idx", .ty = .{ .fixed = .uint32 } },
        },
        .params = &.{
            .{ .name = "TL", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "V", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_lc_argmax_reduce",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) LC_ARGMAX_REDUCE_SOURCE else "",
        .inputs = &.{
            .{ .name = "part_val", .ty = .{ .fixed = .float32 } },
            .{ .name = "part_idx", .ty = .{ .fixed = .uint32 } },
        },
        .outputs = &.{.{ .name = "best_id", .ty = .{ .fixed = .uint32 } }},
        .params = &.{
            .{ .name = "PARTS", .kind = .fc_int },
        },
    },
    .{
        .name = "hy4_dfly21_confidence",
        .header = if (custom.is_codegen) HEADER else "",
        .source = if (custom.is_codegen) CONFIDENCE_SOURCE else "",
        .inputs = &.{
            .{ .name = "h", .ty = .{ .param = "TH" } },
            .{ .name = "lc_low", .ty = .{ .param = "TX" } },
            .{ .name = "w_conf", .ty = .{ .param = "TW" } },
            .{ .name = "b_conf", .ty = .{ .param = "TB" } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "TH", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TX", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TW", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "TB", .kind = .fc_dtype, .dtypes = &f32_bf16 },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "R", .kind = .fc_int },
        },
    },
};

pub const specs: []const KernelSpec = &specs_array;

/// Returns DFly2.1 kernel specs for comptime concat in `src/hy4flash/metallib.zig` (`base_specs ++ hy4_dfly_msl.registerSpecs()`).
pub fn registerSpecs() []const KernelSpec {
    return &specs_array;
}
