//! Step-5-Preview dedicated Cooler GQA attention kernels (`head_dim = 192` & `96`, NAX + SIMD).
//!
//! Unified single-dispatch kernels serving:
//! - Sliding-window causal attention (prefill, chunked prefill with ring history, and decode)
//! - Non-causal full attention (`window < 0`, e.g., ViT `head_dim = 96`)
//! - DSA sparse region-gathered attention (`packed [G * T, topk + 1]` int32, `counts [G * T]` int32)
//! - Optional split-K across regions/keys for decode (`num_splits > 1`) merged via `sushi_step5_attn_merge`.
//!
//! Both arms keep exact BF16 `Q * K^T -> FP32` and FP32 online softmax:
//! - NAX arm (`sushi_step5_attn_nax`, M5 `matrix_g17`): 16x16x32 `matmul2d` for scores, 2-part BF16 `P` (16-bit
//!   precision) x BF16 `V` via 16x32x16 `matmul2d`, `NSG = D / 32` simdgroups (`6` SGs = 192 threads at `D = 192`),
//!   ~8.4 KiB TG memory.
//! - SIMD arm (`sushi_step5_attn_simd`, M1-M4 / `simdOnly()`): IEEE FP32 `simdgroup_float8x8` MMA with M1 G13-safe
//!   `threadgroup_barrier(mem_threadgroup)` handoffs.
const std = @import("std");
const api = @import("../tensor/api.zig");
const metal_def = @import("../metal_def.zig");
const nax_gate = @import("../nax_gate.zig");
const step5_store = @import("step5_store.zig");
const step5_kv = @import("step5_kv.zig");
const slab_layout = @import("step5_slab_layout.zig");
const kv_quant = @import("../kv_quant.zig");
const Arr = api.Arr;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const QuantKv = step5_store.QuantKv;

/// Test seam: force NAX (`true`), force SIMD (`false`), or follow `nax_gate.verifyQmmNaxAvailable()` (`null`).
pub var force_nax: ?bool = null;

pub fn useNax() bool {
    return force_nax orelse nax_gate.verifyQmmNaxAvailable();
}

// ── Shared NAX Header ────────────────────────────────────────────────────────────────────────────

pub const nax_header: [:0]const u8 = metal_def.NAX_HEADER ++
    \\inline short s5_nax_r(ushort lane, int i) { return sushi_nax_r(lane, i); }
    \\inline short s5_nax_c(ushort lane, int i) { return sushi_nax_c(lane, i); }
    \\template <int N, int KK, typename AT, typename BT>
    \\inline void s5_nax_mma(thread float* c, thread const AT* a, thread const BT* b) { sushi_nax_mma<N, KK>(c, a, b); }
    \\
;

pub const nax_quant_header: [:0]const u8 = nax_header ++
    \\inline metal::vec<bfloat16_t, 4> s5_deq4_bf16(
    \\    const device uint32_t* q_row,
    \\    int col0,
    \\    bfloat16_t scale,
    \\    bfloat16_t bias,
    \\    int bits) {
    \\  uint q0, q1, q2, q3;
    \\  if (bits == 8) {
    \\    const uint w = q_row[col0 >> 2];
    \\    q0 = w & 0xFFu;
    \\    q1 = (w >> 8) & 0xFFu;
    \\    q2 = (w >> 16) & 0xFFu;
    \\    q3 = (w >> 24) & 0xFFu;
    \\  } else if (bits == 6) {
    \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col0 >> 2) * 3u;
    \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
    \\    q0 = p & 0x3Fu;
    \\    q1 = (p >> 6) & 0x3Fu;
    \\    q2 = (p >> 12) & 0x3Fu;
    \\    q3 = (p >> 18) & 0x3Fu;
    \\  } else {
    \\    const uint w = q_row[col0 >> 3] >> ((col0 & 4) * 4);
    \\    q0 = w & 0xFu;
    \\    q1 = (w >> 4) & 0xFu;
    \\    q2 = (w >> 8) & 0xFu;
    \\    q3 = (w >> 12) & 0xFu;
    \\  }
    \\  return metal::vec<bfloat16_t, 4>(
    \\      scale * uint8_t(q0) + bias,
    \\      scale * uint8_t(q1) + bias,
    \\      scale * uint8_t(q2) + bias,
    \\      scale * uint8_t(q3) + bias);
    \\}
    \\
;

// ── Shared SIMD Header ───────────────────────────────────────────────────────────────────────────

pub const simd_header: [:0]const u8 =
    \\#include <metal_simdgroup_matrix>
    \\inline short2 s5_simd_coord(ushort lane) {
    \\  const short qid = short(lane / 4u);
    \\  const short fm = (qid & 4) + ((short(lane) / 2) % 4);
    \\  const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
    \\  return short2(fn, fm);
    \\}
    \\inline float2 s5_bf16_u1_f2(uint w) {
    \\  return float2(as_type<float>((w & 0xffffu) << 16u), as_type<float>(w & 0xffff0000u));
    \\}
    \\inline void s5_simd_mma(thread float2 &d, float2 a, float2 b) {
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
;

pub const simd_quant_header: [:0]const u8 = simd_header ++
    \\inline float s5_deq1_f32(
    \\    const device uint32_t* q_row,
    \\    int col,
    \\    bfloat16_t scale,
    \\    bfloat16_t bias,
    \\    int bits) {
    \\  uint qv;
    \\  if (bits == 8) {
    \\    qv = reinterpret_cast<const device uint8_t*>(q_row)[col];
    \\  } else if (bits == 6) {
    \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col >> 2) * 3u;
    \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
    \\    qv = (p >> ((col & 3) * 6)) & 0x3Fu;
    \\  } else {
    \\    const uint8_t byte = reinterpret_cast<const device uint8_t*>(q_row)[col >> 1];
    \\    qv = (byte >> ((col & 1) * 4)) & 0xFu;
    \\  }
    \\  return float(scale * uint8_t(qv) + bias);
    \\}
    \\inline float2 s5_deq2_f32(
    \\    const device uint32_t* q_row,
    \\    int col_even,
    \\    bfloat16_t scale,
    \\    bfloat16_t bias,
    \\    int bits) {
    \\  uint q0, q1;
    \\  if (bits == 8) {
    \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col_even);
    \\    q0 = bp[0];
    \\    q1 = bp[1];
    \\  } else if (bits == 6) {
    \\    const device uint8_t* bp = reinterpret_cast<const device uint8_t*>(q_row) + size_t(col_even >> 2) * 3u;
    \\    const uint p = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
    \\    const uint sh = uint((col_even & 2) * 6);
    \\    q0 = (p >> sh) & 0x3Fu;
    \\    q1 = (p >> (sh + 6u)) & 0x3Fu;
    \\  } else {
    \\    const uint8_t byte = reinterpret_cast<const device uint8_t*>(q_row)[col_even >> 1];
    \\    q0 = byte & 0xFu;
    \\    q1 = (byte >> 4) & 0xFu;
    \\  }
    \\  return float2(float(scale * uint8_t(q0) + bias), float(scale * uint8_t(q1) + bias));
    \\}
    \\
;

// ── 1. NAX Unified Sliding + Sparse GQA Attention (`sushi_step5_attn_nax`) ───────────────────────

pub const nax_source: [:0]const u8 =
    \\constexpr int HB = 16;
    \\constexpr int KT = 16;
    \\constexpr int SP_STRIDE = HB + 2;
    \\constexpr int PF_STR = KT + 4;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int g = int(threadgroup_position_in_grid.x);
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int sp_idx = int(threadgroup_position_in_grid.z);
    \\const int T = q_shape[0];
    \\const int H = q_shape[1];
    \\const int D = NSG * 32;
    \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
    \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
    \\const int slots_per_split = meta[5], topk_stride = meta[6];
    \\const int h0 = g * HPG;
    \\const int d0 = int(sg) * 32;
    \\alignas(8) threadgroup float sp[NSG * KT * SP_STRIDE];
    \\alignas(8) threadgroup bfloat16_t ph[HB * PF_STR], pl[HB * PF_STR];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\// 64-thread softmax (16 heads x 4 lanes/head, 4 keys/lane): works for any NSG >= 2.
    \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
    \\const bool soft = int(tid) < HB * 4;
    \\float m = -INFINITY, lsum = 0.0f;
    \\// Load Q [16 heads x 32 channels] BF16 into NAX right-operand fragment.
    \\bfloat16_t qf[16];
    \\{
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) {
    \\    const int ch = (i / 8) * 16 + s5_nax_r(lane, i % 8);
    \\    const int lh = s5_nax_c(lane, i % 8);
    \\    bfloat16_t v = bfloat16_t(0.0f);
    \\    if (lh < HPG) {
    \\      v = q[(size_t(l) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + ch)];
    \\    }
    \\    qf[i] = v;
    \\  }
    \\}
    \\float o[16];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) o[i] = 0.0f;
    \\const short r0 = s5_nax_r(lane, 0), c0f = s5_nax_c(lane, 0);
    \\const size_t kv_row_stride = size_t(G) * size_t(D);
    \\const device bfloat16_t* k_base = k + size_t(g) * size_t(D) + size_t(d0);
    \\const device bfloat16_t* v_base = v + size_t(g) * size_t(D) + size_t(d0);
    \\int iter_begin = 0, iter_end = 0, iter_step = KT;
    \\int range_c0 = 0;
    \\const int meta_row = g * T + l;
    \\if (SPARSE) {
    \\  const int reg_count = counts[meta_row];
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
    \\  iter_step = KT / rsize;
    \\} else {
    \\  const int pos = p0 + l;
    \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
    \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
    \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
    \\  range_c0 = c0;
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
    \\  iter_step = KT;
    \\}
    \\for (int it = iter_begin; it < iter_end; it += iter_step) {
    \\  if (tid < uint(KT)) {
    \\    int tok = -1;
    \\    if (SPARSE) {
    \\      const int slot = it + int(tid) / rsize;
    \\      const int off = int(tid) % rsize;
    \\      if (slot < iter_end) {
    \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
    \\        const int phys = entry & 0xFFFFFF;
    \\        const int valid = entry >> 24;
    \\        const int cand = phys * rsize + off;
    \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
    \\      }
    \\    } else {
    \\      const int idx = it + int(tid);
    \\      if (idx < iter_end) tok = range_c0 + idx;
    \\    }
    \\    rsrc[tid] = tok;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  // Score MMA: K[16, 32] @ Q[32, 16] -> s[16, 16]
    \\  const int ra = rsrc[r0], rb = rsrc[r0 + 8];
    \\  bfloat16_t kf[16];
    \\  #pragma clang loop unroll(full)
    \\  for (int fg = 0; fg < 4; ++fg) {
    \\    const int src = (fg & 1) ? rb : ra;
    \\    const int ch0 = (fg >> 1) * 16 + int(c0f);
    \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    \\    if (src >= 0) bv = *(const device metal::vec<bfloat16_t, 4>*)(k_base + size_t(src) * kv_row_stride + size_t(ch0));
    \\    kf[fg * 4 + 0] = bv[0]; kf[fg * 4 + 1] = bv[1]; kf[fg * 4 + 2] = bv[2]; kf[fg * 4 + 3] = bv[3];
    \\  }
    \\  float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\  s5_nax_mma<16, 32>(s, kf, qf);
    \\  threadgroup float* sp0 = sp + (int(sg) * KT + int(r0)) * SP_STRIDE + int(c0f);
    \\  threadgroup float* sp1 = sp0 + 8 * SP_STRIDE;
    \\  *(threadgroup float2*)(sp0 + 0) = float2(s[0], s[1]);
    \\  *(threadgroup float2*)(sp0 + 2) = float2(s[2], s[3]);
    \\  *(threadgroup float2*)(sp1 + 0) = float2(s[4], s[5]);
    \\  *(threadgroup float2*)(sp1 + 2) = float2(s[6], s[7]);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  // Online softmax over KT=16 keys across 4 lanes per head.
    \\  if (soft) {
    \\    float sv[4], tmax = -INFINITY;
    \\    constexpr int SP_STEP = KT * SP_STRIDE;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      float v_sc = -INFINITY;
    \\      if (rsrc[j] >= 0) {
    \\        const threadgroup float* spp = sp + j * SP_STRIDE + hh;
    \\        float a = 0.0f;
    \\        #pragma clang loop unroll(full)
    \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
    \\        v_sc = a * scale2;
    \\      }
    \\      sv[jj] = v_sc;
    \\      tmax = metal::max(tmax, v_sc);
    \\    }
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
    \\    const float mn = metal::max(m, tmax);
    \\    const bool empty_all = (mn == -INFINITY);
    \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\    float psum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\      const bfloat16_t hi = bfloat16_t(p);
    \\      psum += p;
    \\      ph[hh * PF_STR + j] = hi;
    \\      pl[hh * PF_STR + j] = bfloat16_t(p - float(hi));
    \\    }
    \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
    \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
    \\    lsum = lsum * corr + psum;
    \\    m = mn;
    \\    if (sub == 0) cr[hh] = corr;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  // Rescale O and run PV MMA: P[16, 16] @ V[16, 32] -> o[16, 32]
    \\  const float cr0 = cr[int(r0)], cr1 = cr[int(r0) + 8];
    \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
    \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
    \\    }
    \\  }
    \\  bfloat16_t vf[16];
    \\  #pragma clang loop unroll(full)
    \\  for (int fg = 0; fg < 4; ++fg) {
    \\    const int src = (fg & 1) ? rb : ra;
    \\    const int ch0 = (fg >> 1) * 16 + int(c0f);
    \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    \\    if (src >= 0) bv = *(const device metal::vec<bfloat16_t, 4>*)(v_base + size_t(src) * kv_row_stride + size_t(ch0));
    \\    vf[fg * 4 + 0] = bv[0]; vf[fg * 4 + 1] = bv[1]; vf[fg * 4 + 2] = bv[2]; vf[fg * 4 + 3] = bv[3];
    \\  }
    \\  const metal::vec<bfloat16_t, 4> ah0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + int(r0) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> ah1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (int(r0) + 8) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> al0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + int(r0) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> al1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (int(r0) + 8) * PF_STR + int(c0f));
    \\  const bfloat16_t ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
    \\  const bfloat16_t al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
    \\  s5_nax_mma<32, 16>(o, al, vf);
    \\  s5_nax_mma<32, 16>(o, ah, vf);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (soft && sub == 0) {
    \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\  if (SPLIT && hh < HPG) {
    \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
    \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int hs = 0; hs < 2; ++hs) {
    \\  const int lh = int(r0) + hs * 8;
    \\  if (lh < HPG) {
    \\    const float inv = rl[lh];
    \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + int(c0f));
    \\#ifdef SUSHI_METALLIB
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 0), o[f * 8 + hs * 4 + 0] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 1), o[f * 8 + hs * 4 + 1] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 2), o[f * 8 + hs * 4 + 2] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 3), o[f * 8 + hs * 4 + 3] * inv, OT_DT);
    \\    }
    \\#else
    \\    device OT* dst = out + head_off;
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      dst[f * 16 + 0] = static_cast<OT>(o[f * 8 + hs * 4 + 0] * inv);
    \\      dst[f * 16 + 1] = static_cast<OT>(o[f * 8 + hs * 4 + 1] * inv);
    \\      dst[f * 16 + 2] = static_cast<OT>(o[f * 8 + hs * 4 + 2] * inv);
    \\      dst[f * 16 + 3] = static_cast<OT>(o[f * 8 + hs * 4 + 3] * inv);
    \\    }
    \\#endif
    \\  }
    \\}
;

// ── 2. SIMD (`simdgroup_float8x8`) Unified Sliding + Sparse GQA Attention (`sushi_step5_attn_simd`) ─

pub const simd_source: [:0]const u8 =
    \\constexpr int HB = 16;
    \\constexpr int KT = 16;
    \\constexpr int RT = 2, KC = 2, DT = 4;
    \\constexpr int KT_PAD = KT + 1;
    \\constexpr int PF_STR = KT + 2;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int g = int(threadgroup_position_in_grid.x);
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int sp_idx = int(threadgroup_position_in_grid.z);
    \\const int T = q_shape[0];
    \\const int H = q_shape[1];
    \\const int D = NSG * 32;
    \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
    \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
    \\const int slots_per_split = meta[5], topk_stride = meta[6];
    \\const int h0 = g * HPG;
    \\const int d0 = int(sg) * 32;
    \\const short2 rc = s5_simd_coord(lane);
    \\const int fn = int(rc.x), fm = int(rc.y);
    \\threadgroup float sp[NSG * HB * KT_PAD];
    \\threadgroup float pf[HB * PF_STR];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
    \\const bool soft = int(tid) < HB * 4;
    \\float m = -INFINITY, lsum = 0.0f;
    \\// Load Q [RT=2 x 8 heads, DT=4 x 8 channels] into FP32 fragments (transposed for A=Q[8,8] @ B=K^T[8,8]).
    \\// In s5_simd_mma(D, A, B): A holds (row=fm, col=fn..fn+1), B holds (row=fm, col=fn..fn+1).
    \\// For scores S[8 heads, 8 keys] = Q[8 heads, 8 ch] @ K^T[8 ch, 8 keys]:
    \\//   A = Q: row = head (r*8 + fm), col = ch (d*8 + fn, d*8 + fn + 1).
    \\float2 qf[RT][DT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const int lh = r * 8 + fm;
    \\  const size_t qrow = (size_t(l) * size_t(H) + size_t(h0 + (lh < HPG ? lh : 0))) * size_t(D) + size_t(d0);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) {
    \\    const int ch = d * 8 + fn;
    \\    if (lh < HPG) {
    \\      const uint packed2 = *(const device uint*)(q + qrow + size_t(ch));
    \\      qf[r][d] = s5_bf16_u1_f2(packed2);
    \\    } else {
    \\      qf[r][d] = float2(0.0f);
    \\    }
    \\  }
    \\}
    \\float2 o[RT][DT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) o[r][d] = float2(0.0f);
    \\const size_t kv_row_stride = size_t(G) * size_t(D);
    \\const device bfloat16_t* k_base = k + size_t(g) * size_t(D) + size_t(d0);
    \\const device bfloat16_t* v_base = v + size_t(g) * size_t(D) + size_t(d0);
    \\int iter_begin = 0, iter_end = 0, iter_step = KT;
    \\int range_c0 = 0;
    \\const int meta_row = g * T + l;
    \\if (SPARSE) {
    \\  const int reg_count = counts[meta_row];
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
    \\  iter_step = KT / rsize;
    \\} else {
    \\  const int pos = p0 + l;
    \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
    \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
    \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
    \\  range_c0 = c0;
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
    \\  iter_step = KT;
    \\}
    \\for (int it = iter_begin; it < iter_end; it += iter_step) {
    \\  if (tid < uint(KT)) {
    \\    int tok = -1;
    \\    if (SPARSE) {
    \\      const int slot = it + int(tid) / rsize;
    \\      const int off = int(tid) % rsize;
    \\      if (slot < iter_end) {
    \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
    \\        const int phys = entry & 0xFFFFFF;
    \\        const int valid = entry >> 24;
    \\        const int cand = phys * rsize + off;
    \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
    \\      }
    \\    } else {
    \\      const int idx = it + int(tid);
    \\      if (idx < iter_end) tok = range_c0 + idx;
    \\    }
    \\    rsrc[tid] = tok;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  // Scores S[r, c] = sum_d Q[r, d] @ K^T[d, c] where B = K^T has row = ch (d*8 + fm), col = key (c*8 + fn, fn+1).
    \\  float2 sc[RT][KC];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) sc[r][c] = float2(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    const int k0 = rsrc[c * 8 + fn], k1 = rsrc[c * 8 + fn + 1];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fm;
    \\      const float kv0 = (k0 >= 0) ? float(k_base[size_t(k0) * kv_row_stride + size_t(ch)]) : 0.0f;
    \\      const float kv1 = (k1 >= 0) ? float(k_base[size_t(k1) * kv_row_stride + size_t(ch)]) : 0.0f;
    \\      const float2 kt = float2(kv0, kv1);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) s5_simd_mma(sc[r][c], qf[r][d], kt);
    \\    }
    \\  }
    \\  threadgroup float* sp_sg = sp + int(sg) * HB * KT_PAD;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) {
    \\      const int hr = r * 8 + fm;
    \\      const int kc = c * 8 + fn;
    \\      sp_sg[hr * KT_PAD + kc + 0] = sc[r][c].x;
    \\      sp_sg[hr * KT_PAD + kc + 1] = sc[r][c].y;
    \\    }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (soft) {
    \\    float sv[4], tmax = -INFINITY;
    \\    constexpr int SP_STEP = HB * KT_PAD;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      float v_sc = -INFINITY;
    \\      if (rsrc[j] >= 0) {
    \\        const threadgroup float* spp = sp + hh * KT_PAD + j;
    \\        float a = 0.0f;
    \\        #pragma clang loop unroll(full)
    \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
    \\        v_sc = a * scale2;
    \\      }
    \\      sv[jj] = v_sc;
    \\      tmax = metal::max(tmax, v_sc);
    \\    }
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
    \\    const float mn = metal::max(m, tmax);
    \\    const bool empty_all = (mn == -INFINITY);
    \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\    float psum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\      psum += p;
    \\      pf[hh * PF_STR + j] = p;
    \\    }
    \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
    \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
    \\    lsum = lsum * corr + psum;
    \\    m = mn;
    \\    if (sub == 0) cr[hh] = corr;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  // Rescale O and run PV MMA: O[r, d] += sum_c P[r, c] @ V[c, d]
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r) {
    \\    const float crr = cr[r * 8 + fm];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) o[r][d] *= crr;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    const int kv_row = rsrc[c * 8 + fm];
    \\    float2 pa[RT];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) {
    \\      const int hr = r * 8 + fm;
    \\      pa[r] = float2(pf[hr * PF_STR + c * 8 + fn], pf[hr * PF_STR + c * 8 + fn + 1]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fn;
    \\      float2 vf = float2(0.0f);
    \\      if (kv_row >= 0) {
    \\        const uint packed2 = *(const device uint*)(v_base + size_t(kv_row) * kv_row_stride + size_t(ch));
    \\        vf = s5_bf16_u1_f2(packed2);
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) s5_simd_mma(o[r][d], pa[r], vf);
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (soft && sub == 0) {
    \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\  if (SPLIT && hh < HPG) {
    \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
    \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const int lh = r * 8 + fm;
    \\  if (lh < HPG) {
    \\    const float inv = rl[lh];
    \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0);
    \\#ifdef SUSHI_METALLIB
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fn;
    \\      sushi_fc_st(out, head_off + size_t(ch + 0), o[r][d].x * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(ch + 1), o[r][d].y * inv, OT_DT);
    \\    }
    \\#else
    \\    device OT* dst = out + head_off;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fn;
    \\      dst[ch + 0] = static_cast<OT>(o[r][d].x * inv);
    \\      dst[ch + 1] = static_cast<OT>(o[r][d].y * inv);
    \\    }
    \\#endif
    \\  }
    \\}
;

// ── 3. In-Kernel Quantized-KV NAX & SIMD GQA Attention (`kv8` / `kv6` / `kv4`, g64) ──────────────

pub const nax_quant_source: [:0]const u8 =
    \\constexpr int HB = 16;
    \\constexpr int KT = 16;
    \\constexpr int SP_STRIDE = HB + 2;
    \\constexpr int PF_STR = KT + 4;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int g = int(threadgroup_position_in_grid.x);
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int sp_idx = int(threadgroup_position_in_grid.z);
    \\const int T = q_shape[0];
    \\const int H = q_shape[1];
    \\const int D = NSG * 32;
    \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
    \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
    \\const int slots_per_split = meta[5], topk_stride = meta[6];
    \\const int start_slot = meta[8], ring_len = meta[9];
    \\const int h0 = g * HPG;
    \\const int d0 = int(sg) * 32;
    \\alignas(8) threadgroup float sp[NSG * KT * SP_STRIDE];
    \\alignas(8) threadgroup bfloat16_t ph[HB * PF_STR], pl[HB * PF_STR];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
    \\const bool soft = int(tid) < HB * 4;
    \\float m = -INFINITY, lsum = 0.0f;
    \\bfloat16_t qf[16];
    \\{
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) {
    \\    const int ch = (i / 8) * 16 + s5_nax_r(lane, i % 8);
    \\    const int lh = s5_nax_c(lane, i % 8);
    \\    bfloat16_t v = bfloat16_t(0.0f);
    \\    if (lh < HPG) {
    \\      v = q[(size_t(l) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + ch)];
    \\    }
    \\    qf[i] = v;
    \\  }
    \\}
    \\float o[16];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) o[i] = 0.0f;
    \\const short r0 = s5_nax_r(lane, 0), c0f = s5_nax_c(lane, 0);
    \\const int col_base = g * D + d0;
    \\const int grp_idx = g * (D / 64) + (int(sg) >> 1);
    \\const size_t kv_grp_stride = size_t(G) * size_t(D / 64);
    \\const size_t kv_word_stride = (size_t(G) * size_t(D) * size_t(BITS)) >> 5;
    \\int iter_begin = 0, iter_end = 0, iter_step = KT;
    \\int range_c0 = 0;
    \\const int meta_row = g * T + l;
    \\if (SPARSE) {
    \\  const int reg_count = counts[meta_row];
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
    \\  iter_step = KT / rsize;
    \\} else {
    \\  const int pos = p0 + l;
    \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
    \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
    \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
    \\  range_c0 = c0;
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
    \\  iter_step = KT;
    \\}
    \\for (int it = iter_begin; it < iter_end; it += iter_step) {
    \\  if (tid < uint(KT)) {
    \\    int tok = -1;
    \\    if (SPARSE) {
    \\      const int slot = it + int(tid) / rsize;
    \\      const int off = int(tid) % rsize;
    \\      if (slot < iter_end) {
    \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
    \\        const int phys = entry & 0xFFFFFF;
    \\        const int valid = entry >> 24;
    \\        const int cand = phys * rsize + off;
    \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
    \\      }
    \\    } else {
    \\      const int idx = it + int(tid);
    \\      if (idx < iter_end) {
    \\        const int logical = range_c0 + idx;
    \\        tok = (ring_len > 0) ? ((start_slot + logical) % ring_len) : logical;
    \\      }
    \\    }
    \\    rsrc[tid] = tok;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const int ra = rsrc[r0], rb = rsrc[r0 + 8];
    \\  const bfloat16_t ksa = (ra >= 0) ? k_s[size_t(ra) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t kba = (ra >= 0) ? k_b[size_t(ra) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t ksb = (rb >= 0) ? k_s[size_t(rb) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t kbb = (rb >= 0) ? k_b[size_t(rb) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const device uint32_t* kqa = (ra >= 0) ? (k_q + size_t(ra) * kv_word_stride) : k_q;
    \\  const device uint32_t* kqb = (rb >= 0) ? (k_q + size_t(rb) * kv_word_stride) : k_q;
    \\  bfloat16_t kf[16];
    \\  #pragma clang loop unroll(full)
    \\  for (int fg = 0; fg < 4; ++fg) {
    \\    const int src = (fg & 1) ? rb : ra;
    \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
    \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    \\    if (src >= 0) bv = s5_deq4_bf16((fg & 1) ? kqb : kqa, col0, (fg & 1) ? ksb : ksa, (fg & 1) ? kbb : kba, BITS);
    \\    kf[fg * 4 + 0] = bv[0]; kf[fg * 4 + 1] = bv[1]; kf[fg * 4 + 2] = bv[2]; kf[fg * 4 + 3] = bv[3];
    \\  }
    \\  float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\  s5_nax_mma<16, 32>(s, kf, qf);
    \\  threadgroup float* sp0 = sp + (int(sg) * KT + int(r0)) * SP_STRIDE + int(c0f);
    \\  threadgroup float* sp1 = sp0 + 8 * SP_STRIDE;
    \\  *(threadgroup float2*)(sp0 + 0) = float2(s[0], s[1]);
    \\  *(threadgroup float2*)(sp0 + 2) = float2(s[2], s[3]);
    \\  *(threadgroup float2*)(sp1 + 0) = float2(s[4], s[5]);
    \\  *(threadgroup float2*)(sp1 + 2) = float2(s[6], s[7]);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (soft) {
    \\    float sv[4], tmax = -INFINITY;
    \\    constexpr int SP_STEP = KT * SP_STRIDE;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      float v_sc = -INFINITY;
    \\      if (rsrc[j] >= 0) {
    \\        const threadgroup float* spp = sp + j * SP_STRIDE + hh;
    \\        float a = 0.0f;
    \\        #pragma clang loop unroll(full)
    \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
    \\        v_sc = a * scale2;
    \\      }
    \\      sv[jj] = v_sc;
    \\      tmax = metal::max(tmax, v_sc);
    \\    }
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
    \\    const float mn = metal::max(m, tmax);
    \\    const bool empty_all = (mn == -INFINITY);
    \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\    float psum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\      const bfloat16_t hi = bfloat16_t(p);
    \\      psum += p;
    \\      ph[hh * PF_STR + j] = hi;
    \\      pl[hh * PF_STR + j] = bfloat16_t(p - float(hi));
    \\    }
    \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
    \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
    \\    lsum = lsum * corr + psum;
    \\    m = mn;
    \\    if (sub == 0) cr[hh] = corr;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const float cr0 = cr[int(r0)], cr1 = cr[int(r0) + 8];
    \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
    \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
    \\    }
    \\  }
    \\  const bfloat16_t vsa = (ra >= 0) ? v_s[size_t(ra) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t vba = (ra >= 0) ? v_b[size_t(ra) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t vsb = (rb >= 0) ? v_s[size_t(rb) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const bfloat16_t vbb = (rb >= 0) ? v_b[size_t(rb) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\  const device uint32_t* vqa = (ra >= 0) ? (v_q + size_t(ra) * kv_word_stride) : v_q;
    \\  const device uint32_t* vqb = (rb >= 0) ? (v_q + size_t(rb) * kv_word_stride) : v_q;
    \\  bfloat16_t vf[16];
    \\  #pragma clang loop unroll(full)
    \\  for (int fg = 0; fg < 4; ++fg) {
    \\    const int src = (fg & 1) ? rb : ra;
    \\    const int col0 = col_base + (fg >> 1) * 16 + int(c0f);
    \\    metal::vec<bfloat16_t, 4> bv = metal::vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    \\    if (src >= 0) bv = s5_deq4_bf16((fg & 1) ? vqb : vqa, col0, (fg & 1) ? vsb : vsa, (fg & 1) ? vbb : vba, BITS);
    \\    vf[fg * 4 + 0] = bv[0]; vf[fg * 4 + 1] = bv[1]; vf[fg * 4 + 2] = bv[2]; vf[fg * 4 + 3] = bv[3];
    \\  }
    \\  const metal::vec<bfloat16_t, 4> ah0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + int(r0) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> ah1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(ph + (int(r0) + 8) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> al0 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + int(r0) * PF_STR + int(c0f));
    \\  const metal::vec<bfloat16_t, 4> al1 = *(const threadgroup metal::vec<bfloat16_t, 4>*)(pl + (int(r0) + 8) * PF_STR + int(c0f));
    \\  const bfloat16_t ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
    \\  const bfloat16_t al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
    \\  s5_nax_mma<32, 16>(o, al, vf);
    \\  s5_nax_mma<32, 16>(o, ah, vf);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (soft && sub == 0) {
    \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\  if (SPLIT && hh < HPG) {
    \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
    \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int hs = 0; hs < 2; ++hs) {
    \\  const int lh = int(r0) + hs * 8;
    \\  if (lh < HPG) {
    \\    const float inv = rl[lh];
    \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0 + int(c0f));
    \\#ifdef SUSHI_METALLIB
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 0), o[f * 8 + hs * 4 + 0] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 1), o[f * 8 + hs * 4 + 1] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 2), o[f * 8 + hs * 4 + 2] * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(f * 16 + 3), o[f * 8 + hs * 4 + 3] * inv, OT_DT);
    \\    }
    \\#else
    \\    device OT* dst = out + head_off;
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f) {
    \\      dst[f * 16 + 0] = static_cast<OT>(o[f * 8 + hs * 4 + 0] * inv);
    \\      dst[f * 16 + 1] = static_cast<OT>(o[f * 8 + hs * 4 + 1] * inv);
    \\      dst[f * 16 + 2] = static_cast<OT>(o[f * 8 + hs * 4 + 2] * inv);
    \\      dst[f * 16 + 3] = static_cast<OT>(o[f * 8 + hs * 4 + 3] * inv);
    \\    }
    \\#endif
    \\  }
    \\}
;

pub const simd_quant_source: [:0]const u8 =
    \\constexpr int HB = 16;
    \\constexpr int KT = 16;
    \\constexpr int RT = 2, KC = 2, DT = 4;
    \\constexpr int KT_PAD = KT + 1;
    \\constexpr int PF_STR = KT + 2;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int g = int(threadgroup_position_in_grid.x);
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int sp_idx = int(threadgroup_position_in_grid.z);
    \\const int T = q_shape[0];
    \\const int H = q_shape[1];
    \\const int D = NSG * 32;
    \\const int p0 = meta[0], window = meta[1], N_kv = meta[2], rsize = meta[3];
    \\const float scale2 = as_type<float>(meta[4]) * LOG2E;
    \\const int slots_per_split = meta[5], topk_stride = meta[6];
    \\const int start_slot = meta[8], ring_len = meta[9];
    \\const int h0 = g * HPG;
    \\const int d0 = int(sg) * 32;
    \\const short2 rc = s5_simd_coord(lane);
    \\const int fn = int(rc.x), fm = int(rc.y);
    \\threadgroup float sp[NSG * HB * KT_PAD];
    \\threadgroup float pf[HB * PF_STR];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\const int hh = int(tid) >> 2, sub = int(tid) & 3;
    \\const bool soft = int(tid) < HB * 4;
    \\float m = -INFINITY, lsum = 0.0f;
    \\float2 qf[RT][DT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const int lh = r * 8 + fm;
    \\  const size_t qrow = (size_t(l) * size_t(H) + size_t(h0 + (lh < HPG ? lh : 0))) * size_t(D) + size_t(d0);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) {
    \\    const int ch = d * 8 + fn;
    \\    if (lh < HPG) {
    \\      const uint packed2 = *(const device uint*)(q + qrow + size_t(ch));
    \\      qf[r][d] = s5_bf16_u1_f2(packed2);
    \\    } else {
    \\      qf[r][d] = float2(0.0f);
    \\    }
    \\  }
    \\}
    \\float2 o[RT][DT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) o[r][d] = float2(0.0f);
    \\const int col_base = g * D + d0;
    \\const int grp_idx = g * (D / 64) + (int(sg) >> 1);
    \\const size_t kv_grp_stride = size_t(G) * size_t(D / 64);
    \\const size_t kv_word_stride = (size_t(G) * size_t(D) * size_t(BITS)) >> 5;
    \\int iter_begin = 0, iter_end = 0, iter_step = KT;
    \\int range_c0 = 0;
    \\const int meta_row = g * T + l;
    \\if (SPARSE) {
    \\  const int reg_count = counts[meta_row];
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(reg_count, iter_begin + slots_per_split);
    \\  iter_step = KT / rsize;
    \\} else {
    \\  const int pos = p0 + l;
    \\  const int c0 = (window < 0) ? 0 : (window > 0 ? metal::max(0, pos - window + 1) : 0);
    \\  const int c1 = (window < 0) ? (N_kv - 1) : metal::min(pos, N_kv - 1);
    \\  const int full_total = (c1 >= c0) ? (c1 - c0 + 1) : 0;
    \\  range_c0 = c0;
    \\  iter_begin = sp_idx * slots_per_split;
    \\  iter_end = metal::min(full_total, iter_begin + slots_per_split);
    \\  iter_step = KT;
    \\}
    \\for (int it = iter_begin; it < iter_end; it += iter_step) {
    \\  if (tid < uint(KT)) {
    \\    int tok = -1;
    \\    if (SPARSE) {
    \\      const int slot = it + int(tid) / rsize;
    \\      const int off = int(tid) % rsize;
    \\      if (slot < iter_end) {
    \\        const int entry = packed[size_t(meta_row) * size_t(topk_stride) + size_t(slot)];
    \\        const int phys = entry & 0xFFFFFF;
    \\        const int valid = entry >> 24;
    \\        const int cand = phys * rsize + off;
    \\        if (entry >= 0 && off < valid && cand < N_kv) tok = cand;
    \\      }
    \\    } else {
    \\      const int idx = it + int(tid);
    \\      if (idx < iter_end) {
    \\        const int logical = range_c0 + idx;
    \\        tok = (ring_len > 0) ? ((start_slot + logical) % ring_len) : logical;
    \\      }
    \\    }
    \\    rsrc[tid] = tok;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float2 sc[RT][KC];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) sc[r][c] = float2(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    const int k0 = rsrc[c * 8 + fn], k1 = rsrc[c * 8 + fn + 1];
    \\    const bfloat16_t ks0 = (k0 >= 0) ? k_s[size_t(k0) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const bfloat16_t kb0 = (k0 >= 0) ? k_b[size_t(k0) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const bfloat16_t ks1 = (k1 >= 0) ? k_s[size_t(k1) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const bfloat16_t kb1 = (k1 >= 0) ? k_b[size_t(k1) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const device uint32_t* kq0 = (k0 >= 0) ? (k_q + size_t(k0) * kv_word_stride) : k_q;
    \\    const device uint32_t* kq1 = (k1 >= 0) ? (k_q + size_t(k1) * kv_word_stride) : k_q;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int col = col_base + d * 8 + fm;
    \\      const float kv0 = (k0 >= 0) ? s5_deq1_f32(kq0, col, ks0, kb0, BITS) : 0.0f;
    \\      const float kv1 = (k1 >= 0) ? s5_deq1_f32(kq1, col, ks1, kb1, BITS) : 0.0f;
    \\      const float2 kt = float2(kv0, kv1);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) s5_simd_mma(sc[r][c], qf[r][d], kt);
    \\    }
    \\  }
    \\  threadgroup float* sp_sg = sp + int(sg) * HB * KT_PAD;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) {
    \\      const int hr = r * 8 + fm;
    \\      const int kc = c * 8 + fn;
    \\      sp_sg[hr * KT_PAD + kc + 0] = sc[r][c].x;
    \\      sp_sg[hr * KT_PAD + kc + 1] = sc[r][c].y;
    \\    }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (soft) {
    \\    float sv[4], tmax = -INFINITY;
    \\    constexpr int SP_STEP = HB * KT_PAD;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      float v_sc = -INFINITY;
    \\      if (rsrc[j] >= 0) {
    \\        const threadgroup float* spp = sp + hh * KT_PAD + j;
    \\        float a = 0.0f;
    \\        #pragma clang loop unroll(full)
    \\        for (int sgi = 0; sgi < NSG; ++sgi) a += spp[sgi * SP_STEP];
    \\        v_sc = a * scale2;
    \\      }
    \\      sv[jj] = v_sc;
    \\      tmax = metal::max(tmax, v_sc);
    \\    }
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
    \\    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
    \\    const float mn = metal::max(m, tmax);
    \\    const bool empty_all = (mn == -INFINITY);
    \\    const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\    float psum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int jj = 0; jj < 4; ++jj) {
    \\      const int j = sub + jj * 4;
    \\      const float p = (!empty_all && sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\      psum += p;
    \\      pf[hh * PF_STR + j] = p;
    \\    }
    \\    psum += metal::simd_shuffle_xor(psum, ushort(2));
    \\    psum += metal::simd_shuffle_xor(psum, ushort(1));
    \\    lsum = lsum * corr + psum;
    \\    m = mn;
    \\    if (sub == 0) cr[hh] = corr;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r) {
    \\    const float crr = cr[r * 8 + fm];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) o[r][d] *= crr;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    const int kv_row = rsrc[c * 8 + fm];
    \\    const bfloat16_t vs = (kv_row >= 0) ? v_s[size_t(kv_row) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const bfloat16_t vb = (kv_row >= 0) ? v_b[size_t(kv_row) * kv_grp_stride + size_t(grp_idx)] : bfloat16_t(0.0f);
    \\    const device uint32_t* vq = (kv_row >= 0) ? (v_q + size_t(kv_row) * kv_word_stride) : v_q;
    \\    float2 pa[RT];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) {
    \\      const int hr = r * 8 + fm;
    \\      pa[r] = float2(pf[hr * PF_STR + c * 8 + fn], pf[hr * PF_STR + c * 8 + fn + 1]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int col = col_base + d * 8 + fn;
    \\      const float2 vf = (kv_row >= 0) ? s5_deq2_f32(vq, col, vs, vb, BITS) : float2(0.0f);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) s5_simd_mma(o[r][d], pa[r], vf);
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (soft && sub == 0) {
    \\  rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\  if (SPLIT && hh < HPG) {
    \\    lse[(size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + hh)] =
    \\        (lsum > 0.0f) ? (m * LN2 + metal::log(lsum)) : -INFINITY;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const int lh = r * 8 + fm;
    \\  if (lh < HPG) {
    \\    const float inv = rl[lh];
    \\    const size_t head_off = ((size_t(sp_idx) * size_t(T) + size_t(l)) * size_t(H) + size_t(h0 + lh)) * size_t(D) + size_t(d0);
    \\#ifdef SUSHI_METALLIB
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fn;
    \\      sushi_fc_st(out, head_off + size_t(ch + 0), o[r][d].x * inv, OT_DT);
    \\      sushi_fc_st(out, head_off + size_t(ch + 1), o[r][d].y * inv, OT_DT);
    \\    }
    \\#else
    \\    device OT* dst = out + head_off;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int ch = d * 8 + fn;
    \\      dst[ch + 0] = static_cast<OT>(o[r][d].x * inv);
    \\      dst[ch + 1] = static_cast<OT>(o[r][d].y * inv);
    \\    }
    \\#endif
    \\  }
    \\}
;

// ── 4. Split-K LSE Merge (`sushi_step5_attn_merge`) ──────────────────────────────────────────────

/// Combines `[S, T, H, D]` F32 partial outputs + `[S, T, H]` F32 LSE -> `[T, H, D]` BF16 (`S <= 64`).
/// Reads `S` from `partial_lse_shape[0]` so all split counts share one compiled PSO per `D`.
pub const merge_source: [:0]const u8 =
    \\constexpr uint TG = 64u;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint h = threadgroup_position_in_grid.y;
    \\const uint t = threadgroup_position_in_grid.z;
    \\const uint S = uint(partial_lse_shape[0]);
    \\const uint T = uint(partial_lse_shape[1]);
    \\const uint H = uint(partial_lse_shape[2]);
    \\threadgroup float w_s[64];
    \\threadgroup float inv_tot[1];
    \\if (tid == 0u) {
    \\  float peak = -INFINITY;
    \\  for (uint s = 0u; s < S; ++s) {
    \\    const float lv = partial_lse[(size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)];
    \\    if (metal::isfinite(lv)) peak = metal::max(peak, lv);
    \\  }
    \\  const bool peak_fin = metal::isfinite(peak);
    \\  float tot = 0.0f;
    \\  for (uint s = 0u; s < S; ++s) {
    \\    const float lv = partial_lse[(size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)];
    \\    const float w = (peak_fin && metal::isfinite(lv)) ? metal::precise::exp(lv - peak) : 0.0f;
    \\    w_s[s] = w;
    \\    tot += w;
    \\  }
    \\  inv_tot[0] = (tot > 0.0f) ? (1.0f / metal::max(tot, 1e-20f)) : 0.0f;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = inv_tot[0];
    \\device bfloat16_t* dst = out + (size_t(t) * size_t(H) + size_t(h)) * size_t(D);
    \\for (uint d = tid; d < uint(D); d += TG) {
    \\  float acc = 0.0f;
    \\  for (uint s = 0u; s < S; ++s) {
    \\    if (w_s[s] > 0.0f) {
    \\      const size_t off = ((size_t(s) * size_t(T) + size_t(t)) * size_t(H) + size_t(h)) * size_t(D) + size_t(d);
    \\      acc += partial_out[off] * w_s[s];
    \\    }
    \\  }
    \\  dst[d] = static_cast<bfloat16_t>(acc * inv);
    \\}
;

// ── SSD KV-Offload Slab Layout & Slab-Backed Sparse Kernels ──────────────────────────────────────
//
// One KV page ("slab") holds one DSA region: `page_tokens = 8` consecutive tokens of one layer, K and V together, so
// a single `pread` lands every plane a sparse attention tile needs. Planes sit at fixed byte offsets inside the slab,
// token-major within each plane exactly like the all-RAM row store (`[8, hkv * head_dim]` BF16, or `[8, words]` U32 +
// `[8, groups]` BF16 scale/bias per K and V). The slab kernels are the RAM sparse kernels with ONLY the K/V addressing
// and the region guard swapped (see `slabify*`): identical softmax/MMA code, hence bit-identical results.

pub const SlabLayout = slab_layout.SlabLayout;

/// Quant slab layout for a `QuantKv`-style config, or BF16 when `bits == 16`.
pub fn slabLayoutFor(hkv: usize, head_dim: usize, bits: u8) SlabLayout.Error!SlabLayout {
    return SlabLayout.init(@intCast(hkv), @intCast(head_dim), bits);
}

fn comptimeReplace(comptime src: []const u8, comptime needle: []const u8, comptime repl: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(50_000_000);
        const n = std.mem.count(u8, src, needle);
        if (n == 0) return src;
        const len = src.len - n * needle.len + n * repl.len;
        var out: [len]u8 = undefined;
        _ = std.mem.replace(u8, src, needle, repl, &out);
        const done = out;
        return &done;
    }
}

fn comptimeTerminated(comptime s: []const u8) [:0]const u8 {
    comptime {
        var buf: [s.len:0]u8 = undefined;
        @memcpy(buf[0..s.len], s);
        buf[s.len] = 0;
        const done = buf;
        return &done;
    }
}

fn comptimeContains(comptime s: []const u8, comptime needle: []const u8) bool {
    comptime {
        @setEvalBranchQuota(50_000_000);
        return std.mem.indexOf(u8, s, needle) != null;
    }
}

/// Prelude of the BF16 slab kernels: plane offsets from `meta[10..12]` and the two row-pointer macros that replace
/// the RAM kernels' `k_base` / `v_base` (token `t` lives in slab `t >> 3`, row `t & 7`).
const slab_bf16_prelude: []const u8 =
    \\const uint S5_PG = uint(meta[10]);
    \\const uint S5_KO = uint(meta[11]);
    \\const uint S5_VO = uint(meta[12]);
    \\#define S5_KP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_KO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
    \\#define S5_VP(t) ((const device bfloat16_t*)(slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(S5_VO)) + size_t((t) & 7) * kv_row_stride + size_t(g) * size_t(D) + size_t(d0))
    \\
;

const slab_quant_prelude: []const u8 =
    \\const uint S5_PG = uint(meta[10]);
    \\const uint S5_KQ = uint(meta[11]), S5_KS = uint(meta[12]), S5_KB = uint(meta[13]);
    \\const uint S5_VQ = uint(meta[14]), S5_VS = uint(meta[15]), S5_VB = uint(meta[16]);
    \\#define S5_PAGE(t, off) (slab + size_t((t) >> 3) * size_t(S5_PG) + size_t(off))
    \\#define S5_QP(t, off) ((const device uint32_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_word_stride)
    \\#define S5_SP(t, off) ((const device bfloat16_t*)S5_PAGE(t, off) + size_t((t) & 7) * kv_grp_stride)
    \\
;

/// The RAM BF16 sparse kernel with K/V addressed through slab pages. Fails to compile if the RAM source drifts.
fn slabifyBf16(comptime src: []const u8) [:0]const u8 {
    comptime {
        var s: []const u8 = slab_bf16_prelude ++ src;
        s = comptimeReplace(s, "const device bfloat16_t* k_base = k + size_t(g) * size_t(D) + size_t(d0);", "");
        s = comptimeReplace(s, "const device bfloat16_t* v_base = v + size_t(g) * size_t(D) + size_t(d0);", "");
        s = comptimeReplace(s, "k_base + size_t(src) * kv_row_stride", "S5_KP(src)");
        s = comptimeReplace(s, "v_base + size_t(src) * kv_row_stride", "S5_VP(src)");
        s = comptimeReplace(s, "k_base[size_t(k0) * kv_row_stride + size_t(ch)]", "S5_KP(k0)[size_t(ch)]");
        s = comptimeReplace(s, "k_base[size_t(k1) * kv_row_stride + size_t(ch)]", "S5_KP(k1)[size_t(ch)]");
        s = comptimeReplace(s, "v_base + size_t(kv_row) * kv_row_stride + size_t(ch)", "S5_VP(kv_row) + size_t(ch)");
        // Remapped entries carry slab ids, not token regions: `cand < N_kv` would silently drop every `phys >= pos / 8`.
        s = comptimeReplace(s, "off < valid && cand < N_kv", "off < valid && phys < N_kv");
        if (comptimeContains(s, "k_base") or comptimeContains(s, "v_base") or comptimeContains(s, "cand < N_kv")) {
            @compileError("step5_attn: a slab kernel site still reads the RAM K/V arrays");
        }
        return comptimeTerminated(s);
    }
}

fn slabifyQuant(comptime src: []const u8) [:0]const u8 {
    comptime {
        var s: []const u8 = slab_quant_prelude ++ src;
        const vars = [_][]const u8{ "ra", "rb", "k0", "k1", "kv_row" };
        const sb = [_][2][]const u8{ .{ "k_s", "S5_KS" }, .{ "k_b", "S5_KB" }, .{ "v_s", "S5_VS" }, .{ "v_b", "S5_VB" } };
        for (vars) |v| {
            for (sb) |p| {
                s = comptimeReplace(s, p[0] ++ "[size_t(" ++ v ++ ") * kv_grp_stride + size_t(grp_idx)]", "S5_SP(" ++ v ++ ", " ++ p[1] ++ ")[size_t(grp_idx)]");
            }
            s = comptimeReplace(s, "(k_q + size_t(" ++ v ++ ") * kv_word_stride)", "S5_QP(" ++ v ++ ", S5_KQ)");
            s = comptimeReplace(s, "(v_q + size_t(" ++ v ++ ") * kv_word_stride)", "S5_QP(" ++ v ++ ", S5_VQ)");
        }
        s = comptimeReplace(s, ": k_q;", ": S5_QP(0, S5_KQ);");
        s = comptimeReplace(s, ": v_q;", ": S5_QP(0, S5_VQ);");
        s = comptimeReplace(s, "off < valid && cand < N_kv", "off < valid && phys < N_kv");
        const left = [_][]const u8{ "k_s[", "k_b[", "v_s[", "v_b[", "k_q +", "v_q +", ": k_q", ": v_q", "cand < N_kv" };
        for (left) |l| {
            if (comptimeContains(s, l)) @compileError("step5_attn: a slab quant kernel site still reads the RAM planes: " ++ l);
        }
        return comptimeTerminated(s);
    }
}

pub const nax_slab_source: [:0]const u8 = slabifyBf16(nax_source);
pub const simd_slab_source: [:0]const u8 = slabifyBf16(simd_source);
pub const nax_quant_slab_source: [:0]const u8 = slabifyQuant(nax_quant_source);
pub const simd_quant_slab_source: [:0]const u8 = slabifyQuant(simd_quant_source);

// ── Slab Pack ("appendKvSlab"): quantized or BF16 K/V rows -> pinned tail slabs ──────────────────

/// Writes `k_src` / `v_src` `[T, COLS]` BF16 token rows into slab pages: token `meta[0] + r` goes to page
/// `tail[((meta[0] + r) >> 3) - meta[1]]`, row `(meta[0] + r) & 7`. Offsets from `meta[2..5]` = {page_bytes, k_off, v_off}.
pub const slab_append_bf16_source: [:0]const u8 =
    \\const uint col = thread_position_in_grid.x;
    \\const uint r = thread_position_in_grid.y;
    \\if (col >= uint(COLS)) return;
    \\const uint p = uint(meta[0]) + r;
    \\const uint page_rel = (p >> 3) - uint(meta[1]);
    \\const size_t base = size_t(uint(tail[page_rel])) * size_t(uint(meta[2])) + size_t((p & 7u)) * size_t(COLS) * 2u + size_t(col) * 2u;
    \\const size_t s_off = size_t(r) * size_t(COLS) + size_t(col);
    \\*(device bfloat16_t*)(slab + base + size_t(uint(meta[3]))) = k_src[s_off];
    \\*(device bfloat16_t*)(slab + base + size_t(uint(meta[4]))) = v_src[s_off];
;

/// Quantized variant: `k_q`/`v_q` `[T, WORDS]` U32 and `k_s`,`k_b`,`v_s`,`v_b` `[T, GROUPS]` BF16 (the stock affine
/// quantizer's output, so slab contents are bit-identical to the RAM store's). Offsets `meta[2..8]` = {page_bytes,
/// k_q, k_s, k_b, v_q, v_s, v_b}. Thread `x` writes word `x` of both rows and, while `x < GROUPS`, its scale/bias.
pub const slab_append_q_source: [:0]const u8 =
    \\const uint x = thread_position_in_grid.x;
    \\const uint r = thread_position_in_grid.y;
    \\const uint p = uint(meta[0]) + r;
    \\const uint page_rel = (p >> 3) - uint(meta[1]);
    \\const size_t page = size_t(uint(tail[page_rel])) * size_t(uint(meta[2]));
    \\const size_t row = size_t(p & 7u);
    \\if (x < uint(WORDS)) {
    \\  const size_t q_off = size_t(r) * size_t(WORDS) + size_t(x);
    \\  *(device uint32_t*)(slab + page + size_t(uint(meta[3])) + (row * size_t(WORDS) + size_t(x)) * 4u) = k_q[q_off];
    \\  *(device uint32_t*)(slab + page + size_t(uint(meta[6])) + (row * size_t(WORDS) + size_t(x)) * 4u) = v_q[q_off];
    \\}
    \\if (x < uint(GROUPS)) {
    \\  const size_t g_off = size_t(r) * size_t(GROUPS) + size_t(x);
    \\  const size_t sb = (row * size_t(GROUPS) + size_t(x)) * 2u;
    \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[4])) + sb) = k_s[g_off];
    \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[5])) + sb) = k_b[g_off];
    \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[7])) + sb) = v_s[g_off];
    \\  *(device bfloat16_t*)(slab + page + size_t(uint(meta[8])) + sb) = v_b[g_off];
    \\}
;

// ── Launch Plumbing ──────────────────────────────────────────────────────────────────────────────

var nax_kernel: ?api.Kernel = null;
var simd_kernel: ?api.Kernel = null;
var nax_quant_kernel: ?api.Kernel = null;
var simd_quant_kernel: ?api.Kernel = null;
var merge_kernel: ?api.Kernel = null;

fn getAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_kernel else &simd_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax" else "sushi_step5_attn_simd";
    const src = if (is_nax) nax_source else simd_source;
    const hdr = if (is_nax) nax_header else simd_header;
    const k = try api.createKernel(name, &.{ "q", "k", "v", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getQuantAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_quant_kernel else &simd_quant_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_q" else "sushi_step5_attn_simd_q";
    const src = if (is_nax) nax_quant_source else simd_quant_source;
    const hdr = if (is_nax) nax_quant_header else simd_quant_header;
    const k = try api.createKernel(name, &.{ "q", "k_q", "k_s", "k_b", "v_q", "v_s", "v_b", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getMergeKernel() !api.Kernel {
    if (merge_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_attn_merge", &.{ "partial_out", "partial_lse" }, &.{"out"}, merge_source, "", true, false);
    merge_kernel = k;
    return k;
}

const AttnKey = struct {
    is_nax: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    splits: c_int,
    sparse: bool,
    out_dt: api.Dtype,
};
var attn_cfgs: Kcfg.Cache(AttnKey) = .{};

fn buildAttn(k: AttnKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const d = k.nsg * 32;
    const h = k.g * k.hpg;
    if (k.splits > 1) {
        try cfg.addOutput(&.{ k.splits, k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{ k.splits, k.t, h }, .float32);
    } else {
        try cfg.addOutput(&.{ k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{1}, .float32);
    }
    const tg = k.nsg * 32;
    cfg.grid = .{ k.g * tg, k.t, k.splits };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("NSG", .{ .int = k.nsg });
    try cfg.addTemplate("G", .{ .int = k.g });
    try cfg.addTemplate("HPG", .{ .int = k.hpg });
    try cfg.addTemplate("SPARSE", .{ .boolean = k.sparse });
    try cfg.addTemplate("SPLIT", .{ .boolean = k.splits > 1 });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    return cfg;
}

const QuantAttnKey = struct {
    is_nax: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    bits: c_int,
    splits: c_int,
    sparse: bool,
    out_dt: api.Dtype,
};
var quant_attn_cfgs: Kcfg.Cache(QuantAttnKey) = .{};

fn buildQuantAttn(k: QuantAttnKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const d = k.nsg * 32;
    const h = k.g * k.hpg;
    if (k.splits > 1) {
        try cfg.addOutput(&.{ k.splits, k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{ k.splits, k.t, h }, .float32);
    } else {
        try cfg.addOutput(&.{ k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{1}, .float32);
    }
    const tg = k.nsg * 32;
    cfg.grid = .{ k.g * tg, k.t, k.splits };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("NSG", .{ .int = k.nsg });
    try cfg.addTemplate("G", .{ .int = k.g });
    try cfg.addTemplate("HPG", .{ .int = k.hpg });
    try cfg.addTemplate("BITS", .{ .int = k.bits });
    try cfg.addTemplate("SPARSE", .{ .boolean = k.sparse });
    try cfg.addTemplate("SPLIT", .{ .boolean = k.splits > 1 });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    return cfg;
}

const MergeKey = struct { t: c_int, h: c_int, d: c_int };
var merge_cfgs: Kcfg.Cache(MergeKey) = .{};

fn buildMerge(k: MergeKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.h, k.d }, .bfloat16);
    cfg.grid = .{ 64, k.h, k.t };
    cfg.group = .{ 64, 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.d });
    return cfg;
}

pub fn applies(s: api.Stream, q: Arr, k: Arr, v: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const vs = api.getShape(v);
    if (qs.len != 3 or ks.len != 3 or vs.len != 3) return false;
    if (qs[0] <= 0 or ks[0] <= 0 or ks[0] != vs[0] or ks[1] != vs[1] or ks[2] != vs[2] or qs[2] != ks[2]) return false;
    if (qs[1] <= 0 or ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return false;
    const hpg = @divExact(qs[1], ks[1]);
    const d = qs[2];
    if (hpg > 16 or (d != 192 and d != 96)) return false;
    return api.dtype(q) == .bfloat16 and api.dtype(k) == .bfloat16 and api.dtype(v) == .bfloat16;
}

pub fn quantParamsSupported(s: api.Stream, q: Arr, hkv: usize, head_dim: usize, bits: u8, group_size: u32) bool {
    if (!api.streamIsGpu(s)) return false;
    const qs = api.getShape(q);
    if (qs.len != 3 or qs[0] <= 0 or qs[1] <= 0 or hkv == 0) return false;
    if (@as(usize, @intCast(qs[2])) != head_dim or head_dim != 192) return false;
    const hq: usize = @intCast(qs[1]);
    if (hq % hkv != 0) return false;
    const hpg = hq / hkv;
    if (hpg == 0 or hpg > 16) return false;
    if (group_size != 64) return false;
    if (bits != 4 and bits != 6 and bits != 8) return false;
    return api.dtype(q) == .bfloat16;
}

pub fn appliesQuant(s: api.Stream, q: Arr, kv: QuantKv) bool {
    if (kv.n_kv == 0) return false;
    if (!quantParamsSupported(s, q, kv.hkv, kv.head_dim, kv.bits, kv.group_size)) return false;
    return api.dtype(kv.k_q) == .uint32 and
        api.dtype(kv.k_s) == .bfloat16 and
        api.dtype(kv.k_b) == .bfloat16 and
        api.dtype(kv.v_q) == .uint32 and
        api.dtype(kv.v_s) == .bfloat16 and
        api.dtype(kv.v_b) == .bfloat16;
}

/// Sliding-window or non-causal GQA attention: `q [T, H_q, D]`, `k, v [N_kv, G, D]` BF16 -> `[T, H_q, D]` BF16.
/// - `window > 0`: causal sliding window of size `window` with query `l` at offset `p0 + l` in `k`/`v`.
/// - `window == 0`: full causal attention with query `l` at offset `p0 + l`.
/// - `window < 0`: non-causal full attention over all `N_kv` keys (e.g., decode on unordered ring or ViT).
pub fn slidingRange(s: api.Stream, q: Arr, k: Arr, v: Arr, p0: c_int, window: c_int, scale: f32) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g = ks[1];
    const hpg = @divExact(hq, g);
    const n_kv = ks[0];
    const nsg = @divExact(d, 32);
    const dummy = try api.newInt(0);
    defer api.free(dummy);
    const d1 = try api.reshape(dummy, &.{1});
    defer api.free(d1);

    // Use split-K when decoding small T against many keys (>= 256) to saturate GPU cores.
    const splits: c_int = if (t <= 4 and n_kv >= 256) @min(@as(c_int, 16), @divTrunc(n_kv + 63, 64)) else 1;
    const slots_per_split: c_int = if (splits > 1)
        @divTrunc(n_kv + splits - 1, splits)
    else
        n_kv;
    return runAttn(s, q, k, v, d1, d1, false, t, g, hpg, nsg, p0, window, n_kv, 8, scale, slots_per_split, 1, splits);
}

/// In-kernel quantized (`kv8`/`kv6`/`kv4` g64) sliding-window or causal/full GQA attention with optional ring modulo wrap:
/// when `ring_len > 0`, logical key `j` reads physical row `(start_slot + j) % ring_len` directly in registers.
pub fn slidingRangeQuant(
    s: api.Stream,
    q: Arr,
    kv: QuantKv,
    p0: c_int,
    window: c_int,
    start_slot: c_int,
    ring_len: c_int,
    scale: f32,
) !Arr {
    const qs = api.getShape(q);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g: c_int = @intCast(kv.hkv);
    const hpg = @divExact(hq, g);
    const n_kv: c_int = @intCast(kv.n_kv);
    const nsg = @divExact(d, 32);
    const dummy = try api.newInt(0);
    defer api.free(dummy);
    const d1 = try api.reshape(dummy, &.{1});
    defer api.free(d1);

    const eff_keys: c_int = if (window > 0) @min(n_kv, window) else n_kv;
    const splits: c_int = if (t <= 4 and eff_keys >= 256) @min(@as(c_int, 16), @divTrunc(eff_keys + 63, 64)) else 1;
    const slots_per_split: c_int = if (splits > 1)
        @divTrunc(eff_keys + splits - 1, splits)
    else
        eff_keys;
    return runAttnQuant(s, q, kv, d1, d1, false, t, g, hpg, nsg, p0, window, n_kv, 8, scale, slots_per_split, 1, splits, start_slot, ring_len);
}

/// Sparse DSA GQA attention over per-group packed regions:
/// `q [T, H_q, D]`, `k, v [N_kv, G, D]` BF16, `packed [G * T, topk + 1]` I32, `counts [G * T]` I32 -> `[T, H_q, D]` BF16.
pub fn sparseRegions(s: api.Stream, q: Arr, k: Arr, v: Arr, packed_regions: Arr, counts: Arr, rsize: c_int, scale: f32) !Arr {
    if (rsize < 1 or rsize > 16 or @rem(16, rsize) != 0) return error.Step5UnsupportedRegionSize;
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const ps = api.getShape(packed_regions);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g = ks[1];
    const hpg = @divExact(hq, g);
    const n_kv = ks[0];
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    // Split-K across regions when decoding small T with many selected regions (>= 32).
    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;

    return runAttn(s, q, k, v, packed_regions, counts, true, t, g, hpg, nsg, 0, 0, n_kv, rsize, scale, slots_per_split, topk_stride, splits);
}

/// In-kernel quantized (`kv8`/`kv6`/`kv4` g64) sparse DSA GQA attention over per-group packed regions.
/// Reads ONLY the selected region tokens directly from `kv`'s backing buffers (zero full-cache dequantization).
pub fn sparseRegionsQuant(s: api.Stream, q: Arr, kv: QuantKv, packed_regions: Arr, counts: Arr, rsize: c_int, scale: f32) !Arr {
    if (rsize < 1 or rsize > 16 or @rem(16, rsize) != 0) return error.Step5UnsupportedRegionSize;
    const qs = api.getShape(q);
    const ps = api.getShape(packed_regions);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g: c_int = @intCast(kv.hkv);
    const hpg = @divExact(hq, g);
    const n_kv: c_int = @intCast(kv.n_kv);
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;

    return runAttnQuant(s, q, kv, packed_regions, counts, true, t, g, hpg, nsg, 0, 0, n_kv, rsize, scale, slots_per_split, topk_stride, splits, 0, 0);
}

fn runMerge(_: api.Stream, out0: Arr, lse: Arr, t: c_int, h: c_int, d: c_int) !Arr {
    const mk = try getMergeKernel();
    const mcfg = try merge_cfgs.get(.{ .t = t, .h = h, .d = d }, buildMerge);
    return api.launch1(mk, &.{ out0, lse }, mcfg);
}

fn runAttn(
    s: api.Stream,
    q: Arr,
    k: Arr,
    v: Arr,
    packed_regions: Arr,
    counts: Arr,
    is_sparse: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    p0: c_int,
    window: c_int,
    n_kv: c_int,
    rsize: c_int,
    scale: f32,
    slots_per_split: c_int,
    topk_stride: c_int,
    splits: c_int,
) !Arr {
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;
    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    const kern = try getAttnKernel(is_nax);
    const cfg = try attn_cfgs.get(.{
        .is_nax = is_nax,
        .t = t,
        .g = g,
        .hpg = hpg,
        .nsg = nsg,
        .splits = splits,
        .sparse = is_sparse,
        .out_dt = out_dt,
    }, buildAttn);

    const mv = [_]i32{ p0, window, n_kv, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits };
    const meta = try api.newData(&mv, &.{8}, .int32);
    defer api.free(meta);

    const out = try api.launch2(kern, &.{ q, k, v, packed_regions, counts, meta }, cfg);
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

fn runAttnQuant(
    s: api.Stream,
    q: Arr,
    kv: QuantKv,
    packed_regions: Arr,
    counts: Arr,
    is_sparse: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    p0: c_int,
    window: c_int,
    n_kv: c_int,
    rsize: c_int,
    scale: f32,
    slots_per_split: c_int,
    topk_stride: c_int,
    splits: c_int,
    start_slot: c_int,
    ring_len: c_int,
) !Arr {
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;
    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    const kern = try getQuantAttnKernel(is_nax);
    const cfg = try quant_attn_cfgs.get(.{
        .is_nax = is_nax,
        .t = t,
        .g = g,
        .hpg = hpg,
        .nsg = nsg,
        .bits = @intCast(kv.bits),
        .splits = splits,
        .sparse = is_sparse,
        .out_dt = out_dt,
    }, buildQuantAttn);

    const mv = [_]i32{ p0, window, n_kv, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits, start_slot, ring_len };
    const meta = try api.newData(&mv, &.{10}, .int32);
    defer api.free(meta);

    const out = try api.launch2(kern, &.{ q, kv.k_q, kv.k_s, kv.k_b, kv.v_q, kv.v_s, kv.v_b, packed_regions, counts, meta }, cfg);
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

// ── Slab Launch Plumbing ─────────────────────────────────────────────────────────────────────────

var nax_slab_kernel: ?api.Kernel = null;
var simd_slab_kernel: ?api.Kernel = null;
var nax_quant_slab_kernel: ?api.Kernel = null;
var simd_quant_slab_kernel: ?api.Kernel = null;
var slab_append_bf16_kernel: ?api.Kernel = null;
var slab_append_q_kernel: ?api.Kernel = null;

fn getSlabAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_slab_kernel else &simd_slab_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_slab" else "sushi_step5_attn_simd_slab";
    const src = if (is_nax) nax_slab_source else simd_slab_source;
    const hdr = if (is_nax) nax_header else simd_header;
    const k = try api.createKernel(name, &.{ "q", "slab", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getSlabQuantAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_quant_slab_kernel else &simd_quant_slab_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_q_slab" else "sushi_step5_attn_simd_q_slab";
    const src = if (is_nax) nax_quant_slab_source else simd_quant_slab_source;
    const hdr = if (is_nax) nax_quant_header else simd_quant_header;
    const k = try api.createKernel(name, &.{ "q", "slab", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getSlabAppendBf16Kernel() !api.Kernel {
    if (slab_append_bf16_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_slab_append_bf16", &.{ "k_src", "v_src", "tail", "meta" }, &.{"slab"}, slab_append_bf16_source, "", true, false);
    slab_append_bf16_kernel = k;
    return k;
}

fn getSlabAppendQKernel() !api.Kernel {
    if (slab_append_q_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_slab_append_q", &.{ "k_q", "k_s", "k_b", "v_q", "v_s", "v_b", "tail", "meta" }, &.{"slab"}, slab_append_q_source, "", true, false);
    slab_append_q_kernel = k;
    return k;
}

var slab_attn_cfgs: Kcfg.Cache(AttnKey) = .{};
var slab_quant_attn_cfgs: Kcfg.Cache(QuantAttnKey) = .{};

const SlabAppendBf16Key = struct { rows: c_int, cols: c_int };
var slab_append_bf16_cfgs: Kcfg.Cache(SlabAppendBf16Key) = .{};

fn buildSlabAppendBf16(k: SlabAppendBf16Key) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{1}, .uint8);
    cfg.grid = .{ k.cols, k.rows, 1 };
    cfg.group = .{ @min(k.cols, 256), 1, 1 };
    try cfg.addTemplate("COLS", .{ .int = k.cols });
    return cfg;
}

const SlabAppendQKey = struct { rows: c_int, words: c_int, groups: c_int };
var slab_append_q_cfgs: Kcfg.Cache(SlabAppendQKey) = .{};

fn buildSlabAppendQ(k: SlabAppendQKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{1}, .uint8);
    cfg.grid = .{ @max(k.words, k.groups), k.rows, 1 };
    cfg.group = .{ @min(@max(k.words, k.groups), 128), 1, 1 };
    try cfg.addTemplate("WORDS", .{ .int = k.words });
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    return cfg;
}

/// Sparse DSA attention reading K/V from slab pages instead of the RAM row store:
/// `q [T, H_q, D]` BF16, `slab` the whole pool as a flat `uint8` array, `packed_phys [G * T, topk + 1]` I32 whose entries
/// are `phys_slab | (valid << 24)` (`-1` = empty), `counts [G * T]` I32. `n_kv` is the logical token count (it only sizes
/// the split-K plan, so the plan, and every FP accumulation order, matches `sparseRegions` bit for bit) and `n_slabs`
/// bounds `phys`. BF16 layouts only; `sparseRegionsSlabQuant` serves `kv8`/`kv6`/`kv4`.
pub fn sparseRegionsSlab(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    if (layout.isQuant()) return error.Step5SlabLayoutUnsupported;
    return runSlabSparse(s, q, slab, packed_phys, counts, n_kv, n_slabs, layout, scale);
}

/// `kv8`/`kv6`/`kv4` slab variant of `sparseRegionsSlab` (same arguments; `layout.bits` in `{8, 6, 4}`).
pub fn sparseRegionsSlabQuant(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    if (!layout.isQuant()) return error.Step5SlabLayoutUnsupported;
    return runSlabSparse(s, q, slab, packed_phys, counts, n_kv, n_slabs, layout, scale);
}

fn runSlabSparse(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    const rsize: c_int = @intCast(SlabLayout.page_tokens);
    const qs = api.getShape(q);
    const ps = api.getShape(packed_phys);
    if (qs.len != 3 or ps.len != 2 or n_slabs <= 0) return error.TensorShape;
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    if (@as(u32, @intCast(d)) != layout.head_dim) return error.TensorShape;
    const g: c_int = @intCast(layout.hkv);
    const hpg = @divExact(hq, g);
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    // Split-K plan identical to `sparseRegions` / `sparseRegionsQuant` at the same logical `n_kv`.
    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;

    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    var mv: [17]i32 = .{ 0, 0, n_slabs, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const mb = layout.metaBlock();
    @memcpy(mv[10..17], &mb);
    const meta = try api.newData(&mv, &.{17}, .int32);
    defer api.free(meta);

    const out = if (layout.isQuant()) blk: {
        const kern = try getSlabQuantAttnKernel(is_nax);
        const cfg = try slab_quant_attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .bits = @intCast(layout.bits),
            .splits = splits,
            .sparse = true,
            .out_dt = out_dt,
        }, buildQuantAttn);
        break :blk try api.launch2(kern, &.{ q, slab, packed_phys, counts, meta }, cfg);
    } else blk: {
        const kern = try getSlabAttnKernel(is_nax);
        const cfg = try slab_attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .splits = splits,
            .sparse = true,
            .out_dt = out_dt,
        }, buildAttn);
        break :blk try api.launch2(kern, &.{ q, slab, packed_phys, counts, meta }, cfg);
    };
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

/// Writes `T` new tokens' K/V (`k_in`, `v_in`: `[T, hkv, head_dim]` or `[T, hkv * head_dim]` BF16) straight into slab
/// pages: token `pos0 + r` lands in slab `tail_phys[((pos0 + r) >> 3) - first_page]` at row `(pos0 + r) & 7`. Quantized
/// layouts first run the stock affine quantizer (the exact arithmetic of the RAM row store) and the pack kernel then
/// scatters its planes into `SlabLayout`'s offsets, so a slab's bytes equal the RAM store's rows. Works for `T = 1`
/// decode and `T > 1` prefill/verify spanning consecutive pinned tail slabs. `tail_phys` is an I32 array covering
/// every page `[first_page, ((pos0 + T - 1) >> 3)]`.
pub fn appendKvSlab(s: api.Stream, layout: SlabLayout, slab: Arr, tail_phys: Arr, k_in: Arr, v_in: Arr, pos0: c_int, first_page: c_int) !void {
    const sh = api.getShape(k_in);
    if (sh.len < 2 or sh[0] <= 0) return;
    const t = sh[0];
    const cols: c_int = @intCast(layout.cols());
    const kc = try api.contiguous(k_in);
    defer api.free(kc);
    const vc = try api.contiguous(v_in);
    defer api.free(vc);
    const kf = try api.reshape(kc, &.{ t, cols });
    defer api.free(kf);
    const vf = try api.reshape(vc, &.{ t, cols });
    defer api.free(vf);
    const mb = layout.metaBlock();
    if (!layout.isQuant()) {
        const mv = [_]i32{ pos0, first_page, mb[0], mb[1], mb[2] };
        const meta = try api.newData(&mv, &.{5}, .int32);
        defer api.free(meta);
        const cfg = try slab_append_bf16_cfgs.get(.{ .rows = t, .cols = cols }, buildSlabAppendBf16);
        try api.launchInPlace(try getSlabAppendBf16Kernel(), &.{ kf, vf, tail_phys, meta }, cfg, &.{slab});
        return;
    }
    const qcfg = kv_quant.KVQuantConfig.affine(layout.bits);
    var kq = try step5_kv.quantizeRows(s, kf, qcfg);
    defer kq.deinit();
    var vq = try step5_kv.quantizeRows(s, vf, qcfg);
    defer vq.deinit();
    const mv = [_]i32{ pos0, first_page, mb[0], mb[1], mb[2], mb[3], mb[4], mb[5], mb[6] };
    const meta = try api.newData(&mv, &.{9}, .int32);
    defer api.free(meta);
    const cfg = try slab_append_q_cfgs.get(.{ .rows = t, .words = @intCast(layout.rowWords()), .groups = @intCast(layout.rowGroups()) }, buildSlabAppendQ);
    try api.launchInPlace(try getSlabAppendQKernel(), &.{ kq.q, kq.scales, kq.biases, vq.q, vq.scales, vq.biases, tail_phys, meta }, cfg, &.{slab});
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

test "step5 attn: NAX and SIMD arms match f64 truth for sliding causal prefill, decode split-K, and sparse DSA at head_dim=192" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const n_kv: usize = 48;
    const t: usize = 48;
    const window: c_int = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var prng = std.Random.DefaultPrng.init(2026);
    const rnd = prng.random();
    const q_h = try testing.allocator.alloc(f32, t * hq * d);
    defer testing.allocator.free(q_h);
    const k_h = try testing.allocator.alloc(f32, n_kv * g * d);
    defer testing.allocator.free(k_h);
    const v_h = try testing.allocator.alloc(f32, n_kv * g * d);
    defer testing.allocator.free(v_h);
    for (q_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));
    for (k_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));
    for (v_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));

    const qf = try api.newData(q_h.ptr, &.{ t, hq, d }, .float32);
    defer api.free(qf);
    const kf = try api.newData(k_h.ptr, &.{ n_kv, g, d }, .float32);
    defer api.free(kf);
    const vf = try api.newData(v_h.ptr, &.{ n_kv, g, d }, .float32);
    defer api.free(vf);
    const q = try api.astype(qf, .bfloat16);
    defer api.free(q);
    const k = try api.astype(kf, .bfloat16);
    defer api.free(k);
    const v = try api.astype(vf, .bfloat16);
    defer api.free(v);

    // Build f64 sliding reference
    const ref_slide = try testing.allocator.alloc(f64, t * hq * d);
    defer testing.allocator.free(ref_slide);
    @memset(ref_slide, 0);
    for (0..t) |ti| {
        const c0 = if (ti + 1 >= @as(usize, @intCast(window))) ti + 1 - @as(usize, @intCast(window)) else 0;
        for (0..g) |gi| for (0..hpg) |lh| {
            const hi = gi * hpg + lh;
            var scores: [n_kv]f64 = undefined;
            var smax: f64 = -std.math.inf(f64);
            for (c0..ti + 1) |ki| {
                var dot: f64 = 0;
                for (0..d) |ci| dot += @as(f64, q_h[(ti * hq + hi) * d + ci]) * @as(f64, k_h[(ki * g + gi) * d + ci]);
                scores[ki] = dot * @as(f64, scale);
                smax = @max(smax, scores[ki]);
            }
            var sum: f64 = 0;
            for (c0..ti + 1) |ki| {
                scores[ki] = @exp(scores[ki] - smax);
                sum += scores[ki];
            }
            for (c0..ti + 1) |ki| {
                const p = scores[ki] / sum;
                for (0..d) |ci| ref_slide[(ti * hq + hi) * d + ci] += p * @as(f64, v_h[(ki * g + gi) * d + ci]);
            }
        };
    }

    // Test both SIMD and (when available) NAX arms
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};
    for (arms) |is_nax| {
        force_nax = is_nax;
        const out = try slidingRange(s, q, k, v, 0, window, scale);
        defer api.free(out);
        const of32 = try api.astype(out, .float32);
        defer api.free(of32);
        try api.eval(of32);
        const got = (try api.data(f32, of32))[0 .. t * hq * d];
        var worst: f64 = 0;
        for (got, ref_slide) |gv, rv| worst = @max(worst, @abs(@as(f64, gv) - rv));
        try testing.expect(worst < 1.5e-2);
    }
}

fn expectBf16Close(_: api.Stream, got_arr: Arr, want_arr: Arr, max_abs_bar: f32) !void {
    const gf = try api.astype(got_arr, .float32);
    defer api.free(gf);
    const wf = try api.astype(want_arr, .float32);
    defer api.free(wf);
    try api.eval(gf);
    try api.eval(wf);
    const n = api.size(gf);
    try testing.expectEqual(n, api.size(wf));
    const gd = (try api.data(f32, gf))[0..n];
    const wd = (try api.data(f32, wf))[0..n];
    var worst: f32 = 0;
    for (gd, wd) |gv, wv| {
        try testing.expect(!std.math.isNan(gv));
        worst = @max(worst, @abs(gv - wv));
    }
    try testing.expect(worst <= max_abs_bar);
}

test "step5 attn: in-kernel kv8/kv6/kv4 sliding (split-K + wrapped ring) and sparse DSA match dequantized BF16 on NAX and SIMD" {
    try api.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};

    var prng = std.Random.DefaultPrng.init(202604);
    const rnd = prng.random();

    // Hoist ALL read-only random input tensors ONCE before the bits loop.
    var inputs_o: Ops = .{ .s = s };
    defer inputs_o.deinit();

    const n_dec: usize = 320;
    const q_h = try testing.allocator.alloc(f32, hq * d);
    defer testing.allocator.free(q_h);
    const k_h = try testing.allocator.alloc(f32, n_dec * g * d);
    defer testing.allocator.free(k_h);
    const v_h = try testing.allocator.alloc(f32, n_dec * g * d);
    defer testing.allocator.free(v_h);
    for (q_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (k_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (v_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));

    const q_dec = try inputs_o.cast(try inputs_o.own(try api.newData(q_h.ptr, &.{ 1, hq, d }, .float32)), .bfloat16);
    const k_bf = try inputs_o.cast(try inputs_o.own(try api.newData(k_h.ptr, &.{ @intCast(n_dec), g, d }, .float32)), .bfloat16);
    const v_bf = try inputs_o.cast(try inputs_o.own(try api.newData(v_h.ptr, &.{ @intCast(n_dec), g, d }, .float32)), .bfloat16);
    const k_bf_23 = try inputs_o.slice(k_bf, 0, 0, 23);
    const v_bf_23 = try inputs_o.slice(v_bf, 0, 0, 23);

    const t_w: usize = 12;
    const qw_h = try testing.allocator.alloc(f32, t_w * hq * d);
    defer testing.allocator.free(qw_h);
    for (qw_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const q_wrap = try inputs_o.cast(try inputs_o.own(try api.newData(qw_h.ptr, &.{ t_w, hq, d }, .float32)), .bfloat16);

    const n_tok: usize = 512;
    const rsize: usize = 8;
    const topk_stride: usize = 41; // 40 history + 1 current -> max_regions=41 >= 32 -> splits=3 at T=2!
    const kd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(kd_h);
    const vd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(vd_h);
    for (kd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (vd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const k_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(kd_h.ptr, &.{ n_tok, g, d }, .float32)), .bfloat16);
    const v_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(vd_h.ptr, &.{ n_tok, g, d }, .float32)), .bfloat16);

    var q_sp: [2]Arr = undefined;
    var pk: [2]Arr = undefined;
    var ct: [2]Arr = undefined;
    for ([_]usize{ 2, 6 }, 0..) |t_sp, si| {
        const qh = try testing.allocator.alloc(f32, t_sp * hq * d);
        defer testing.allocator.free(qh);
        for (qh) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
        q_sp[si] = try inputs_o.cast(try inputs_o.own(try api.newData(qh.ptr, &.{ @intCast(t_sp), hq, d }, .float32)), .bfloat16);

        const pk_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pk_h);
        const ct_h = try testing.allocator.alloc(i32, g * t_sp);
        defer testing.allocator.free(ct_h);
        for (0..g) |gi| for (0..t_sp) |ti| {
            const row = gi * t_sp + ti;
            ct_h[row] = @intCast(topk_stride);
            for (0..topk_stride - 1) |slot| {
                const rid: i32 = @intCast((slot + gi * 3 + ti) % 63);
                pk_h[row * topk_stride + slot] = rid | (@as(i32, rsize) << 24);
            }
            const valid_tail: i32 = @intCast((ti % rsize) + 1);
            pk_h[row * topk_stride + (topk_stride - 1)] = 63 | (valid_tail << 24);
        };
        pk[si] = try inputs_o.own(try api.newData(pk_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        ct[si] = try inputs_o.own(try api.newData(ct_h.ptr, &.{@intCast(g * t_sp)}, .int32));
    }

    for ([_]u8{ 8, 6, 4 }) |bits| {
        const kv_cfg = kv_quant.KVQuantConfig.affine(bits);

        // (a) Sliding decode (T=1) with split-K (n_kv=320 -> splits=5) and wrapped ring causal (window=16, pos=23, start_slot=7).
        {
            var o: Ops = .{ .s = s };
            defer o.deinit();

            var sl_dec = step5_store.SlidingState.init(512, g, d, kv_cfg);
            defer sl_dec.deinit();
            try sl_dec.append(k_bf, v_bf, s);
            const qkv_dec = sl_dec.rawQuantKv() orelse return error.UnexpectedNull;
            try testing.expect(appliesQuant(s, q_dec, qkv_dec));
            const deq_dec = try sl_dec.readBf16(&o, false);

            // Wrapped ring causal: window=16, append 23 rows -> oldestSlot == 7; causal T=12 starting at p0=4.
            var sl_wrap = step5_store.SlidingState.init(16, g, d, kv_cfg);
            defer sl_wrap.deinit();
            try sl_wrap.append(k_bf_23, v_bf_23, s);
            try testing.expectEqual(@as(usize, 7), sl_wrap.oldestSlot());
            const qkv_wrap = sl_wrap.rawQuantKv() orelse return error.UnexpectedNull;
            const deq_wrap = try sl_wrap.readBf16(&o, true);

            // Batch all (a) outputs across arms, then ONE eval + per-pair compare.
            var pairs_a: [4][2]Arr = undefined;
            var n_a: usize = 0;
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs_a[n_a][0] = try o.own(try slidingRange(s, q_dec, deq_dec.k, deq_dec.v, 0, -1, scale));
                pairs_a[n_a][1] = try o.own(try slidingRangeQuant(s, q_dec, qkv_dec, 0, -1, 0, 0, scale));
                n_a += 1;
            }
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs_a[n_a][0] = try o.own(try slidingRange(s, q_wrap, deq_wrap.k, deq_wrap.v, 4, 16, scale));
                pairs_a[n_a][1] = try o.own(try slidingRangeQuant(s, q_wrap, qkv_wrap, 4, 16, @intCast(sl_wrap.oldestSlot()), 16, scale));
                n_a += 1;
            }
            {
                var arrs: [8]Arr = undefined;
                for (pairs_a[0..n_a], 0..) |pair, pi| {
                    arrs[pi * 2] = pair[0];
                    arrs[pi * 2 + 1] = pair[1];
                }
                try api.evalAll(arrs[0 .. n_a * 2]);
            }
            for (pairs_a[0..n_a]) |pair| {
                try expectBf16Close(s, pair[1], pair[0], 1e-4);
            }
        }

        // (b) DSA sparse regions on DsaState backing row_store (cap > pos): T=2 (split-K, splits=3) and T=6 (splits=1).
        {
            var o: Ops = .{ .s = s };
            defer o.deinit();

            var dsa = step5_store.DsaState.init(g, d, 64, rsize, kv_cfg);
            defer dsa.deinit();
            try dsa.reserveFor(600, s); // Force cap > pos to test rawQuantKv stride directly.
            try dsa.appendKv(k_dsa, v_dsa, s);
            const qkv_dsa = dsa.rawQuantKv() orelse return error.UnexpectedNull;
            const deq_dsa = try dsa.readAllKvBf16(&o);

            // Batch all (b) outputs across t_sp and arms, then ONE eval + per-pair compare.
            var pairs_b: [4][2]Arr = undefined;
            var n_b: usize = 0;
            for ([_]usize{ 2, 6 }, 0..) |_, si| {
                for (arms) |is_nax| {
                    force_nax = is_nax;
                    pairs_b[n_b][0] = try o.own(try sparseRegions(s, q_sp[si], deq_dsa.k, deq_dsa.v, pk[si], ct[si], rsize, scale));
                    pairs_b[n_b][1] = try o.own(try sparseRegionsQuant(s, q_sp[si], qkv_dsa, pk[si], ct[si], rsize, scale));
                    n_b += 1;
                }
            }
            {
                var arrs: [8]Arr = undefined;
                for (pairs_b[0..n_b], 0..) |pair, pi| {
                    arrs[pi * 2] = pair[0];
                    arrs[pi * 2 + 1] = pair[1];
                }
                try api.evalAll(arrs[0 .. n_b * 2]);
            }
            for (pairs_b[0..n_b]) |pair| {
                try expectBf16Close(s, pair[1], pair[0], 1e-4);
            }
        }
    }
}

test "step5 attn: sushi_step5_attn_merge compiles one PSO across varying split counts on sealed Cooler" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const Ops = @import("../mlx_ops.zig").Ops;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const d: usize = 192;
    const g: usize = 4;
    const hq: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const q = try o.zeros(&.{ 1, hq, d }, .bfloat16);
    const k_big = try o.zeros(&.{ 1024, g, d }, .bfloat16);
    const v_big = try o.zeros(&.{ 1024, g, d }, .bfloat16);

    var sl = step5_store.SlidingState.init(1024, g, d, kv_quant.KVQuantConfig.affine(8));
    defer sl.deinit();
    try sl.append(k_big, v_big, s);
    var qkv = sl.rawQuantKv() orelse return error.UnexpectedNull;

    // Warm once at splits=4 (n_kv=256) for both BF16 and kv8 split paths + merge.
    qkv.n_kv = 256;
    const w0 = try o.own(try slidingRange(s, q, try o.slice(k_big, 0, 0, 256), try o.slice(v_big, 0, 0, 256), 0, -1, scale));
    const w1 = try o.own(try slidingRangeQuant(s, q, qkv, 0, -1, 0, 0, scale));
    try api.eval(w0);
    try api.eval(w1);

    const was_sealed = core.sealed;
    core.sealed = true;
    defer {
        core.sealed = was_sealed;
        api.engine.late_names.clear();
    }
    const late0 = api.engine.latePipelines();
    api.engine.late_names.clear();

    // Sweep split counts 5, 6, 7, 8, 12, 16: zero late PSOs allowed!
    for ([_]c_int{ 320, 384, 448, 512, 768, 1024 }) |n_kv| {
        var so: Ops = .{ .s = s };
        defer so.deinit();
        const ob = try so.own(try slidingRange(s, q, try so.slice(k_big, 0, 0, n_kv), try so.slice(v_big, 0, 0, n_kv), 0, -1, scale));
        qkv.n_kv = @intCast(n_kv);
        const oq = try so.own(try slidingRangeQuant(s, q, qkv, 0, -1, 0, 0, scale));
        try api.eval(ob);
        try api.eval(oq);
    }
    try testing.expectEqual(late0, api.engine.latePipelines());
}

test "step5 attn slab: layout-driven pack + sparse attention over remapped slab pages is bit-identical to the RAM sparse kernels (BF16/kv8/kv6/kv4, NAX+SIMD)" {
    try api.requireGpu();
    const Ops = @import("../mlx_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};
    const rsize: usize = 8;
    const n_tok: usize = 512;
    const n_pages: usize = n_tok / rsize;
    const n_slabs: usize = 80;
    const topk_stride: usize = 41; // 40 history + 1 current: max_regions = 41 >= 32 -> split-K at T=2.

    var prng = std.Random.DefaultPrng.init(0x51ab);
    const rnd = prng.random();
    var inputs_o: Ops = .{ .s = s };
    defer inputs_o.deinit();

    const kd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(kd_h);
    const vd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(vd_h);
    for (kd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (vd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const k_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(kd_h.ptr, &.{ @intCast(n_tok), g, d }, .float32)), .bfloat16);
    const v_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(vd_h.ptr, &.{ @intCast(n_tok), g, d }, .float32)), .bfloat16);

    // Region -> slab: injective, non-monotone, and with most ids above `n_pages` (the old `cand < N_kv` guard dropped those).
    var perm: [n_pages]i32 = undefined;
    for (&perm, 0..) |*p, r| p.* = @intCast((r * 7 + 3) % n_slabs);
    var above: usize = 0;
    for (perm) |p| above += @intFromBool(p >= n_pages);
    try testing.expect(above > 10);

    var q_sp: [2]Arr = undefined;
    var pk_ram: [2]Arr = undefined;
    var pk_slab: [2]Arr = undefined;
    var ct: [2]Arr = undefined;
    const t_list = [_]usize{ 2, 6 };
    for (t_list, 0..) |t_sp, si| {
        const qh = try testing.allocator.alloc(f32, t_sp * hq * d);
        defer testing.allocator.free(qh);
        for (qh) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
        q_sp[si] = try inputs_o.cast(try inputs_o.own(try api.newData(qh.ptr, &.{ @intCast(t_sp), hq, d }, .float32)), .bfloat16);

        const pk_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pk_h);
        const pks_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pks_h);
        const ct_h = try testing.allocator.alloc(i32, g * t_sp);
        defer testing.allocator.free(ct_h);
        for (0..g) |gi| for (0..t_sp) |ti| {
            const row = gi * t_sp + ti;
            ct_h[row] = @intCast(topk_stride);
            for (0..topk_stride - 1) |slot| {
                const rid: i32 = @intCast((slot + gi * 3 + ti) % 63);
                pk_h[row * topk_stride + slot] = if (slot % 13 == 7) -1 else rid | (@as(i32, rsize) << 24);
            }
            const valid_tail: i32 = @intCast((ti % rsize) + 1);
            pk_h[row * topk_stride + (topk_stride - 1)] = 63 | (valid_tail << 24);
        };
        // The CPU resolver's remap: keep `valid << 24` and the -1 sentinel, replace the region id by its slab.
        for (pk_h, pks_h) |e, *out| out.* = if (e < 0) e else perm[@intCast(e & 0xFFFFFF)] | (e & ~@as(i32, 0xFFFFFF));
        pk_ram[si] = try inputs_o.own(try api.newData(pk_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        pk_slab[si] = try inputs_o.own(try api.newData(pks_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        ct[si] = try inputs_o.own(try api.newData(ct_h.ptr, &.{@intCast(g * t_sp)}, .int32));
    }

    for ([_]u8{ 16, 8, 6, 4 }) |bits| {
        const layout = try SlabLayout.init(g, d, bits);
        const slab = try api.allocExternalSlab(n_slabs * layout.page_bytes);
        defer api.freeExternalSlab(slab);
        @memset(slab.bytes(), 0xA5);
        const slab_arr = try api.wrapExternalSlab(slab, 0, &.{ @intCast(n_slabs), @intCast(layout.page_bytes) }, .uint8);
        defer api.free(slab_arr);

        // Fill through `appendKvSlab` in chunks that straddle pages: [0,203) | single tokens 203..219 | [219,512).
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const Chunk = struct { lo: usize, hi: usize };
        var chunks: [2 + 16]Chunk = undefined;
        var n_chunks: usize = 0;
        chunks[n_chunks] = .{ .lo = 0, .hi = 203 };
        n_chunks += 1;
        for (203..219) |tpos| {
            chunks[n_chunks] = .{ .lo = tpos, .hi = tpos + 1 };
            n_chunks += 1;
        }
        chunks[n_chunks] = .{ .lo = 219, .hi = n_tok };
        n_chunks += 1;
        for (chunks[0..n_chunks]) |ch| {
            const first_page = ch.lo / rsize;
            const last_page = (ch.hi - 1) / rsize;
            const tail = try o.own(try api.newData(&perm[first_page], &.{@intCast(last_page - first_page + 1)}, .int32));
            const kc = try o.slice(k_dsa, 0, @intCast(ch.lo), @intCast(ch.hi));
            const vc = try o.slice(v_dsa, 0, @intCast(ch.lo), @intCast(ch.hi));
            try appendKvSlab(s, layout, slab_arr, tail, kc, vc, @intCast(ch.lo), @intCast(first_page));
        }

        // RAM reference at the same width.
        var dsa: ?step5_store.DsaState = null;
        defer if (dsa) |*x| x.deinit();
        var qkv: ?QuantKv = null;
        if (bits != 16) {
            dsa = step5_store.DsaState.init(g, d, 64, rsize, kv_quant.KVQuantConfig.affine(bits));
            try dsa.?.reserveFor(600, s);
            try dsa.?.appendKv(k_dsa, v_dsa, s);
            qkv = dsa.?.rawQuantKv() orelse return error.UnexpectedNull;
        }

        var pairs: [4][2]Arr = undefined;
        var n_pairs: usize = 0;
        for (t_list, 0..) |_, si| {
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs[n_pairs][0] = if (bits == 16)
                    try o.own(try sparseRegions(s, q_sp[si], k_dsa, v_dsa, pk_ram[si], ct[si], @intCast(rsize), scale))
                else
                    try o.own(try sparseRegionsQuant(s, q_sp[si], qkv.?, pk_ram[si], ct[si], @intCast(rsize), scale));
                pairs[n_pairs][1] = if (bits == 16)
                    try o.own(try sparseRegionsSlab(s, q_sp[si], slab_arr, pk_slab[si], ct[si], @intCast(n_tok), @intCast(n_slabs), layout, scale))
                else
                    try o.own(try sparseRegionsSlabQuant(s, q_sp[si], slab_arr, pk_slab[si], ct[si], @intCast(n_tok), @intCast(n_slabs), layout, scale));
                n_pairs += 1;
            }
        }
        {
            var arrs: [8]Arr = undefined;
            for (pairs[0..n_pairs], 0..) |pair, pi| {
                arrs[pi * 2] = pair[0];
                arrs[pi * 2 + 1] = pair[1];
            }
            try api.evalAll(arrs[0 .. n_pairs * 2]);
        }
        for (pairs[0..n_pairs]) |pair| {
            const want = try api.data(u16, pair[0]);
            const got = try api.data(u16, pair[1]);
            const n = api.size(pair[0]);
            try testing.expectEqual(n, api.size(pair[1]));
            try testing.expectEqualSlices(u16, want[0..n], got[0..n]);
        }

        // Pack placement: every token's rows sit at the layout's offsets (token t -> slab perm[t / 8], row t % 8).
        const bytes = slab.bytes();
        if (bits == 16) {
            const kb = try api.data(u16, k_dsa);
            const vb = try api.data(u16, v_dsa);
            const row = g * d;
            for (0..n_tok) |tpos| {
                const base = @as(usize, @intCast(perm[tpos / rsize])) * layout.page_bytes + (tpos % rsize) * row * 2;
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(kb[tpos * row ..][0..row]), bytes[base + layout.k_q ..][0 .. row * 2]);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(vb[tpos * row ..][0..row]), bytes[base + layout.v_q ..][0 .. row * 2]);
            }
        } else {
            const words = layout.rowWords();
            const groups = layout.rowGroups();
            const planes = [_]struct { arr: Arr, off: u32, per_row: u32, is_u32: bool }{
                .{ .arr = qkv.?.k_q, .off = layout.k_q, .per_row = words, .is_u32 = true },
                .{ .arr = qkv.?.k_s, .off = layout.k_s, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.k_b, .off = layout.k_b, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.v_q, .off = layout.v_q, .per_row = words, .is_u32 = true },
                .{ .arr = qkv.?.v_s, .off = layout.v_s, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.v_b, .off = layout.v_b, .per_row = groups, .is_u32 = false },
            };
            for (planes) |pl| {
                const esz: usize = if (pl.is_u32) 4 else 2;
                const row_bytes = @as(usize, pl.per_row) * esz;
                const raw: []const u8 = if (pl.is_u32)
                    std.mem.sliceAsBytes((try api.data(u32, pl.arr))[0 .. n_tok * pl.per_row])
                else
                    std.mem.sliceAsBytes((try api.data(u16, pl.arr))[0 .. n_tok * pl.per_row]);
                for (0..n_tok) |tpos| {
                    const base = @as(usize, @intCast(perm[tpos / rsize])) * layout.page_bytes + pl.off + (tpos % rsize) * row_bytes;
                    try testing.expectEqualSlices(u8, raw[tpos * row_bytes ..][0..row_bytes], bytes[base..][0..row_bytes]);
                }
            }
        }
    }
}

test "splithunt3: step5 attn merge_source must guard empty-split NaN partial_out and +Inf/NaN partial_lse" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const D: c_int = 64;
    const S: usize = 2;
    const nan = std.math.nan(f32);
    const ninf = -std.math.inf(f32);
    const pinf = std.math.inf(f32);

    // Case 1: split 0 valid (lse=0.0, out=2.0), split 1 empty (lse=-inf, w_s[1]=0.0, partial_out=NaN).
    // merge_source:1094 multiplies `partial_out[off] * w_s[s]` with NO `if (w_s[s] > 0.0f)` -> NaN * 0.0f = NaN!
    var pout1: [S * @as(usize, D)]f32 = undefined;
    for (0..@as(usize, D)) |d| {
        pout1[d] = 2.0;
        pout1[@as(usize, D) + d] = nan;
    }
    const lse1 = [_]f32{ 0.0, ninf };
    const pout1_arr = try api.newData(pout1[0..].ptr, &.{ @intCast(S), 1, 1, D }, .float32);
    defer api.free(pout1_arr);
    const lse1_arr = try api.newData(lse1[0..].ptr, &.{ @intCast(S), 1, 1 }, .float32);
    defer api.free(lse1_arr);
    const got1 = try runMerge(s, pout1_arr, lse1_arr, 1, 1, D);
    defer api.free(got1);
    try api.eval(got1);
    const d1 = try api.data(u16, got1);
    for (d1[0..@as(usize, D)]) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        try testing.expect(std.math.isFinite(v));
    }

    // Case 2: split 0 valid (lse=0.0, out=2.0), split 1 has +Inf LSE (peak=+Inf -> exp(+Inf - +Inf) = NaN!).
    var pout2: [S * @as(usize, D)]f32 = @splat(2.0);
    const lse2 = [_]f32{ 0.0, pinf };
    const pout2_arr = try api.newData(pout2[0..].ptr, &.{ @intCast(S), 1, 1, D }, .float32);
    defer api.free(pout2_arr);
    const lse2_arr = try api.newData(lse2[0..].ptr, &.{ @intCast(S), 1, 1 }, .float32);
    defer api.free(lse2_arr);
    const got2 = try runMerge(s, pout2_arr, lse2_arr, 1, 1, D);
    defer api.free(got2);
    try api.eval(got2);
    const d2 = try api.data(u16, got2);
    for (d2[0..@as(usize, D)]) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        try testing.expect(std.math.isFinite(v));
    }
}
