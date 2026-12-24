//! Attention & QSA MSL kernel sources (src/attn_kernels.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const ATTN_PD_KERNEL_HEADER =
    \\#include <metal_simdgroup_matrix>
    \\
    \\// Fragment layout mirrors MLX steel BaseMMAFrag<float,8,8>: each thread
    \\// of a simdgroup holds 2 adjacent elements of an 8x8 tile; the hardware
    \\// mma runs on simdgroup_float8x8 built from those elements. The 4 threads
    \\// holding one row differ in lane bits 0 and 3 (see sushi_coord).
    \\inline short2 sushi_coord(ushort lane) {
    \\  const short qid = lane / 4;
    \\  const short fm = (qid & 4) + ((lane / 2) % 4);
    \\  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    \\  return short2(fn, fm);
    \\}
    \\
    \\inline void sushi_mma(thread float2 &d, float2 a, float2 b) {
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
    \\inline float sushi_row_max(float2 v) {
    \\  float t = metal::max(v.x, v.y);
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
    \\  return t;
    \\}
    \\
    \\inline float sushi_row_sum(float2 v) {
    \\  float t = v.x + v.y;
    \\  t += metal::simd_shuffle_xor(t, ushort(1));
    \\  t += metal::simd_shuffle_xor(t, ushort(8));
    \\  return t;
    \\}
    \\
;
pub const ATTN_PD_KERNEL_SOURCE =
    \\constexpr int BQ = 64;
    \\constexpr int BK = 32;
    \\constexpr int LDK = BK + 8;
    \\constexpr int LDV = BDV + 8;
    \\constexpr int NT = 256;
    \\// uint4 staging strides: 8 halves per instruction along each width.
    \\constexpr int NWK = BDK / 8;
    \\constexpr int NWV = BDV / 8;
    \\
    \\const int qL = q_shape[2];
    \\const int kL = k_shape[2];
    \\const int Hq = q_shape[1];
    \\const int Hk = k_shape[1];
    \\const int gqa = Hq / Hk;
    \\
    \\const int tqx = int(threadgroup_position_in_grid.x);
    \\const int hq = int(threadgroup_position_in_grid.y);
    \\const int bb = int(threadgroup_position_in_grid.z);
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
    \\
    \\// exp2-based softmax (steel convention): fold log2(e) into the scale.
    \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
    \\const int SW = win[0];
    \\
    \\// Budgeted kv-chunk dispatch (causal arm): this dispatch covers keys
    \\// [k_begin, k_end); online-softmax state (m/l/unnormalized O) rides fp32
    \\// carry buffers between dispatches — exact register precision, so the
    \\// chunked chain is bit-identical to one long dispatch. phase bit 0 =
    \\// carry-in present, bit 1 = final chunk (normalize + bf16 store).
    \\const int k_begin = kr[0];
    \\const int k_end = metal::min(kr[1], kL);
    \\// The buffer is not always the cache: a quantized cache hands each
    \\// dispatch a DEQUANTIZED SLICE, so `koff` is where this buffer's row 0
    \\// sits in the cache and `kL_abs` is the cache's own length. Every causal
    \\// and band comparison is in cache coordinates; staging is in buffer
    \\// coordinates. A dense caller passes {0, kL} and nothing below moves.
    \\const int koff = kr[2];
    \\const int kL_abs = kr[3];
    \\const bool has_carry = (phase[0] & 1) != 0;
    \\const bool is_final = (phase[0] & 2) != 0;
    \\
    \\// Bottom-right aligned causal: query row r of this chunk sits at
    \\// absolute KV position q_off + r.
    \\const int q_off = kL_abs - qL;
    \\
    \\const device T* Qp = q + bb * q_strides[0] + hq * q_strides[1]
    \\    + (long)(tqx * BQ) * q_strides[2];
    \\const device T* Kp = k + bb * k_strides[0] + (hq / gqa) * k_strides[1];
    \\const device T* Vp = v + bb * v_strides[0] + (hq / gqa) * v_strides[1];
    \\device T* Op = out + (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ)) * BDV;
    \\
    \\// K^T tile [BDK][LDK] (20.5 KB at qk 256) is strictly larger than the
    \\// V tile [BK][LDV] (16.9 KB at v 256) — share one buffer, steel-style
    \\// (barriers separate the K reads from the V staging).
    \\constexpr int SMEM = (LDK * BDK > BK * LDV) ? (LDK * BDK) : (BK * LDV);
    \\threadgroup T KVs[SMEM];
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\
    \\const int q_rows = metal::min(BQ, qL - tqx * BQ);
    \\
    \\const short2 sc = sushi_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const short tm = 8 * short(warp);
    \\const int Ks_off = sm * LDK + sn;
    \\const int Vs_off = sm * LDV + sn;
    \\
    \\// Q fragment straight from global into registers, once per threadgroup:
    \\// row (tm+sm), element pairs (dd*8+sn, +1). sn is always even, so the
    \\// vec2 load is 4B-aligned for any row whose stride is even (structural:
    \\// a q row strides BDK). Rows past the ragged tail read zero — their
    \\// outputs are discarded by the store guard.
    \\float2 Qfrag[NWK];
    \\{
    \\  const int qr = tm + sm;
    \\  if (qr < q_rows) {
    \\    const device T* Qrow = Qp + (long)qr * q_strides[2];
    \\    for (int dd = 0; dd < NWK; ++dd) {
    \\      const vec<T, 2> p = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
    \\      Qfrag[dd] = float2(float(p.x), float(p.y));
    \\    }
    \\  } else {
    \\    for (int dd = 0; dd < NWK; ++dd) Qfrag[dd] = float2(0.0f);
    \\  }
    \\}
    \\
    \\float2 Ofrag[NWV];
    \\for (int i = 0; i < NWV; ++i) Ofrag[i] = float2(0.0f);
    \\// Init max FINITE (not -inf) so the rescale factor exp2(old-new) can
    \\// never be exp2(nan); masked scores use true -INFINITY so a row whose
    \\// first blocks are fully banded out contributes exp2(-inf)=0, not 1.
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\// Resume carried softmax state from the previous kv chunk. Rows past
    \\// the ragged q tail never carry (their outputs are discarded anyway).
    \\// (m_in/l_in/o_in are indexed directly, never through a typed pointer:
    \\// MLX binds sub-4KB inputs — the no-carry dummies — in the `constant`
    \\// address space and real carries in `device`, and the source must
    \\// compile under both.)
    \\if (has_carry) {
    \\  const int qr = tm + sm;
    \\  if (qr < q_rows) {
    \\    const long crow = (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ + qr));
    \\    max_score = m_in[crow];
    \\    sum_score = l_in[crow];
    \\    const long obase = crow * (long)BDV;
    \\    for (int dd = 0; dd < NWV; ++dd) {
    \\      Ofrag[dd] = float2(o_in[obase + dd * 8 + sn], o_in[obase + dd * 8 + sn + 1]);
    \\    }
    \\  }
    \\}
    \\// Learned per-head sink (template SINK=1): one extra softmax column that
    \\// joins the max and the sum and carries no value row, so it is exactly a
    \\// running state of (max = sink, sum = 1, O = 0) before the first key.
    \\if (SINK && !has_carry) {
    \\  const float sink_val = sinks[hq] * 1.44269504088896340736f;
    \\  if (metal::isfinite(sink_val)) {
    \\    max_score = sink_val;
    \\    sum_score = 1.0f;
    \\  }
    \\}
    \\
    \\const int NK = (k_end + BK - 1) / BK;
    \\const int q_lo = tqx * BQ + q_off;
    \\const int q_hi = q_lo + BQ - 1;
    \\const int kb_lim = metal::min(NK, (q_hi - koff + BK) / BK);
    \\int kb = k_begin / BK;
    \\if (SW > 0) kb = metal::max(kb, metal::max(0, q_lo - SW + 1 - koff) / BK);
    \\const int kb_min_causal = metal::max(0, q_lo - koff) / BK;
    \\const int row_pos = q_lo + tm + sm;
    \\
    \\// QSA arm (template QSA=1): `mask` is the [B,1,qL,kL] bool visibility
    \\// (causal folded in), `skip` the [B, nq_tiles, NK] per-tile any-visible
    \\// table — a key block no row of this tile sees is never staged.
    \\const long skip_base = ((long)bb * ((qL + BQ - 1) / BQ) + tqx) * (long)((kL + BK - 1) / BK);
    \\const long mask_row0 = QSA ? ((long)bb * mask_strides[0] + (long)(tqx * BQ + tm + sm) * mask_strides[2]) : 0;
    \\const bool mask_row_ok = (tqx * BQ + tm + sm) < qL;
    \\
    \\for (; kb < kb_lim; kb++) {
    \\  if (QSA && !skip[skip_base + kb]) continue;
    \\  const int c0 = kb * BK;
    \\  const int rows_k = metal::min(BK, kL - c0);
    \\
    \\  // Stage K transposed (Ks[d][kk]): uint4 global loads (8 bf16 each),
    \\  // scalar transposed scatter into smem. Consecutive lanes take consecutive
    \\  // KEY rows, so a store lands on adjacent addresses of one Ks row; lanes
    \\  // spread over head-dim chunks would stride 8*LDK halves, one bank.
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * NWK; i += NT) {
    \\    const int r = i % BK;
    \\    const int c8 = i / BK;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      w = *((const device uint4*)(Kp + (long)(c0 + r) * k_strides[2]) + c8);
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
    \\  // S = Q @ K^T for this simdgroup's 8 query rows.
    \\  float2 Sfrag[BK / 8];
    \\  for (int i = 0; i < BK / 8; ++i) Sfrag[i] = float2(0.0f);
    \\  for (int dd = 0; dd < NWK; ++dd) {
    \\    const float2 qf = Qfrag[dd];
    \\    const int kbase = Ks_off + dd * 8 * LDK;
    \\    const float2 kf0 = float2(float(Ks[kbase]), float(Ks[kbase + 1]));
    \\    const float2 kf1 = float2(float(Ks[kbase + 8]), float(Ks[kbase + 9]));
    \\    const float2 kf2 = float2(float(Ks[kbase + 16]), float(Ks[kbase + 17]));
    \\    const float2 kf3 = float2(float(Ks[kbase + 24]), float(Ks[kbase + 25]));
    \\    sushi_mma(Sfrag[0], qf, kf0);
    \\    sushi_mma(Sfrag[1], qf, kf1);
    \\    sushi_mma(Sfrag[2], qf, kf2);
    \\    sushi_mma(Sfrag[3], qf, kf3);
    \\  }
    \\  Sfrag[0] *= scale_log2e;
    \\  Sfrag[1] *= scale_log2e;
    \\  Sfrag[2] *= scale_log2e;
    \\  Sfrag[3] *= scale_log2e;
    \\
    \\  // Masking: kL remainder + causal + sliding band, all element-wise.
    \\  const bool tail_k = (rows_k < BK);
    \\  const bool need_causal = (kb >= kb_min_causal);
    \\  const bool need_band = (SW > 0) && (koff + c0 <= q_hi - SW);
    \\  if (QSA || tail_k || need_causal || need_band) {
    \\    for (int kt = 0; kt < BK / 8; ++kt) {
    \\      for (int jj = 0; jj < 2; ++jj) {
    \\        const int col = c0 + kt * 8 + sn + jj;
    \\        const int col_abs = koff + col;
    \\        bool masked = false;
    \\        if (tail_k && col >= kL) masked = true;
    \\        if (need_causal && row_pos < col_abs) masked = true;
    \\        if (need_band && (row_pos - col_abs) >= SW) masked = true;
    \\        if (QSA && !masked && (!mask_row_ok || !mask[mask_row0 + (long)col_abs * mask_strides[3]])) masked = true;
    \\        if (masked) Sfrag[kt][jj] = -INFINITY;
    \\      }
    \\    }
    \\  }
    \\
    \\  // Stage V (same smem as K — K reads are done): uint4 on both sides.
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * NWV; i += NT) {
    \\    const int r = i / NWV;
    \\    const int c8 = i % NWV;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      w = *((const device uint4*)(Vp + (long)(c0 + r) * v_strides[2]) + c8);
    \\    }
    \\    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
    \\  }
    \\
    \\  // Online softmax (registers only, overlaps the V staging above).
    \\  float new_max = max_score;
    \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[0]));
    \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[1]));
    \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[2]));
    \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[3]));
    \\  Sfrag[0] = metal::exp2(Sfrag[0] - new_max);
    \\  Sfrag[1] = metal::exp2(Sfrag[1] - new_max);
    \\  Sfrag[2] = metal::exp2(Sfrag[2] - new_max);
    \\  Sfrag[3] = metal::exp2(Sfrag[3] - new_max);
    \\  const float factor = metal::exp2(max_score - new_max);
    \\  max_score = new_max;
    \\  const float rowsum = sushi_row_sum(Sfrag[0]) + sushi_row_sum(Sfrag[1])
    \\      + sushi_row_sum(Sfrag[2]) + sushi_row_sum(Sfrag[3]);
    \\  sum_score = sum_score * factor + rowsum;
    \\  for (int i = 0; i < NWV; ++i) Ofrag[i] *= factor;
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  // O += P @ V.
    \\  for (int id = 0; id < NWV; ++id) {
    \\    const int vbase = Vs_off + id * 8;
    \\    const float2 vf0 = float2(float(Vs[vbase]), float(Vs[vbase + 1]));
    \\    const float2 vf1 = float2(float(Vs[vbase + 8 * LDV]),
    \\                              float(Vs[vbase + 8 * LDV + 1]));
    \\    const float2 vf2 = float2(float(Vs[vbase + 16 * LDV]),
    \\                              float(Vs[vbase + 16 * LDV + 1]));
    \\    const float2 vf3 = float2(float(Vs[vbase + 24 * LDV]),
    \\                              float(Vs[vbase + 24 * LDV + 1]));
    \\    sushi_mma(Ofrag[id], Sfrag[0], vf0);
    \\    sushi_mma(Ofrag[id], Sfrag[1], vf1);
    \\    sushi_mma(Ofrag[id], Sfrag[2], vf2);
    \\    sushi_mma(Ofrag[id], Sfrag[3], vf3);
    \\  }
    \\}
    \\
    \\// Final chunk: normalize + store bf16 (output freshly allocated,
    \\// contiguous). Mid chunk: store the raw fp32 state for the next
    \\// dispatch (m/l written by all 4 lane-threads of a row — same value).
    \\const int local_row = tm + sm;
    \\if (local_row < q_rows) {
    \\  if (is_final) {
    \\    const float inv = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
    \\    device T* Optr = Op + (long)local_row * BDV + sn;
    \\    for (int id = 0; id < NWV; ++id) {
    \\      Optr[id * 8] = T(Ofrag[id].x * inv);
    \\      Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
    \\    }
    \\  } else {
    \\    const long crow = (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ + local_row));
    \\    m_out[crow] = max_score;
    \\    l_out[crow] = sum_score;
    \\    device float* Orow = o_out + crow * (long)BDV;
    \\    for (int id = 0; id < NWV; ++id) {
    \\      Orow[id * 8 + sn] = Ofrag[id].x;
    \\      Orow[id * 8 + sn + 1] = Ofrag[id].y;
    \\    }
    \\  }
    \\}
;
pub const ATTN_QSA256_KERNEL_HEADER = ATTN_PD_KERNEL_HEADER ++
    \\inline int sushi_qsa_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
    \\  const int b = vi / ratio;
    \\  return (vi < sel_len) ? (blk[b] * ratio + (vi - b * ratio)) : (tail_start + (vi - sel_len));
    \\}
    \\
;
pub const KV_UNPACK_HEADER =
    \\template <typename T, int BITS>
    \\inline void sushi_kv_unpack8(const device uint32_t* wq, int c8, float sj, float bj, thread T* ev) {
    \\  constexpr uint MASKB = (1u << BITS) - 1u;
    \\  if constexpr (BITS == 2) {
    \\    const uint w = wq[c8 >> 1] >> ((c8 & 1) * 16);
    \\    for (int u = 0; u < 8; ++u) ev[u] = T(float((w >> (u * 2)) & MASKB) * sj + bj);
    \\  } else if constexpr (BITS == 3) {
    \\    const device uchar* p = ((const device uchar*)wq) + c8 * 3;
    \\    const uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    \\    for (int u = 0; u < 8; ++u) ev[u] = T(float((v >> (u * 3)) & MASKB) * sj + bj);
    \\  } else if constexpr (BITS == 6) {
    \\    const device uchar* p = ((const device uchar*)wq) + c8 * 6;
    \\    const uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    \\    const uint hi = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 4; ++u) {
    \\      ev[u] = T(float((lo >> (u * 6)) & MASKB) * sj + bj);
    \\      ev[4 + u] = T(float((hi >> (u * 6)) & MASKB) * sj + bj);
    \\    }
    \\  } else if constexpr (BITS == 8) {
    \\    const packed_uint2 w = *((const device packed_uint2*)(wq + c8 * 2));
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 4; ++u) {
    \\      ev[u] = T(float((w[0] >> (u * 8)) & MASKB) * sj + bj);
    \\      ev[4 + u] = T(float((w[1] >> (u * 8)) & MASKB) * sj + bj);
    \\    }
    \\  } else {
    \\    constexpr int VPW = 32 / BITS;
    \\    constexpr int NW = 8 / VPW;
    \\    #pragma clang loop unroll(full)
    \\    for (int wj = 0; wj < NW; ++wj) {
    \\      const uint w = wq[c8 * NW + wj];
    \\      #pragma clang loop unroll(full)
    \\      for (int u = 0; u < VPW; ++u) ev[wj * VPW + u] = T(float((w >> (u * BITS)) & MASKB) * sj + bj);
    \\    }
    \\  }
    \\}
    \\
    \\template <typename T>
    \\inline void sushi_kv_unpack8_fc(const device uint32_t* wq, int c8, float sj, float bj, thread T* ev, int bits) {
    \\  if (bits == 2)      sushi_kv_unpack8<T, 2>(wq, c8, sj, bj, ev);
    \\  else if (bits == 3) sushi_kv_unpack8<T, 3>(wq, c8, sj, bj, ev);
    \\  else if (bits == 4) sushi_kv_unpack8<T, 4>(wq, c8, sj, bj, ev);
    \\  else if (bits == 6) sushi_kv_unpack8<T, 6>(wq, c8, sj, bj, ev);
    \\  else if (bits == 8) sushi_kv_unpack8<T, 8>(wq, c8, sj, bj, ev);
    \\}
    \\
    \\template <typename T>
    \\inline void sushi_kv_unpack8_sym_i8(const device uint32_t* wq, int c8, float sj, thread T* ev) {
    \\  const packed_uint2 w = *((const device packed_uint2*)(wq + c8 * 2));
    \\  const char4 lo = as_type<char4>(w[0]);
    \\  const char4 hi = as_type<char4>(w[1]);
    \\  ev[0] = T(float(lo[0]) * sj);
    \\  ev[1] = T(float(lo[1]) * sj);
    \\  ev[2] = T(float(lo[2]) * sj);
    \\  ev[3] = T(float(lo[3]) * sj);
    \\  ev[4] = T(float(hi[0]) * sj);
    \\  ev[5] = T(float(hi[1]) * sj);
    \\  ev[6] = T(float(hi[2]) * sj);
    \\  ev[7] = T(float(hi[3]) * sj);
    \\}
    \\
    \\// Sixteen 6-bit values from three words (96 bits), as the matmul2d kernels load them.
    \\template <typename T>
    \\inline void sushi_kv_store16_b6(uint w0, uint w1, uint w2, float sj, float bj, threadgroup T* dst) {
    \\  const uint ws[4] = {w0, w1, w2, 0u};
    \\  #pragma clang loop unroll(full)
    \\  for (int u = 0; u < 16; ++u) {
    \\    const int bit = u * 6;
    \\    const int wi = bit >> 5;
    \\    const int sh = bit & 31;
    \\    uint v = ws[wi] >> sh;
    \\    if (sh + 6 > 32) v |= ws[wi + 1] << (32 - sh);
    \\    dst[u] = T(float(v & 63u) * sj + bj);
    \\  }
    \\}
    \\
;
pub const QSA_SCORE_KERNEL_HEADER =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\#include <metal_simdgroup_matrix>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\
;
pub const QSA_ATTN_CONSTS =
    \\const int KC = DK / 8;
    \\const int VC = DV / 8;
    \\// Power-of-two factor masks keep XOR swizzles bijective on [0, BK) and [0, VC) with zero row padding.
    \\const int SWZ_K_MASK = ((BK & 31) == 0) ? 30 : (((BK & 15) == 0) ? 14 : 6);
    \\const int SWZ_V_MASK = ((VC & 7) == 0) ? 7 : (((VC & 3) == 0) ? 3 : (((VC & 1) == 0) ? 1 : 0));
    \\// Simdgroups past NSG only stage tiles: who loads an element never changes its value.
    \\const int NT = 32 * NSGT;
    \\const int KT = BK / 8;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int KC_CAP = 32;
    \\constexpr int VC_CAP = 32;
    \\constexpr int KT_CAP = 4;
    \\#else
    \\constexpr int KC_CAP = DK / 8;
    \\constexpr int VC_CAP = DV / 8;
    \\constexpr int KT_CAP = BK / 8;
    \\constexpr int KV_ELEMS = (DK * BK > BK * DV) ? DK * BK : BK * DV;
    \\#endif
;
pub const QSA_ATTN_SOLO_GRID =
    \\
    \\// Per-length split counts ride the grid, never a template.
    \\const int NSPLIT = int(threadgroups_per_grid.z);
    \\const int qL = q_shape[2];
    \\const int kL = kq_shape[2];
    \\const int Hq = q_shape[1];
    \\const int Hk = kq_shape[1];
    \\const int gqa = Hq / Hk;
    \\const int KB = blocks_shape[2];
    \\
    \\const int s = int(threadgroup_position_in_grid.x);
    \\const int hk = int(threadgroup_position_in_grid.y);
    \\// The caller pins batch to 1 (qs[0] != 1 declines), so the grid's z is
    \\// free to carry the split index instead of the batch index.
    \\const int bb = 0;
    \\const int jsp = int(threadgroup_position_in_grid.z);
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
    \\
    \\const long qS[4] = {q_strides[0], q_strides[1], q_strides[2], q_strides[3]};
    \\const long blS[3] = {blocks_strides[0], blocks_strides[1], blocks_strides[2]};
    \\const long kqS[3] = {kq_strides[0], kq_strides[1], kq_strides[2]};
    \\const long kscS[3] = {ksc_strides[0], ksc_strides[1], ksc_strides[2]};
    \\const long kbiS[3] = {kbi_strides[0], kbi_strides[1], kbi_strides[2]};
    \\const long vqS[3] = {vq_strides[0], vq_strides[1], vq_strides[2]};
    \\const long vscS[3] = {vsc_strides[0], vsc_strides[1], vsc_strides[2]};
    \\const long vbiS[3] = {vbi_strides[0], vbi_strides[1], vbi_strides[2]};
;
pub const QSA_ATTN_ROW =
    \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
    \\// Query s sits at absolute key position p (bottom-right aligned). Its
    \\// visible keys: `count` complete blocks, then the tail [tail_start, p].
    \\// SPARSE=0 has no block list: its whole causal range [0, p] is the tail.
    \\const int p = (kL - qL) + s;
    \\// Cooler registers only SPARSE=1 for slots. KB=0 makes the entire row a causal tail.
    \\const int complete = KB == 0 ? 0 : (p + 1) / RATIO;
    \\const int count = SPARSE ? metal::min(complete, KB) : 0;
    \\const int sel_len = count * RATIO;
    \\const int tail_start = SPARSE ? complete * RATIO : 0;
    \\const int L = sel_len + (p + 1 - tail_start);
    \\// Split-K. This threadgroup owns virtual keys [t_lo, t_hi) of the row's
    \\// own range [0, L). The virtual index already concatenates the row's
    \\// selected blocks and THEN its ragged tail, so a contiguous virtual
    \\// range is exactly a contiguous block range — plus, for the last
    \\// non-empty split, the tail. Boundaries are BK-aligned so every tile
    \\// but a split's last is full. A split starting past L is EMPTY and
    \\// writes the merge's identity.
    \\const int tiles = (L + BK - 1) / BK;
    \\// ceil(tiles/NSPLIT) per split, so the last splits can be short or empty; the
    \\// merge is exact over whatever the boundaries are.
    \\const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
    \\const int t_lo = jsp * tiles_per * BK;
    \\const int t_hi = metal::min(L, t_lo + tiles_per * BK);
;
pub const QSA_ATTN_SOLO_BASES =
    \\
    \\const long block_base = (long)bb * blS[0] + (long)s * blS[1];
    \\const long kq_base  = (long)bb * kqS[0]  + (long)hk * kqS[1];
    \\const long ksc_base = (long)bb * kscS[0] + (long)hk * kscS[1];
    \\const long kbi_base = (long)bb * kbiS[0] + (long)hk * kbiS[1];
    \\const long vq_base  = (long)bb * vqS[0]  + (long)hk * vqS[1];
    \\const long vsc_base = (long)bb * vscS[0] + (long)hk * vscS[1];
    \\const long vbi_base = (long)bb * vbiS[0] + (long)hk * vbiS[1];
    \\
;
pub const QSA_ATTN_BODY =
    \\#ifdef SUSHI_METALLIB
    \\alignas(16) threadgroup T KVs16[256 * 16];
    \\alignas(16) threadgroup T KVs32[256 * 32];
    \\threadgroup T* KVs = (BK <= 16) ? KVs16 : KVs32;
    \\#else
    \\alignas(16) threadgroup T KVs[KV_ELEMS];
    \\#endif
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\
    \\const short2 sc = sushi_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const short tm = 8 * short(warp);
    \\const int row = tm + sm;
    \\const bool row_ok = row < gqa;
    \\const bool mma_sg = int(warp) < NSG;
    \\const device T* Qrow = row_ok ? (q + (long)bb * qS[0] + (long)(hk * gqa + row) * qS[1] + (long)s * qS[2] + sn) : nullptr;
    \\
    \\float2 Ofrag[VC_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] = float2(0.0f); }
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\// Q fragments in registers, loaded ONCE before the KV-tile loop
    \\// (KC_CAP=32: 32 x float2 = 128 B, no L1 spill at DK=256 bf16).
    \\// Rows past the ragged tail hold zero — their scores are discarded.
    \\float2 q_reg[KC_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int dd = 0; dd < KC_CAP; ++dd) {
    \\  if (dd >= KC) break;
    \\  q_reg[dd] = float2(0.0f);
    \\  if (row_ok) {
    \\    const vec<T, 2> qp = *((const device vec<T, 2>*)(Qrow + dd * 8));
    \\    q_reg[dd] = float2(float(qp.x), float(qp.y));
    \\  }
    \\}
    \\
    \\for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
    \\  const int rows_k = metal::min(BK, t_hi - t0);
    \\
    \\  // K tile: transposed [DK][BK] with an even XOR swizzle so (sn, sn + 1) stays contiguous
    \\  // and 4B-aligned for conflict-free vec<T, 2> MMA loads across BK in {16, 32} without row padding.
    \\  if (t0 > t_lo) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * KC; i += NT) {
    \\    const int r = i / KC;
    \\    const int c8 = i % KC;
    \\    const int cb = c8 * 8;
    \\    alignas(16) T ev[8];
    \\    if (r < rows_k) {
    \\      const int vi = t0 + r;
    \\      const int bi = vi / RATIO;
    \\      const int pos = vi < sel_len ? blocks[block_base + bi] * RATIO + (vi - bi * RATIO) : tail_start + vi - sel_len;
    \\      if (QUANT == 2) {
    \\        const long wrow = kq_base + (long)pos * kqS[2];
    \\        const int g = cb / GS;
    \\        const float sj = float(ksc[ksc_base + (long)pos * kscS[2] + (long)g]);
    \\        sushi_kv_unpack8_sym_i8<T>((const device uint32_t*)(kq + wrow), c8, sj, ev);
    \\      } else if (QUANT == 1) {
    \\      const long wrow = kq_base + (long)pos * kqS[2];
    \\      const int g = cb / GS;
    \\      const float sj = float(ksc[ksc_base + (long)pos * kscS[2] + (long)g]);
    \\      const float bj = float(kbi[kbi_base + (long)pos * kbiS[2] + (long)g]);
    \\      sushi_kv_unpack8_fc<T>((const device uint32_t*)(kq + wrow), c8, sj, bj, ev, BITS);
    \\      } else {
    \\        const long ko = kq_base + (long)pos * kqS[2] + cb;
    \\        if constexpr (sizeof(T) == 2) {
    \\          if (((ko & 7L) == 0)) {
    \\            *(thread uint4*)ev = *(const device uint4*)(kq + ko);
    \\          } else {
    \\            for (int j = 0; j < 8; ++j) ev[j] = T(kq[ko + j]);
    \\          }
    \\        } else {
    \\          for (int j = 0; j < 8; ++j) ev[j] = T(kq[ko + j]);
    \\        }
    \\      }
    \\    } else {
    \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 8; ++j) {
    \\      const int swz = ((c8 * 2) ^ ((j & 4) * 2) ^ ((j & 2) * 8)) & SWZ_K_MASK;
    \\      Ks[(cb + j) * BK + (r ^ swz)] = ev[j];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  float2 Sfrag[KT_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KT_CAP; ++i) { if (i >= KT) break; Sfrag[i] = float2(0.0f); }
    \\  if (mma_sg) {
    \\  #pragma clang loop unroll(full)
    \\  for (int dd = 0; dd < KC_CAP; ++dd) {
    \\    if (dd >= KC) break;
    \\    const float2 qf = q_reg[dd];
    \\    const int krow_base = (dd * 8 + int(sm)) * BK;
    \\    const int swz = ((dd * 2) ^ ((int(sm) & 4) * 2) ^ ((int(sm) & 2) * 8)) & SWZ_K_MASK;
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      const vec<T, 2> kp = *((const threadgroup vec<T, 2>*)(Ks + krow_base + ((kt * 8 + int(sn)) ^ swz)));
    \\      sushi_mma(Sfrag[kt], qf, float2(float(kp.x), float(kp.y)));
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; Sfrag[kt] *= scale_log2e; }
    \\  if (rows_k < BK) {
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
    \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
    \\    }
    \\  }
    \\  }
    \\
    \\  // V tile: row-major [BK][DV] with 8-element chunk XOR swizzle for 128-bit vector writes.
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * VC; i += NT) {
    \\    const int r = i / VC;
    \\    const int c8 = i % VC;
    \\    const int cb = c8 * 8;
    \\    alignas(16) T ev[8];
    \\    if (r < rows_k) {
    \\      const int vi = t0 + r;
    \\      const int bi = vi / RATIO;
    \\      const int pos = vi < sel_len ? blocks[block_base + bi] * RATIO + (vi - bi * RATIO) : tail_start + vi - sel_len;
    \\      if (QUANT == 2) {
    \\        const long wrow = vq_base + (long)pos * vqS[2];
    \\        const int g = cb / GS;
    \\        const float sj = float(vsc[vsc_base + (long)pos * vscS[2] + (long)g]);
    \\        sushi_kv_unpack8_sym_i8<T>((const device uint32_t*)(vq + wrow), c8, sj, ev);
    \\      } else if (QUANT == 1) {
    \\      const long wrow = vq_base + (long)pos * vqS[2];
    \\      const int g = cb / GS;
    \\      const float sj = float(vsc[vsc_base + (long)pos * vscS[2] + (long)g]);
    \\      const float bj = float(vbi[vbi_base + (long)pos * vbiS[2] + (long)g]);
    \\      sushi_kv_unpack8_fc<T>((const device uint32_t*)(vq + wrow), c8, sj, bj, ev, BITS);
    \\      } else {
    \\        const long vo = vq_base + (long)pos * vqS[2] + cb;
    \\        if constexpr (sizeof(T) == 2) {
    \\          if ((vo & 7L) == 0) {
    \\            *(thread uint4*)ev = *(const device uint4*)(vq + vo);
    \\          } else {
    \\            for (int j = 0; j < 8; ++j) ev[j] = T(vq[vo + j]);
    \\          }
    \\        } else {
    \\          for (int j = 0; j < 8; ++j) ev[j] = T(vq[vo + j]);
    \\        }
    \\      }
    \\    } else {
    \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    \\    }
    \\    const int swz_c8 = c8 ^ (r & SWZ_V_MASK);
    \\    if constexpr (sizeof(T) == 2) {
    \\      *((threadgroup uint4*)(Vs + r * DV + swz_c8 * 8)) = *((const thread uint4*)ev);
    \\    } else {
    \\      for (int j = 0; j < 8; ++j) Vs[r * DV + swz_c8 * 8 + j] = ev[j];
    \\    }
    \\  }
    \\
    \\  if (mma_sg) {
    \\  float new_max = max_score;
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; new_max = metal::max(new_max, sushi_row_max(Sfrag[kt])); }
    \\  float rowsum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) {
    \\    if (kt >= KT) break;
    \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    \\    rowsum += sushi_row_sum(Sfrag[kt]);
    \\  }
    \\  const float factor = metal::exp2(max_score - new_max);
    \\  max_score = new_max;
    \\  sum_score = sum_score * factor + rowsum;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] *= factor; }
    \\  }
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (mma_sg) {
    \\  #pragma clang loop unroll(full)
    \\  for (int id = 0; id < VC_CAP; ++id) {
    \\    if (id >= VC) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      const int r = kt * 8 + int(sm);
    \\      const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(Vs + r * DV + (id ^ (r & SWZ_V_MASK)) * 8 + int(sn)));
    \\      sushi_mma(Ofrag[id], Sfrag[kt], float2(float(vp.x), float(vp.y)));
    \\    }
    \\  }
    \\  }
    \\}
    \\
    \\// Partials for the merge pass, UNNORMALIZED: the running max and the
    \\// running sum belong to this split alone, and only the merge knows the
    \\// row's global max. `sushi_row_max`/`sushi_row_sum` reduce across the four
    \\// lanes holding a row, so every lane of the row carries the same m/l
    \\// and exactly one of them (sn == 0) writes the pair.
    \\//
    \\// An empty split writes l = 0, which is the merge's skip flag: a
    \\// NON-empty split always has l >= 1, because its own maximum element
    \\// contributes exp2(max - max) = 1. So l == 0 identifies emptiness
    \\// exactly, and the merge never evaluates (-inf) - (-inf).
    \\if (row_ok) {
    \\  const int hq = hk * gqa + row;
    \\  const long pidx = ((long)hq * (long)qL + (long)s) * NSPLIT + jsp;
    \\  device float* Aptr = pacc + pidx * DV + sn;
    \\  #pragma clang loop unroll(full)
    \\  for (int id = 0; id < VC_CAP; ++id) {
    \\    if (id >= VC) break;
    \\    *(device float2*)(Aptr + id * 8) = Ofrag[id];
    \\  }
    \\  if (sn == 0) {
    \\    const bool empty = (t_lo >= t_hi) || !(sum_score > 0.0f);
    \\    pml[pidx * 2] = empty ? -INFINITY : max_score;
    \\    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
    \\  }
    \\}
    \\
;
pub const QSA_ATTN_Q_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_SOLO_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
pub const QSA_ATTN_SLOTS_GRID =
    \\
    \\const int NSPLIT = meta[11];
    \\const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
    \\const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
    \\const int s = int(threadgroup_position_in_grid.x);
    \\const int hk = int(threadgroup_position_in_grid.y);
    \\const int qL = meta[12];
    \\const int Hq = meta[0];
    \\const int Hk = meta[1];
    \\const int gqa = Hq / Hk;
    \\const int KB = meta[2];
    \\const int kL = meta[3 + 2 * bb];
    \\const long cap = meta[4 + 2 * bb];
    \\const device auto* kq = bb == 1 ? kq1 : bb == 2 ? kq2 : bb == 3 ? kq3 : kq0;
    \\const device auto* ksc = bb == 1 ? ksc1 : bb == 2 ? ksc2 : bb == 3 ? ksc3 : ksc0;
    \\const device auto* kbi = bb == 1 ? kbi1 : bb == 2 ? kbi2 : bb == 3 ? kbi3 : kbi0;
    \\const device auto* vq = bb == 1 ? vq1 : bb == 2 ? vq2 : bb == 3 ? vq3 : vq0;
    \\const device auto* vsc = bb == 1 ? vsc1 : bb == 2 ? vsc2 : bb == 3 ? vsc3 : vsc0;
    \\const device auto* vbi = bb == 1 ? vbi1 : bb == 2 ? vbi2 : bb == 3 ? vbi3 : vbi0;
    \\const long qS[4] = {(long)Hq * qL * DK, (long)qL * DK, DK, 1};
    \\const long blS[3] = {(long)qL * KB, KB, 1};
    \\const long KW = (DK * BITS + 31) / 32;
    \\const long VW = (DV * BITS + 31) / 32;
    \\const long kqS[3] = {0, cap * KW, KW};
    \\const long kscS[3] = {0, cap * (DK / GS), DK / GS};
    \\const long kbiS[3] = {0, cap * (DK / GS), DK / GS};
    \\const long vqS[3] = {0, cap * VW, VW};
    \\const long vscS[3] = {0, cap * (DV / GS), DV / GS};
    \\const long vbiS[3] = {0, cap * (DV / GS), DV / GS};
    \\pacc += (long)bb * Hq * qL * NSPLIT * DV;
    \\pml += (long)bb * Hq * qL * NSPLIT * 2;
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
;
pub const QSA_ATTN_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_SLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
pub const QSA_BF16_SLOTS_GRID =
    \\
    \\const int NSPLIT = meta[19];
    \\const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
    \\const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
    \\const int s = int(threadgroup_position_in_grid.x);
    \\const int hk = int(threadgroup_position_in_grid.y);
    \\const int qL = meta[20];
    \\const int Hq = meta[0];
    \\const int Hk = meta[1];
    \\const int gqa = Hq / Hk;
    \\const int KB = meta[2];
    \\const int kL = meta[3 + 2 * bb];
    \\const long cap = meta[4 + 2 * bb];
    \\const device auto* kq = bb == 1 ? k1 : bb == 2 ? k2 : bb == 3 ? k3 : bb == 4 ? k4 : bb == 5 ? k5 : bb == 6 ? k6 : bb == 7 ? k7 : k0;
    \\const device auto* ksc = kq;
    \\const device auto* kbi = kq;
    \\const device auto* vq = bb == 1 ? v1 : bb == 2 ? v2 : bb == 3 ? v3 : bb == 4 ? v4 : bb == 5 ? v5 : bb == 6 ? v6 : bb == 7 ? v7 : v0;
    \\const device auto* vsc = vq;
    \\const device auto* vbi = vq;
    \\const long qS[4] = {(long)Hq * qL * DK, (long)qL * DK, DK, 1};
    \\const long blS[3] = {(long)qL * KB, KB, 1};
    \\const long KW = DK;
    \\const long VW = DV;
    \\const long kqS[3] = {0, cap * KW, KW};
    \\const long kscS[3] = {0, cap * (DK / GS), DK / GS};
    \\const long kbiS[3] = {0, cap * (DK / GS), DK / GS};
    \\const long vqS[3] = {0, cap * VW, VW};
    \\const long vscS[3] = {0, cap * (DV / GS), DV / GS};
    \\const long vbiS[3] = {0, cap * (DV / GS), DV / GS};
    \\pacc += (long)bb * Hq * qL * NSPLIT * DV;
    \\pml += (long)bb * Hq * qL * NSPLIT * 2;
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
;
pub const QSA_BF16_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_BF16_SLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
pub const QSA_ATTN_MERGE_SOURCE =
    \\const int DV = pacc_shape[3];
    \\const int d = int(thread_position_in_grid.x);
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int tg_n = int(threads_per_threadgroup.x);
    \\const int lane = int(thread_index_in_simdgroup);
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int nsg = (tg_n + 31) >> 5;
    \\const int s = int(threadgroup_position_in_grid.y);
    \\const int hq = int(threadgroup_position_in_grid.z);
    \\const int qL = pacc_shape[1];
    \\const int NS = pacc_shape[2];
    \\const long pbase = ((long)hq * (long)qL + (long)s) * NS;
    \\
    \\threadgroup float sw[64];
    \\threadgroup float sm[8];
    \\threadgroup float sz[8];
    \\
    \\float local_m = -INFINITY;
    \\for (int j = tid; j < NS; j += tg_n) {
    \\  if (pml[(pbase + j) * 2 + 1] > 0.0f) local_m = metal::max(local_m, pml[(pbase + j) * 2]);
    \\}
    \\local_m = metal::simd_max(local_m);
    \\if (lane == 0) sm[sg] = local_m;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float M = -INFINITY;
    \\for (int k = 0; k < nsg; ++k) M = metal::max(M, sm[k]);
    \\
    \\float local_z = 0.0f;
    \\for (int j = tid; j < NS; j += tg_n) {
    \\  const float lj = pml[(pbase + j) * 2 + 1];
    \\  const float w = (lj > 0.0f) ? metal::exp2(pml[(pbase + j) * 2] - M) : 0.0f;
    \\  if (NS <= 64) sw[j] = w;
    \\  if (lj > 0.0f) local_z += w * lj;
    \\}
    \\local_z = metal::simd_sum(local_z);
    \\if (lane == 0) sz[sg] = local_z;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float Z = 0.0f;
    \\for (int k = 0; k < nsg; ++k) Z += sz[k];
    \\
    \\float acc = 0.0f;
    \\if (NS <= 64) {
    \\  for (int j = 0; j < NS; ++j) {
    \\    const float w = sw[j];
    \\    if (w > 0.0f) acc = metal::fma(w, pacc[(pbase + j) * DV + d], acc);
    \\  }
    \\} else {
    \\  for (int j = 0; j < NS; ++j) {
    \\    const float lj = pml[(pbase + j) * 2 + 1];
    \\    if (!(lj > 0.0f)) continue;
    \\    const float w = metal::exp2(pml[(pbase + j) * 2] - M);
    \\    if (w > 0.0f) acc = metal::fma(w, pacc[(pbase + j) * DV + d], acc);
    \\  }
    \\}
    \\out[((long)hq * (long)qL + (long)s) * DV + d] = T((Z > 0.0f) ? (acc / Z) : 0.0f);
;
pub const QSA_ATTN_Q_SLAB_SOURCE =
    \\const int KC = DK / 8;
    \\const int VC = DV / 8;
    \\// Power-of-two factor masks keep XOR swizzles bijective on [0, BK) and [0, VC) with zero row padding.
    \\const int SWZ_K_MASK = ((BK & 31) == 0) ? 30 : (((BK & 15) == 0) ? 14 : 6);
    \\const int SWZ_V_MASK = ((VC & 7) == 0) ? 7 : (((VC & 3) == 0) ? 3 : (((VC & 1) == 0) ? 1 : 0));
    \\const int NT = 32 * NSGT;
    \\const int KT = BK / 8;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int KC_CAP = 32;
    \\constexpr int VC_CAP = 32;
    \\constexpr int KT_CAP = 4;
    \\#else
    \\constexpr int KC_CAP = DK / 8;
    \\constexpr int VC_CAP = DV / 8;
    \\constexpr int KT_CAP = BK / 8;
    \\constexpr int KV_ELEMS = (DK * BK > BK * DV) ? DK * BK : BK * DV;
    \\#endif
    \\const int B = q_shape[0];
    \\const int NSPLIT = int(threadgroups_per_grid.z) / B;
    \\
    \\const int qL = q_shape[2];
    \\const int n_slabs = meta[1];
    \\const int page_bytes = meta[2];
    \\const int blk_bytes = meta[3];
    \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
    \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
    \\const int Hq = q_shape[1];
    \\const int Hk = meta[10];
    \\const int gqa = Hq / Hk;
    \\const int KB = blocks_shape[2];
    \\
    \\const int s = int(threadgroup_position_in_grid.x);
    \\const int hk = int(threadgroup_position_in_grid.y);
    \\const int z = int(threadgroup_position_in_grid.z);
    \\const int bb = (B == 1) ? 0 : (z / NSPLIT);
    \\const int jsp = (B == 1) ? z : (z - bb * NSPLIT);
    \\const int kL = (B == 1) ? meta[0] : meta[11 + bb];
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
    \\
    \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
    \\const int p = (kL - qL) + s;
    \\const int complete = (p + 1) / RATIO;
    \\const int count = metal::min(complete, KB);
    \\const int sel_len = count * RATIO;
    \\const int tail_start = complete * RATIO;
    \\const int L = sel_len + (p + 1 - tail_start);
    \\const int tiles = (L + BK - 1) / BK;
    \\const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
    \\const int t_lo = jsp * tiles_per * BK;
    \\const int t_hi = metal::min(L, t_lo + tiles_per * BK);
    \\
    \\const long block_base = (long)bb * blocks_strides[0] + (long)s * blocks_strides[1];
    \\const int s_tail_phys = tail_phys[(long)bb * (long)qL + (long)s];
    \\const ulong k_q_row_bytes = QUANT ? ulong((DK * BITS) / 8) : ulong(DK * 2);
    \\const ulong k_s_row_bytes = ulong((DK / GS) * 2);
    \\const ulong v_q_row_bytes = QUANT ? ulong((DV * BITS) / 8) : ulong(DV * 2);
    \\const ulong v_s_row_bytes = ulong((DV / GS) * 2);
    \\
    \\#ifdef SUSHI_METALLIB
    \\alignas(16) threadgroup T KVs16[256 * 16];
    \\alignas(16) threadgroup T KVs32[256 * 32];
    \\threadgroup T* KVs = (BK <= 16) ? KVs16 : KVs32;
    \\#else
    \\alignas(16) threadgroup T KVs[KV_ELEMS];
    \\#endif
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\
    \\const short2 sc = sushi_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const short tm = 8 * short(warp);
    \\const int row = tm + sm;
    \\const bool row_ok = row < gqa;
    \\const bool mma_sg = int(warp) < NSG;
    \\const device T* Qrow = row_ok ? (q + (long)bb * q_strides[0] + (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2] + sn) : nullptr;
    \\
    \\float2 Ofrag[VC_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] = float2(0.0f); }
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\// Q fragments in registers, loaded ONCE before the KV-tile loop.
    \\float2 q_reg[KC_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int dd = 0; dd < KC_CAP; ++dd) {
    \\  if (dd >= KC) break;
    \\  q_reg[dd] = float2(0.0f);
    \\  if (row_ok) {
    \\    const vec<T, 2> qp = *((const device vec<T, 2>*)(Qrow + dd * 8));
    \\    q_reg[dd] = float2(float(qp.x), float(qp.y));
    \\  }
    \\}
    \\
    \\for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
    \\  const int rows_k = metal::min(BK, t_hi - t0);
    \\
    \\  // K tile: transposed [DK][BK] with an even XOR swizzle so (sn, sn + 1) stays contiguous
    \\  // and 4B-aligned for conflict-free vec<T, 2> MMA loads across BK in {16, 32} without row padding.
    \\  if (t0 > t_lo) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * KC; i += NT) {
    \\    const int r = i / KC;
    \\    const int c8 = i % KC;
    \\    const int cb = c8 * 8;
    \\    alignas(16) T ev[8];
    \\    bool loaded = false;
    \\    if (r < rows_k) {
    \\      const int vi = t0 + r;
    \\      const int bi = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
    \\      const int pb = (vi < sel_len) ? blocks[block_base + bi] : s_tail_phys;
    \\      const int in_blk = (vi < sel_len) ? ((RATIO == 4) ? (vi & 3) : (vi - bi * RATIO)) : (vi - sel_len);
    \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
    \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
    \\        const ulong ridx = ulong(hk * RATIO + in_blk);
    \\        if (QUANT == 2) {
    \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * k_q_row_bytes);
    \\          const device half* ksc_p = (const device half*)(slab + bbase + ulong(off_ks) + ridx * k_s_row_bytes);
    \\          const int g = cb / GS;
    \\          sushi_kv_unpack8_sym_i8<T>(wq, c8, float(ksc_p[g]), ev);
    \\        } else if (QUANT == 1) {
    \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * k_q_row_bytes);
    \\          const device T* ksc_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * k_s_row_bytes);
    \\          const device T* kbi_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * k_s_row_bytes);
    \\          const int g = cb / GS;
    \\          sushi_kv_unpack8_fc<T>(wq, c8, float(ksc_p[g]), float(kbi_p[g]), ev, BITS);
    \\        } else {
    \\          const device T* kp = (const device T*)(slab + bbase + ulong(off_kq) + ridx * k_q_row_bytes) + cb;
    \\          if constexpr (sizeof(T) == 2) {
    \\            *(thread uint4*)ev = *(const device uint4*)kp;
    \\          } else {
    \\            for (int j = 0; j < 8; ++j) ev[j] = kp[j];
    \\          }
    \\        }
    \\        loaded = true;
    \\      }
    \\    }
    \\    if (!loaded) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 8; ++j) {
    \\      const int swz = ((c8 * 2) ^ ((j & 4) * 2) ^ ((j & 2) * 8)) & SWZ_K_MASK;
    \\      Ks[(cb + j) * BK + (r ^ swz)] = ev[j];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  float2 Sfrag[KT_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KT_CAP; ++i) { if (i >= KT) break; Sfrag[i] = float2(0.0f); }
    \\  if (mma_sg) {
    \\  #pragma clang loop unroll(full)
    \\  for (int dd = 0; dd < KC_CAP; ++dd) {
    \\    if (dd >= KC) break;
    \\    const float2 qf = q_reg[dd];
    \\    const int krow_base = (dd * 8 + int(sm)) * BK;
    \\    const int swz = ((dd * 2) ^ ((int(sm) & 4) * 2) ^ ((int(sm) & 2) * 8)) & SWZ_K_MASK;
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      const vec<T, 2> kp = *((const threadgroup vec<T, 2>*)(Ks + krow_base + ((kt * 8 + int(sn)) ^ swz)));
    \\      sushi_mma(Sfrag[kt], qf, float2(float(kp.x), float(kp.y)));
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; Sfrag[kt] *= scale_log2e; }
    \\  if (rows_k < BK) {
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
    \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
    \\    }
    \\  }
    \\  }
    \\
    \\  // V tile: row-major [BK][DV] with 8-element chunk XOR swizzle for 128-bit vector writes.
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * VC; i += NT) {
    \\    const int r = i / VC;
    \\    const int c8 = i % VC;
    \\    const int cb = c8 * 8;
    \\    alignas(16) T ev[8];
    \\    bool loaded = false;
    \\    if (r < rows_k) {
    \\      const int vi = t0 + r;
    \\      const int bi = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
    \\      const int pb = (vi < sel_len) ? blocks[block_base + bi] : s_tail_phys;
    \\      const int in_blk = (vi < sel_len) ? ((RATIO == 4) ? (vi & 3) : (vi - bi * RATIO)) : (vi - sel_len);
    \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
    \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
    \\        const ulong ridx = ulong(hk * RATIO + in_blk);
    \\        if (QUANT == 2) {
    \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * v_q_row_bytes);
    \\          const device half* vsc_p = (const device half*)(slab + bbase + ulong(off_vs) + ridx * v_s_row_bytes);
    \\          const int g = cb / GS;
    \\          sushi_kv_unpack8_sym_i8<T>(wq, c8, float(vsc_p[g]), ev);
    \\        } else if (QUANT == 1) {
    \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * v_q_row_bytes);
    \\          const device T* vsc_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * v_s_row_bytes);
    \\          const device T* vbi_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * v_s_row_bytes);
    \\          const int g = cb / GS;
    \\          sushi_kv_unpack8_fc<T>(wq, c8, float(vsc_p[g]), float(vbi_p[g]), ev, BITS);
    \\        } else {
    \\          const device T* vp = (const device T*)(slab + bbase + ulong(off_vq) + ridx * v_q_row_bytes) + cb;
    \\          if constexpr (sizeof(T) == 2) {
    \\            *(thread uint4*)ev = *(const device uint4*)vp;
    \\          } else {
    \\            for (int j = 0; j < 8; ++j) ev[j] = vp[j];
    \\          }
    \\        }
    \\        loaded = true;
    \\      }
    \\    }
    \\    if (!loaded) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    \\    }
    \\    const int swz_c8 = c8 ^ (r & SWZ_V_MASK);
    \\    if constexpr (sizeof(T) == 2) {
    \\      *((threadgroup uint4*)(Vs + r * DV + swz_c8 * 8)) = *((const thread uint4*)ev);
    \\    } else {
    \\      for (int j = 0; j < 8; ++j) Vs[r * DV + swz_c8 * 8 + j] = ev[j];
    \\    }
    \\  }
    \\
    \\  if (mma_sg) {
    \\  float new_max = max_score;
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; new_max = metal::max(new_max, sushi_row_max(Sfrag[kt])); }
    \\  float rowsum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int kt = 0; kt < KT_CAP; ++kt) {
    \\    if (kt >= KT) break;
    \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    \\    rowsum += sushi_row_sum(Sfrag[kt]);
    \\  }
    \\  const float factor = metal::exp2(max_score - new_max);
    \\  max_score = new_max;
    \\  sum_score = sum_score * factor + rowsum;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] *= factor; }
    \\  }
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (mma_sg) {
    \\  #pragma clang loop unroll(full)
    \\  for (int id = 0; id < VC_CAP; ++id) {
    \\    if (id >= VC) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int kt = 0; kt < KT_CAP; ++kt) {
    \\      if (kt >= KT) break;
    \\      const int r = kt * 8 + int(sm);
    \\      const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(Vs + r * DV + (id ^ (r & SWZ_V_MASK)) * 8 + int(sn)));
    \\      sushi_mma(Ofrag[id], Sfrag[kt], float2(float(vp.x), float(vp.y)));
    \\    }
    \\  }
    \\  }
    \\}
    \\
    \\if (row_ok) {
    \\  const int hq = hk * gqa + row;
    \\  const long pidx = (((long)bb * (long)Hq + (long)hq) * (long)qL + (long)s) * NSPLIT + jsp;
    \\  device float* Aptr = pacc + pidx * DV + sn;
    \\  #pragma clang loop unroll(full)
    \\  for (int id = 0; id < VC_CAP; ++id) {
    \\    if (id >= VC) break;
    \\    *(device float2*)(Aptr + id * 8) = Ofrag[id];
    \\  }
    \\  if (sn == 0) {
    \\    const bool empty = (t_lo >= t_hi) || !(sum_score > 0.0f);
    \\    pml[pidx * 2] = empty ? -INFINITY : max_score;
    \\    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
    \\  }
    \\}
;
