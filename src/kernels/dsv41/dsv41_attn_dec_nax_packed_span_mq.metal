const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int seg_L = q_shape[0];
const int H = q_shape[1];
const int q0 = int(threadgroup_position_in_grid.y) * QB;
const int qb_act = metal::min(QB, seg_L - q0);
if (qb_act <= 0) return;
const int h0 = int(threadgroup_position_in_grid.x) * HB;
const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5], ratio = meta[6];
const auto keys = ring;
constexpr int NT = NSG * 32, SP_STRIDE = HB + 4, PH_STRIDE = KT + 4;
constexpr int DS = 32, QS = 1, QS_CAP = 1;
constexpr int MASK_CAP = 4096, MASK_WORDS = MASK_CAP / 16;
const int d0 = int(sg) * DS;
threadgroup float sp[NSG * KT * SP_STRIDE];
threadgroup T t_ph[HB * PH_STRIDE], t_pl[HB * PH_STRIDE];
threadgroup float cr[HB], rl[QB][HB];
threadgroup metal::atomic_uint tg_mask[MASK_WORDS];
threadgroup metal::atomic_uint tg_flags;
threadgroup metal::atomic_uint tg_max_u;
const int hh = (NSG == 16) ? int(tid >> 5) : int(tid >> 4);
const int rhalf = (NSG == 16) ? int((tid >> 4) & 1u) : 0;
const int sub = int(tid & 15u);
constexpr float LOG2E = 1.4426950408889634f;
const float scale = scal[0] * LOG2E;
const float sink_raw = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
const bool sink_fin = metal::isfinite(sink_raw);
const float sink_val = sink_fin ? sink_raw : -INFINITY;
const float sink_l = sink_fin ? 1.0f : 0.0f;
float m[QB], lsum[QB];
T qt[QB][16];
float o[QB][16];
#pragma clang loop unroll(full)
for (int qi = 0; qi < QB; ++qi) {
  m[qi] = sink_val;
  lsum[qi] = sink_l;
  const int ql = metal::min(q0 + qi, seg_L - 1);
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) {
    qt[qi][i] = q[(size_t(ql) * H + h0 + sushi_nax_c(lane, i % 8)) * D + d0 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) o[qi][i] = 0.0f;
}
const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
// Phase 1: shared sliding window across `qb_act` queries with exact causal position masking.
const int win_lo = metal::max(0, p0 + q0 - window + 1);
const int win_hi = p0 + q0 + qb_act - 1;
const int nw_union = (window > 0 && win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
for (int t0 = 0; t0 < nw_union; t0 += KT) {
  const int t_r0 = t0 + int(nr0), t_r1 = t_r0 + 8;
  const auto row0 = (t_r0 < nw_union) ? (ring + size_t((win_lo + t_r0) % cap) * D) : nullptr;
  const auto row1 = (t_r1 < nw_union) ? (ring + size_t((win_lo + t_r1) % cap) * D) : nullptr;
  T kf[1][16];
  {
    const int kd = d0 + int(nc0);
    const auto zero = metal::vec<T, 4>(T(0));
    const auto k0 = row0 ? dsv41_ld4(row0 + kd) : zero;
    const auto k1 = row1 ? dsv41_ld4(row1 + kd) : zero;
    const auto k2 = row0 ? dsv41_ld4(row0 + kd + 16) : zero;
    const auto k3 = row1 ? dsv41_ld4(row1 + kd + 16) : zero;
    kf[0][0] = k0[0]; kf[0][1] = k0[1]; kf[0][2] = k0[2]; kf[0][3] = k0[3];
    kf[0][4] = k1[0]; kf[0][5] = k1[1]; kf[0][6] = k1[2]; kf[0][7] = k1[3];
    kf[0][8] = k2[0]; kf[0][9] = k2[1]; kf[0][10] = k2[2]; kf[0][11] = k2[3];
    kf[0][12] = k3[0]; kf[0][13] = k3[1]; kf[0][14] = k3[2]; kf[0][15] = k3[3];
  }
  const int key_pos = win_lo + t0 + sub;
  const bool in_union = (t0 + sub) < nw_union;
  #pragma clang loop unroll(full)
  for (int qi = 0; qi < QB; ++qi) {
    if (qi >= qb_act) break;
    const int q_pos = p0 + q0 + qi;
    const int q_lo = metal::max(0, q_pos - window + 1);
    const bool valid_key = in_union && (key_pos >= q_lo) && (key_pos <= q_pos);
    {
      float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      sushi_nax_mma<16, 32>(s, kf[0], qt[qi]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      float a = 0.0f;
      if (NSG == 16) {
        const int g0 = rhalf * 8;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) a += sp[((g0 + g) * KT + sub) * SP_STRIDE + hh];
        a += metal::simd_shuffle_xor(a, ushort(16));
      } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
      }
      const float v_raw = a * scale;
      const float v = (valid_key && metal::isfinite(v_raw)) ? v_raw : -INFINITY;
      float tmax = v;
      for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
      const float mn = metal::max(m[qi], tmax);
      const float corr = (m[qi] > -INFINITY) ? metal::exp2(m[qi] - mn) : 0.0f;
      const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
      const T hi = T(p);
      float psum = p;
      if (rhalf == 0) {
        t_ph[hh * PH_STRIDE + sub] = hi;
        t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
      }
      for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
      lsum[qi] = lsum[qi] * corr + psum;
      m[qi] = mn;
      if (rhalf == 0 && sub == 0) cr[hh] = corr;
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
      #pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f) {
        o[qi][f * 8 + 0] *= cr0; o[qi][f * 8 + 1] *= cr0; o[qi][f * 8 + 2] *= cr0; o[qi][f * 8 + 3] *= cr0;
        o[qi][f * 8 + 4] *= cr1; o[qi][f * 8 + 5] *= cr1; o[qi][f * 8 + 6] *= cr1; o[qi][f * 8 + 7] *= cr1;
      }
      const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
      const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
      sushi_nax_mma<32, 16>(o[qi], al, kf[0]);
      sushi_nax_mma<32, 16>(o[qi], ah, kf[0]);
    }
  }
}
// Phase 2: shared compressed KV via compact 2-bit-per-key mask (`nc <= 4096`, no intra-row dups),
// with automatic per-query fallback for `nc > 4096` or intra-row duplicates.
if (K > 0 && nc > 0) {
  bool use_union = false;
  int u_end = 0;
  if (nc <= MASK_CAP) {
    if (tid < uint(MASK_WORDS)) metal::atomic_store_explicit(&tg_mask[tid], 0u, metal::memory_order_relaxed);
    if (tid == 0) {
      metal::atomic_store_explicit(&tg_flags, 0u, metal::memory_order_relaxed);
      metal::atomic_store_explicit(&tg_max_u, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint local_max = 0u;
    uint local_dup = 0u;
    for (int qi = 0; qi < qb_act; ++qi) {
      const int ql = q0 + qi;
      const int Ki = ratio > 0 ? metal::min(K, (p0 + ql + 1) / ratio) : K;
      for (int k = int(tid); k < Ki; k += NT) {
        const int c = topk[size_t(ql) * K + k];
        if (c >= 0 && c < nc) {
          const uint u = uint(c);
          const uint bit = 1u << ((u & 15u) * 2u + uint(qi));
          const uint prev = metal::atomic_fetch_or_explicit(&tg_mask[u >> 4], bit, metal::memory_order_relaxed);
          if ((prev & bit) != 0u) local_dup = 1u;
          local_max = metal::max(local_max, u + 1u);
        }
      }
    }
    local_max = metal::simd_max(local_max);
    local_dup = metal::simd_max(local_dup);
    if (lane == 0) {
      if (local_max > 0u) metal::atomic_fetch_max_explicit(&tg_max_u, local_max, metal::memory_order_relaxed);
      if (local_dup != 0u) metal::atomic_fetch_or_explicit(&tg_flags, 1u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    u_end = int(metal::atomic_load_explicit(&tg_max_u, metal::memory_order_relaxed));
    use_union = (metal::atomic_load_explicit(&tg_flags, metal::memory_order_relaxed) == 0u);
  }
  if (use_union) {
    for (int u0 = 0; u0 < u_end; u0 += KT) {
      const uint w = metal::atomic_load_explicit(&tg_mask[u0 >> 4], metal::memory_order_relaxed);
      if (w == 0u) continue;
      // Phase-2 union strictly indexes compressed rows `0 <= u < u_end <= nc` (window ring rows were
      // already processed in Phase 1), so dense-ring loads are unreachable here.
      const bool has0 = ((w >> (uint(nr0) * 2u)) & 3u) != 0u;
      const bool has1 = ((w >> (uint(nr0 + 8) * 2u)) & 3u) != 0u;
      const size_t r0 = size_t(u0 + int(nr0));
      const size_t r1 = size_t(u0 + int(nr0) + 8);
  T kf[QS_CAP][16];
  #pragma clang loop unroll(full)
  for (int ks = 0; ks < QS_CAP; ++ks) {
    if (ks >= QS) break;
    const int kd = d0 + ks * 32 + int(nc0);
    metal::vec<T, 4> k0 = metal::vec<T, 4>(T(0)), k2 = metal::vec<T, 4>(T(0));
    if (has0) {
      const ushort p0 = dsv41_ld_u16(ccodes + r0 * (D / 2) + kd / 2);
      const ushort p2 = dsv41_ld_u16(ccodes + r0 * (D / 2) + (kd + 16) / 2);
      if (MODE == 2) {
        half sc0, sc2;
        if (G == 16) {
          const ushort sp_b = dsv41_ld_u16(cscales + r0 * (D / 16) + (d0 + ks * 32) / 16);
          sc0 = dsv41_e4m3_half(sp_b & 255u);
          sc2 = dsv41_e4m3_half(sp_b >> 8);
        } else {
          sc0 = dsv41_e4m3_half(uint(cscales[r0 * (D / G) + kd / G]));
          sc2 = (G >= 32) ? sc0 : dsv41_e4m3_half(uint(cscales[r0 * (D / G) + (kd + 16) / G]));
        }
        const half4 h0 = dsv41_e2m1_half4(p0) * sc0;
        const half4 h2 = dsv41_e2m1_half4(p2) * sc2;
        k0 = metal::vec<T, 4>(static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]));
        k2 = metal::vec<T, 4>(static_cast<T>(h2[0]), static_cast<T>(h2[1]), static_cast<T>(h2[2]), static_cast<T>(h2[3]));
      } else {
        const float sc0 = scale_of(uint(cscales[r0 * (D / G) + kd / G]), MODE);
        const float sc2 = (G >= 32) ? sc0 : scale_of(uint(cscales[r0 * (D / G) + (kd + 16) / G]), MODE);
        const float4 f0 = float4(dsv41_e2m1_half4(p0)) * sc0;
        const float4 f2 = float4(dsv41_e2m1_half4(p2)) * sc2;
        k0 = metal::vec<T, 4>(static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]));
        k2 = metal::vec<T, 4>(static_cast<T>(f2[0]), static_cast<T>(f2[1]), static_cast<T>(f2[2]), static_cast<T>(f2[3]));
      }
    }
    metal::vec<T, 4> k1 = metal::vec<T, 4>(T(0)), k3 = metal::vec<T, 4>(T(0));
    if (has1) {
      const ushort p1 = dsv41_ld_u16(ccodes + r1 * (D / 2) + kd / 2);
      const ushort p3 = dsv41_ld_u16(ccodes + r1 * (D / 2) + (kd + 16) / 2);
      if (MODE == 2) {
        half sc1, sc3;
        if (G == 16) {
          const ushort sp_b = dsv41_ld_u16(cscales + r1 * (D / 16) + (d0 + ks * 32) / 16);
          sc1 = dsv41_e4m3_half(sp_b & 255u);
          sc3 = dsv41_e4m3_half(sp_b >> 8);
        } else {
          sc1 = dsv41_e4m3_half(uint(cscales[r1 * (D / G) + kd / G]));
          sc3 = (G >= 32) ? sc1 : dsv41_e4m3_half(uint(cscales[r1 * (D / G) + (kd + 16) / G]));
        }
        const half4 h1 = dsv41_e2m1_half4(p1) * sc1;
        const half4 h3 = dsv41_e2m1_half4(p3) * sc3;
        k1 = metal::vec<T, 4>(static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        k3 = metal::vec<T, 4>(static_cast<T>(h3[0]), static_cast<T>(h3[1]), static_cast<T>(h3[2]), static_cast<T>(h3[3]));
      } else {
        const float sc1 = scale_of(uint(cscales[r1 * (D / G) + kd / G]), MODE);
        const float sc3 = (G >= 32) ? sc1 : scale_of(uint(cscales[r1 * (D / G) + (kd + 16) / G]), MODE);
        const float4 f1 = float4(dsv41_e2m1_half4(p1)) * sc1;
        const float4 f3 = float4(dsv41_e2m1_half4(p3)) * sc3;
        k1 = metal::vec<T, 4>(static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        k3 = metal::vec<T, 4>(static_cast<T>(f3[0]), static_cast<T>(f3[1]), static_cast<T>(f3[2]), static_cast<T>(f3[3]));
      }
    }
    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
  }
      #pragma clang loop unroll(full)
      for (int qi = 0; qi < QB; ++qi) {
        if (qi >= qb_act) break;
        const uint q_word_mask = (qi == 0) ? 0x55555555u : 0xAAAAAAAAu;
        if ((w & q_word_mask) == 0u) continue;
        const bool valid_key = (((w >> (uint(sub) * 2u + uint(qi))) & 1u) != 0u);
        {
      float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      sushi_nax_mma<16, 32>(s, kf[0], qt[qi]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      float a = 0.0f;
      if (NSG == 16) {
        const int g0 = rhalf * 8;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) a += sp[((g0 + g) * KT + sub) * SP_STRIDE + hh];
        a += metal::simd_shuffle_xor(a, ushort(16));
      } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
      }
      const float v_raw = a * scale;
      const float v = (valid_key && metal::isfinite(v_raw)) ? v_raw : -INFINITY;
      float tmax = v;
      for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
      const float mn = metal::max(m[qi], tmax);
      const float corr = (m[qi] > -INFINITY) ? metal::exp2(m[qi] - mn) : 0.0f;
      const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
      const T hi = T(p);
      float psum = p;
      if (rhalf == 0) {
        t_ph[hh * PH_STRIDE + sub] = hi;
        t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
      }
      for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
      lsum[qi] = lsum[qi] * corr + psum;
      m[qi] = mn;
      if (rhalf == 0 && sub == 0) cr[hh] = corr;
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
      #pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f) {
        o[qi][f * 8 + 0] *= cr0; o[qi][f * 8 + 1] *= cr0; o[qi][f * 8 + 2] *= cr0; o[qi][f * 8 + 3] *= cr0;
        o[qi][f * 8 + 4] *= cr1; o[qi][f * 8 + 5] *= cr1; o[qi][f * 8 + 6] *= cr1; o[qi][f * 8 + 7] *= cr1;
      }
      const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
      const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
      sushi_nax_mma<32, 16>(o[qi], al, kf[0]);
      sushi_nax_mma<32, 16>(o[qi], ah, kf[0]);
        }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (int qi = 0; qi < QB; ++qi) {
      if (qi >= qb_act) break;
      const int ql = q0 + qi;
      const int Ki = ratio > 0 ? metal::min(K, (p0 + ql + 1) / ratio) : K;
      for (int t0 = 0; t0 < Ki; t0 += KT) {
        const int t = t0 + int(lane % KT);
        int row_source = -1;
        if (t < Ki) {
          const int c = topk[size_t(ql) * K + t];
          if (c >= 0 && c < nc) row_source = -2 - c;
        }
        if (!metal::simd_any(row_source != -1)) continue;
        auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
  const int src0 = source_row(int(nr0)), src1 = source_row(int(nr0) + 8);
  T kf[QS_CAP][16];
  #pragma clang loop unroll(full)
  for (int ks = 0; ks < QS_CAP; ++ks) {
    if (ks >= QS) break;
    const int kd = d0 + ks * 32 + int(nc0);
    metal::vec<T, 4> k0 = metal::vec<T, 4>(T(0)), k2 = metal::vec<T, 4>(T(0));
    if (src0 < -1) {
      const size_t r0 = size_t(-2 - src0);
      const ushort p0 = dsv41_ld_u16(ccodes + r0 * (D / 2) + kd / 2);
      const ushort p2 = dsv41_ld_u16(ccodes + r0 * (D / 2) + (kd + 16) / 2);
      if (MODE == 2) {
        half sc0, sc2;
        if (G == 16) {
          const ushort sp_b = dsv41_ld_u16(cscales + r0 * (D / 16) + (d0 + ks * 32) / 16);
          sc0 = dsv41_e4m3_half(sp_b & 255u);
          sc2 = dsv41_e4m3_half(sp_b >> 8);
        } else {
          sc0 = dsv41_e4m3_half(uint(cscales[r0 * (D / G) + kd / G]));
          sc2 = (G >= 32) ? sc0 : dsv41_e4m3_half(uint(cscales[r0 * (D / G) + (kd + 16) / G]));
        }
        const half4 h0 = dsv41_e2m1_half4(p0) * sc0;
        const half4 h2 = dsv41_e2m1_half4(p2) * sc2;
        k0 = metal::vec<T, 4>(static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]));
        k2 = metal::vec<T, 4>(static_cast<T>(h2[0]), static_cast<T>(h2[1]), static_cast<T>(h2[2]), static_cast<T>(h2[3]));
      } else {
        const float sc0 = scale_of(uint(cscales[r0 * (D / G) + kd / G]), MODE);
        const float sc2 = (G >= 32) ? sc0 : scale_of(uint(cscales[r0 * (D / G) + (kd + 16) / G]), MODE);
        const float4 f0 = float4(dsv41_e2m1_half4(p0)) * sc0;
        const float4 f2 = float4(dsv41_e2m1_half4(p2)) * sc2;
        k0 = metal::vec<T, 4>(static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]));
        k2 = metal::vec<T, 4>(static_cast<T>(f2[0]), static_cast<T>(f2[1]), static_cast<T>(f2[2]), static_cast<T>(f2[3]));
      }
    } else if (src0 >= 0) {
      const size_t k_off = size_t(src0) * D + kd;
      k0 = dsv41_ld4(keys + k_off);
      k2 = dsv41_ld4(keys + k_off + 16);
    }
    metal::vec<T, 4> k1 = metal::vec<T, 4>(T(0)), k3 = metal::vec<T, 4>(T(0));
    if (src1 < -1) {
      const size_t r1 = size_t(-2 - src1);
      const ushort p1 = dsv41_ld_u16(ccodes + r1 * (D / 2) + kd / 2);
      const ushort p3 = dsv41_ld_u16(ccodes + r1 * (D / 2) + (kd + 16) / 2);
      if (MODE == 2) {
        half sc1, sc3;
        if (G == 16) {
          const ushort sp_b = dsv41_ld_u16(cscales + r1 * (D / 16) + (d0 + ks * 32) / 16);
          sc1 = dsv41_e4m3_half(sp_b & 255u);
          sc3 = dsv41_e4m3_half(sp_b >> 8);
        } else {
          sc1 = dsv41_e4m3_half(uint(cscales[r1 * (D / G) + kd / G]));
          sc3 = (G >= 32) ? sc1 : dsv41_e4m3_half(uint(cscales[r1 * (D / G) + (kd + 16) / G]));
        }
        const half4 h1 = dsv41_e2m1_half4(p1) * sc1;
        const half4 h3 = dsv41_e2m1_half4(p3) * sc3;
        k1 = metal::vec<T, 4>(static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        k3 = metal::vec<T, 4>(static_cast<T>(h3[0]), static_cast<T>(h3[1]), static_cast<T>(h3[2]), static_cast<T>(h3[3]));
      } else {
        const float sc1 = scale_of(uint(cscales[r1 * (D / G) + kd / G]), MODE);
        const float sc3 = (G >= 32) ? sc1 : scale_of(uint(cscales[r1 * (D / G) + (kd + 16) / G]), MODE);
        const float4 f1 = float4(dsv41_e2m1_half4(p1)) * sc1;
        const float4 f3 = float4(dsv41_e2m1_half4(p3)) * sc3;
        k1 = metal::vec<T, 4>(static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        k3 = metal::vec<T, 4>(static_cast<T>(f3[0]), static_cast<T>(f3[1]), static_cast<T>(f3[2]), static_cast<T>(f3[3]));
      }
    } else if (src1 >= 0) {
      const size_t k_off = size_t(src1) * D + kd;
      k1 = dsv41_ld4(keys + k_off);
      k3 = dsv41_ld4(keys + k_off + 16);
    }
    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
  }
        const bool valid_key = (source_row(sub) != -1);
        {
      float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      sushi_nax_mma<16, 32>(s, kf[0], qt[qi]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
      *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      float a = 0.0f;
      if (NSG == 16) {
        const int g0 = rhalf * 8;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) a += sp[((g0 + g) * KT + sub) * SP_STRIDE + hh];
        a += metal::simd_shuffle_xor(a, ushort(16));
      } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
      }
      const float v_raw = a * scale;
      const float v = (valid_key && metal::isfinite(v_raw)) ? v_raw : -INFINITY;
      float tmax = v;
      for (int off = 8; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
      const float mn = metal::max(m[qi], tmax);
      const float corr = (m[qi] > -INFINITY) ? metal::exp2(m[qi] - mn) : 0.0f;
      const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
      const T hi = T(p);
      float psum = p;
      if (rhalf == 0) {
        t_ph[hh * PH_STRIDE + sub] = hi;
        t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
      }
      for (int off = 8; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
      lsum[qi] = lsum[qi] * corr + psum;
      m[qi] = mn;
      if (rhalf == 0 && sub == 0) cr[hh] = corr;
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
      #pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f) {
        o[qi][f * 8 + 0] *= cr0; o[qi][f * 8 + 1] *= cr0; o[qi][f * 8 + 2] *= cr0; o[qi][f * 8 + 3] *= cr0;
        o[qi][f * 8 + 4] *= cr1; o[qi][f * 8 + 5] *= cr1; o[qi][f * 8 + 6] *= cr1; o[qi][f * 8 + 7] *= cr1;
      }
      const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
      const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
      const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
      const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
      sushi_nax_mma<32, 16>(o[qi], al, kf[0]);
      sushi_nax_mma<32, 16>(o[qi], ah, kf[0]);
        }
      }
    }
  }
}
// Epilogue: normalize by sink-seeded `lsum`, apply per-query inverse tail RoPE & optional FP8 QAT, store strided.
if (rhalf == 0 && sub == 0) {
  #pragma clang loop unroll(full)
  for (int qi = 0; qi < QB; ++qi) rl[qi][hh] = (lsum[qi] > 0.0f) ? (1.0f / lsum[qi]) : 0.0f;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int cc0 = sushi_nax_c(lane, 0);
#pragma clang loop unroll(full)
for (int qi = 0; qi < QB; ++qi) {
  if (qi >= qb_act) break;
  const int ql = q0 + qi;
  const int q_pos = p0 + ql;
  #pragma clang loop unroll(full)
  for (int hs = 0; hs < 2; ++hs) {
    const int row = sushi_nax_r(lane, hs * 4);
    const float inv = rl[qi][row];
    const int head = h0 + row;
    float v[2][4];
    #pragma clang loop unroll(full)
    for (int f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[qi][f * 8 + hs * 4 + j] * inv, OT_DT);
      #pragma clang loop unroll(full)
      for (int p = 0; p < 2; ++p) {
        const int c = d0 + f * 16 + cc0 + p * 2;
        if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], q_pos, freqs[(c - (D - RD)) / 2], OT_DT);
      }
    }
    if (QAT) {
      float amax = 0.0f;
      #pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
      const float sc = qat_scale<0>(amax);
      #pragma clang loop unroll(full)
      for (int f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(qat_round<0>(v[f][j], sc), OT_DT);
    }
    const size_t dst_off = dsv41_head_at(meta[7] + ql, head, H, meta[1], OG) * D + d0 + cc0;
    #pragma clang loop unroll(full)
    for (int f = 0; f < 2; ++f) {
      sushi_fc_st4(out, dst_off + f * 16, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
    }
  }
}