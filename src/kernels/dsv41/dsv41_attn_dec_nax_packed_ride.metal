if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
#pragma clang fp contract(off)
  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
  const int l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const int hc_mix = (2 + HC) * HC;
threadgroup float t_zr[64];
if (z_shape[1] == (hc_mix + 1) * (HC + 1)) {
  const device float* zp = z + size_t(l) * size_t(z_shape[1]);
  const device float* sp_row = zp + hc_mix * (HC + 1);
  float sq = 0.0f;
  for (int i = 0; i < HC; ++i) sq += sp_row[i];
  const float inv_rms = metal::precise::rsqrt(sq * sp_row[HC] + eps[0]);
  for (int m = int(lane); m < hc_mix; m += 32) {
    const device float* mp = zp + m * (HC + 1);
    float a = 0.0f;
    for (int i = 0; i < HC; ++i) a += mp[i];
    t_zr[m] = a * inv_rms + mp[HC];
  }
} else {
  const device float* zp = z + size_t(l) * hc_mix;
  for (int m = int(lane); m < hc_mix; m += 32) t_zr[m] = zp[m];
}
metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
const threadgroup float* zr = t_zr;
#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
const float e = eps[1];
if (lane < HC) {
  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
}
const bool act = lane < HC * HC;
const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
float v = zr[2 * HC + a * HC + b];
float mx = metal::simd_shuffle(v, a * HC);
for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
v = metal::precise::exp(v - mx);
float sm = 0.0f;
for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
v = v / sm + e;
for (int t = 0; t < 2 * ITERS - 1; ++t) {
  const bool rows = t % 2 == 1;
  sm = 0.0f;
  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
  v = v / (sm + e);
}
if (act) HC_SPLIT_COMB(lane, v);  return;
}
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
const int H = q_shape[1];
const int pos = p0 + l;
const int lo = metal::max(0, pos - window + 1);
const int nw = pos - lo + 1;
const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
const int S = int(threadgroups_per_grid.z), sp_idx = threadgroup_position_in_grid.z;
const int chunk = (nw + Ki + S - 1) / S;
const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
const auto keys = ring;
constexpr int NT = NSG * 32, TPH = NT / HB, SP_STRIDE = HB + 4, PH_STRIDE = KT + 4;
const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
#ifdef SUSHI_METALLIB
constexpr int QS_CAP = 2, OF_CAP = 4;
#else
constexpr int QS_CAP = QS, OF_CAP = OF;
#endif
const int d0 = int(sg) * DS;
threadgroup float sp[NSG * KT * SP_STRIDE];
threadgroup T t_ph[HB * PH_STRIDE], t_pl[HB * PH_STRIDE];
threadgroup float cr[HB];
threadgroup float rl[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float INV_LOG2E = 0.6931471805599453f;
const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0] * LOG2E;
T qt[QS_CAP][16];
float o[OF_CAP * 8];
#pragma clang loop unroll(full)
for (int ks = 0; ks < QS_CAP; ++ks) {
  if (ks >= QS) break;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0 + sushi_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
}
#pragma clang loop unroll(full)
for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
  const int t = t0 + int(lane % KT);
  int row_source = -1;
  if (t < t_hi) {
    if (t < nw) row_source = (lo + t) % cap;
    else {
      const int c = topk[size_t(l) * K + t - nw];
      if (c >= 0 && c < nc) row_source = -2 - c;
    }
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
  float s[8];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
  #pragma clang loop unroll(full)
  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; sushi_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float v = -INFINITY;
  if (source_row(sub) != -1) {
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
    v = a * scale;
    if (!metal::isfinite(v)) v = -INFINITY;
  }
  float tmax = v;
  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
  const float mn = metal::max(m, tmax);
  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
  const T hi = T(p);
  float psum = p;
  t_ph[hh * PH_STRIDE + sub] = hi;
  t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
  lsum = lsum * corr + psum;
  m = mn;
  if (sub == 0) cr[hh] = corr;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
  #pragma clang loop unroll(full)
  for (int f = 0; f < OF_CAP; ++f) {
    if (f >= OF) break;
    o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
    o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
  }
  const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
  const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
  const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
  const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
  const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
  const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
  #pragma clang loop unroll(full)
  for (int g = 0; g < QS_CAP; ++g) {
    if (g >= QS) break;
    sushi_nax_mma<32, 16>(o + g * 16, al, kf[g]);
    sushi_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
  }
}
if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int cc0 = sushi_nax_c(lane, 0);
#pragma clang loop unroll(full)
for (int hs = 0; hs < 2; ++hs) {
  const int row = sushi_nax_r(lane, hs * 4);
  const float inv = rl[row];
  const int head = h0 + row;
  float v[OF_CAP][4];
  #pragma clang loop unroll(full)
  for (int f = 0; f < OF_CAP; ++f) {
    if (f >= OF) break;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[f * 8 + hs * 4 + j] * inv, OT_DT);
    #pragma clang loop unroll(full)
    for (int p = 0; p < 2; ++p) {
      const int c = d0 + f * 16 + cc0 + p * 2;
      if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2], OT_DT);
    }
  }
  if (QAT) {
    #pragma clang loop unroll(full)
    for (int g = 0; g < OF_CAP / 2; ++g) {
      if (g >= OF / 2) break;
      float amax = 0.0f;
      #pragma clang loop unroll(full)
      for (int f = g * 2; f < g * 2 + 2; ++f)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
      const float sc = qat_scale<0>(amax);
      #pragma clang loop unroll(full)
      for (int f = g * 2; f < g * 2 + 2; ++f)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(qat_round<0>(v[f][j], sc), OT_DT);
    }
  }
  const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;
  #pragma clang loop unroll(full)
  for (int f = 0; f < OF_CAP; ++f) {
    if (f >= OF) break;
    sushi_fc_st4(out, dst_off + f * 16, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
  }
}