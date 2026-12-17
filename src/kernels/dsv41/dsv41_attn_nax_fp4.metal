const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
const int H = q_shape[1];
const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
constexpr int HBLK = HB / 16, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH, SP_STRIDE = HB + 4;
const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
#ifdef SUSHI_METALLIB
constexpr int QS_CAP = 2, OF_CAP = 4;
#else
constexpr int QS_CAP = QS, OF_CAP = OF;
#endif
const int d0 = int(sg) * DS;
threadgroup float sp[NSG * KT * SP_STRIDE];
threadgroup T ph[HB * KT], pl[HB * KT];
threadgroup float cr[HB], rl[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0] * LOG2E;
T qt[HBLK][QS_CAP][16];
float o[HBLK][OF_CAP * 8];
#pragma clang loop unroll(full)
for (int hb = 0; hb < HBLK; ++hb) {
  #pragma clang loop unroll(full)
  for (int ks = 0; ks < QS_CAP; ++ks) {
    if (ks >= QS) break;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) qt[hb][ks][i] = q[(size_t(l) * H + h0 + hb * 16 + sushi_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[hb][i] = 0.0f; }
}
const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
for (int t0 = 0; t0 < total; t0 += KT) {
  const int t = t0 + int(lane % KT);
  int row_source = -1;
  if (t < nw) row_source = c0 + t;
  else if (t < total) {
    const int c = topk[size_t(l) * K + t - nw];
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
  float s[HBLK][8];
  #pragma clang loop unroll(full)
  for (int hb = 0; hb < HBLK; ++hb)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) s[hb][i] = 0.0f;
  #pragma clang loop unroll(full)
  for (int ks = 0; ks < QS_CAP; ++ks) {
    if (ks >= QS) break;
    #pragma clang loop unroll(full)
    for (int hb = 0; hb < HBLK; ++hb) sushi_nax_mma<16, 32>(s[hb], kf[ks], qt[hb][ks]);
  }
  #pragma clang loop unroll(full)
  for (int hb = 0; hb < HBLK; ++hb) {
    *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + hb * 16 + int(nc0)) = float4(s[hb][0], s[hb][1], s[hb][2], s[hb][3]);
    *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + hb * 16 + int(nc0)) = float4(s[hb][4], s[hb][5], s[hb][6], s[hb][7]);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float sv[NJ], tmax = -INFINITY;
  #pragma clang loop unroll(full)
  for (int jj = 0; jj < NJ; ++jj) {
    const int j = sub + jj * TPH;
    float v = -INFINITY;
    if (source_row(j) != -1) {
      float a = 0.0f;
      #pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) a += sp[(g * KT + j) * SP_STRIDE + hh];
      v = a * scale;
      if (!metal::isfinite(v)) v = -INFINITY;
    }
    sv[jj] = v;
    tmax = metal::max(tmax, v);
  }
  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
  const float mn = metal::max(m, tmax);
  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
  float psum = 0.0f;
  #pragma clang loop unroll(full)
  for (int jj = 0; jj < NJ; ++jj) {
    const int j = sub + jj * TPH;
    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    const T hi = T(p);
    psum += p;
    ph[hh * KT + j] = hi;
    pl[hh * KT + j] = T(p - float(hi));
  }
  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
  lsum = lsum * corr + psum;
  m = mn;
  if (sub == 0) cr[hh] = corr;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int hb = 0; hb < HBLK; ++hb) {
    const float cr0 = cr[hb * 16 + int(nr0)], cr1 = cr[hb * 16 + int(nr0) + 8];
    if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
      #pragma clang loop unroll(full)
      for (int f = 0; f < OF_CAP; ++f) {
        if (f >= OF) break;
        o[hb][f * 8 + 0] *= cr0; o[hb][f * 8 + 1] *= cr0; o[hb][f * 8 + 2] *= cr0; o[hb][f * 8 + 3] *= cr0;
        o[hb][f * 8 + 4] *= cr1; o[hb][f * 8 + 5] *= cr1; o[hb][f * 8 + 6] *= cr1; o[hb][f * 8 + 7] *= cr1;
      }
    }
    const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(ph + (hb * 16 + int(nr0)) * KT + int(nc0));
    const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(ph + (hb * 16 + int(nr0) + 8) * KT + int(nc0));
    const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(pl + (hb * 16 + int(nr0)) * KT + int(nc0));
    const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(pl + (hb * 16 + int(nr0) + 8) * KT + int(nc0));
    const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
    const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
    #pragma clang loop unroll(full)
    for (int g = 0; g < QS_CAP; ++g) {
      if (g >= QS) break;
      sushi_nax_mma<32, 16>(o[hb] + g * 16, al, kf[g]);
      sushi_nax_mma<32, 16>(o[hb] + g * 16, ah, kf[g]);
    }
  }
}
if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int cc0 = sushi_nax_c(lane, 0);
#pragma clang loop unroll(full)
for (int hb = 0; hb < HBLK; ++hb) {
  #pragma clang loop unroll(full)
  for (int hs = 0; hs < 2; ++hs) {
    const int row = hb * 16 + sushi_nax_r(lane, hs * 4);
    const float inv = rl[row];
    const int head = h0 + row;
    if (EPI) {
      float v[OF_CAP][4];
      #pragma clang loop unroll(full)
      for (int f = 0; f < OF_CAP; ++f) {
        if (f >= OF) break;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) v[f][j] = sushi_fc_round(o[hb][f * 8 + hs * 4 + j] * inv, OT_DT);
        #pragma clang loop unroll(full)
        for (int p = 0; p < 2; ++p) {
          const int c = d0 + f * 16 + cc0 + p * 2;
          if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[f][p * 2], v[f][p * 2 + 1], meta[4] + l, freqs[(c - (D - RD)) / 2], OT_DT);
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
      #pragma clang loop unroll(full)
      for (int f = 0; f < OF_CAP; ++f) {
        if (f >= OF) break;
        const int flat = head * D + d0 + f * 16 + cc0;
        const size_t dst_off = (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
        sushi_fc_st4(out, dst_off, float4(v[f][0], v[f][1], v[f][2], v[f][3]), OT_DT);
      }
    } else {
      const size_t dst_off = (size_t(l) * H + head) * D + d0 + cc0;
      #pragma clang loop unroll(full)
      for (int f = 0; f < OF_CAP; ++f) {
        if (f >= OF) break;
        sushi_fc_st4(out, dst_off + f * 16, float4(
          o[hb][f * 8 + hs * 4 + 0] * inv, o[hb][f * 8 + hs * 4 + 1] * inv,
          o[hb][f * 8 + hs * 4 + 2] * inv, o[hb][f * 8 + hs * 4 + 3] * inv), OT_DT);
      }
    }
  }
}