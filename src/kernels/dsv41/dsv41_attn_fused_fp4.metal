const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
const int H = q_shape[1];
const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
const int DS = D / NSG, DT = DS / 8, KT_STRIDE = D;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
#else
constexpr int D_CAP = D, DT_CAP = DT;
#endif
const int d0 = int(sg) * DS;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
threadgroup T kt[KT * D_CAP];
threadgroup float sp[NSG * HB * KT];
threadgroup T ph[HB * KT], pl[HB * KT];
threadgroup float cr[HB], rl[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT);
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0];
metal::simdgroup_matrix<T, 8, 8> qf[RT][DT_CAP];
metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_load(qf[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D);
    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }threadgroup int rsrc[KT];
for (int t0 = 0; t0 < total; t0 += KT) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (tid < KT) {
    const int t = t0 + int(tid);
    int src = -1;
    if (t < nw) src = c0 + t;
    else if (t < total) { const int c = topk[size_t(l) * K + t - nw]; if (c >= 0 && c < nc) src = -2 - c; }
    rsrc[tid] = src;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  bool any = false;
  for (int j = 0; j < KT; ++j) any = any || rsrc[j] != -1;
  if (!any) continue;
  auto source_row = [&](int j) { return rsrc[j]; };  for (int i = int(tid); i < KT * (D / 8); i += NT) {
    const int j = i / (D / 8), cc = i % (D / 8), src = source_row(j);
    if (src < -1) {
      const size_t row = size_t(-2 - src);
      const uint packed = ((const device uint*)(ccodes + row * (D / 2)))[cc];
      const float s = scale_of(uint(cscales[row * (D / G) + cc * 8 / G]), MODE);
      metal::vec<T, 4> lo, hi;
      #pragma clang loop unroll(full)
      for (int e = 0; e < 4; ++e) {
        const uint c0 = (packed >> (e * 4)) & 15u;
        const float v0 = E2M1[c0 & 7u] * s;
        lo[e] = static_cast<T>((c0 & 8u) ? -v0 : v0);
        const uint c1 = (packed >> ((e + 4) * 4)) & 15u;
        const float v1 = E2M1[c1 & 7u] * s;
        hi[e] = static_cast<T>((c1 & 8u) ? -v1 : v1);
      }
      threadgroup metal::vec<T, 4>* dst4 = (threadgroup metal::vec<T, 4>*)(kt + j * KT_STRIDE + cc * 8);
      dst4[0] = lo;
      dst4[1] = hi;
    } else {
      metal::uint4 v = metal::uint4(0);
      if (src >= 0) v = ((const device metal::uint4*)(keys + size_t(src) * D))[cc];
      ((threadgroup metal::uint4*)(kt + j * KT_STRIDE))[cc] = v;
    }
  }  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  metal::simdgroup_matrix<float, 8, 8> s[RT][KC];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) s[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_matrix<T, 8, 8> b[KC];
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) metal::simdgroup_load(b[c], kt + c * 8 * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r)
      #pragma clang loop unroll(full)
      for (int c = 0; c < KC; ++c) metal::simdgroup_multiply_accumulate(s[r][c], qf[r][d], b[c], s[r][c]);
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) metal::simdgroup_store(s[r][c], sp + (int(sg) * HB + r * 8) * KT + c * 8, KT);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float sv[NJ], tmax = -INFINITY;
  for (int jj = 0; jj < NJ; ++jj) {
    const int j = sub + jj * TPH;
    float v = -INFINITY;
    if (source_row(j) != -1) {
      float a = 0.0f;
      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + j];
      v = a * scale;
      if (!metal::isfinite(v)) v = -INFINITY;
    }
    sv[jj] = v;
    tmax = metal::max(tmax, v);
  }
  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::precise::exp(m - mn) : 0.0f;
  float psum = 0.0f;
  for (int jj = 0; jj < NJ; ++jj) {
    const int j = sub + jj * TPH;
    const float p = (sv[jj] > -INFINITY) ? metal::precise::exp(sv[jj] - mn) : 0.0f;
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
  for (int r = 0; r < RT; ++r) {
    const float c = cr[r * 8 + fm];
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      o[r][d].thread_elements()[0] *= c;
      o[r][d].thread_elements()[1] *= c;
    }
  }
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    metal::simdgroup_matrix<T, 8, 8> a_hi[RT], a_lo[RT];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) {
      metal::simdgroup_load(a_hi[r], ph + r * 8 * KT + c * 8, KT);
      metal::simdgroup_load(a_lo[r], pl + r * 8 * KT + c * 8, KT);
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      metal::simdgroup_matrix<T, 8, 8> v;
      metal::simdgroup_load(v, kt + c * 8 * D + d0 + d * 8, D);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) {
        metal::simdgroup_multiply_accumulate(o[r][d], a_lo[r], v, o[r][d]);
        metal::simdgroup_multiply_accumulate(o[r][d], a_hi[r], v, o[r][d]);
      }
    }
  }
}
if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r) {
  const float inv = rl[r * 8 + fm];
  const int head = h0 + r * 8 + fm;
  if (EPI) {
    float v[DT_CAP][2];
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      const auto e = o[r][d].thread_elements();
      v[d][0] = sushi_fc_round(e[0] * inv, OT_DT);
      v[d][1] = sushi_fc_round(e[1] * inv, OT_DT);
      const int c = d0 + d * 8 + fn;
      if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[d][0], v[d][1], meta[4] + l, freqs[(c - (D - RD)) / 2], OT_DT);
    }
    if (QAT) {
      #pragma clang loop unroll(full)
      for (int g = 0; g < DT_CAP / 4; ++g) {
        if (g >= DT / 4) break;
        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        const float sc = qat_scale<0>(amax);
        #pragma clang loop unroll(full)
        for (int d = g * 4; d < g * 4 + 4; ++d) {
          v[d][0] = sushi_fc_round(qat_round<0>(v[d][0], sc), OT_DT);
          v[d][1] = sushi_fc_round(qat_round<0>(v[d][1], sc), OT_DT);
        }
      }
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      const int flat = head * D + d0 + d * 8 + fn;
      const size_t dst_off = (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
      sushi_fc_st(out, dst_off, v[d][0], OT_DT);
      sushi_fc_st(out, dst_off + 1, v[d][1], OT_DT);
    }
  } else {
    const size_t dst_off = (size_t(l) * H + head) * D + d0 + fn;
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      const auto e = o[r][d].thread_elements();
      sushi_fc_st(out, dst_off + d * 8, e[0] * inv, OT_DT);
      sushi_fc_st(out, dst_off + d * 8 + 1, e[1] * inv, OT_DT);
    }
  }
}