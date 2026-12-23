const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
const int H = q_shape[1];
const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH, SP_STRIDE = HB + 4;
const int DS = D / NSG, DT = DS / 8;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
#else
constexpr int D_CAP = D, DT_CAP = DT;
#endif
const int d0 = int(sg) * DS;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
alignas(16) threadgroup float sp[NSG * KT * SP_STRIDE];
alignas(16) threadgroup float pf[HB * KT];
threadgroup float cr[HB], rl[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0] * LOG2E;
metal::simdgroup_matrix<T, 8, 8> qt[RT][DT_CAP];
metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_load(qt[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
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
  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int src = source_row(c * 8 + fm);
    if (src < -1) {
      const size_t row = size_t(-2 - src);
#ifdef DSV41_SYM_I8
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        const int ch = d0 + d * 8 + fn;
        const float sc = float(cscales[row * (D / G) + ch / G]);
        kv[c][d].thread_elements()[0] = T(float(as_type<char>(ccodes[row * D + ch])) * sc);
        kv[c][d].thread_elements()[1] = T(float(as_type<char>(ccodes[row * D + ch + 1])) * sc);
      }
#else
      const device uint8_t* code_row = ccodes + row * (D / 2);
      const device uint8_t* scale_row = cscales + row * (D / G);
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        const int ch = d0 + d * 8 + fn;
        const uint b = uint(code_row[ch / 2]);
        const float sc = scale_of(uint(scale_row[ch / G]), MODE);
        const uint c0n = b & 15u, c1n = b >> 4;
        const float v0 = E2M1[c0n & 7u] * sc;
        const float v1 = E2M1[c1n & 7u] * sc;
        kv[c][d].thread_elements()[0] = static_cast<T>((c0n & 8u) ? -v0 : v0);
        kv[c][d].thread_elements()[1] = static_cast<T>((c1n & 8u) ? -v1 : v1);
      }
#endif
    } else {
      const device T* rp = (src >= 0) ? (keys + size_t(src) * D + d0) : nullptr;
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
        kv[c][d].thread_elements()[0] = pair[0];
        kv[c][d].thread_elements()[1] = pair[1];
      }
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
    }
  }
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c)
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) {
      const auto e = s[c][r].thread_elements();
      *(threadgroup float2*)(sp + (int(sg) * KT + c * 8 + fm) * SP_STRIDE + r * 8 + fn) = float2(e[0], e[1]);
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
  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
  float psum = 0.0f;
  #pragma clang loop unroll(full)
  for (int jj = 0; jj < NJ; ++jj) {
    const int j = sub + jj * TPH;
    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    psum += p;
    pf[hh * KT + j] = p;
  }
  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
  lsum = lsum * corr + psum;
  m = mn;
  if (sub == 0) cr[hh] = corr;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r) {
    const float c = cr[r * 8 + fm];
    if (metal::simd_any(c != 1.0f)) {
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        o[r][d].thread_elements()[0] *= c;
        o[r][d].thread_elements()[1] *= c;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    metal::simdgroup_matrix<float, 8, 8> af[RT];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) metal::simdgroup_load(af[r], pf + r * 8 * KT + c * 8, KT);
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      metal::simdgroup_matrix<float, 8, 8> vf;
      vf.thread_elements()[0] = float(kv[c][d].thread_elements()[0]);
      vf.thread_elements()[1] = float(kv[c][d].thread_elements()[1]);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(o[r][d], af[r], vf, o[r][d]);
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
        float sc, inv_sc;
        dsv41_qat_scale0_pair(amax, sc, inv_sc);
        #pragma clang loop unroll(full)
        for (int d = g * 4; d < g * 4 + 4; d += 2) {
          const float4 q4 = dsv41_qat_round0_f4(float4(v[d][0], v[d][1], v[d + 1][0], v[d + 1][1]), sc, inv_sc);
          v[d][0] = sushi_fc_round(q4[0], OT_DT);
          v[d][1] = sushi_fc_round(q4[1], OT_DT);
          v[d + 1][0] = sushi_fc_round(q4[2], OT_DT);
          v[d + 1][1] = sushi_fc_round(q4[3], OT_DT);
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