const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const int h = threadgroup_position_in_grid.y, i = threadgroup_position_in_grid.z;
const int H = pm_shape[1], S = pm_shape[2];
const size_t base = (size_t(i) * H + h) * S;
const int c0 = int(tid) * 2;
const float sk_raw = sushi_fc_ld(sink, h, ST_DT);
const bool sk_fin = metal::isfinite(sk_raw);
const float sk = sk_fin ? sk_raw : -INFINITY;
float total;
float2 o2 = float2(0.0f);
if (S <= 32) {
  const float lj = int(lane) < S ? pl[base + lane] : 0.0f;
  const float pmj = int(lane) < S ? pm[base + lane] : -INFINITY;
  const bool live = int(lane) < S && (lj > 0.0f) && metal::isfinite(pmj);
  const float pj = live ? pmj : -INFINITY;
  const float M = metal::max(sk, metal::simd_max(pj));
  const bool m_fin = metal::isfinite(M);
  const float wj = (live && m_fin) ? metal::precise::exp(pj - M) : 0.0f;
  const float ljwj = (wj > 0.0f) ? (lj * wj) : 0.0f;
  total = (sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f;
  auto add_split = [&](int j) {
    const float w = metal::simd_shuffle(wj, ushort(j));
    total += metal::simd_shuffle(ljwj, ushort(j));
    if (w > 0.0f && ((D >= 64 && (D & 63) == 0) || c0 < D)) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
  };
  if (S == 16) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) add_split(j);
  } else {
    for (int j = 0; j < S; ++j) add_split(j);
  }
} else {
  float M = sk;
  for (int j = 0; j < S; ++j) {
    const float lj = pl[base + j];
    const float pmj = pm[base + j];
    if (lj > 0.0f && metal::isfinite(pmj)) M = metal::max(M, pmj);
  }
  const bool m_fin = metal::isfinite(M);
  total = (sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f;
  for (int j = 0; j < S; ++j) {
    const float lj = pl[base + j];
    const float pmj = pm[base + j];
    if (!(lj > 0.0f) || !metal::isfinite(pmj)) continue;
    const float w = m_fin ? metal::precise::exp(pmj - M) : 0.0f;
    if (w > 0.0f) {
      total += lj * w;
      if (c0 < D) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
    }
  }
}
if (c0 >= D) return;
float v0 = sushi_fc_round((total > 0.0f) ? (o2.x / total) : 0.0f, OT_DT);
float v1 = sushi_fc_round((total > 0.0f) ? (o2.y / total) : 0.0f, OT_DT);
if (RD > 0 && c0 >= D - RD) {
  #pragma clang fp contract(off)
  const float theta = float(meta[0] + i) * freqs[(c0 - (D - RD)) / 2];
  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
  const float x1 = v0, x2 = v1;
  v0 = sushi_fc_round(x1 * cs - x2 * sn, OT_DT);
  v1 = sushi_fc_round(x1 * sn + x2 * cs, OT_DT);
}
if (QAT != 0) {
  #pragma clang fp contract(off)
  #pragma clang fp reassociate(off)
  float amax = metal::max(metal::fabs(v0), metal::fabs(v1));
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
  const float s = qat_scale<0>(amax);
  v0 = sushi_fc_round(qat_round<0>(v0, s), OT_DT);
  v1 = sushi_fc_round(qat_round<0>(v1, s), OT_DT);
}
dsv41_fc_st2(out, dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + c0, v0, v1, OT_DT);