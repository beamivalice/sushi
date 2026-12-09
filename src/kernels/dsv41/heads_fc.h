template <typename P>
inline float dsv41_unrope_fc(float v, int d, int pos, P freqs, int RD, int D, int ot_dt) {
  #pragma clang fp contract(off)
  const float pv = metal::simd_shuffle_xor(v, ushort(1));
  if (RD == 0 || d < D - RD) return v;
  const bool even = (d - (D - RD)) % 2 == 0;
  const float x1 = even ? v : pv, x2 = even ? pv : v;
  const float theta = float(pos) * freqs[(d - (D - RD)) / 2];
  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
  return sushi_fc_round(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, ot_dt);
}
inline float dsv41_fp8_store_fc(float v, int ot_dt) {
  #pragma clang fp contract(off)
  #pragma clang fp reassociate(off)
  const float s = qat_scale<0>(metal::simd_max(metal::fabs(v)));
  return sushi_fc_round(qat_round<0>(v, s), ot_dt);
}
