#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (QK == 0 && i >= threads_per_grid.x) return;const int c = i % D, row = i / ROW;
const int head = D - RD;
float r = sushi_fc_ld(x, i, T_DT);
if (c >= head) {
  const int p = (c - head) / 2;
  const size_t b = i - (c - head) % 2;
  const float x1 = sushi_fc_ld(x, b, T_DT), x2 = sushi_fc_ld(x, b + 1, T_DT);
  const float theta = float(pos[row]) * freqs[p];
  const float cs = metal::precise::cos(theta), sn = (INV ? -1.0f : 1.0f) * metal::precise::sin(theta);
  r = sushi_fc_round((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, T_DT);
}
if (QK != 0) {
  float amax = metal::abs(r);
  for (ushort m = (QK == 3 ? 8 : 16); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
  r = qat_round_m(r, qat_scale_m(amax, QK - 1), QK - 1);
}
sushi_fc_st(out, i, sushi_fc_round(r, T_DT), OT_DT);