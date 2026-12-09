inline void dsv41_rope_pair_fc(thread float& a, thread float& b, int pos, float freq, int ot_dt) {
  #pragma clang fp contract(off)
  const float theta = float(pos) * freq;
  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
  const float x1 = a, x2 = b;
  a = sushi_fc_round(x1 * cs - x2 * sn, ot_dt);
  b = sushi_fc_round(x1 * sn + x2 * cs, ot_dt);
}
