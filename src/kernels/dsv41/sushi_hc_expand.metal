#pragma clang fp contract(off)
const int d = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
const int D = x_shape[2];
if (d >= D) return;
const size_t xo = size_t(l) * HC * D + d;
float xv[HC];
for (int j = 0; j < HC; ++j) xv[j] = as_type<float>(as_type<uint>(sushi_fc_ld(x, xo + size_t(j) * D, T_DT)) & 0xFFFFE000u);
const float yv = sushi_fc_ld(y, size_t(l) * D + d, T_DT);
const int k0 = COPY ? int(thread_position_in_grid.z) : 0, k1 = COPY ? k0 + 1 : HC;
for (int k = k0; k < k1; ++k) {
  float p[HC];
  for (int j = 0; j < HC; ++j) p[j] = as_type<float>(as_type<uint>(comb[l * HC * HC + j * HC + k]) & 0xFFFFE000u) * xv[j];
  sushi_fc_st(out, xo + size_t(k) * D, post[l * HC + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])), T_DT);
}