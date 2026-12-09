const uint lane = thread_index_in_simdgroup;
const uint n0 = thread_position_in_grid.y * RPS;
float tot[RPS], a[RPS];
size_t rows[RPS];
for (int r = 0; r < RPS; ++r) tot[r] = 0.0f;
for (int e = 0; e < TOPK; ++e) {
  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
  dsv41_dots_fc<RPS, 1, true>(dw, ds, dw, ds, rows, x, size_t(e) * K, T_DT, K, lane, a);
  for (int r = 0; r < RPS; ++r) tot[r] += sushi_fc_round(a[r], T_DT);
}
for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
dsv41_dots_fc<RPS, 1, false>(sdw, sds, sdw, sds, rows, x, size_t(TOPK) * K, T_DT, K, lane, a);
if (lane == 0) for (int r = 0; r < RPS; ++r) {
  const uint d = n0 + r;
  const float y = sushi_fc_round(tot[r] + sushi_fc_round(a[r], T_DT), T_DT);
  for (int i = 0; i < HC; ++i) {
    float acc = 0.0f;
    for (int j = 0; j < HC; ++j) acc = metal::fma(comb[j * HC + i], sushi_fc_ld(res, size_t(j) * N + d, T_DT), acc);
    sushi_fc_st(out, size_t(i) * N + d, metal::fma(post[i], y, acc), T_DT);
  }
}