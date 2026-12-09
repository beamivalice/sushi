const uint lane = thread_index_in_simdgroup;
const uint n0 = thread_position_in_grid.y * RPS, e = thread_position_in_grid.z;
float a[2 * RPS];
size_t rows[RPS];
if (e < TOPK) {
  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
  dsv41_dots_fc<RPS, 2, true>(gw, gs, uw, us, rows, x, 0, T_DT, K, lane, a);
} else {
  for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
  dsv41_dots_fc<RPS, 2, false>(sgw, sgs, suw, sus, rows, x, 0, T_DT, K, lane, a);
}
const float wt = e < TOPK ? wts[e] : 1.0f;
if (lane == 0) for (int r = 0; r < RPS; ++r) {
  float g = sushi_fc_round(a[r], T_DT), u = sushi_fc_round(a[RPS + r], T_DT);
  if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); u = metal::clamp(u, -lim[0], lim[0]); }
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
  sushi_fc_st(out, size_t(e) * N + n0 + r, (g * (g < 0.0f ? y : 1.0f - y)) * u * wt, T_DT);
}