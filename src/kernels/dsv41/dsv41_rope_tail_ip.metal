#pragma clang fp contract(off)
const uint rows = uint(meta[0]);
const int H = meta[1];
const uint p_idx = thread_position_in_grid.x;const int HALF_RD = RD / 2;
const int HEAD = D - RD;
const uint total_p = uint(rows) * uint(H * HALF_RD);
if (p_idx < total_p) {
  const uint row = p_idx / uint(H * HALF_RD);
  const uint rem = p_idx - row * uint(H * HALF_RD);
  const uint h = rem / uint(HALF_RD);
  const uint p = rem - h * uint(HALF_RD);
  const size_t off = (size_t(row) * uint(H) + h) * uint(D) + uint(HEAD) + p * 2u;
  const float x1 = sushi_fc_ld(qout, off, T_DT), x2 = sushi_fc_ld(qout, off + 1, T_DT);
  const float theta = float(pos[row]) * freqs[p];
  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
  sushi_fc_st(qout, off, x1 * cs - x2 * sn, T_DT);
  sushi_fc_st(qout, off + 1, x1 * sn + x2 * cs, T_DT);
}