#pragma clang fp contract(off)
const uint hw = uint(codes_shape[1]);
const uint w = hw * 2u;
const uint per_row = hw / 4u;
const uint n = uint(topk_shape[0]) * uint(topk_shape[1]);
const uint i = thread_position_in_grid.x;
if (i >= n * per_row) return;
const uint r = i / per_row, q = i - r * per_row;
const int t = topk[r];
if (q == 0u) ids[r] = t >= 0 ? int(r) : t;
const uint src = uint(max(t, 0));
const uint c0 = q * 8u;
const float s = scale_of(uint(scales[src * (w / uint(G)) + c0 / uint(G)]), MODE);
const device uchar* cp = codes + src * hw + q * 4u;
const size_t y_base = size_t(r) * w + c0;
for (uint j = 0; j < 4u; ++j) {
  const uint byte = uint(cp[j]);
  const float lo = E2M1[byte & 7u] * s, hi = E2M1[(byte >> 4) & 7u] * s;
  sushi_fc_st(y, y_base + 2u * j, (byte & 8u) ? -lo : lo, T_DT);
  sushi_fc_st(y, y_base + 2u * j + 1u, (byte & 128u) ? -hi : hi, T_DT);
}