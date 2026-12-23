#pragma clang fp contract(off)
const uint w = uint(codes_shape[1]);
const uint per_row = w / 8u;
const uint n = uint(topk_shape[0]) * uint(topk_shape[1]);
const uint i = thread_position_in_grid.x;
if (i >= n * per_row) return;
const uint r = i / per_row, q = i - r * per_row;
const int t = topk[r];
const bool valid = uint(t) < uint(codes_shape[0]);
if (q == 0u) ids[r] = valid ? int(r) : -1;
const uint c0 = q * 8u;
const float s = valid ? float(scales[uint(t) * (w / uint(G)) + c0 / uint(G)]) : 0.0f;
const size_t dst = size_t(r) * w + c0;
for (uint j = 0u; j < 8u; ++j) {
  const float v = valid ? float(as_type<char>(codes[uint(t) * w + c0 + j])) : 0.0f;
  sushi_fc_st(y, dst + j, v * s, T_DT);
}
