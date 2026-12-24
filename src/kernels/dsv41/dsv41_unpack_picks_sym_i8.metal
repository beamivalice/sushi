#pragma clang fp contract(off)
const size_t w = size_t(codes_shape[1]);
const size_t per_row = w / 8u;
const size_t n = size_t(topk_shape[0]) * size_t(topk_shape[1]);
const size_t i = size_t(thread_position_in_grid.x);
if (i >= n * per_row) return;
const size_t r = i / per_row, q = i - r * per_row;
const int t = topk[r];
const bool valid = uint(t) < uint(codes_shape[0]);
if (q == 0u) ids[r] = valid ? int(r) : -1;
const size_t c0 = q * 8u;
const size_t src_row = size_t(uint(t));
const float s = valid ? float(scales[src_row * (w / size_t(G)) + c0 / size_t(G)]) : 0.0f;
const size_t dst = r * w + c0;
for (size_t j = 0u; j < 8u; ++j) {
  const float v = valid ? float(as_type<char>(codes[src_row * w + c0 + j])) : 0.0f;
  sushi_fc_st(y, dst + j, v * s, T_DT);
}
