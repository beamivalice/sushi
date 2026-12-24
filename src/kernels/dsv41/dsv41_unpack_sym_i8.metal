#pragma clang fp contract(off)
const size_t i = size_t(thread_position_in_grid.x);
const size_t total = size_t(codes_shape[0]) * size_t(codes_shape[1]);
if (i >= total) return;
const float v = float(as_type<char>(codes[i]));
const float s = float(scales[i / size_t(G)]);
sushi_fc_st(y, i, v * s, T_DT);
