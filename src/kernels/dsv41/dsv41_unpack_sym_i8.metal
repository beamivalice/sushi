#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
const uint total = uint(codes_shape[0]) * uint(codes_shape[1]);
if (i >= total) return;
const float v = float(as_type<char>(codes[i]));
const float s = float(scales[i / uint(G)]);
sushi_fc_st(y, i, v * s, T_DT);
