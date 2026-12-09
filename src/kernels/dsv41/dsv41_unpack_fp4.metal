#pragma clang fp contract(off)
const uint i = thread_position_in_grid.x;
if (i >= uint(codes_shape[0]) * uint(codes_shape[1]) * 2u) return;
const uint byte = uint(codes[i / 2u]);
const uint code = (i & 1u) ? byte >> 4 : byte & 15u;
const float s = scale_of(uint(scales[i / uint(G)]), MODE);
const float v = E2M1[code & 7u] * s;
sushi_fc_st(y, i, (code & 8u) ? -v : v, T_DT);