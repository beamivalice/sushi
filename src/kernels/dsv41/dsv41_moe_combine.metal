const uint i = thread_position_in_grid.x;
const uint row = i / D, c = i % D;
if (row >= uint(sh_shape[0])) return;
float acc = 0.0f;
for (int j = 0; j < K; ++j) acc += sushi_fc_ld(dn, size_t(inv[row * K + j]) * D + c, T_DT);
sushi_fc_st(out, i, acc + sushi_fc_ld(sh, i, T_DT), T_DT);