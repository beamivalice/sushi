#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
const uint gid = thread_position_in_grid.x;
if (gid >= threads_per_grid.x) return;
const uint base = gid * uint(G);
float amax = 0.0f;
for (uint k = 0; k < uint(G); ++k) amax = max(amax, fabs(sushi_fc_ld(x, base + k, T_DT)));
const float s = qat_scale_m(amax, MODE);
for (uint k = 0; k < uint(G); ++k) sushi_fc_st(y, base + k, qat_round_m(sushi_fc_ld(x, base + k, T_DT), s, MODE), T_DT);