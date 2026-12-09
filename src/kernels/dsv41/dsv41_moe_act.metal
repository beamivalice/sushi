const uint i = thread_position_in_grid.x;
const uint row = i / N;
if (row >= uint(g_shape[0])) return;
float gv = sushi_fc_ld(g, i, T_DT), uv = sushi_fc_ld(u, i, T_DT);
if (lim[0] > 0.0f) { gv = metal::min(gv, lim[0]); uv = metal::clamp(uv, -lim[0], lim[0]); }
const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
sushi_fc_st(out, i, gv * (gv < 0.0f ? s : 1.0f - s) * uv * wts[row], T_DT);