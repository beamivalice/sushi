const int l = threadgroup_position_in_grid.x;
const uint t = thread_index_in_threadgroup;
const int h = int(t) / 4, g = int(t) % 4;
threadgroup int emax[128], emin[128], bad[128], wbad[32], hs[32];
const auto qp = q + (size_t(l) * 32 + h) * 128 + g * 32;
float amax = 0.0f;
for (int j = 0; j < 32; ++j) amax = metal::max(amax, metal::abs(qp[j]));
int flag = (amax >= 0.0f && !metal::isinf(amax)) ? 0 : 1;
const uint eb = (as_type<uint>(amax) >> 23) & 255u;
const int ex = amax > 0.0f ? int(eb) - 127 : 0;
const int eq = ex - 3;
if (amax > 0.0f && (eb == 0u || eb == 255u || eq < -40 || eq > 40)) flag = 1;
const float up = as_type<float>(uint(metal::clamp(130 - ex, 1, 254)) << 23);
for (int j = 0; j < 32; ++j) {
  const float v = qp[j] * up;
  if (!(v == metal::rint(v)) || metal::abs(v) > 16.0f) flag = 1;
}
emax[t] = amax > 0.0f ? eq : -1000;
emin[t] = amax > 0.0f ? eq : 1000;
bad[t] = flag;
if (t < 32) {
  const float aw = metal::abs(sushi_fc_ld(w, size_t(l) * 32 + t, W_DT) * wsc[0]);
  wbad[t] = (aw != 0.0f && !(aw >= as_type<float>(67u << 23) && aw <= as_type<float>(187u << 23))) ? 1 : 0;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
int mx = -1000, mn = 1000;
for (int k = 0; k < 4; ++k) { mx = metal::max(mx, emax[h * 4 + k]); mn = metal::min(mn, emin[h * 4 + k]); }
const int e0 = mx < mn ? 0 : mx;
const float fold = amax > 0.0f ? as_type<float>(uint(metal::clamp(127 + eq - e0, 1, 254)) << 23) : 0.0f;
for (int j = 0; j < 32; ++j)
  qa[((size_t(l) * 32 + h) * 4 + g) * 32 + (j >> 2) + 8 * (j & 3)] = half(qp[j] * up * fold);
if (g == 0) {
  pq[size_t(l) * 32 + h] = as_type<float>(uint(e0 + 127) << 23);
  hs[h] = mx < mn ? 0 : mx - mn;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (t == 0) {
  int s = 0, b = 0;
  for (int k = 0; k < 32; ++k) { s = metal::max(s, hs[k]); b |= wbad[k]; }
  for (int k = 0; k < 128; ++k) b |= bad[k];
  sqr[l] = b ? 1000 : s;
}