const int l = threadgroup_position_in_grid.x;
const uint t = thread_index_in_threadgroup;
const int h = int(t) / 4, g = int(t) % 4;
threadgroup int spread[4];
const auto qp = q + (size_t(l) * 32 + h) * 128 + g * 32;
float amax = 0.0f;
#pragma clang loop unroll(full)
for (int j = 0; j < 32; j += 4) {
  const float4 v = metal::abs(*(const device float4*)(qp + j));
  for (int i = 0; i < 4; ++i) amax = metal::max(amax, v[i]);
}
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
if (t < 32) {
  const float aw = metal::abs(sushi_fc_ld(w, size_t(l) * 32 + t, W_DT) * wsc[0]);
  flag |= (aw != 0.0f && !(aw >= as_type<float>(67u << 23) && aw <= as_type<float>(187u << 23))) ? 1 : 0;
}
// Four adjacent lanes cover one head. Ignore zero groups in both extrema.
int mx = amax > 0.0f ? eq : -1000;
int mn = amax > 0.0f ? eq : 1000;
for (ushort mask = 1; mask <= 2; mask <<= 1) {
  mx = metal::max(mx, metal::simd_shuffle_xor(mx, mask));
  mn = metal::min(mn, metal::simd_shuffle_xor(mn, mask));
}
const int e0 = mx < mn ? 0 : mx;
const float fold = amax > 0.0f ? as_type<float>(uint(metal::clamp(127 + eq - e0, 1, 254)) << 23) : 0.0f;
for (int j = 0; j < 32; ++j)
  qa[((size_t(l) * 32 + h) * 4 + g) * 32 + (j >> 2) + 8 * (j & 3)] = half(qp[j] * up * fold);
if (g == 0) {
  pq[size_t(l) * 32 + h] = as_type<float>(uint(e0 + 127) << 23);
}
const int worst = metal::simd_max(flag ? 1000 : (mx < mn ? 0 : mx - mn));
if ((t & 31) == 0) spread[t >> 5] = worst;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (t == 0) sqr[l] = metal::max(metal::max(spread[0], spread[1]), metal::max(spread[2], spread[3]));