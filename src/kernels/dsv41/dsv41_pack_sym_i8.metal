#pragma clang fp contract(off)
const size_t gid = size_t(thread_position_in_grid.x);
const size_t ng = size_t(x_shape[0]) * size_t(x_shape[1]) / size_t(G);
if (gid >= ng) return;
const size_t base = gid * size_t(G);
auto finite_x = [&](size_t i) {
  const float v = sushi_fc_ld(x, i, X_DT);
  return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
};
float amax = 0.0f;
for (uint k = 0; k < uint(G); ++k)
  amax = metal::max(amax, metal::fabs(finite_x(base + k)));
// half(65504/127) rounds up to 516, whose product with 127 overflows half.
const half stored = amax == 0.0f ? half(0) :
    half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
scales[gid] = stored;
const float sc = float(stored);
const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
for (uint k = 0; k < uint(G); ++k) {
  const float v = finite_x(base + k);
  const float a = metal::min(metal::fabs(v), 127.0f * sc);
  // A rounded reciprocal can move a tie. The half-scale midpoint is exact in f32.
  const int lo = int(metal::min(a * inv_s, 126.0f));
  const float mid = (float(lo) + 0.5f) * sc;
  const int q = lo + int(a > mid || (a == mid && (lo & 1)));
  codes[base + k] = as_type<uchar>(char(v < 0.0f ? -q : q));
}
