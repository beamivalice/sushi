const uint lane = thread_index_in_simdgroup;
const int e = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
const int l0 = int(threadgroup_position_in_grid.y) * 8;
const int L = x_shape[0], E = w_shape[0], D = w_shape[1];
if (e >= E || l0 >= L) return;
const int nr = metal::min(8, L - l0);
const size_t w_row = size_t(e) * D;
if (nr == 1) {
  const size_t x_row = size_t(l0) * D;
  float acc = 0.0f;
  for (int k = int(lane) * 8; k < D; k += 256) {
    const float4 x0 = sushi_fc_ld4(x, x_row + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, x_row + k + 4, XT_DT);
    const float4 w0 = sushi_fc_ld4(w, w_row + k, WT_DT);
    const float4 w1 = sushi_fc_ld4(w, w_row + k + 4, WT_DT);
    acc += x0.x * w0.x;
    acc += x0.y * w0.y;
    acc += x0.z * w0.z;
    acc += x0.w * w0.w;
    acc += x1.x * w1.x;
    acc += x1.y * w1.y;
    acc += x1.z * w1.z;
    acc += x1.w * w1.w;
  }
  acc = metal::simd_sum(acc);
  if (lane == 0u) logits[size_t(l0) * E + e] = acc;
  return;
}
float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
for (int k = int(lane) * 8; k < D; k += 256) {
  const float4 w0 = sushi_fc_ld4(w, w_row + k, WT_DT);
  const float4 w1 = sushi_fc_ld4(w, w_row + k + 4, WT_DT);
  for (int r = 0; r < nr; ++r) {
    const size_t x_row = size_t(l0 + r) * D;
    const float4 x0 = sushi_fc_ld4(x, x_row + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, x_row + k + 4, XT_DT);
    acc[r] += x0.x * w0.x;
    acc[r] += x0.y * w0.y;
    acc[r] += x0.z * w0.z;
    acc[r] += x0.w * w0.w;
    acc[r] += x1.x * w1.x;
    acc[r] += x1.y * w1.y;
    acc[r] += x1.z * w1.z;
    acc[r] += x1.w * w1.w;
  }
}
for (int r = 0; r < nr; ++r) {
  const float v = metal::simd_sum(acc[r]);
  if (lane == 0u) logits[size_t(l0 + r) * E + e] = v;
}