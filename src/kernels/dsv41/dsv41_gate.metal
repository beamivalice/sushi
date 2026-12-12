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
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
for (int k = int(lane) * 8; k < D; k += 256) {
  const float4 w0 = sushi_fc_ld4(w, w_row + k, WT_DT);
  const float4 w1 = sushi_fc_ld4(w, w_row + k + 4, WT_DT);
  if (nr > 0) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0) * D + k + 4, XT_DT);
    a0 += x0.x * w0.x; a0 += x0.y * w0.y; a0 += x0.z * w0.z; a0 += x0.w * w0.w;
    a0 += x1.x * w1.x; a0 += x1.y * w1.y; a0 += x1.z * w1.z; a0 += x1.w * w1.w;
  }
  if (nr > 1) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 1) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 1) * D + k + 4, XT_DT);
    a1 += x0.x * w0.x; a1 += x0.y * w0.y; a1 += x0.z * w0.z; a1 += x0.w * w0.w;
    a1 += x1.x * w1.x; a1 += x1.y * w1.y; a1 += x1.z * w1.z; a1 += x1.w * w1.w;
  }
  if (nr > 2) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 2) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 2) * D + k + 4, XT_DT);
    a2 += x0.x * w0.x; a2 += x0.y * w0.y; a2 += x0.z * w0.z; a2 += x0.w * w0.w;
    a2 += x1.x * w1.x; a2 += x1.y * w1.y; a2 += x1.z * w1.z; a2 += x1.w * w1.w;
  }
  if (nr > 3) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 3) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 3) * D + k + 4, XT_DT);
    a3 += x0.x * w0.x; a3 += x0.y * w0.y; a3 += x0.z * w0.z; a3 += x0.w * w0.w;
    a3 += x1.x * w1.x; a3 += x1.y * w1.y; a3 += x1.z * w1.z; a3 += x1.w * w1.w;
  }
  if (nr > 4) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 4) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 4) * D + k + 4, XT_DT);
    a4 += x0.x * w0.x; a4 += x0.y * w0.y; a4 += x0.z * w0.z; a4 += x0.w * w0.w;
    a4 += x1.x * w1.x; a4 += x1.y * w1.y; a4 += x1.z * w1.z; a4 += x1.w * w1.w;
  }
  if (nr > 5) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 5) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 5) * D + k + 4, XT_DT);
    a5 += x0.x * w0.x; a5 += x0.y * w0.y; a5 += x0.z * w0.z; a5 += x0.w * w0.w;
    a5 += x1.x * w1.x; a5 += x1.y * w1.y; a5 += x1.z * w1.z; a5 += x1.w * w1.w;
  }
  if (nr > 6) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 6) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 6) * D + k + 4, XT_DT);
    a6 += x0.x * w0.x; a6 += x0.y * w0.y; a6 += x0.z * w0.z; a6 += x0.w * w0.w;
    a6 += x1.x * w1.x; a6 += x1.y * w1.y; a6 += x1.z * w1.z; a6 += x1.w * w1.w;
  }
  if (nr > 7) {
    const float4 x0 = sushi_fc_ld4(x, size_t(l0 + 7) * D + k, XT_DT);
    const float4 x1 = sushi_fc_ld4(x, size_t(l0 + 7) * D + k + 4, XT_DT);
    a7 += x0.x * w0.x; a7 += x0.y * w0.y; a7 += x0.z * w0.z; a7 += x0.w * w0.w;
    a7 += x1.x * w1.x; a7 += x1.y * w1.y; a7 += x1.z * w1.z; a7 += x1.w * w1.w;
  }
}
if (nr > 0) { const float v = metal::simd_sum(a0); if (lane == 0u) logits[size_t(l0) * E + e] = v; }
if (nr > 1) { const float v = metal::simd_sum(a1); if (lane == 0u) logits[size_t(l0 + 1) * E + e] = v; }
if (nr > 2) { const float v = metal::simd_sum(a2); if (lane == 0u) logits[size_t(l0 + 2) * E + e] = v; }
if (nr > 3) { const float v = metal::simd_sum(a3); if (lane == 0u) logits[size_t(l0 + 3) * E + e] = v; }
if (nr > 4) { const float v = metal::simd_sum(a4); if (lane == 0u) logits[size_t(l0 + 4) * E + e] = v; }
if (nr > 5) { const float v = metal::simd_sum(a5); if (lane == 0u) logits[size_t(l0 + 5) * E + e] = v; }
if (nr > 6) { const float v = metal::simd_sum(a6); if (lane == 0u) logits[size_t(l0 + 6) * E + e] = v; }
if (nr > 7) { const float v = metal::simd_sum(a7); if (lane == 0u) logits[size_t(l0 + 7) * E + e] = v; }