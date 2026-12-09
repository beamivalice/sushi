const uint lane = thread_index_in_simdgroup;
const int n0 = int(threadgroup_position_in_grid.y) * RPS;
const int l = int(threadgroup_position_in_grid.z);
const int K = x_shape[1], N = w_shape[0];
const size_t x_off = size_t(l) * K;
if (RPS == 1) {
  if (n0 >= N) return;
  const size_t w_off = size_t(n0) * K;
  float acc = 0.0f;
  for (int k = int(lane) * 4; k < K; k += 128) {
    const float4 xv = sushi_fc_ld4(x, x_off + k, OT_DT);
    const float4 wv = sushi_fc_ld4(w, w_off + k, W_DT);
    acc += float(xv.x) * float(wv.x) + float(xv.y) * float(wv.y) + float(xv.z) * float(wv.z) + float(xv.w) * float(wv.w);
  }
  const float v = metal::simd_sum(acc);
  if (lane == 0u) sushi_fc_st(out, size_t(l) * N + n0, v, OT_DT);
  return;
}
float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
for (int k = int(lane) * 4; k < K; k += 128) {
  const float4 xv = sushi_fc_ld4(x, x_off + k, OT_DT);
  const float x0 = float(xv.x), x1 = float(xv.y), x2 = float(xv.z), x3 = float(xv.w);
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    if (r < RPS && n0 + r < N) {
      const float4 wv = sushi_fc_ld4(w, size_t(n0 + r) * K + k, W_DT);
      acc[r] += x0 * float(wv.x) + x1 * float(wv.y) + x2 * float(wv.z) + x3 * float(wv.w);
    }
  }
}
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  if (r < RPS) {
    const float v = metal::simd_sum(acc[r]);
    if (lane == 0u && n0 + r < N) sushi_fc_st(out, size_t(l) * N + n0 + r, v, OT_DT);
  }
}