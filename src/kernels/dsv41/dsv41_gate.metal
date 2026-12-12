const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int e = int(threadgroup_position_in_grid.x);
const int l0 = int(threadgroup_position_in_grid.y) * 8;
const int L = x_shape[0], E = w_shape[0], D = w_shape[1];
if (e >= E || l0 >= L) return;
const int nr = metal::min(8, L - l0);
const size_t w_row = size_t(e) * D;
// One expert per threadgroup; the SGS simdgroups split K so D=5120 needs only
// ceil(D / (32*SGS*8)) vector steps per lane (5 at SGS=4) instead of 20, and the
// threadgroup count rises SGS-fold (384 threadgroups for E=384), filling a 64-core GPU.
const int k0 = int(sg) * 256;
threadgroup float t_part[4][8];
// Keep the original bfloat4 alignment for views while loading eight elements.
auto load8 = [](const device uint8_t* p, size_t i, int dt, thread float4& lo, thread float4& hi) {
  if (dt == SUSHI_DT_BF16) {
    typedef uint4 Load __attribute__((aligned(8)));
    const uint4 v = *(const device Load*)(p + i * 2);
    lo = float4(as_type<metal::vec<bfloat16_t, 4>>(v.xy));
    hi = float4(as_type<metal::vec<bfloat16_t, 4>>(v.zw));
  } else {
    lo = sushi_fc_ld4(p, i, dt);
    hi = sushi_fc_ld4(p, i + 4, dt);
  }
};
if (nr == 1) {
  const size_t x_row = size_t(l0) * D;
  float acc = 0.0f;
  for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
    float4 x0, x1;
    load8(x, x_row + k, XT_DT, x0, x1);
    float4 w0, w1;
    load8(w, w_row + k, WT_DT, w0, w1);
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
  if (lane == 0u) t_part[sg][0] = acc;
} else {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
    float4 w0, w1;
    load8(w, w_row + k, WT_DT, w0, w1);
    if (nr > 0) {
      float4 x0, x1;
      load8(x, size_t(l0) * D + k, XT_DT, x0, x1);
      a0 += x0.x * w0.x; a0 += x0.y * w0.y; a0 += x0.z * w0.z; a0 += x0.w * w0.w;
      a0 += x1.x * w1.x; a0 += x1.y * w1.y; a0 += x1.z * w1.z; a0 += x1.w * w1.w;
    }
    if (nr > 1) {
      float4 x0, x1;
      load8(x, size_t(l0 + 1) * D + k, XT_DT, x0, x1);
      a1 += x0.x * w0.x; a1 += x0.y * w0.y; a1 += x0.z * w0.z; a1 += x0.w * w0.w;
      a1 += x1.x * w1.x; a1 += x1.y * w1.y; a1 += x1.z * w1.z; a1 += x1.w * w1.w;
    }
    if (nr > 2) {
      float4 x0, x1;
      load8(x, size_t(l0 + 2) * D + k, XT_DT, x0, x1);
      a2 += x0.x * w0.x; a2 += x0.y * w0.y; a2 += x0.z * w0.z; a2 += x0.w * w0.w;
      a2 += x1.x * w1.x; a2 += x1.y * w1.y; a2 += x1.z * w1.z; a2 += x1.w * w1.w;
    }
    if (nr > 3) {
      float4 x0, x1;
      load8(x, size_t(l0 + 3) * D + k, XT_DT, x0, x1);
      a3 += x0.x * w0.x; a3 += x0.y * w0.y; a3 += x0.z * w0.z; a3 += x0.w * w0.w;
      a3 += x1.x * w1.x; a3 += x1.y * w1.y; a3 += x1.z * w1.z; a3 += x1.w * w1.w;
    }
    if (nr > 4) {
      float4 x0, x1;
      load8(x, size_t(l0 + 4) * D + k, XT_DT, x0, x1);
      a4 += x0.x * w0.x; a4 += x0.y * w0.y; a4 += x0.z * w0.z; a4 += x0.w * w0.w;
      a4 += x1.x * w1.x; a4 += x1.y * w1.y; a4 += x1.z * w1.z; a4 += x1.w * w1.w;
    }
    if (nr > 5) {
      float4 x0, x1;
      load8(x, size_t(l0 + 5) * D + k, XT_DT, x0, x1);
      a5 += x0.x * w0.x; a5 += x0.y * w0.y; a5 += x0.z * w0.z; a5 += x0.w * w0.w;
      a5 += x1.x * w1.x; a5 += x1.y * w1.y; a5 += x1.z * w1.z; a5 += x1.w * w1.w;
    }
    if (nr > 6) {
      float4 x0, x1;
      load8(x, size_t(l0 + 6) * D + k, XT_DT, x0, x1);
      a6 += x0.x * w0.x; a6 += x0.y * w0.y; a6 += x0.z * w0.z; a6 += x0.w * w0.w;
      a6 += x1.x * w1.x; a6 += x1.y * w1.y; a6 += x1.z * w1.z; a6 += x1.w * w1.w;
    }
    if (nr > 7) {
      float4 x0, x1;
      load8(x, size_t(l0 + 7) * D + k, XT_DT, x0, x1);
      a7 += x0.x * w0.x; a7 += x0.y * w0.y; a7 += x0.z * w0.z; a7 += x0.w * w0.w;
      a7 += x1.x * w1.x; a7 += x1.y * w1.y; a7 += x1.z * w1.z; a7 += x1.w * w1.w;
    }
  }
  if (nr > 0) { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[sg][0] = v; }
  if (nr > 1) { const float v = metal::simd_sum(a1); if (lane == 0u) t_part[sg][1] = v; }
  if (nr > 2) { const float v = metal::simd_sum(a2); if (lane == 0u) t_part[sg][2] = v; }
  if (nr > 3) { const float v = metal::simd_sum(a3); if (lane == 0u) t_part[sg][3] = v; }
  if (nr > 4) { const float v = metal::simd_sum(a4); if (lane == 0u) t_part[sg][4] = v; }
  if (nr > 5) { const float v = metal::simd_sum(a5); if (lane == 0u) t_part[sg][5] = v; }
  if (nr > 6) { const float v = metal::simd_sum(a6); if (lane == 0u) t_part[sg][6] = v; }
  if (nr > 7) { const float v = metal::simd_sum(a7); if (lane == 0u) t_part[sg][7] = v; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u && lane < uint(nr)) {
  logits[size_t(l0 + int(lane)) * E + e] = t_part[0][lane] + t_part[1][lane] + t_part[2][lane] + t_part[3][lane];
}
