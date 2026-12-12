threadgroup float t_m[8][8];
// Inline both widths so the compiler sees constant chunk counts and can promote hv.
auto stage = [&](int L, int D, int chunks) __attribute__((always_inline)) {
#pragma clang fp contract(off)
const uint role = threadgroup_position_in_grid.x;
const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int nr = metal::min(RBLK, L - l0);
if (int(role) < RBLK) {
  const int l = l0 + int(role);
  if (l >= L) return;
  const size_t x_off = size_t(l) * 4 * D;
  float cp[4];
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) cp[j] = cpre[l * 4 + j];
  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
  float hv[8][4];
  #pragma clang loop unroll(full)
  for (int c = 0; c < chunks; ++c) {
    const int d = int(tid) * 4 + c * 1024;
    if (d < D) {
      const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
        if (RBLK != 1) {
          sq0 = metal::fma(v0, v0, sq0);
          sq1 = metal::fma(v1, v1, sq1);
          sq2 = metal::fma(v2, v2, sq2);
          sq3 = metal::fma(v3, v3, sq3);
        }
        const float h = sushi_fc_round(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3, T_DT);
        hv[c][k] = h;
        ss += h * h;
      }
    }
  }
  ss = metal::simd_sum(ss);
  if (RBLK != 1) {
    sq0 = metal::simd_sum(sq0); sq1 = metal::simd_sum(sq1); sq2 = metal::simd_sum(sq2); sq3 = metal::simd_sum(sq3);
    if (lane == 0u) { t_m[1][sg] = sq0; t_m[2][sg] = sq1; t_m[3][sg] = sq2; t_m[4][sg] = sq3; }
  }
  if (lane == 0u) t_m[0][sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) tot += t_m[0][g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < chunks; ++c) {
    const int d = int(tid) * 4 + c * 1024;
    if (d < D) {
      const float4 wv = sushi_fc_ld4(w, d, T_DT);
      float4 ov;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) ov[k] = dsv41_fc_mul(wv[k], sushi_fc_round(hv[c][k] * inv, T_DT), T_DT);
      sushi_fc_st4(h_out, size_t(l) * D + d, ov, T_DT);
    }
  }
  if (RBLK != 1 && tid < 4u) {
    float s = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) s += t_m[1 + tid][g];
    z_part[size_t(l) * 125 + 24 * 5 + int(tid)] = s;
  } else if (tid == 4u) {
    z_part[size_t(l) * 125 + 24 * 5 + 4] = 1.0f / float(4 * D);
  }
  return;
}
const int idx = int(role) - RBLK;
const int m = idx >> 2, i = idx & 3;
const device float* fr = fn + (size_t(m) * 4 + i) * D;
if (RBLK == 1) {
  const size_t x_off = (size_t(l0) * 4 + i) * D;
  float dd = 0.0f, sq = 0.0f;
  for (int d = int(tid) * 4; d < D; d += 1024) {
    const float4 fv = *(const device float4*)(fr + d);
    const float4 xv = sushi_fc_ld4(x, x_off + d, T_DT);
    const float x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    if (m == 0) {
      sq = metal::fma(x0, x0, sq); sq = metal::fma(x1, x1, sq);
      sq = metal::fma(x2, x2, sq); sq = metal::fma(x3, x3, sq);
    }
    dd = metal::fma(x0, fv[0], dd);
    dd = metal::fma(x1, fv[1], dd);
    dd = metal::fma(x2, fv[2], dd);
    dd = metal::fma(x3, fv[3], dd);
  }
  if (m == 0) {
    sq = metal::simd_sum(sq);
    if (lane == 0u) t_m[1][sg] = sq;
  }
  dd = metal::simd_sum(dd);
  if (lane == 0u) t_m[0][sg] = dd;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (m == 0 && tid == 0) {
    float a = 0.0f;
    for (int g = 0; g < 8; ++g) a += t_m[1][g];
    z_part[size_t(l0) * 125 + 24 * 5 + i] = a;
  }
  if (tid == 0u) {
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) a += t_m[0][g];
    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    z_part[size_t(l0) * 125 + m * 5 + i] = a * sc;
    if (i == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
  }
  return;
}
float dd[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) dd[r] = 0.0f;
for (int d = int(tid) * 4; d < D; d += 1024) {
  const float4 fv = *(const device float4*)(fr + d);
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    if (r < RBLK && l0 + r < L) {
      const float4 xv = sushi_fc_ld4(x, (size_t(l0 + r) * 4 + i) * D + d, T_DT);
      const float x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
      dd[r] = metal::fma(x0, fv[0], dd[r]);
      dd[r] = metal::fma(x1, fv[1], dd[r]);
      dd[r] = metal::fma(x2, fv[2], dd[r]);
      dd[r] = metal::fma(x3, fv[3], dd[r]);
    }
  }
}
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  if (r < RBLK && l0 + r < L) {
    const float v = metal::simd_sum(dd[r]);
    if (lane == 0u) t_m[r][sg] = v;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (int(tid) < nr) {
  const int r = int(tid);
  float a = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) a += t_m[r][g];
  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
  z_part[size_t(l0 + r) * 125 + m * 5 + i] = a * sc;
  if (i == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
}
};
if (x_shape[2] == 5120) stage(x_shape[0], 5120, 5);
else stage(x_shape[0], x_shape[2], 8);