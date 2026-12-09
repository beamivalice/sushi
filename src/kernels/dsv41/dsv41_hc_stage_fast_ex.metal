#pragma clang fp contract(off)
const uint role = threadgroup_position_in_grid.x;
const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int L = x_shape[0], D = x_shape[2];
const int nr = metal::min(RBLK, L - l0);
threadgroup float t_m[16][8];
if (int(role) < RBLK) {
  const int l = l0 + int(role);
  if (l >= L) return;
  const size_t x_off = size_t(l) * 4 * D;
  const size_t y_off = size_t(l) * D;
  float cp[4], po[4], cb[4][4];
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    cp[j] = cpre[l * 4 + j];
    po[j] = post[l * 4 + j];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) cb[j][i] = comb[l * 16 + j * 4 + i];
  }
  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
  float hv[8][4];
  #pragma clang loop unroll(full)
  for (int c = 0; c < 8; ++c) {
    const int d = int(tid) * 4 + c * 1024;
    if (d < D) {
      const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
      const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
      float4 n0, n1, n2, n3;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
        const float v0 = sushi_fc_round(po[0] * yf + ((cb[0][0] * u0 + cb[1][0] * u1) + (cb[2][0] * u2 + cb[3][0] * u3)), T_DT);
        const float v1 = sushi_fc_round(po[1] * yf + ((cb[0][1] * u0 + cb[1][1] * u1) + (cb[2][1] * u2 + cb[3][1] * u3)), T_DT);
        const float v2 = sushi_fc_round(po[2] * yf + ((cb[0][2] * u0 + cb[1][2] * u1) + (cb[2][2] * u2 + cb[3][2] * u3)), T_DT);
        const float v3 = sushi_fc_round(po[3] * yf + ((cb[0][3] * u0 + cb[1][3] * u1) + (cb[2][3] * u2 + cb[3][3] * u3)), T_DT);
        n0[k] = v0; n1[k] = v1; n2[k] = v2; n3[k] = v3;
        sq0 = metal::fma(v0, v0, sq0);
        sq1 = metal::fma(v1, v1, sq1);
        sq2 = metal::fma(v2, v2, sq2);
        sq3 = metal::fma(v3, v3, sq3);
        const float h = sushi_fc_round(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3, T_DT);
        hv[c][k] = h;
        ss += h * h;
      }
      sushi_fc_st4(x1_out, x_off + d, n0, T_DT);
      sushi_fc_st4(x1_out, x_off + D + d, n1, T_DT);
      sushi_fc_st4(x1_out, x_off + 2 * D + d, n2, T_DT);
      sushi_fc_st4(x1_out, x_off + 3 * D + d, n3, T_DT);
    }
  }
  ss = metal::simd_sum(ss);
  sq0 = metal::simd_sum(sq0); sq1 = metal::simd_sum(sq1); sq2 = metal::simd_sum(sq2); sq3 = metal::simd_sum(sq3);
  if (lane == 0u) { t_m[0][sg] = ss; t_m[1][sg] = sq0; t_m[2][sg] = sq1; t_m[3][sg] = sq2; t_m[4][sg] = sq3; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) tot += t_m[0][g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < 8; ++c) {
    const int d = int(tid) * 4 + c * 1024;
    if (d < D) {
      const float4 wv = sushi_fc_ld4(w, d, T_DT);
      float4 ov;
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) ov[k] = dsv41_fc_mul(wv[k], sushi_fc_round(hv[c][k] * inv, T_DT), T_DT);
      sushi_fc_st4(h_out, size_t(l) * D + d, ov, T_DT);
    }
  }
  if (tid < 4u) {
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
const int m0 = (idx >> 2) * 2, i = idx & 3;
const device float* fr0 = fn + (size_t(m0) * 4 + i) * D;
const device float* fr1 = fn + (size_t(m0 + 1) * 4 + i) * D;
if (RBLK == 1) {
  const size_t x_off = size_t(l0) * 4 * D;
  const size_t y_off = size_t(l0) * D;
  const float po_i = post[l0 * 4 + i];
  const float cb0 = comb[l0 * 16 + 0 * 4 + i], cb1 = comb[l0 * 16 + 1 * 4 + i], cb2 = comb[l0 * 16 + 2 * 4 + i], cb3 = comb[l0 * 16 + 3 * 4 + i];
  float dd0 = 0.0f, dd1 = 0.0f;
  for (int d = int(tid) * 4; d < D; d += 1024) {
    const float4 fv0 = *(const device float4*)(fr0 + d);
    const float4 fv1 = *(const device float4*)(fr1 + d);
    const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
    const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
    const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
    const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
    const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const float nx = sushi_fc_round(po_i * yv[k] + ((cb0 * x0[k] + cb1 * x1[k]) + (cb2 * x2[k] + cb3 * x3[k])), T_DT);
      dd0 = metal::fma(nx, fv0[k], dd0); dd1 = metal::fma(nx, fv1[k], dd1);
    }
  }
  dd0 = metal::simd_sum(dd0);
  dd1 = metal::simd_sum(dd1);
  if (lane == 0u) { t_m[0][sg] = dd0; t_m[1][sg] = dd1; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (tid < 2u) {
    const int m = m0 + int(tid);
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) a += t_m[tid][g];
    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    z_part[size_t(l0) * 125 + m * 5 + i] = a * sc;
    if (i == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
  }
  return;
}
float dd0[8], dd1[8], po_r[8], cb0_r[8], cb1_r[8], cb2_r[8], cb3_r[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  dd0[r] = 0.0f; dd1[r] = 0.0f;
  if (r < RBLK && l0 + r < L) {
    const int lr = l0 + r;
    po_r[r] = post[lr * 4 + i];
    cb0_r[r] = comb[lr * 16 + 0 * 4 + i];
    cb1_r[r] = comb[lr * 16 + 1 * 4 + i];
    cb2_r[r] = comb[lr * 16 + 2 * 4 + i];
    cb3_r[r] = comb[lr * 16 + 3 * 4 + i];
  }
}
for (int d = int(tid) * 4; d < D; d += 1024) {
  const float4 fv0 = *(const device float4*)(fr0 + d);
  const float4 fv1 = *(const device float4*)(fr1 + d);
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    if (r < RBLK && l0 + r < L) {
      const size_t x_off = size_t(l0 + r) * 4 * D + d;
      const float4 x0 = sushi_fc_ld4(x, x_off, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_off + D, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D, T_DT);
      const float4 yv = sushi_fc_ld4(y, size_t(l0 + r) * D + d, T_DT);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float nx = sushi_fc_round(po_r[r] * yv[k] + ((cb0_r[r] * x0[k] + cb1_r[r] * x1[k]) + (cb2_r[r] * x2[k] + cb3_r[r] * x3[k])), T_DT);
        dd0[r] = metal::fma(nx, fv0[k], dd0[r]); dd1[r] = metal::fma(nx, fv1[k], dd1[r]);
      }
    }
  }
}
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  if (r < RBLK && l0 + r < L) {
    const float v0 = metal::simd_sum(dd0[r]);
    const float v1 = metal::simd_sum(dd1[r]);
    if (lane == 0u) { t_m[r][sg] = v0; t_m[8 + r][sg] = v1; }
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (int(tid) < nr * 2) {
  const int r = int(tid) % nr;
  const int k = int(tid) / nr;
  const int m = m0 + k;
  float a = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) a += t_m[k * 8 + r][g];
  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
  z_part[size_t(l0 + r) * 125 + m * 5 + i] = a * sc;
  if (i == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
}