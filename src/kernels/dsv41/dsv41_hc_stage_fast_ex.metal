threadgroup float t_m[8][8];
threadgroup float4 tg_po[8];
threadgroup float4 tg_cb[8][4];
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
  for (int c = 0; c < chunks; ++c) {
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
const int m = idx >> 2, q = idx & 3;
const int q_vecs = (D / 4 + 3) / 4;
const int d_lo = q * q_vecs * 4;
const int d_hi = metal::min(D, (q + 1) * q_vecs * 4);
const device float* fr = fn + size_t(m) * 4 * D;
if (RBLK == 1) {
  const size_t x_off = size_t(l0) * 4 * D;
  const size_t y_off = size_t(l0) * D;
  const float4 po = *(const device float4*)(post + l0 * 4);
  const float4 cb0 = *(const device float4*)(comb + l0 * 16 + 0);
  const float4 cb1 = *(const device float4*)(comb + l0 * 16 + 4);
  const float4 cb2 = *(const device float4*)(comb + l0 * 16 + 8);
  const float4 cb3 = *(const device float4*)(comb + l0 * 16 + 12);
  float dd = 0.0f;
  for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
    const float4 fv0 = *(const device float4*)(fr + d);
    const float4 fv1 = *(const device float4*)(fr + D + d);
    const float4 fv2 = *(const device float4*)(fr + 2 * D + d);
    const float4 fv3 = *(const device float4*)(fr + 3 * D + d);
    const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
    const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
    const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
    const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
    const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
      const float e0 = sushi_fc_round(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3)), T_DT);
      const float e1 = sushi_fc_round(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3)), T_DT);
      const float e2 = sushi_fc_round(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3)), T_DT);
      const float e3 = sushi_fc_round(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3)), T_DT);
      dd = metal::fma(e0, fv0[k], metal::fma(e1, fv1[k], metal::fma(e2, fv2[k], metal::fma(e3, fv3[k], dd))));
    }
  }
  dd = metal::simd_sum(dd);
  if (lane == 0u) t_m[0][sg] = dd;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) a += t_m[0][g];
    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    z_part[size_t(l0) * 125 + m * 5 + q] = a * sc;
    if (q == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
  }
  return;
}
if (int(tid) < nr) {
  const int lr = l0 + int(tid);
  tg_po[tid] = *(const device float4*)(post + lr * 4);
  tg_cb[tid][0] = *(const device float4*)(comb + lr * 16 + 0);
  tg_cb[tid][1] = *(const device float4*)(comb + lr * 16 + 4);
  tg_cb[tid][2] = *(const device float4*)(comb + lr * 16 + 8);
  tg_cb[tid][3] = *(const device float4*)(comb + lr * 16 + 12);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float dd[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) dd[r] = 0.0f;
for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
  const float4 fv0 = *(const device float4*)(fr + d);
  const float4 fv1 = *(const device float4*)(fr + D + d);
  const float4 fv2 = *(const device float4*)(fr + 2 * D + d);
  const float4 fv3 = *(const device float4*)(fr + 3 * D + d);
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    if (r < RBLK && l0 + r < L) {
      const float4 po = tg_po[r];
      const float4 cb0 = tg_cb[r][0];
      const float4 cb1 = tg_cb[r][1];
      const float4 cb2 = tg_cb[r][2];
      const float4 cb3 = tg_cb[r][3];
      const size_t x_off = size_t(l0 + r) * 4 * D + d;
      const float4 x0 = sushi_fc_ld4(x, x_off, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_off + D, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D, T_DT);
      const float4 yv = sushi_fc_ld4(y, size_t(l0 + r) * D + d, T_DT);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
        const float e0 = sushi_fc_round(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3)), T_DT);
        const float e1 = sushi_fc_round(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3)), T_DT);
        const float e2 = sushi_fc_round(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3)), T_DT);
        const float e3 = sushi_fc_round(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3)), T_DT);
        dd[r] = metal::fma(e0, fv0[k], metal::fma(e1, fv1[k], metal::fma(e2, fv2[k], metal::fma(e3, fv3[k], dd[r]))));
      }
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
  z_part[size_t(l0 + r) * 125 + m * 5 + q] = a * sc;
  if (q == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
}
};
if (x_shape[2] == 5120) stage(x_shape[0], 5120, 5);
else stage(x_shape[0], x_shape[2], 8);