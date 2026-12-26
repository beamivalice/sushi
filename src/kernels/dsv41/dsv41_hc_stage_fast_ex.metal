#pragma clang fp contract(off)
threadgroup float t_m[16][9];
const int L = x_shape[0];
const int D = x_shape[2];
const uint role = threadgroup_position_in_grid.x;
const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int nr = metal::min(RBLK, L - l0);
if (int(role) < RBLK) {
  const int l = l0 + int(role);
  if (l >= L) return;
  const size_t x_off = size_t(l) * 4 * D;
  const size_t y_off = size_t(l) * D;
  const float4 cp = *(const device float4*)(cpre + l * 4);
  const float4 po = *(const device float4*)(post + l * 4);
  const float4 cb0 = *(const device float4*)(comb + l * 16 + 0);
  const float4 cb1 = *(const device float4*)(comb + l * 16 + 4);
  const float4 cb2 = *(const device float4*)(comb + l * 16 + 8);
  const float4 cb3 = *(const device float4*)(comb + l * 16 + 12);
  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
  const size_t h_off = size_t(l) * D;
  for (int d = int(tid) * 4; d < D; d += 1024) {
    const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
    const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
    const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
    const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
    const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
    float4 n0, n1, n2, n3;
    float4 hc4;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
      const float v0 = sushi_fc_round(po[0] * yf + ((cb0[0] * u0 + cb1[0] * u1) + (cb2[0] * u2 + cb3[0] * u3)), T_DT);
      const float v1 = sushi_fc_round(po[1] * yf + ((cb0[1] * u0 + cb1[1] * u1) + (cb2[1] * u2 + cb3[1] * u3)), T_DT);
      const float v2 = sushi_fc_round(po[2] * yf + ((cb0[2] * u0 + cb1[2] * u1) + (cb2[2] * u2 + cb3[2] * u3)), T_DT);
      const float v3 = sushi_fc_round(po[3] * yf + ((cb0[3] * u0 + cb1[3] * u1) + (cb2[3] * u2 + cb3[3] * u3)), T_DT);
      n0[k] = v0; n1[k] = v1; n2[k] = v2; n3[k] = v3;
      sq0 = metal::fma(v0, v0, sq0);
      sq1 = metal::fma(v1, v1, sq1);
      sq2 = metal::fma(v2, v2, sq2);
      sq3 = metal::fma(v3, v3, sq3);
      const float h = sushi_fc_round(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3, T_DT);
      hc4[k] = h;
      ss += h * h;
    }
    sushi_fc_st4(h_out, h_off + d, hc4, T_DT);
    sushi_fc_st4(x1_out, x_off + d, n0, T_DT);
    sushi_fc_st4(x1_out, x_off + D + d, n1, T_DT);
    sushi_fc_st4(x1_out, x_off + 2 * D + d, n2, T_DT);
    sushi_fc_st4(x1_out, x_off + 3 * D + d, n3, T_DT);
  }
  ss = metal::simd_sum(ss);
  sq0 = metal::simd_sum(sq0); sq1 = metal::simd_sum(sq1); sq2 = metal::simd_sum(sq2); sq3 = metal::simd_sum(sq3);
  if (lane == 0u) { t_m[0][sg] = ss; t_m[1][sg] = sq0; t_m[2][sg] = sq1; t_m[3][sg] = sq2; t_m[4][sg] = sq3; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) tot += t_m[0][g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  for (int d = int(tid) * 4; d < D; d += 1024) {
    const float4 wv = sushi_fc_ld4(w, d, T_DT);
    const float4 hc4 = sushi_fc_ld4(h_out, h_off + d, T_DT);
    float4 ov;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) ov[k] = dsv41_fc_mul(wv[k], sushi_fc_round(hc4[k] * inv, T_DT), T_DT);
    sushi_fc_st4(h_out, h_off + d, ov, T_DT);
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
const int mg = idx >> 2, q = idx & 3;
const int m0 = mg * 2, m1 = m0 + 1;
const int q_vecs = (D / 4 + 3) / 4;
const int d_lo = q * q_vecs * 4;
const int d_hi = metal::min(D, (q + 1) * q_vecs * 4);
const device float* fr0 = fn + size_t(m0) * 4 * D;
const device float* fr1 = fn + size_t(m1) * 4 * D;
if (RBLK == 1) {
  const size_t x_off = size_t(l0) * 4 * D;
  const size_t y_off = size_t(l0) * D;
  const float4 po = *(const device float4*)(post + l0 * 4);
  const float4 cb0 = *(const device float4*)(comb + l0 * 16 + 0);
  const float4 cb1 = *(const device float4*)(comb + l0 * 16 + 4);
  const float4 cb2 = *(const device float4*)(comb + l0 * 16 + 8);
  const float4 cb3 = *(const device float4*)(comb + l0 * 16 + 12);
  float dd0 = 0.0f, dd1 = 0.0f;
  for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
    float4 e0, e1, e2, e3;
    {
      const float4 x0 = sushi_fc_ld4(x, x_off + d, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_off + D + d, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_off + 2 * D + d, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_off + 3 * D + d, T_DT);
      const float4 yv = sushi_fc_ld4(y, y_off + d, T_DT);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
        e0[k] = sushi_fc_round(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3)), T_DT);
        e1[k] = sushi_fc_round(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3)), T_DT);
        e2[k] = sushi_fc_round(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3)), T_DT);
        e3[k] = sushi_fc_round(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3)), T_DT);
      }
    }
    {
      const float4 fv0 = *(const device float4*)(fr0 + d);
      const float4 fv1 = *(const device float4*)(fr0 + D + d);
      const float4 fv2 = *(const device float4*)(fr0 + 2 * D + d);
      const float4 fv3 = *(const device float4*)(fr0 + 3 * D + d);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k)
        dd0 = metal::fma(e0[k], fv0[k], metal::fma(e1[k], fv1[k], metal::fma(e2[k], fv2[k], metal::fma(e3[k], fv3[k], dd0))));
    }
    {
      const float4 fv0 = *(const device float4*)(fr1 + d);
      const float4 fv1 = *(const device float4*)(fr1 + D + d);
      const float4 fv2 = *(const device float4*)(fr1 + 2 * D + d);
      const float4 fv3 = *(const device float4*)(fr1 + 3 * D + d);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k)
        dd1 = metal::fma(e0[k], fv0[k], metal::fma(e1[k], fv1[k], metal::fma(e2[k], fv2[k], metal::fma(e3[k], fv3[k], dd1))));
    }
  }
  dd0 = metal::simd_sum(dd0);
  dd1 = metal::simd_sum(dd1);
  if (lane == 0u) { t_m[0][sg] = dd0; t_m[1][sg] = dd1; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (tid < 2u) {
    const int mm = (tid == 0u) ? m0 : m1;
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) a += t_m[tid][g];
    const float sc = scale[mm < 4 ? 0 : (mm < 8 ? 1 : 2)];
    z_part[size_t(l0) * 125 + mm * 5 + q] = a * sc;
    if (q == 0) z_part[size_t(l0) * 125 + mm * 5 + 4] = base[mm];
  }
  return;
}
for (int r = 0; r < nr; ++r) {
  const int l = l0 + r;
  const float4 po = *(const device float4*)(post + size_t(l) * 4);
  const float4 cb0 = *(const device float4*)(comb + size_t(l) * 16 + 0);
  const float4 cb1 = *(const device float4*)(comb + size_t(l) * 16 + 4);
  const float4 cb2 = *(const device float4*)(comb + size_t(l) * 16 + 8);
  const float4 cb3 = *(const device float4*)(comb + size_t(l) * 16 + 12);
  const size_t x_base = size_t(l) * 4 * D;
  const size_t y_base = size_t(l) * D;
  float dd0 = 0.0f, dd1 = 0.0f;
  for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
    float4 e0, e1, e2, e3;
    {
      const float4 x0 = sushi_fc_ld4(x, x_base + d, T_DT);
      const float4 x1 = sushi_fc_ld4(x, x_base + D + d, T_DT);
      const float4 x2 = sushi_fc_ld4(x, x_base + 2 * D + d, T_DT);
      const float4 x3 = sushi_fc_ld4(x, x_base + 3 * D + d, T_DT);
      const float4 yv = sushi_fc_ld4(y, y_base + d, T_DT);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k) {
        const float u0 = x0[k], u1 = x1[k], u2 = x2[k], u3 = x3[k], yf = yv[k];
        e0[k] = sushi_fc_round(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3)), T_DT);
        e1[k] = sushi_fc_round(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3)), T_DT);
        e2[k] = sushi_fc_round(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3)), T_DT);
        e3[k] = sushi_fc_round(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3)), T_DT);
      }
    }
    {
      const float4 fv0 = *(const device float4*)(fr0 + d);
      const float4 fv1 = *(const device float4*)(fr0 + D + d);
      const float4 fv2 = *(const device float4*)(fr0 + 2 * D + d);
      const float4 fv3 = *(const device float4*)(fr0 + 3 * D + d);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k)
        dd0 = metal::fma(e0[k], fv0[k], metal::fma(e1[k], fv1[k], metal::fma(e2[k], fv2[k], metal::fma(e3[k], fv3[k], dd0))));
    }
    {
      const float4 fv0 = *(const device float4*)(fr1 + d);
      const float4 fv1 = *(const device float4*)(fr1 + D + d);
      const float4 fv2 = *(const device float4*)(fr1 + 2 * D + d);
      const float4 fv3 = *(const device float4*)(fr1 + 3 * D + d);
      #pragma clang loop unroll(full)
      for (int k = 0; k < 4; ++k)
        dd1 = metal::fma(e0[k], fv0[k], metal::fma(e1[k], fv1[k], metal::fma(e2[k], fv2[k], metal::fma(e3[k], fv3[k], dd1))));
    }
  }
  const float v0 = metal::simd_sum(dd0);
  const float v1 = metal::simd_sum(dd1);
  if (lane == 0u) { t_m[r * 2][sg] = v0; t_m[r * 2 + 1][sg] = v1; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (int(tid) < nr * 2) {
  const int r = int(tid) >> 1;
  const int mm = ((tid & 1u) == 0u) ? m0 : m1;
  float a = 0.0f;
  #pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) a += t_m[tid][g];
  const float sc = scale[mm < 4 ? 0 : (mm < 8 ? 1 : 2)];
  z_part[size_t(l0 + r) * 125 + mm * 5 + q] = a * sc;
  if (q == 0) z_part[size_t(l0 + r) * 125 + mm * 5 + 4] = base[mm];
}