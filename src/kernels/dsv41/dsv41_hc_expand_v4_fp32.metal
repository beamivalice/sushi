#pragma clang fp contract(off)
const int d0 = int(thread_position_in_grid.x) * 8, l = int(thread_position_in_grid.y);
const int D = x_shape[2];
if (d0 >= D) return;
const float4 pv = dsv41_ld4(post + size_t(l) * 4);
const float4 c0 = dsv41_ld4(comb + size_t(l) * 16 + 0);
const float4 c1 = dsv41_ld4(comb + size_t(l) * 16 + 4);
const float4 c2 = dsv41_ld4(comb + size_t(l) * 16 + 8);
const float4 c3 = dsv41_ld4(comb + size_t(l) * 16 + 12);
if (T_DT == SUSHI_DT_BF16 && (D & 7) == 0 && d0 + 8 <= D) {
  const size_t xo = size_t(l) * 4 * D + d0;
  const uint4 r0 = *(const device uint4*)((const device ushort*)x + xo);
  const uint4 r1 = *(const device uint4*)((const device ushort*)x + xo + D);
  const uint4 r2 = *(const device uint4*)((const device ushort*)x + xo + 2 * D);
  const uint4 r3 = *(const device uint4*)((const device ushort*)x + xo + 3 * D);
  const uint4 ry = *(const device uint4*)((const device ushort*)y + size_t(l) * D + d0);
  const uint w0[4] = { r0.x, r0.y, r0.z, r0.w };
  const uint w1[4] = { r1.x, r1.y, r1.z, r1.w };
  const uint w2[4] = { r2.x, r2.y, r2.z, r2.w };
  const uint w3[4] = { r3.x, r3.y, r3.z, r3.w };
  const uint wy[4] = { ry.x, ry.y, ry.z, ry.w };
  uint oq[4][4];
  #pragma clang loop unroll(full)
  for (int p = 0; p < 4; ++p) {
    const float2 fx0 = float2(as_type<float>(w0[p] << 16), as_type<float>(w0[p] & 0xffff0000u));
    const float2 fx1 = float2(as_type<float>(w1[p] << 16), as_type<float>(w1[p] & 0xffff0000u));
    const float2 fx2 = float2(as_type<float>(w2[p] << 16), as_type<float>(w2[p] & 0xffff0000u));
    const float2 fx3 = float2(as_type<float>(w3[p] << 16), as_type<float>(w3[p] & 0xffff0000u));
    const float2 fy  = float2(as_type<float>(wy[p] << 16), as_type<float>(wy[p] & 0xffff0000u));
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const float2 p0 = c0[k] * fx0;
      const float2 p1 = c1[k] * fx1;
      const float2 p2 = c2[k] * fx2;
      const float2 p3 = c3[k] * fx3;
      const float2 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
      const bfloat b0 = bfloat(res.x), b1 = bfloat(res.y);
      oq[k][p] = uint(as_type<ushort>(b0)) | (uint(as_type<ushort>(b1)) << 16);
    }
  }
  #pragma clang loop unroll(full)
  for (int k = 0; k < 4; ++k) {
    *(device uint4*)((device ushort*)out + xo + size_t(k) * D) = uint4(oq[k][0], oq[k][1], oq[k][2], oq[k][3]);
  }
  return;
}
#pragma clang loop unroll(full)
for (int half_i = 0; half_i < 2; ++half_i) {
  const int dc = d0 + half_i * 4;
  if (dc < D) {
    const size_t xo = size_t(l) * 4 * D + dc;
    const float4 x0 = sushi_fc_ld4(x, xo, T_DT);
    const float4 x1 = sushi_fc_ld4(x, xo + D, T_DT);
    const float4 x2 = sushi_fc_ld4(x, xo + 2 * D, T_DT);
    const float4 x3 = sushi_fc_ld4(x, xo + 3 * D, T_DT);
    const float4 yv = sushi_fc_ld4(y, size_t(l) * D + dc, T_DT);
    const float4 fx0 = float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]));
    const float4 fx1 = float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]));
    const float4 fx2 = float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]));
    const float4 fx3 = float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]));
    const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const float4 p0 = c0[k] * fx0;
      const float4 p1 = c1[k] * fx1;
      const float4 p2 = c2[k] * fx2;
      const float4 p3 = c3[k] * fx3;
      const float4 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
      sushi_fc_st4(out, xo + size_t(k) * D, res, T_DT);
    }
  }
}