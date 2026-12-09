#pragma clang fp contract(off)
const int d0 = int(thread_position_in_grid.x) * 4, l = int(thread_position_in_grid.y);
const int D = x_shape[2];
if (d0 >= D) return;
const size_t xo = size_t(l) * 4 * D + d0;
const float4 x0 = sushi_fc_ld4(x, xo, T_DT);
const float4 x1 = sushi_fc_ld4(x, xo + D, T_DT);
const float4 x2 = sushi_fc_ld4(x, xo + 2 * D, T_DT);
const float4 x3 = sushi_fc_ld4(x, xo + 3 * D, T_DT);
const float4 yv = sushi_fc_ld4(y, size_t(l) * D + d0, T_DT);
const float4 fx0 = as_type<float4>(as_type<uint4>(float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]))) & uint4(0xFFFFE000u));
const float4 fx1 = as_type<float4>(as_type<uint4>(float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]))) & uint4(0xFFFFE000u));
const float4 fx2 = as_type<float4>(as_type<uint4>(float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]))) & uint4(0xFFFFE000u));
const float4 fx3 = as_type<float4>(as_type<uint4>(float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]))) & uint4(0xFFFFE000u));
const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
const float4 pv  = dsv41_ld4(post + size_t(l) * 4);
const float4 c0  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 0)) & uint4(0xFFFFE000u));
const float4 c1  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 4)) & uint4(0xFFFFE000u));
const float4 c2  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 8)) & uint4(0xFFFFE000u));
const float4 c3  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 12)) & uint4(0xFFFFE000u));
#pragma clang loop unroll(full)
for (int k = 0; k < 4; ++k) {
  const float4 p0 = c0[k] * fx0;
  const float4 p1 = c1[k] * fx1;
  const float4 p2 = c2[k] * fx2;
  const float4 p3 = c3[k] * fx3;
  const float4 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
  sushi_fc_st4(out, xo + size_t(k) * D, res, T_DT);
}