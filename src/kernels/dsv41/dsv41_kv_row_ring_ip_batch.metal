#pragma clang fp contract(off)
const int l = int(threadgroup_position_in_grid.y);
const int seg = meta[l * 2];
const int cap = meta[l * 2 + 1];
threadgroup float local_sums[32], inv_s[1];
const device uint8_t* x = kx;
device uint8_t* rout = r0;
switch (seg) {
  case 1: rout = r1; break;
  case 2: rout = r2; break;
  case 3: rout = r3; break;
  case 4: rout = r4; break;
  case 5: rout = r5; break;
  case 6: rout = r6; break;
  case 7: rout = r7; break;
  default: break;
}
device uint8_t* out = rout;const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const size_t base = size_t(l) * D;
float xs[4], acc = 0.0f;
for (int i = 0; i < 4; ++i) {
  const int idx = int(t) * 4 + i;
  xs[i] = idx < D ? sushi_fc_ld(x, base + idx, T_DT) : 0.0f;
  acc = metal::fma(xs[i], xs[i], acc);
}
acc = metal::simd_sum(acc);
if (sg == 0) local_sums[lane] = 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (lane == 0) local_sums[sg] = acc;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0) {
  acc = metal::simd_sum(local_sums[lane]);
  if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / float(D) + eps[0]);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const float inv = inv_s[0];
float r[4];
for (int i = 0; i < 4; ++i) {
  const int idx = int(t) * 4 + i;
  r[i] = idx < D ? dsv41_fc_mul(sushi_fc_ld(w, idx, T_DT), sushi_fc_round(xs[i] * inv, T_DT), T_DT) : 0.0f;
}
const int head = D - RD;
for (int i = 0; i < 4; i += 2) {
  const int idx = int(t) * 4 + i;
  if (idx >= head && idx < D) {
    const float theta = float(pos[l]) * freqs[(idx - head) / 2];
    const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    const float x1 = r[i], x2 = r[i + 1];
    r[i] = sushi_fc_round(x1 * cs - x2 * sn, T_DT);
    r[i + 1] = sushi_fc_round(x1 * sn + x2 * cs, T_DT);
  }
}
if (QAT) {
  float amax = 0.0f;
  for (int i = 0; i < 4; ++i) amax = metal::max(amax, metal::abs(r[i]));
  for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
  const float s = qat_scale<0>(amax);
  for (int i = 0; i < 4; ++i) r[i] = qat_round<0>(r[i], s);
}
const size_t out_row = size_t(int(pos[l]) % cap) * D;
for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) sushi_fc_st(out, out_row + int(t) * 4 + i, r[i], T_DT);