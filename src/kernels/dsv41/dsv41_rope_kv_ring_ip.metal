#pragma clang fp contract(off)
threadgroup float local_sums[32], inv_s[1];
const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
const int cap = meta[0], H = meta[1];
if (tgid < rows) {
  const int l = int(tgid);
  const device uint8_t* x = kx;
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
for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) sushi_fc_st(out, out_row + int(t) * 4 + i, r[i], T_DT);} else {
  const uint p_idx = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;const int HALF_RD = RD / 2;
const int HEAD = D - RD;
const uint total_p = uint(rows) * uint(H * HALF_RD);
if (p_idx < total_p) {
  const uint row = p_idx / uint(H * HALF_RD);
  const uint rem = p_idx - row * uint(H * HALF_RD);
  const uint h = rem / uint(HALF_RD);
  const uint p = rem - h * uint(HALF_RD);
  const size_t off = (size_t(row) * uint(H) + h) * uint(D) + uint(HEAD) + p * 2u;
  const float x1 = sushi_fc_ld(qout, off, T_DT), x2 = sushi_fc_ld(qout, off + 1, T_DT);
  const float theta = float(pos[row]) * freqs[p];
  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
  sushi_fc_st(qout, off, x1 * cs - x2 * sn, T_DT);
  sushi_fc_st(qout, off + 1, x1 * sn + x2 * cs, T_DT);
}}