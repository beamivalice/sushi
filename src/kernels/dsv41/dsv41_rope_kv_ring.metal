#pragma clang fp contract(off)
threadgroup float local_sums[32], inv_s[1];
const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
const int cap = ring_shape[0];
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
for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) sushi_fc_st(out, out_row + int(t) * 4 + i, r[i], T_DT);} else if (tgid < rows + QTG) {
  const uint i = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
  if (i >= rows * ROW) return;
  const device uint8_t* x = qx;
  device uint8_t* out = qout;const int c = i % D, row = i / ROW;
const int head = D - RD;
float r = sushi_fc_ld(x, i, T_DT);
if (c >= head) {
  const int p = (c - head) / 2;
  const size_t b = i - (c - head) % 2;
  const float x1 = sushi_fc_ld(x, b, T_DT), x2 = sushi_fc_ld(x, b + 1, T_DT);
  const float theta = float(pos[row]) * freqs[p];
  const float cs = metal::precise::cos(theta), sn = (INV ? -1.0f : 1.0f) * metal::precise::sin(theta);
  r = sushi_fc_round((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, T_DT);
}
if (QK != 0) {
  float amax = metal::abs(r);
  for (ushort m = (QK == 3 ? 8 : 16); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
  r = qat_round_m(r, qat_scale_m(amax, QK - 1), QK - 1);
}
sushi_fc_st(out, i, sushi_fc_round(r, T_DT), OT_DT);} else {
  const int U = D * dsv41_fc_elem_bytes(T_DT) / 16;
  const uint u = (tgid - rows - QTG) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
  if (u >= uint(cap * U)) return;
  if ((int(u) / U + cap - int(pos[0]) % cap) % cap < int(rows)) return;
  ((device uint4*)rout)[u] = ((const device uint4*)ring)[u];
}