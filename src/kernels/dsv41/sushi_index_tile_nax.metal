using B4 = metal::vec<bfloat, 4>;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0];
const int l0 = threadgroup_position_in_grid.y * 8;
const int l = l0 + int(sg);
const int l_max = metal::min(l0 + 7, L - 1);
const int tile0 = threadgroup_position_in_grid.x * (IT * 32);
const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
if (tile0 >= max_seen) {
  const int end = metal::min(nb, tile0 + IT * 32);
  for (int rr = l0; rr <= l_max; ++rr)
    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
  return;
}
const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
const short r0 = sushi_nax_r(lane, 0), cb = sushi_nax_c(lane, 0);
bfloat a[4][2][16];
float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
if (l < L) {
  const float sc = wsc[0];
  const size_t wb = size_t(l) * 32;
  w0 = sushi_fc_ld(w, wb + r0, WDT_DT) * sc;
  w1 = sushi_fc_ld(w, wb + r0 + 8, WDT_DT) * sc;
  w2 = sushi_fc_ld(w, wb + r0 + 16, WDT_DT) * sc;
  w3 = sushi_fc_ld(w, wb + r0 + 24, WDT_DT) * sc;
  const device bfloat* qr = q + size_t(l) * 32 * 128;
  #pragma clang loop unroll(full)
  for (int hh = 0; hh < 2; ++hh) {
    const device bfloat* qh0 = qr + (hh * 16 + r0) * 128;
    const device bfloat* qh1 = qr + (hh * 16 + r0 + 8) * 128;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
      const B4 v0 = *(const device B4*)(qh0 + g * 32 + cb);
      const B4 v1 = *(const device B4*)(qh1 + g * 32 + cb);
      const B4 v2 = *(const device B4*)(qh0 + g * 32 + 16 + cb);
      const B4 v3 = *(const device B4*)(qh1 + g * 32 + 16 + cb);
      a[g][hh][0] = v0[0]; a[g][hh][1] = v0[1]; a[g][hh][2] = v0[2]; a[g][hh][3] = v0[3];
      a[g][hh][4] = v1[0]; a[g][hh][5] = v1[1]; a[g][hh][6] = v1[2]; a[g][hh][7] = v1[3];
      a[g][hh][8] = v2[0]; a[g][hh][9] = v2[1]; a[g][hh][10] = v2[2]; a[g][hh][11] = v2[3];
      a[g][hh][12] = v3[0]; a[g][hh][13] = v3[1]; a[g][hh][14] = v3[2]; a[g][hh][15] = v3[3];
    }
  }
}
// Each 8-channel by 16-key panel is 32 B4s in NAX lane order.
// Rotate the four-key groups across chunks on the staging side.
threadgroup B4 kt[16 * 2 * 32];
const int chunk = int(tid) & 7;
const int k_local = (int(tid) >> 3) ^ (chunk * 4);
const int c_chunk = chunk * 16;
const int panel = chunk * 4 + (k_local >> 4);
const int group_lane = ((k_local >> 2) & 1) | (k_local & 8);
for (int it = 0; it < IT; ++it) {
  const int n0 = tile0 + it * 32;
  if (n0 >= nb) break;
  if (n0 >= max_seen) {
    const int end = metal::min(nb, tile0 + IT * 32);
    for (int rr = l0; rr <= l_max; ++rr)
      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    break;
  }
  const int kn = n0 + k_local;
  #pragma clang loop unroll(full)
  for (int v = 0; v < 4; ++v) {
    B4 vals = B4(bfloat(0.0f));
    if (kn < nb) vals = *(const device B4*)(keys + size_t(kn) * 128 + c_chunk + v * 4);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const int dst = (panel + (v >> 1) * 2) * 32 + (v & 1) * 16 + j * 2 + group_lane;
      ((threadgroup bfloat*)kt)[dst * 4 + (k_local & 3)] = vals[j];
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (l < L) {
    #pragma clang loop unroll(full)
    for (int u = 0; u < 2; ++u) {
      float c0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      float c1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
      #pragma clang loop unroll(full)
      for (int g = 0; g < 4; ++g) {
        bfloat b[16];
        const int base = (g * 8 + u) * 32 + lane;
        const B4 b0 = kt[base];
        const B4 b1 = kt[base + 64];
        const B4 b2 = kt[base + 128];
        const B4 b3 = kt[base + 192];
        b[0] = b0[0]; b[1] = b0[1]; b[2] = b0[2]; b[3] = b0[3];
        b[4] = b1[0]; b[5] = b1[1]; b[6] = b1[2]; b[7] = b1[3];
        b[8] = b2[0]; b[9] = b2[1]; b[10] = b2[2]; b[11] = b2[3];
        b[12] = b3[0]; b[13] = b3[1]; b[14] = b3[2]; b[15] = b3[3];
        sushi_nax_mma<16, 32>(c0, a[g][0], b);
        sushi_nax_mma<16, 32>(c1, a[g][1], b);
      }
      float s[4];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        float acc = metal::max(c0[j], 0.0f) * w0
                  + metal::max(c0[4 + j], 0.0f) * w1
                  + metal::max(c1[j], 0.0f) * w2
                  + metal::max(c1[4 + j], 0.0f) * w3;
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));
        acc += metal::simd_shuffle_xor(acc, ushort(16));
        s[j] = acc;
      }
      if (r0 == 0) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const int n = n0 + u * 16 + int(cb) + j;
          if (n < nb) scores[size_t(l) * nb + n] = n < seen ? s[j] : -INFINITY;
        }
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}