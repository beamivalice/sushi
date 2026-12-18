const int L = q_shape[0], nb = keys_shape[0];
const int l0 = int(threadgroup_position_in_grid.y) * 8;
const int n0 = int(threadgroup_position_in_grid.x) * KT;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int l = l0 + int(sg);
const int l_max = metal::min(l0 + 7, L - 1);
const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
const int end = metal::min(nb, n0 + KT);
if (n0 >= max_seen) {
  for (int rr = l0; rr <= l_max; ++rr)
    for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
  return;
}
const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
#ifdef SUSHI_METALLIB
constexpr int IHD_CAP = 128;
#else
constexpr int IHD_CAP = IHD;
#endif
constexpr int KSTEP = KT / 2;
constexpr int CK = KSTEP / 8;
constexpr int PAD = 4;
const int RT = IH / 8, C4 = IHD / 4, KS = IHD + PAD, CS4 = C4 + 1;
using T4 = metal::vec<T, 4>;
alignas(T4) threadgroup T kt[KSTEP * (IHD_CAP + PAD)];
const ushort qid = lane >> 2;
const int fm = int((qid & 4u) | ((lane >> 1) & 3u));
const int fn = int(((qid & 2u) << 1) | ((lane & 1u) << 1));
const float wsc_v = wsc[0];
float w_reg[8];
if (l < L) {
  const size_t wb = size_t(l) * IH;
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    if (r >= RT) break;
    w_reg[r] = sushi_fc_ld(w, wb + size_t(r * 8 + fm), WDT_DT) * wsc_v;
  }
}
const device T* qr = (l < L) ? (q + size_t(l) * IH * IHD) : nullptr;
const uint total_t4 = uint(KSTEP * C4);
for (int step = 0; step < 2; ++step) {
  const int ns = n0 + step * KSTEP;
  if (ns >= nb) break;
  if (ns >= max_seen) {
    const int send = metal::min(nb, ns + KSTEP);
    for (int rr = l0; rr <= l_max; ++rr)
      for (int n = ns + int(tid); n < send; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    break;
  }
  for (uint i = tid; i < total_t4; i += 256) {
    const int row = int(i / uint(C4));
    const int col4 = int(i % uint(C4));
    const int n = ns + row;
    ((threadgroup T4*)kt)[row * CS4 + col4] = n < nb ? ((const device T4*)keys)[size_t(n) * C4 + col4] : T4(0);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (l < L) {
    if (ns >= seen) {
      const int send = metal::min(nb, ns + KSTEP);
      for (int n = ns + int(lane); n < send; n += 32) scores[size_t(l) * nb + n] = -INFINITY;
    } else {
      float s0[CK], s1[CK];
      #pragma clang loop unroll(full)
      for (int c = 0; c < CK; ++c) { s0[c] = 0.0f; s1[c] = 0.0f; }
      #pragma clang loop unroll(full)
      for (int r0 = 0; r0 < 8; r0 += 4) {
        if (r0 >= RT) break;
        metal::simdgroup_matrix<float, 8, 8> acc[4][CK];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          if (r0 + r >= RT) break;
          #pragma clang loop unroll(full)
          for (int c = 0; c < CK; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll_count(2)
        for (int d = 0; d < IHD; d += 8) {
          metal::simdgroup_matrix<T, 8, 8> a[4], b[CK];
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            if (r0 + r >= RT) break;
            metal::simdgroup_load(a[r], qr + (r0 + r) * 8 * IHD + d, IHD);
          }
          #pragma clang loop unroll(full)
          for (int c = 0; c < CK; ++c) {
            metal::simdgroup_load(b[c], kt + c * 8 * KS + d, KS, metal::ulong2(0, 0), true);
          }
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            if (r0 + r >= RT) break;
            #pragma clang loop unroll(full)
            for (int c = 0; c < CK; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
          }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          if (r0 + r >= RT) break;
          const float w_head = w_reg[r0 + r];
          #pragma clang loop unroll(full)
          for (int c = 0; c < CK; ++c) {
            const auto e = acc[r][c].thread_elements();
            s0[c] += metal::max(e[0], 0.0f) * w_head;
            s1[c] += metal::max(e[1], 0.0f) * w_head;
          }
        }
      }
      #pragma clang loop unroll(full)
      for (int c = 0; c < CK; ++c) {
        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(2));
        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(4));
        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(16));
        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(2));
        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(4));
        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(16));
      }
      if (fm == 0) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < CK; ++c) {
          const int n_even = ns + c * 8 + fn;
          if (n_even < nb) scores[size_t(l) * nb + n_even] = n_even < seen ? s0[c] : -INFINITY;
          if (n_even + 1 < nb) scores[size_t(l) * nb + n_even + 1] = (n_even + 1) < seen ? s1[c] : -INFINITY;
        }
      }
    }
  }
  if (step == 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
