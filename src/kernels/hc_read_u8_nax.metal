// SPDX-License-Identifier: Apache-2.0
// BM=16 NAX hyper-connection up-projection + sigmoid-mix + distributed INJ reduction (HC=4, BITS=8, GS=64).
// Grid: (128 * (H / 16), ceil(NROWS / 16), 1), TG: (128, 1, 1) — 4 simdgroups per TG (1 stream per simdgroup)
// over 16 hidden columns h0..h0+15 and 8,192 B XOR-swizzled TG SRAM (4 TGs/core = 160 TGs in 1 wave on 40-core GPU).
// Each row in 0..15 runs the exact same 16x16x32 NAX MMA sequence over K=0..R-1 regardless of NROWS,
// so outputs are 0-ULP width-invariant across NROWS = 1..64 with a single PSO per (H, R, INJ).
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);
const int tg_x = int(threadgroup_position_in_grid.x);
const int h0 = tg_x * 16;
const int row0 = int(threadgroup_position_in_grid.y) * 16;
const int NROWS = int(act_in_shape[0]) / R;
const int rows_rem = NROWS - row0;

if (INJ && tg_x == 0 && tid < 64u) {
  const uint r = tid >> 2;
  const uint c = tid & 3u;
  if (int(r) < rows_rem) {
    const uint rr = uint(row0) + r;
    const int NIPART = H / 32;
    const size_t base_ip = (size_t)rr * (size_t)(NIPART * 4);
    float tt = 0.0f;
    for (int b = 0; b < NIPART; ++b) tt += ipart_in[base_ip + (size_t)b * 4u + c];
    const T v = T(tt);
    const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
    inj_out[(size_t)rr * 4u + c] = sig * T(2.0f);
  }
}

// 8,192 B exact 16-byte-aligned backing for XOR-swizzled Ws[64 * 64] and float32 epilogue staging ps[4 * 16 * 16] (4,096 B).
alignas(16) threadgroup uint32_t Ws_raw[64 * 64 / 2];
threadgroup T* Ws = reinterpret_cast<threadgroup T*>(Ws_raw);

const int R_by_p = R / 4;
const int R_by_gs = R / 64;
const int base_row_in_pass = int(tid >> 2);
const int lane_in_row = int(tid & 3u);
const short2 fc = hcn_frag_coord(lane);
const device T* xa = act_in + (size_t)row0 * (size_t)R;
const threadgroup T* wt = Ws + int(sg) * 16 * 64;

hcn_acc C = hcn_acc(0);

constexpr auto mma_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 16, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<mma_desc, metal::execution_simdgroup> gemm_op;

for (int k = 0; k < R; k += 64) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int p = 0; p < 2; ++p) {
    const int bi = p * 32 + base_row_in_pass;
    const int stream = bi >> 4;
    const int wrow = stream * H + h0 + (bi & 15);
    const size_t g_off = (size_t)wrow * (size_t)R_by_gs + (size_t)(k >> 6);
    const float sc = float(uw_s[g_off]);
    const float bi_v = float(uw_b[g_off]);
    const device uint4* wp4 = (const device uint4*)(uw_q + (size_t)wrow * (size_t)R_by_p + (size_t)((k >> 2) + lane_in_row * 4));
    const uint4 wv4 = *wp4;
    const int swiz_hi = (lane_in_row ^ (bi & 3)) << 4;
    threadgroup T* dst_row = Ws + bi * 64 + swiz_hi;
    // XOR row bits into both the 16- and 4-element fields (mask 16 + 4).
    // Each unrolled store uses the same packed word across all lanes.
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const uint32_t wv = wv4[i];
      const uchar4 qb = as_type<uchar4>(wv);
      const vec<T, 4> v = vec<T, 4>(
          static_cast<T>(sc * float(qb.x) + bi_v),
          static_cast<T>(sc * float(qb.y) + bi_v),
          static_cast<T>(sc * float(qb.z) + bi_v),
          static_cast<T>(sc * float(qb.w) + bi_v));
      *(threadgroup vec<T, 4>*)(dst_row + 4 * (i ^ (bi & 3))) = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (short kk = 0; kk < 64; kk += 32) {
    const vec<T, 8> A0 = hcn_load_a<T, false>(xa + k + kk, R, fc, rows_rem);
    const vec<T, 8> A1 = hcn_load_a<T, false>(xa + k + kk + 16, R, fc, rows_rem);
    vec<T, 8> B0, B1;
    #pragma clang loop unroll(full)
    for (short r = 0; r < 2; ++r) {
      const int br = int(fc.y) + int(r) * 8;
      const int scol0 = (int(kk) + int(fc.x)) ^ ((br & 3) * 20);
      const int scol1 = (int(kk) + 16 + int(fc.x)) ^ ((br & 3) * 20);
      const vec<T, 4> q0 = *(const threadgroup vec<T, 4>*)(wt + br * 64 + scol0);
      const vec<T, 4> q1 = *(const threadgroup vec<T, 4>*)(wt + br * 64 + scol1);
      B0[4 * r] = q0[0];
      B0[4 * r + 1] = q0[1];
      B0[4 * r + 2] = q0[2];
      B0[4 * r + 3] = q0[3];
      B1[4 * r] = q1[0];
      B1[4 * r + 1] = q1[1];
      B1[4 * r + 2] = q1[2];
      B1[4 * r + 3] = q1[3];
    }
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>,
                                                                    metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
      ct_a[i] = A0[i];
      ct_a[8 + i] = A1[i];
      ct_b[i] = B0[i];
      ct_b[8 + i] = B1[i];
      ct_c[i] = C[i];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) C[i] = ct_c[i];
  }
}

// Fence last Ws read before reusing Ws_raw as float32 epilogue staging ps[4 * 16 * 16] (4,096 B).
threadgroup_barrier(mem_flags::mem_threadgroup);
// Both phases use the same fragment owner. Give each component a plane of 32 banks.
threadgroup float* ps = reinterpret_cast<threadgroup float*>(Ws_raw);
#pragma clang loop unroll(full)
for (short r = 0; r < 2; ++r) {
  const int lr = fc.y + r * 8;
  if (lr < rows_rem) {
    const size_t x_row = (size_t)(row0 + lr) * (size_t)(4 * H) + (size_t)sg * (size_t)H + (size_t)(h0 + fc.x);
    const vec<T, 4> xn = *(const device vec<T, 4>*)(xn_in + x_row);
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      const T u = static_cast<T>(C[r * 4 + c]);
      const T g = T(1.0f / (1.0f + metal::exp(-float(u))));
      ps[int(sg) * 256 + r * 128 + c * 32 + int(lane)] = float(T(float(g) * float(xn[c])));
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  #pragma clang loop unroll(full)
  for (short r = 0; r < 2; ++r) {
    const int lr = fc.y + r * 8;
    if (lr < rows_rem) {
      vec<T, 4> out4;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const int idx = r * 128 + c * 32 + int(lane);
        const float sum = (ps[idx] + ps[256 + idx]) + (ps[512 + idx] + ps[768 + idx]);
        out4[c] = T(float(T(sum)) * float(T(0.25f)));
      }
      *(device vec<T, 4>*)(mixed_out + (size_t)(row0 + lr) * (size_t)H + h0 + fc.x) = out4;
    }
  }
}
