// SPDX-License-Identifier: Apache-2.0
// BM=16, BN=16, KSPLIT=4 counted-finish NAX hyper-connection down-projection + SiLU + L2-hot INJ partials (HC=4, BITS=8, GS=64).
// Grid: (256 * (R / 16), 4, ceil(NROWS / 16)), TG: (256, 1, 1) — 80 TGs on Flash-Next (2 TGs/core = 512 thr/core across all 40 cores),
// 64 TGs on Qwen4-35B-A3B. Each TG covers K_per_tg = H (8 simdgroups x 32 K/iter = 256 K/iter, zero threadgroup_barrier in K-loop)
// in exact 8,192 B XOR-swizzled TG SRAM. The last of the 4 K-splits per (tg_x, tg_z) tile reduces the 4 float partials in fixed
// order 0..3, applies SiLU, writes BF16 act_out for stock hc_read_u8_nax (3 dispatches total, 0-ULP width-invariant across NROWS=1..64),
// and resets its counter word back to 0.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tg_x = int(threadgroup_position_in_grid.x);
const int tg_y = int(threadgroup_position_in_grid.y);
const int tg_z = int(threadgroup_position_in_grid.z);
const int r0 = tg_x * 16;
const int row0 = tg_z * 16;
const int K = 4 * H;
const int NROWS = int(xn_in_shape[0]) / K;
const int rows_rem = NROWS - row0;

// 8,192 B exact 16-byte-aligned backing for 8 x (16 x 32) BF16 weight tiles and 8 x (16 x 16) float32 epilogue staging.
alignas(16) threadgroup uint32_t Ws_raw[8 * 16 * 32 / 2];
threadgroup T* wt = reinterpret_cast<threadgroup T*>(Ws_raw) + int(sg) * 16 * 32;

const int K_by_p = K / 4;
const int K_by_gs = K / 64;
const int l_row = int(lane >> 1);
const int l_half = int(lane & 1u);
// In four-element units row bit 0 selects bank bit 3 via the stride.
// XOR bits 1:2 into bits 0:1 for stores and bit 1 into bit 2 for fragment reads.
const int swiz_w = ((l_row & 6) << 1) ^ ((l_row & 2) << 3);
const int wrow = r0 + l_row;
const short2 fc = hcn_frag_coord(ushort(lane));
const device T* xa = xn_in + (size_t)row0 * (size_t)K;

hcn_acc C = hcn_acc(0);

constexpr auto mma_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 16, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<mma_desc, metal::execution_simdgroup> gemm_op;

const int k_begin = tg_y * H;
const int k_end = k_begin + H;
// Four lanes per row cache successive K iterations. Each SIMD group uses
// every fourth quantization group. Clamp the final two-iteration tail.
const int meta_row = r0 + int(lane >> 2);
const size_t meta_stride = 8 * (size_t)K_by_gs;
uint2 meta = uint2(0);
for (int k = k_begin; k < k_end; k += 256) {
  const int k_sg = k + int(sg) * 32;
  const int step = ((k - k_begin) >> 8) & 3;
  if (step == 0) {
    const int col_g = min((k_sg >> 6) + int(lane & 3u) * 4, (k_end >> 6) - 1);
    const size_t g = (size_t)meta_row * (size_t)K_by_gs + (size_t)col_g;
    meta.x = as_type<uint>(vec<T, 2>(dw_s[g], dw_b[g]));
    meta.y = as_type<uint>(vec<T, 2>(dw_s[g + meta_stride], dw_b[g + meta_stride]));
  }
  const uint2 pair = simd_shuffle(meta, ushort((l_row & 7) * 4 + step));
  const vec<T, 2> sb = as_type<vec<T, 2>>(l_row < 8 ? pair.x : pair.y);
  const float sc = float(sb.x);
  const float bi_v = float(sb.y);
  const uint4 wv4 = *(const device uint4*)(dw_q + (size_t)wrow * (size_t)K_by_p + (size_t)((k_sg >> 2) + l_half * 4));
  threadgroup T* dst_row = wt + l_row * 32;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const uint32_t wv = wv4[i];
    const uchar4 qb = as_type<uchar4>(wv);
    const vec<T, 4> v = vec<T, 4>(
        static_cast<T>(sc * float(qb.x) + bi_v),
        static_cast<T>(sc * float(qb.y) + bi_v),
        static_cast<T>(sc * float(qb.z) + bi_v),
        static_cast<T>(sc * float(qb.w) + bi_v));
    const int col = l_half * 16 + i * 4;
    *(threadgroup vec<T, 4>*)(dst_row + (col ^ swiz_w)) = v;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const vec<T, 8> A0 = hcn_load_a<T, false>(xa + k_sg, K, fc, rows_rem);
  const vec<T, 8> A1 = hcn_load_a<T, false>(xa + k_sg + 16, K, fc, rows_rem);
  vec<T, 8> B0, B1;
  #pragma clang loop unroll(full)
  for (short r = 0; r < 2; ++r) {
    const int br = int(fc.y) + int(r) * 8;
    const int bswiz = ((br & 6) << 1) ^ ((br & 2) << 3);
    const vec<T, 4> q0 = *(const threadgroup vec<T, 4>*)(wt + br * 32 + (int(fc.x) ^ bswiz));
    const vec<T, 4> q1 = *(const threadgroup vec<T, 4>*)(wt + br * 32 + ((16 + int(fc.x)) ^ bswiz));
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
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Distributed INJ partials: each tg_y owns slices_per_k = H / 128 contiguous 128-element slices
// inside its own L1/L2-hot [k_begin, k_end) span (exact 1:1 with R/16 on both Flash-Next and Qwen4).
if (INJ && sg == 0u) {
  const int NIPART = H / 32;
  const int slices_per_k = H / 128;
  const int n_tiles = R / 16;
  for (int lb = tg_x; lb < slices_per_k; lb += n_tiles) {
    const int b = tg_y * slices_per_k + lb;
    const int k_ip = b * 128 + int(lane) * 4;
    const device T* iwp = iw + (size_t)k_ip * 4;
    // Two aligned 16-byte loads per lane, preserving the four channel vectors.
    const vec<T, 8> iw01 = *(const device vec<T, 8>*)(iwp);
    const vec<T, 8> iw23 = *(const device vec<T, 8>*)(iwp + 8);
    const float4 iw0 = float4(iw01[0], iw01[1], iw01[2], iw01[3]);
    const float4 iw1 = float4(iw01[4], iw01[5], iw01[6], iw01[7]);
    const float4 iw2 = float4(iw23[0], iw23[1], iw23[2], iw23[3]);
    const float4 iw3 = float4(iw23[4], iw23[5], iw23[6], iw23[7]);
    for (int r = 0; r < 16; ++r) {
      if (r >= rows_rem) break;
      const float4 nv = float4(*(const device vec<T, 4>*)(xa + (size_t)r * (size_t)K + (size_t)k_ip));
      const float4 ip = float4(
          metal::fma(nv.x, iw0.x, metal::fma(nv.y, iw1.x, metal::fma(nv.z, iw2.x, nv.w * iw3.x))),
          metal::fma(nv.x, iw0.y, metal::fma(nv.y, iw1.y, metal::fma(nv.z, iw2.y, nv.w * iw3.y))),
          metal::fma(nv.x, iw0.z, metal::fma(nv.y, iw1.z, metal::fma(nv.z, iw2.z, nv.w * iw3.z))),
          metal::fma(nv.x, iw0.w, metal::fma(nv.y, iw1.w, metal::fma(nv.z, iw2.w, nv.w * iw3.w))));
      const float s0 = metal::simd_sum(ip.x);
      const float s1 = metal::simd_sum(ip.y);
      const float s2 = metal::simd_sum(ip.z);
      const float s3 = metal::simd_sum(ip.w);
      if (lane == 0) {
        const size_t base_ip = (size_t)(row0 + r) * (size_t)(NIPART * 4) + (size_t)b * 4u;
        ipart_out[base_ip + 0u] = s0;
        ipart_out[base_ip + 1u] = s1;
        ipart_out[base_ip + 2u] = s2;
        ipart_out[base_ip + 3u] = s3;
      }
    }
  }
}

// Fence last wt read before reusing Ws_raw as 8 x (16 x 16) float32 epilogue staging ps4[8][16][4] (8,192 B exact).
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float4* ps4 = reinterpret_cast<threadgroup float4*>(Ws_raw);
const int col4 = int(fc.x) >> 2;
#pragma clang loop unroll(full)
for (short r = 0; r < 2; ++r) {
  const int lr = int(fc.y) + int(r) * 8;
  if (lr < rows_rem) {
    ps4[int(sg) * 64 + lr * 4 + (col4 ^ (lr & 3))] = float4(C[r * 4], C[r * 4 + 1], C[r * 4 + 2], C[r * 4 + 3]);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg < 2u) {
  const int lr = int(fc.y) + int(sg) * 8;
  if (lr < rows_rem) {
    const int idx = lr * 4 + (col4 ^ (lr & 3));
    const float4 s03 = (ps4[idx] + ps4[64 + idx]) + (ps4[128 + idx] + ps4[192 + idx]);
    const float4 s47 = (ps4[256 + idx] + ps4[320 + idx]) + (ps4[384 + idx] + ps4[448 + idx]);
    const float4 v = s03 + s47;
    const size_t dst = ((size_t)(row0 + lr) * 4u + (size_t)tg_y) * (size_t)R + (size_t)(r0 + int(fc.x));
    device metal::atomic_float* dp = (device metal::atomic_float*)(dpart_out + dst);
    metal::atomic_store_explicit(dp + 0, v.x, metal::memory_order_relaxed);
    metal::atomic_store_explicit(dp + 1, v.y, metal::memory_order_relaxed);
    metal::atomic_store_explicit(dp + 2, v.z, metal::memory_order_relaxed);
    metal::atomic_store_explicit(dp + 3, v.w, metal::memory_order_relaxed);
  }
}

// Counted finish across the 4 K-splits for tile (tg_z, tg_x); aliases dead Ws_raw[0] so TG stays 8,192 B.
const uint tile_id = uint(tg_z) * uint(R / 16) + uint(tg_x);
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
if (tid == 0u) {
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
  Ws_raw[0] = (metal::atomic_fetch_add_explicit((device metal::atomic_uint*)cnt + tile_id, 1u, metal::memory_order_relaxed) == 3u) ? 1u : 0u;
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (Ws_raw[0] == 0u) return;
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);

// Last of the 4 K-splits: 256 threads map 1:1 to the 16 x 16 output tile (lr, lc), sum 0..3 + SiLU -> BF16 act_out.
const int lr = int(tid >> 4);
const int lc = int(tid & 15u);
if (lr < rows_rem) {
  const size_t base = (size_t)(row0 + lr) * (size_t)(4 * R) + (size_t)(r0 + lc);
  device metal::atomic_float* dp = (device metal::atomic_float*)(dpart_out + base);
  const float p0 = metal::atomic_load_explicit(dp + (size_t)0 * (size_t)R, metal::memory_order_relaxed);
  const float p1 = metal::atomic_load_explicit(dp + (size_t)1 * (size_t)R, metal::memory_order_relaxed);
  const float p2 = metal::atomic_load_explicit(dp + (size_t)2 * (size_t)R, metal::memory_order_relaxed);
  const float p3 = metal::atomic_load_explicit(dp + (size_t)3 * (size_t)R, metal::memory_order_relaxed);
  const T v = T((p0 + p1) + (p2 + p3));
  const T sig = T(1.0f / (1.0f + metal::exp(-float(v))));
  act_out[(size_t)(row0 + lr) * (size_t)R + (size_t)(r0 + lc)] = v * sig;
}
if (tid == 0u) {
  metal::atomic_store_explicit((device metal::atomic_uint*)cnt + tile_id, 0u, metal::memory_order_relaxed);
}
