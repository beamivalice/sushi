// Sushi Cooler function-constant SIMD floating-point quantized wrappers — wraps
// MLX's MIT-licensed fp_quantized.h (Copyright (c) 2025-2026 Apple Inc., see
// NOTICE), folding bits ({4, 8}), aligned_N ({false, true}), batched
// ({false, true}), D ({64, 128}), and vecs_per_tg ({2, 3, 4, 5}) into Metal
// function constants so mxfp4/mxfp8 share one metallib function per family/type.

#pragma once

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

constant int FC_FP_BITS [[function_constant(1)]];
constant bool FC_FP_ALIGNED [[function_constant(2)]];
constant int FC_FP_NV [[function_constant(3)]];
constant int FC_FP_D [[function_constant(4)]];
constant bool FC_FP_BATCHED [[function_constant(5)]];

template <typename T>
[[kernel]] void fp_qmv_quad_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  if (FC_FP_BATCHED) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if (FC_FP_BITS == 4) {
    if (FC_FP_D == 64) {
      fp_qmv_quad_impl<T, 32, 4, 64>(
          w, scales, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
    } else {
      fp_qmv_quad_impl<T, 32, 4, 128>(
          w, scales, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
    }
  } else {
    if (FC_FP_D == 64) {
      fp_qmv_quad_impl<T, 32, 8, 64>(
          w, scales, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
    } else {
      fp_qmv_quad_impl<T, 32, 8, 128>(
          w, scales, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
    }
  }
}

template <typename T, int results_per_simdgroup = 4>
[[kernel]] void fp_qmv_fast_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (FC_FP_BATCHED) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if (FC_FP_BITS == 4) {
    fp_qmv_fast_impl<T, 32, 4, false, results_per_simdgroup>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  } else {
    fp_qmv_fast_impl<T, 32, 8, false, results_per_simdgroup>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  }
}

template <typename T, int results_per_simdgroup = 4>
[[kernel]] void fp_qmv_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (FC_FP_BATCHED) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if (FC_FP_BITS == 4) {
    fp_qmv_impl<T, 32, 4, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  } else {
    fp_qmv_impl<T, 32, 8, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  }
}

template <typename T, int k_lanes>
[[kernel]] void fp_qmv_wide_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (FC_FP_BATCHED) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if (FC_FP_BITS == 4) {
    if (FC_FP_NV == 2) {
      fp_qmv_wide_impl<T, 32, 4, 2, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else if (FC_FP_NV == 3) {
      fp_qmv_wide_impl<T, 32, 4, 3, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else if (FC_FP_NV == 4) {
      fp_qmv_wide_impl<T, 32, 4, 4, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else {
      fp_qmv_wide_impl<T, 32, 4, 5, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    }
  } else {
    if (FC_FP_NV == 2) {
      fp_qmv_wide_impl<T, 32, 8, 2, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else if (FC_FP_NV == 3) {
      fp_qmv_wide_impl<T, 32, 8, 3, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else if (FC_FP_NV == 4) {
      fp_qmv_wide_impl<T, 32, 8, 4, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    } else {
      fp_qmv_wide_impl<T, 32, 8, 5, k_lanes>(
          w, scales, x, y, in_vec_size, out_vec_size, M, tid, simd_gid, simd_lid);
    }
  }
}

template <typename T, const int BM = 32, const int BK = 32, const int BN = 32>
[[kernel]] void fp_qmm_t_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  if (FC_FP_BATCHED) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }

  if (FC_FP_BITS == 4) {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_impl<T, 32, 4, true, false, BM, BK, BN>(
          w, scales, global_scale, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_impl<T, 32, 4, false, false, BM, BK, BN>(
          w, scales, global_scale, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
    }
  } else {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_impl<T, 32, 8, true, false, BM, BK, BN>(
          w, scales, global_scale, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_impl<T, 32, 8, false, false, BM, BK, BN>(
          w, scales, global_scale, x, y, Xs, Ws, K, N, M, K, tid, lid, simd_gid, simd_lid);
    }
  }
}

template <typename T, const int BM = 32, const int BK = 32, const int BN = 32>
[[kernel]] void fp_qmm_t_splitk_fc(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device T* x [[buffer(2)]],
    device T* y [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& k_partition_size [[buffer(7)]],
    const constant int& split_k_partition_stride [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  const int pack_factor = (FC_FP_BITS == 4) ? 2 : 1;
  constexpr int bytes_per_pack = get_bytes_per_pack();
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  const int k_start = tid.z * k_partition_size;
  x += k_start;

  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / 32;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  if (FC_FP_BITS == 4) {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_impl<T, 32, 4, true, false, BM, BK, BN>(
          (const device uint32_t*)wl, scales, nullptr, x, y, Xs, Ws, K, N, M, k_partition_size, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_impl<T, 32, 4, false, false, BM, BK, BN>(
          (const device uint32_t*)wl, scales, nullptr, x, y, Xs, Ws, K, N, M, k_partition_size, tid, lid, simd_gid, simd_lid);
    }
  } else {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_impl<T, 32, 8, true, false, BM, BK, BN>(
          (const device uint32_t*)wl, scales, nullptr, x, y, Xs, Ws, K, N, M, k_partition_size, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_impl<T, 32, 8, false, false, BM, BK, BN>(
          (const device uint32_t*)wl, scales, nullptr, x, y, Xs, Ws, K, N, M, k_partition_size, tid, lid, simd_gid, simd_lid);
    }
  }
}

template <typename T>
[[kernel]] void fp_gather_qmv_fast_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<false>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  if (FC_FP_BITS == 4) {
    fp_qmv_fast_impl<T, 32, 4, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  } else {
    fp_qmv_fast_impl<T, 32, 8, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  }
}

template <typename T>
[[kernel]] void fp_gather_qmv_fc(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<false>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  if (FC_FP_BITS == 4) {
    fp_qmv_impl<T, 32, 4, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  } else {
    fp_qmv_impl<T, 32, 8, false>(
        w, scales, global_scale, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
  }
}

template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose,
    bool has_global_scale = false>
METAL_FUNC void fp_gather_qmm_rhs_body(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device int32_t* offsets,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    const constant int& num_groups,
    uint3 tid,
    uint simd_group_id,
    uint simd_lane_id) {
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      transpose,
      BK_padded,
      transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      has_global_scale>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;

  thread mma_t mma_op(simd_group_id, simd_lane_id);

  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id,
      global_scale + group);

  if (tgp_bm == BM && (align_N || tgp_bn == BN)) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result(y, N);
  } else if (align_N || tgp_bn == BN) {
    gemm_loop_unaligned<false, true, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(BN, tgp_bm));
  } else if (tgp_bm == BM) {
    gemm_loop_unaligned<true, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, BM));
  } else {
    gemm_loop_unaligned<false, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, tgp_bm));
  }
}

template <
    typename T,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose>
[[kernel]] void fp_gather_qmm_rhs_fc(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device int32_t* offsets,
    device T* y,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    const constant int& num_groups,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  if (FC_FP_BITS == 4) {
    fp_gather_qmm_rhs_body<T, 32, 4, BM, BN, BK, WM, WN, transpose, false>(
        x, w, scales, global_scale, offsets, y, Xs, Ws, M, N, K, num_groups, tid, simd_group_id, simd_lane_id);
  } else {
    fp_gather_qmm_rhs_body<T, 32, 8, BM, BN, BK, WM, WN, transpose, false>(
        x, w, scales, global_scale, offsets, y, Xs, Ws, M, N, K, num_groups, tid, simd_group_id, simd_lane_id);
  }
}

template <typename T, int bits>
METAL_FUNC void fp_dequantize_body(
    const device uint8_t* w,
    const device uint8_t* scales,
    device T* out,
    uint2 index,
    uint2 grid_dim) {
  constexpr int pack_factor = bits == 8 ? 1 : 2;
  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t oindex = offset * pack_factor;
  size_t gindex = oindex / 32;

  out += oindex;

  auto q_scale = ((const device fp8_e8m0*)(scales))[gindex];
  auto scale = float(q_scale);

  uint val = w[offset];
#pragma clang loop unroll(full)
  for (int i = 0; i < pack_factor; i++) {
    uint8_t d;
    if constexpr (bits == 4) {
      d = (val >> (bits * i)) & 0x0f;
    } else {
      d = val;
    }
    out[i] = static_cast<T>(scale * Dequantize<bits>{}(d));
  }
}

template <typename T>
[[kernel]] void fp_dequantize_fc(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device float* global_scale [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  (void)global_scale;
  if (FC_FP_BITS == 4) {
    fp_dequantize_body<T, 4>(w, scales, out, index, grid_dim);
  } else {
    fp_dequantize_body<T, 8>(w, scales, out, index, grid_dim);
  }
}
