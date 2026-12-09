// Sushi Cooler function-constant NAX floating-point quantized wrappers — wraps
// MLX's MIT-licensed fp_quantized_nax.h (Copyright (c) 2025-2026 Apple Inc.,
// see NOTICE), folding bits ({4, 8}), aligned_N ({false, true}), and batched
// ({false, true}) into Metal function constants so mxfp4/mxfp8 share one NAX
// metallib function per (T, BM) tile.

#pragma once

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/fp_quantized_nax.h"

constant int FC_FP_BITS [[function_constant(1)]];
constant bool FC_FP_ALIGNED [[function_constant(2)]];
constant bool FC_FP_BATCHED [[function_constant(5)]];

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2,
    typename Wtype = bfloat>
METAL_FUNC void fp_qmm_t_splitk_nax_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device float* y,
    threadgroup Wtype* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_partition,
    const constant int& split_stride,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      false>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;
  const int k_start = int(tid.z) * K_partition;

  auto wl = (const device uint8_t*)w;

  x += int64_t(y_row) * K + k_start;
  wl += int64_t(y_col) * K_w + int64_t(k_start) * bytes_per_pack / pack_factor;
  scales += int64_t(y_col) * K_g + k_start / group_size;
  y += int64_t(tid.z) * split_stride + int64_t(y_row) * N + y_col;

  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid, nullptr);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  const short sgp_sm = min(int(SM), M - (y_row + tm));
  // Threadgroup-uniform M-tail predicate so `threadgroup_barrier` inside the K loop
  // never sits in warp-divergent control flow (MSL §6.9).
  const bool is_unaligned_bm = (y_row + BM > M);

  const short sgp_sn = aligned_N ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - y_col));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += int64_t(tm) * K;

  dispatch_bool(!is_unaligned_bm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_partition; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sgp_sm > 0) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<Wtype, BK_padded, 1>(Ws + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<transpose_a>{},
                Btile,
                metal::bool_constant<transpose_b>{});

            (void)compiler_barrier;
          }
        }

        x += BK;
        loader_w.next();
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + int64_t(tm) * N + tn, N);
      } else if (sgp_sm == SM && (kAlignedN.value || sgp_sn == SN)) {
        Dtile.store(y + int64_t(tm) * N + tn, N);
      } else {
        Dtile.store_safe(y + int64_t(tm) * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <
    typename T,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_splitk_nax_fc(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device T* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& K_partition [[buffer(7)]],
    const constant int& split_stride [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  threadgroup Wtype Ws[BN * BK_padded];

  if (FC_FP_BITS == 4) {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_splitk_nax_impl<T, 32, 4, true, BM, BK, BN, WM, WN, Wtype>(
          w, scales, x, y, Ws, K, N, M, K_partition, split_stride, tid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_splitk_nax_impl<T, 32, 4, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, x, y, Ws, K, N, M, K_partition, split_stride, tid, simd_gid, simd_lid);
    }
  } else {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_splitk_nax_impl<T, 32, 8, true, BM, BK, BN, WM, WN, Wtype>(
          w, scales, x, y, Ws, K, N, M, K_partition, split_stride, tid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_splitk_nax_impl<T, 32, 8, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, x, y, Ws, K, N, M, K_partition, split_stride, tid, simd_gid, simd_lid);
    }
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const bool has_global_scale = false,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2,
    typename Wtype = bfloat>
METAL_FUNC void fp_qmm_t_nax_fc_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    threadgroup Wtype* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      has_global_scale>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  auto wl = (const device uint8_t*)w;

  x += int64_t(y_row) * K;
  wl += int64_t(y_col) * K_w;
  scales += int64_t(y_col) * K_g;
  y += int64_t(y_row) * N + y_col;

  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid, global_scale);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  const short sgp_sm = min(int(SM), M - (y_row + tm));
  // Threadgroup-uniform M-tail predicate so `threadgroup_barrier` protecting
  // `Ws` never sits in warp-divergent control flow (MSL §6.9).
  const bool is_unaligned_bm = (y_row + BM > M);

  const short sgp_sn = aligned_N ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - y_col));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += int64_t(tm) * K;

  dispatch_bool(!is_unaligned_bm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sgp_sm > 0) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<Wtype, BK_padded, 1>(Ws + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<transpose_a>{},
                Btile,
                metal::bool_constant<transpose_b>{});

            (void)compiler_barrier;
          }
        }

        x += BK;
        loader_w.next();
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + int64_t(tm) * N + tn, N);
      } else if (sgp_sm == SM && sgp_sn == SN) {
        Dtile.store(y + int64_t(tm) * N + tn, N);
      } else if (sgp_sm > 0 && sgp_sn > 0) {
        Dtile.store_safe(
            y + int64_t(tm) * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <
    typename T,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_nax_fc(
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

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  threadgroup Wtype Ws[BN * BK_padded];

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
      fp_qmm_t_nax_fc_impl<T, 32, 4, true, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, global_scale, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_nax_fc_impl<T, 32, 4, false, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, global_scale, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
    }
  } else {
    if (FC_FP_ALIGNED) {
      fp_qmm_t_nax_fc_impl<T, 32, 8, true, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, global_scale, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
    } else {
      fp_qmm_t_nax_fc_impl<T, 32, 8, false, false, BM, BK, BN, WM, WN, Wtype>(
          w, scales, global_scale, x, y, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
    }
  }
}

template <
    typename T,
    int group_size,
    const int bits,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose,
    bool has_global_scale = false,
    typename Wtype = bfloat>
METAL_FUNC void fp_gather_qmm_rhs_nax_body(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device int32_t* offsets,
    device T* y,
    threadgroup Wtype* Ws,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    const constant int& num_groups,
    uint3 tid,
    uint simd_group_id,
    uint simd_lane_id) {
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int BN_padded = (BN + 16 / sizeof(Wtype));

  using loader_w_t = QuantizedBlockLoader<
      Wtype,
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
  const size_t stride_w = transpose ? size_t(N) * size_t(K_w) : size_t(K) * size_t(N_w);
  const size_t stride_s = transpose ? size_t(N) * size_t(K_g) : size_t(K) * size_t(N_g);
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
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const short sgp_sm = short(clamp(int(tgp_bm) - tm, 0, int(SM)));
  const short sgp_sn = align_N ? SN : min(int(SN), max(0, (N - (y_col + tn))));

  // Threadgroup-uniform M-tail predicate so `threadgroup_barrier` protecting
  // `Ws` never sits in warp-divergent control flow (MSL §6.9).
  const bool rows_in_bounds = (y_row + BM <= M) && (tgp_bm == BM);
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  constexpr short BR = transpose ? TN : TK;
  constexpr short BC = transpose ? TK : TN;

  using AccumType = float;

  const bool sg_active = sgp_sm > 0;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const device T* xn = x + int64_t(tm) * K;

  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id,
      global_scale + group);

  dispatch_bool(rows_in_bounds, [&](auto kAlignedM) {
    dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(
              transpose ? short2(BK, tgp_bn) : short2(tgp_bn, BK));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(xn + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(xn + kk1, K);
            } else {
              Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
            }

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }

        xn += BK;
        loader_w.next();
      }

      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_w.load_safe(tile_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            const short psk = min(int(SK), max(0, (k_remain - kk1)));
            Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kAlignedN.value) {
        if (sgp_sm == SM) {
          Dtile.store(y + int64_t(tm) * N + tn, N);
        } else {
          Dtile.store_slice(
              y + int64_t(tm) * N + tn, N, short2(0, 0), short2(SN, sgp_sm));
        }
      } else {
        Dtile.store_slice(
            y + int64_t(tm) * N + tn, N, short2(0, 0), short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <
    typename T,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_rhs_nax_fc(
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
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int BN_padded = (BN + 16 / sizeof(Wtype));
  threadgroup Wtype Ws[transpose ? BN * BK_padded : BK * BN_padded];

  if (FC_FP_BITS == 4) {
    fp_gather_qmm_rhs_nax_body<T, 32, 4, BM, BN, BK, WM, WN, transpose, false, Wtype>(
        x, w, scales, global_scale, offsets, y, Ws, M, N, K, num_groups, tid, simd_group_id, simd_lane_id);
  } else {
    fp_gather_qmm_rhs_nax_body<T, 32, 8, BM, BN, BK, WM, WN, transpose, false, Wtype>(
        x, w, scales, global_scale, offsets, y, Ws, M, N, K, num_groups, tid, simd_group_id, simd_lane_id);
  }
}
