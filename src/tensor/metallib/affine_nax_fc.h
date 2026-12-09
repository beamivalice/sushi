// Sushi Cooler function-constant NAX affine quantized kernels — adapted from
// MLX's MIT-licensed mlx/backend/metal/kernels/quantized_nax.h (Copyright (c)
// 2023-2025 Apple Inc., see NOTICE). Folds group_size in {32, 64, 128}, bits
// in {2, 3, 4, 5, 6, 8}, and aligned_N via Metal [[function_constant]]
// specialization while keeping BM in {32, 64} as distinct NAXTile shapes.

#pragma once

#include "affine_fc_common.h"

using namespace mlx::steel;

template <
    typename T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
METAL_FUNC void qmm_t_nax_tgp_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(BK >= AFFINE_SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(
      BK % AFFINE_SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoaderFC<
      T,
      BN,
      BK,
      BK_padded,
      WM * WN * AFFINE_SIMD_SIZE>;

  const int K_w = (K >> 3) * FC_BITS;
  const int K_g = K / FC_GROUP_SIZE;
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  auto wl = (const device uint8_t*)w;

  x += int64_t(y_row) * K;
  wl += int64_t(y_col) * K_w;
  scales += int64_t(y_col) * K_g;
  biases += int64_t(y_col) * K_g;
  y += int64_t(y_row) * N + y_col;

  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);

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

  const short sgp_sn = FC_ALIGNED ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = FC_ALIGNED ? BN : min(BN, int(N - y_col));
  const bool is_unaligned_bn = FC_ALIGNED ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += int64_t(tm) * K;

  dispatch_bool(!is_unaligned_bm, [&](auto kAlignedM) {
    dispatch_bool(FC_ALIGNED || !is_unaligned_bn, [&](auto kAlignedN) {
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
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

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
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
METAL_FUNC void qmm_t_splitk_nax_tgp_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device float* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_partition,
    const constant int& split_stride,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  static_assert(BK >= AFFINE_SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(
      BK % AFFINE_SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoaderFC<
      T,
      BN,
      BK,
      BK_padded,
      WM * WN * AFFINE_SIMD_SIZE>;

  const int K_w = (K >> 3) * FC_BITS;
  const int K_g = K / FC_GROUP_SIZE;
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;
  const int k_start = int(tid.z) * K_partition;

  auto wl = (const device uint8_t*)w;

  x += int64_t(y_row) * K + k_start;
  wl += int64_t(y_col) * K_w + int64_t(k_start >> 3) * FC_BITS;
  scales += int64_t(y_col) * K_g + k_start / FC_GROUP_SIZE;
  biases += int64_t(y_col) * K_g + k_start / FC_GROUP_SIZE;
  y += int64_t(tid.z) * split_stride + int64_t(y_row) * N + y_col;

  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);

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

  const short sgp_sn = FC_ALIGNED ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = FC_ALIGNED ? BN : min(BN, int(N - y_col));
  const bool is_unaligned_bn = FC_ALIGNED ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += int64_t(tm) * K;

  dispatch_bool(!is_unaligned_bm, [&](auto kAlignedM) {
    dispatch_bool(FC_ALIGNED || !is_unaligned_bn, [&](auto kAlignedN) {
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
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(x + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(x + kk1, K);
            } else {
              Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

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
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void affine_qmm_t_splitk_nax_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& K_partition [[buffer(8)]],
    const constant int& split_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Ws[BN * BK_padded];

  qmm_t_splitk_nax_tgp_impl_fc<T, BM, BK, BN, WM, WN>(
      w, scales, biases, x, y, Ws, K, N, M, K_partition, split_stride, tid, simd_gid, simd_lid);
}

template <
    typename T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2>
[[kernel]] void affine_qmm_t_nax_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Ws[BN * BK_padded];

  qmm_t_nax_tgp_impl_fc<T, BM, BK, BN, WM, WN>(
      w, scales, biases, x, y, Ws, K, N, M, tid, simd_gid, simd_lid);
}

template <typename T, int BM, int BN, int BK, int WM, int WN>
[[kernel]] void affine_gather_qmm_rhs_nax_fc_nt(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    const device int32_t* offsets [[buffer(4)]],
    device T* y [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const constant int& num_groups [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoaderFC<
      T,
      BN,
      BK,
      BK_padded,
      WM * WN * AFFINE_SIMD_SIZE>;

  threadgroup T Ws[BN * BK_padded];

  const int K_w = (K >> 3) * FC_BITS;
  const int K_g = K / FC_GROUP_SIZE;
  const int K_it = K / BK;
  const size_t stride_w = size_t(N) * K_w;
  const size_t stride_s = size_t(N) * K_g;

  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = int(tid.x) * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_w = short2(k_remain, tgp_bn);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += y_col_long * K_w;
  scales += y_col_long * K_g;
  biases += y_col_long * K_g;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const short sgp_sm = short(clamp(int(tgp_bm) - tm, 0, int(SM)));
  const short sgp_sn =
      align_N ? SN : min(SN, short(max(0, (N - (y_col + tn)))));

  // Threadgroup-uniform M-tail predicate so `threadgroup_barrier` protecting
  // `Ws` never sits in warp-divergent control flow (MSL §6.9).
  const bool rows_in_bounds = (y_row + BM <= M) && (tgp_bm == BM);
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  using AccumType = float;

  const bool sg_active = sgp_sm > 0;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const device T* xn = x + int64_t(tm) * K;

  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      biases + group * stride_s,
      K,
      Ws,
      simd_group_id,
      simd_lane_id);

  dispatch_bool(rows_in_bounds, [&](auto kAlignedM) {
    dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(xn + kk1, K);
            } else if (sgp_sm == SM) {
              Atile.load(xn + kk1, K);
            } else {
              Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
            }

            Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<true>{});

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
            NAXTile<T, TN, TK> Btile;

            volatile int compiler_barrier;

            const short psk = min(int(SK), max(0, (k_remain - kk1)));
            Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));

            Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<true>{});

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
