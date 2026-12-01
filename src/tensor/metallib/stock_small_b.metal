// Sushi Cooler consolidated small stock kernels (unit B) — instantiates MLX's
// MIT-licensed kernels (Copyright (c) 2023-2026 Apple Inc., see NOTICE):
// forward contiguous scan, logsumexp, forward layer_norm, and SIMD
// steel_attention (head-dim-64 tile). Split from stock_small_a.metal because
// layer_norm and rms_norm share function_constant(20), and steel/attn/mma.h
// conflicts with steel/gemm/mma.h.

#include <metal_common>
#include <metal_math>
#include <metal_simdgroup>

using namespace metal;

// clang-format off
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/utils.h"

// Suppress full MLX instantiations for selective layer_norm.
#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/layer_norm.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

// ── Forward layer norm (drops unused vjp_layer_norm*) ──
#define instantiate_sushi_layer_norm(name, itype)                         \
  instantiate_kernel("layer_norm" #name, layer_norm_single_row, itype)    \
  instantiate_kernel("layer_norm_looped" #name, layer_norm_looped, itype)

instantiate_sushi_layer_norm(float32, float)
instantiate_sushi_layer_norm(float16, half)
instantiate_sushi_layer_norm(bfloat16, bfloat16_t)

// ── Whole-file small MLX kernel (logsumexp) ──
#include "mlx/backend/metal/kernels/logsumexp.metal"

// ── Forward contiguous cumulative-sum scan (5 active dtypes) ──
#include "mlx/backend/metal/kernels/scan.h"

#define instantiate_contiguous_scan(                                    \
    name, itype, otype, op, inclusive, reverse, nreads)                 \
  template [[host_name("contig_scan_" #name)]] [[kernel]] void          \
  contiguous_scan<itype, otype, op<otype>, nreads, inclusive, reverse>( \
      const device itype* in [[buffer(0)]],                             \
      device otype* out [[buffer(1)]],                                  \
      const constant size_t& axis_size [[buffer(2)]],                   \
      uint3 gid [[threadgroup_position_in_grid]],                       \
      uint3 gsize [[threadgroups_per_grid]],                            \
      uint3 lid [[thread_position_in_threadgroup]],                     \
      uint3 lsize [[threads_per_threadgroup]],                          \
      uint simd_lane_id [[thread_index_in_simdgroup]],                  \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);

#define instantiate_scan_helper(name, itype, otype, op, nreads)                        \
  instantiate_contiguous_scan(inclusive_##name, itype, otype, op, true, false, nreads) \
  instantiate_contiguous_scan(exclusive_##name, itype, otype, op, false, false, nreads)

instantiate_scan_helper(sum_uint32_uint32,       uint32_t,    uint32_t,    CumSum, 4)
instantiate_scan_helper(sum_int32_int32,         int32_t,     int32_t,     CumSum, 4)
instantiate_scan_helper(sum_float16_float16,     half,        half,        CumSum, 4)
instantiate_scan_helper(sum_float32_float32,     float,       float,       CumSum, 4)
instantiate_scan_helper(sum_bfloat16_bfloat16,   bfloat16_t,  bfloat16_t,  CumSum, 4)

// ── SIMD full-attention (head-dim-64/96/192 tiles off NAX) ──
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

#define instantiate_sushi_attn(tname, dtype)                                      \
  instantiate_kernel(                                                             \
      "steel_attention_" #tname "_bq32_bk32_bd64_bv64_wm4_wn1_mask" #tname,       \
      attention, dtype, 32, 32, 64, 64, 4, 1, dtype, float)                       \
  instantiate_kernel(                                                             \
      "steel_attention_" #tname "_bq32_bk32_bd96_bv96_wm4_wn1_mask" #tname,       \
      attention, dtype, 32, 32, 96, 96, 4, 1, dtype, float)                       \
  instantiate_kernel(                                                             \
      "steel_attention_" #tname "_bq32_bk16_bd192_bv192_wm4_wn2_mask" #tname,     \
      attention, dtype, 32, 16, 192, 192, 4, 2, dtype, float)

instantiate_sushi_attn(float16, half);
instantiate_sushi_attn(bfloat16, bfloat16_t);
instantiate_sushi_attn(float32, float);
// clang-format on
