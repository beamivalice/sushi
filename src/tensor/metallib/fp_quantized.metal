// Sushi Cooler SIMD floating-point quantized kernels — function-constant
// wrappers around MLX's MIT-licensed fp_quantized.h (Copyright (c) 2025-2026
// Apple Inc., see NOTICE) for half-precision mxfp4/mxfp8 products and
// f32/f16/bf16 mxfp4/mxfp8 dequantize in src/tensor/{stock,quantized}.zig.

// clang-format off
#include "fp_fc.h"

#define instantiate_fp_fc_dequant(type) \
  instantiate_kernel("fp_dequantize_fc_" #type, fp_dequantize_fc, type)

#define instantiate_fp_fc_matmul_types(type)                                                       \
  instantiate_kernel("fp_gather_qmv_fast_fc_" #type, fp_gather_qmv_fast_fc, type)                  \
  instantiate_kernel("fp_gather_qmv_fc_" #type, fp_gather_qmv_fc, type)                            \
  instantiate_kernel("fp_qmv_fast_fc_" #type, fp_qmv_fast_fc, type)                                \
  instantiate_kernel("fp_qmv_fc_" #type, fp_qmv_fc, type)                                          \
  instantiate_kernel("fp_qmv_quad_fc_" #type, fp_qmv_quad_fc, type)                                \
  instantiate_kernel("fp_qmv_wide_fc_" #type "_kl_16", fp_qmv_wide_fc, type, 16)                   \
  instantiate_kernel("fp_qmm_t_splitk_fc_" #type, fp_qmm_t_splitk_fc, type)                        \
  instantiate_kernel("fp_qmm_t_fc_" #type, fp_qmm_t_fc, type)                                      \
  instantiate_kernel(                                                                              \
      "fp_gather_qmm_rhs_fc_nt_" #type "_bm_16_bn_32_bk_32_wm_1_wn_2",                             \
      fp_gather_qmm_rhs_fc, type, 16, 32, 32, 1, 2, true)

instantiate_fp_fc_dequant(float)
instantiate_fp_fc_dequant(bfloat16_t)
instantiate_fp_fc_dequant(float16_t)

instantiate_fp_fc_matmul_types(bfloat16_t)
instantiate_fp_fc_matmul_types(float16_t)
// clang-format on
