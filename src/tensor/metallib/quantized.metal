// Sushi Cooler SIMD affine quantized kernels — function-constant folded
// adaptation of MLX's MIT-licensed quantized.h (Copyright (c) 2023-2024 Apple
// Inc., see NOTICE) for transposed unbatched half-precision affine products
// (batch_0 only; no gather_qmm_t) and f32/f16/bf16 quantize/dequantize in
// src/tensor/{stock,quantized}.zig.
//
// Function constants:
//   0: FC_GROUP_SIZE (int: 32, 64, 128)
//   1: FC_BITS       (int: 2, 3, 4, 5, 6, 8)
//   2: FC_ALIGNED    (bool: qmm_t, qmm_t_splitk)
//   3: FC_NV         (int: 2..5, qmv_wide)
//   4: FC_D          (int: 64, 128, qmv_quad)
// 201: align_N       (bool: gather_qmm_rhs_nt)
// 202: align_K       (bool: gather_qmm_rhs_nt)

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "affine_fc.h"

#define instantiate_affine_fc(name, type) \
  instantiate_kernel(#name "_" #type, name, type)

#define instantiate_affine_qd_fc(type)        \
  instantiate_affine_fc(affine_quantize_fc, type) \
  instantiate_affine_fc(affine_dequantize_fc, type)

#define instantiate_affine_matmul_fc(type)                                                 \
  instantiate_affine_fc(affine_gather_qmv_fast_fc, type)                                   \
  instantiate_affine_fc(affine_gather_qmv_fc, type)                                        \
  instantiate_affine_fc(affine_qmv_fast_fc, type)                                          \
  instantiate_affine_fc(affine_qmv_fc, type)                                               \
  instantiate_affine_fc(affine_qmv_quad_fc, type)                                          \
  instantiate_kernel("affine_qmv_wide_fc_" #type "_kl_8", affine_qmv_wide_fc, type)        \
  instantiate_affine_fc(affine_qmm_t_fc, type)                                             \
  instantiate_affine_fc(affine_qmm_t_splitk_fc, type)                                      \
  instantiate_kernel(                                                                      \
      "affine_gather_qmm_rhs_fc_nt_" #type "_bm_16_bn_32_bk_32_wm_1_wn_2",                 \
      affine_gather_qmm_rhs_fc_nt, type, 16, 32, 32, 1, 2)

instantiate_affine_qd_fc(float)
instantiate_affine_qd_fc(float16_t)
instantiate_affine_qd_fc(bfloat16_t)

instantiate_affine_matmul_fc(float16_t)
instantiate_affine_matmul_fc(bfloat16_t)
// clang-format on
