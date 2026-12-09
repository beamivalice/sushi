// Sushi Cooler NAX affine quantized kernels — function-constant folded
// adaptation of MLX's MIT-licensed quantized_nax.h (Copyright (c) 2023-2025
// Apple Inc., see NOTICE) for transposed unbatched half-precision affine
// products (batch_0 only; no gather_qmm_t_nax) in src/tensor/quantized.zig.
//
// Function constants:
//   0: FC_GROUP_SIZE (int: 32, 64, 128)
//   1: FC_BITS       (int: 2, 3, 4, 5, 6, 8)
//   2: FC_ALIGNED    (bool: qmm_t_nax)
// 201: align_N       (bool: gather_qmm_rhs_nax_nt)
// 202: align_K       (bool: gather_qmm_rhs_nax_nt)

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "affine_nax_fc.h"

#define instantiate_affine_qmm_t_nax_fc(type, bm, bn, bk, wm, wn)                                 \
  instantiate_kernel(                                                                             \
      "affine_qmm_t_nax_fc_" #type "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,             \
      affine_qmm_t_nax_fc, type, bm, bk, bn, wm, wn)

#define instantiate_affine_qmm_t_splitk_nax_fc(type, bm, bn, bk, wm, wn)                          \
  instantiate_kernel(                                                                             \
      "affine_qmm_t_splitk_nax_fc_" #type "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,      \
      affine_qmm_t_splitk_nax_fc, type, bm, bk, bn, wm, wn)

#define instantiate_affine_gather_qmm_rhs_nax_fc_nt(type, bm, bn, bk, wm, wn)                     \
  instantiate_kernel(                                                                             \
      "affine_gather_qmm_rhs_nax_fc_nt_" #type "_bm_" #bm "_bn_" #bn "_bk_" #bk "_wm_" #wm "_wn_" #wn, \
      affine_gather_qmm_rhs_nax_fc_nt, type, bm, bn, bk, wm, wn)

#define instantiate_affine_nax_fc(type)                                    \
  instantiate_affine_qmm_t_nax_fc(type, 64, 64, 64, 2, 2)                  \
  instantiate_affine_qmm_t_nax_fc(type, 32, 64, 64, 2, 2)                  \
  instantiate_affine_qmm_t_splitk_nax_fc(type, 64, 64, 64, 2, 2)           \
  instantiate_affine_qmm_t_splitk_nax_fc(type, 32, 64, 64, 2, 2)           \
  instantiate_affine_gather_qmm_rhs_nax_fc_nt(type, 64, 64, 64, 2, 2)      \
  instantiate_affine_gather_qmm_rhs_nax_fc_nt(type, 32, 64, 64, 2, 2)

instantiate_affine_nax_fc(float16_t)
instantiate_affine_nax_fc(bfloat16_t)
// clang-format on
