// Sushi Cooler NAX floating-point quantized kernels — function-constant
// wrappers around MLX's MIT-licensed fp_quantized_nax.h (Copyright (c)
// 2025-2026 Apple Inc., see NOTICE) for half-precision mxfp4 and mxfp8
// products in src/tensor/quantized.zig.

// clang-format off
#include "fp_nax_fc.h"

#define instantiate_fp_nax_fc_qmm(type, bm, bn, bk, wm, wn)                                     \
  instantiate_kernel(                                                                           \
      "fp_qmm_t_nax_fc_" #type "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,               \
      fp_qmm_t_nax_fc, type, bm, bk, bn, wm, wn)

#define instantiate_fp_nax_fc_qmm_splitk(type, bm, bn, bk, wm, wn)                              \
  instantiate_kernel(                                                                           \
      "fp_qmm_t_splitk_nax_fc_" #type "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,        \
      fp_qmm_t_splitk_nax_fc, type, bm, bk, bn, wm, wn)

#define instantiate_fp_nax_fc_rhs_nt(type, bm, bn, bk, wm, wn)                                  \
  instantiate_kernel(                                                                           \
      "fp_gather_qmm_rhs_nax_fc_nt_" #type "_bm_" #bm "_bn_" #bn "_bk_" #bk "_wm_" #wm "_wn_" #wn, \
      fp_gather_qmm_rhs_nax_fc, type, bm, bn, bk, wm, wn, true)

#define instantiate_fp_nax_fc_types(type)                \
  instantiate_fp_nax_fc_qmm(type, 64, 64, 64, 2, 2)      \
  instantiate_fp_nax_fc_qmm(type, 32, 64, 64, 2, 2)      \
  instantiate_fp_nax_fc_qmm_splitk(type, 64, 64, 64, 2, 2) \
  instantiate_fp_nax_fc_qmm_splitk(type, 32, 64, 64, 2, 2) \
  instantiate_fp_nax_fc_rhs_nt(type, 64, 64, 64, 2, 2)   \
  instantiate_fp_nax_fc_rhs_nt(type, 32, 64, 64, 2, 2)

instantiate_fp_nax_fc_types(bfloat16_t)
instantiate_fp_nax_fc_types(float16_t)
// clang-format on
