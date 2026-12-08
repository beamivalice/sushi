// Sushi Cooler SIMD split-K GEMM kernels — instantiates MLX's MIT-licensed
// steel_gemm_splitk.h (Copyright (c) 2024 Apple Inc., see NOTICE) via
// steel_gemm_splitk_fc.h (folding MN_aligned and K_aligned into Metal FCs).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h"
#include "steel_gemm_splitk_fc.h"

#define instantiate_gemm(                                              \
    tname, trans_a, trans_b, iname, itype, oname, otype,               \
    bm, bn, bk, wm, wn)                                                \
  instantiate_kernel(                                                  \
      "steel_gemm_splitk_fc_" #tname "_" #iname "_" #oname             \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,               \
      gemm_splitk_fc, itype, otype, bm, bn, bk, wm, wn,                \
      trans_a, trans_b)

#define instantiate_gemm_transpose_helper(iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_gemm(nn, false, false, iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(nt, false, true,  iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(tn, true,  false, iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(tt, true,  true,  iname, itype, oname, otype, bm, bn, bk, wm, wn)

#define instantiate_gemm_shapes_helper(iname, itype, oname, otype)                    \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 16, 16, 16, 2, 2)     \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 16, 32, 16, 2, 2)     \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 32, 16, 16, 2, 2)     \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 32, 32, 16, 2, 2)

instantiate_gemm_shapes_helper(float16, half, float32, float);
instantiate_gemm_shapes_helper(bfloat16, bfloat16_t, float32, float);
instantiate_gemm_shapes_helper(float32, float, float32, float);

#define instantiate_accum(oname, otype) \
  instantiate_kernel("steel_gemm_splitk_accum_" #oname "_float32", gemm_splitk_accum, float, otype)

instantiate_accum(bfloat16, bfloat16_t);
instantiate_accum(float16, half);
instantiate_accum(float32, float);
// clang-format on
