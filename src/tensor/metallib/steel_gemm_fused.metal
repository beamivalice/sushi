// Sushi Cooler SIMD fused GEMM kernels — instantiates MLX's MIT-licensed
// steel_gemm_fused.h (Copyright (c) 2024 Apple Inc., see NOTICE) for only the
// 33 (dtype, transpose, tile) combinations reachable from src/tensor/matmul.zig
// `gemmTile` across all GPU classes.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h"

#define instantiate_gemm(tname, trans_a, trans_b, iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_kernel(                                                                             \
      "steel_gemm_fused_" #tname "_" #iname "_" #oname                                            \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,                                          \
      gemm, itype, bm, bn, bk, wm, wn, trans_a, trans_b, float)

#define instantiate_gemm_transpose_helper(iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_gemm(nn, false, false, iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(nt, false, true,  iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(tn, true,  false, iname, itype, oname, otype, bm, bn, bk, wm, wn)      \
  instantiate_gemm(tt, true,  true,  iname, itype, oname, otype, bm, bn, bk, wm, wn)

#define instantiate_gemm_non_nt_helper(iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_gemm(nn, false, false, iname, itype, oname, otype, bm, bn, bk, wm, wn)   \
  instantiate_gemm(tn, true,  false, iname, itype, oname, otype, bm, bn, bk, wm, wn)   \
  instantiate_gemm(tt, true,  true,  iname, itype, oname, otype, bm, bn, bk, wm, wn)

// Half-precision (float16/bfloat16): 64x32x32 is nt-only; 32x64x16 is non-nt-only.
#define instantiate_gemm_half_shapes(iname, itype, oname, otype)                    \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 64, 64, 16, 2, 2)   \
  instantiate_gemm_transpose_helper(iname, itype, oname, otype, 64, 64, 16, 1, 2)   \
  instantiate_gemm(nt, false, true, iname, itype, oname, otype, 64, 32, 32, 2, 2)   \
  instantiate_gemm_non_nt_helper(iname, itype, oname, otype, 32, 64, 16, 1, 2)

instantiate_gemm_half_shapes(float16, half, float16, half);
instantiate_gemm_half_shapes(bfloat16, bfloat16_t, bfloat16, bfloat16_t);

// float32: half_tile (64x64x16 wm1 wn2) is unreachable; 32x64x16 is nt-only.
instantiate_gemm_transpose_helper(float32, float, float32, float, 64, 64, 16, 2, 2);
instantiate_gemm_transpose_helper(float32, float, float32, float, 64, 32, 32, 2, 2);
instantiate_gemm(nt, false, true, float32, float, float32, float, 32, 64, 16, 1, 2);
// clang-format on
