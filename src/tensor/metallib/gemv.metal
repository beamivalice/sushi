// Sushi Cooler GEMV and gathered GEMV kernels — instantiates MLX's MIT-licensed
// gemv.h (Copyright (c) 2023-2024 Apple Inc., see NOTICE) via gemv_fc.h
// (folding nc into function_constant(0) and gemv_wide nv into function_constant(2)).

#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/gemv.h"
#include "gemv_fc.h"

using namespace metal;

// clang-format off
#define instantiate_gemv_fc(name, itype, bm, bn, sm, sn, tm, tn)      \
  instantiate_kernel(                                                 \
      "gemv_fc_" #name "_bm" #bm "_bn" #bn "_sm" #sm "_sn" #sn        \
      "_tm" #tm "_tn" #tn "_axpby0",                                  \
      gemv_fc, itype, bm, bn, sm, sn, tm, tn)

#define instantiate_gemv_blocks(name, itype)          \
  instantiate_gemv_fc(name, itype, 1, 8, 1, 32, 4, 4) \
  instantiate_gemv_fc(name, itype, 1, 8, 1, 32, 1, 4) \
  instantiate_gemv_fc(name, itype, 1, 1, 8,  4, 4, 4) \
  instantiate_gemv_fc(name, itype, 1, 1, 8,  4, 1, 4) \
  instantiate_gemv_fc(name, itype, 4, 1, 1, 32, 1, 4) \
  instantiate_gemv_fc(name, itype, 4, 1, 1, 32, 4, 4) \
  instantiate_gemv_fc(name, itype, 8, 1, 1, 32, 4, 4)

instantiate_gemv_blocks(float32, float);
instantiate_gemv_blocks(float16, half);
instantiate_gemv_blocks(bfloat16, bfloat16_t);

#define instantiate_gemv_bs_helper(nm, itype, bm, bn, sm, sn, tm, tn) \
  instantiate_kernel(                                                 \
      "gemv_gather_" #nm "_bm" #bm "_bn" #bn "_sm" #sm                \
      "_sn" #sn "_tm" #tm "_tn" #tn,                                  \
      gemv_gather, itype, bm, bn, sm, sn, tm, tn)

#define instantiate_gemv_bs_blocks(name, itype)               \
  instantiate_gemv_bs_helper(name, itype, 4, 1, 1, 32, 1, 4)  \
  instantiate_gemv_bs_helper(name, itype, 4, 1, 1, 32, 4, 4)  \
  instantiate_gemv_bs_helper(name, itype, 8, 1, 1, 32, 4, 4)

instantiate_gemv_bs_blocks(float32, float);
instantiate_gemv_bs_blocks(float16, half);
instantiate_gemv_bs_blocks(bfloat16, bfloat16_t);

#define instantiate_gemv_t_fc(name, itype, bm, bn, sm, sn, tm, tn)    \
  instantiate_kernel(                                                 \
      "gemv_t_fc_" #name "_bm" #bm "_bn" #bn "_sm" #sm "_sn" #sn      \
      "_tm" #tm "_tn" #tn "_axpby0",                                  \
      gemv_t_fc, itype, bm, bn, sm, sn, tm, tn)

#define instantiate_gemv_t_blocks(name, itype)          \
  instantiate_gemv_t_fc(name, itype, 1,  2, 8, 4, 4, 1) \
  instantiate_gemv_t_fc(name, itype, 1,  2, 8, 4, 4, 4) \
  instantiate_gemv_t_fc(name, itype, 1,  4, 8, 4, 4, 4) \
  instantiate_gemv_t_fc(name, itype, 1, 16, 8, 4, 4, 4) \
  instantiate_gemv_t_fc(name, itype, 1, 16, 4, 8, 4, 4)

instantiate_gemv_t_blocks(float32, float);
instantiate_gemv_t_blocks(float16, half);
instantiate_gemv_t_blocks(bfloat16, bfloat16_t);

#define instantiate_gemv_t_bs_helper(nm, itype, bm, bn, sm, sn, tm, tn) \
  instantiate_kernel(                                                   \
      "gemv_t_gather_" #nm "_bm" #bm "_bn" #bn "_sm" #sm                \
      "_sn" #sn "_tm" #tm "_tn" #tn,                                    \
      gemv_t_gather, itype, bm, bn, sm, sn, tm, tn)

#define instantiate_gemv_t_bs_blocks(name, itype)              \
  instantiate_gemv_t_bs_helper(name, itype, 1,  2, 8, 4, 4, 1) \
  instantiate_gemv_t_bs_helper(name, itype, 1,  2, 8, 4, 4, 4) \
  instantiate_gemv_t_bs_helper(name, itype, 1,  4, 8, 4, 4, 4) \
  instantiate_gemv_t_bs_helper(name, itype, 1, 16, 8, 4, 4, 4) \
  instantiate_gemv_t_bs_helper(name, itype, 1, 16, 4, 8, 4, 4)

instantiate_gemv_t_bs_blocks(float32, float);
instantiate_gemv_t_bs_blocks(float16, half);
instantiate_gemv_t_bs_blocks(bfloat16, bfloat16_t);

#define instantiate_gemv_wide_fc_helper(name, itype, kl) \
  instantiate_kernel(                                    \
      "gemv_wide_fc_" #name "_kl" #kl,                   \
      gemv_wide_fc, itype, kl)

instantiate_gemv_wide_fc_helper(float16, half, 16);
instantiate_gemv_wide_fc_helper(bfloat16, bfloat16_t, 16);
instantiate_gemv_wide_fc_helper(float16, half, 32);
instantiate_gemv_wide_fc_helper(bfloat16, bfloat16_t, 32);
// clang-format on
