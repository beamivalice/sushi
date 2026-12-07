// Sushi Cooler sort and searchsorted kernels — instantiates MLX's MIT-licensed
// sort.h and searchsorted.h (Copyright (c) 2023-2026 Apple Inc., see NOTICE)
// for the five active dtypes src/tensor/sort.zig dispatches (contiguous block
// sorts folded via sort_fc.h + multi-block merge sorts).

#include <metal_stdlib>

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/sort.h"
#include "mlx/backend/metal/kernels/searchsorted.h"
#include "sort_fc.h"

#define instantiate_block_sort_fc(itname, itype, bn) \
  instantiate_kernel("c_block_sort_fc_" #itname "_bn" #bn "_tn4", block_sort_fc, itype, bn, 4)

#define instantiate_multi_block_sort(vtname, vtype)                                         \
  instantiate_kernel("sort_mbsort_" #vtname "_uint32_bn512_tn4",                            \
                     mb_block_sort, vtype, uint32_t, true, 512, 4)                          \
  instantiate_kernel("partition_mbsort_" #vtname "_uint32_bn512_tn4",                       \
                     mb_block_partition, vtype, uint32_t, true, 512, 4)                     \
  instantiate_kernel("merge_mbsort_" #vtname "_uint32_bn512_tn4",                           \
                     mb_block_merge, vtype, uint32_t, true, 512, 4)

#define instantiate_sushi_sort(tname, type)                       \
  instantiate_block_sort_fc(tname, type, 32)                      \
  instantiate_block_sort_fc(tname, type, 64)                      \
  instantiate_block_sort_fc(tname, type, 128)                     \
  instantiate_block_sort_fc(tname, type, 256)                     \
  instantiate_block_sort_fc(tname, type, 512)                     \
  instantiate_multi_block_sort(tname, type)

instantiate_sushi_sort(uint32, uint32_t)
instantiate_sushi_sort(int32, int32_t)
instantiate_sushi_sort(float16, half)
instantiate_sushi_sort(float32, float)
instantiate_sushi_sort(bfloat16, bfloat16_t)

// Only src/tensor/random.zig:inverseCdf calls searchSorted (float32, right=true).
instantiate_kernel("searchsorted_float32_right", searchsorted, float, true)
// clang-format on
