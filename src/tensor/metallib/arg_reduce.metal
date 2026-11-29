// Sushi Cooler argmax kernels — instantiates MLX's MIT-licensed arg_reduce.metal
// (Copyright (c) 2023 Apple Inc., see NOTICE) for argmax_* only in
// src/tensor/reduce.zig (drops unused argmin_*).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/arg_reduce.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define instantiate_sushi_argmax(name, itype) \
  instantiate_kernel("argmax_" #name, arg_reduce_general, itype, ArgMax<itype>)

instantiate_sushi_argmax(bool_, bool)
instantiate_sushi_argmax(uint8, uint8_t)
instantiate_sushi_argmax(uint16, uint16_t)
instantiate_sushi_argmax(uint32, uint32_t)
instantiate_sushi_argmax(uint64, uint64_t)
instantiate_sushi_argmax(int8, int8_t)
instantiate_sushi_argmax(int16, int16_t)
instantiate_sushi_argmax(int32, int32_t)
instantiate_sushi_argmax(int64, int64_t)
instantiate_sushi_argmax(float16, half)
instantiate_sushi_argmax(float32, float)
instantiate_sushi_argmax(bfloat16, bfloat16_t)
// clang-format on
