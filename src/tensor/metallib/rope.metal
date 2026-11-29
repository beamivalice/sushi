// Sushi Cooler RoPE kernels — instantiates MLX's MIT-licensed rope.metal
// (Copyright (c) 2023-2024 Apple Inc., see NOTICE) for int32-indexed and
// single-token RoPE only in src/tensor/stock.zig (drops unused *_large_*).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/rope.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define instantiate_sushi_rope(name, type)                             \
  instantiate_kernel("rope_single_" #name, rope_single, type)          \
  instantiate_kernel("rope_single_freqs_" #name, rope_single_freqs, type) \
  instantiate_kernel("rope_" #name, rope, type, int32_t)               \
  instantiate_kernel("rope_freqs_" #name, rope_freqs, type, int32_t)

instantiate_sushi_rope(float16, half)
instantiate_sushi_rope(bfloat16, bfloat16_t)
instantiate_sushi_rope(float32, float)
// clang-format on
