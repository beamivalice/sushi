// Sushi Cooler forward layer norm kernels — instantiates MLX's MIT-licensed
// layer_norm.metal (Copyright (c) 2024 Apple Inc., see NOTICE) for forward
// layer_norm and layer_norm_looped only in src/tensor/stock.zig (drops unused
// vjp_layer_norm*).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/layer_norm.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define instantiate_sushi_layer_norm(name, itype)                         \
  instantiate_kernel("layer_norm" #name, layer_norm_single_row, itype)    \
  instantiate_kernel("layer_norm_looped" #name, layer_norm_looped, itype)

instantiate_sushi_layer_norm(float32, float)
instantiate_sushi_layer_norm(float16, half)
instantiate_sushi_layer_norm(bfloat16, bfloat16_t)
// clang-format on
