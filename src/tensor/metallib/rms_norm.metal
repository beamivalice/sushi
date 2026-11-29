// Sushi Cooler forward RMS norm kernels — instantiates MLX's MIT-licensed
// rms_norm.metal (Copyright (c) 2024 Apple Inc., see NOTICE) for forward rms
// and rms_looped only in src/tensor/stock.zig (drops unused vjp_rms*).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/rms_norm.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define instantiate_sushi_rms(name, itype)                    \
  instantiate_kernel("rms" #name, rms_single_row, itype)      \
  instantiate_kernel("rms_looped" #name, rms_looped, itype)

instantiate_sushi_rms(float32, float)
instantiate_sushi_rms(float16, half)
instantiate_sushi_rms(bfloat16, bfloat16_t)
// clang-format on
