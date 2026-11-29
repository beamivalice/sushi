// Sushi Cooler depthwise conv1d kernels — adapted from MLX's MIT-licensed
// mlx/backend/metal/kernels/conv.metal (Copyright (c) 2023-2024 Apple Inc.,
// see NOTICE) for depthwise_conv_1d_{float32,float16,bfloat16} in
// src/tensor/stock.zig (drops unused 2d/unfold/winograd/int64-large kernels).

#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

template <typename T, typename IdxT>
[[kernel]] void depthwise_conv_1d(
    const device T* in [[buffer(0)]],
    const device T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant const IdxT strides[3],
    constant const int& kernel_size,
    uint3 tid [[thread_position_in_grid]],
    uint3 grid_dim [[threads_per_grid]]) {
  out += (tid.z * static_cast<IdxT>(grid_dim.y) + tid.y) * grid_dim.x + tid.x;
  in += tid.z * strides[0] + tid.y * strides[1] + tid.x * strides[2];
  w += tid.x * kernel_size;

  float acc = 0.0;
  for (int i = 0; i < kernel_size; ++i) {
    acc += static_cast<float>(in[0]) * w[i];
    in += strides[1];
  }
  *out = static_cast<T>(acc);
}

// clang-format off
#define instantiate_sushi_depthconv1d(iname, itype) \
  instantiate_kernel("depthwise_conv_1d_" #iname, depthwise_conv_1d, itype, int32_t)

instantiate_sushi_depthconv1d(float32, float);
instantiate_sushi_depthconv1d(float16, half);
instantiate_sushi_depthconv1d(bfloat16, bfloat16_t);
// clang-format on
