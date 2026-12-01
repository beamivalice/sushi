// Sushi Cooler consolidated small stock kernels (unit A) — instantiates MLX's
// MIT-licensed kernels (Copyright (c) 2023-2026 Apple Inc., see NOTICE):
// rope, argmax (arg_reduce), forward rms_norm, softmax, dot, gather_mm_offsets,
// steel_conv, depthwise_conv_1d (conv), and contiguous rbitsc (random).
// Split from stock_small_b.metal because rms_norm and layer_norm share
// function_constant(20), and steel/gemm/mma.h conflicts with steel/attn/mma.h.

#include <metal_common>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

// Suppress full MLX instantiations for selective units.
#undef instantiate_kernel
#define instantiate_kernel(name, func, ...)

#include "mlx/backend/metal/kernels/rope.metal"
#include "mlx/backend/metal/kernels/arg_reduce.metal"
#include "mlx/backend/metal/kernels/rms_norm.metal"

#undef instantiate_kernel
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

// ── RoPE (int32-indexed and single-token; drops unused *_large_*) ──
#define instantiate_sushi_rope(name, type)                                \
  instantiate_kernel("rope_single_" #name, rope_single, type)             \
  instantiate_kernel("rope_single_freqs_" #name, rope_single_freqs, type) \
  instantiate_kernel("rope_" #name, rope, type, int32_t)                  \
  instantiate_kernel("rope_freqs_" #name, rope_freqs, type, int32_t)

instantiate_sushi_rope(float16, half)
instantiate_sushi_rope(bfloat16, bfloat16_t)
instantiate_sushi_rope(float32, float)

// ── Argmax (drops unused argmin_*) ──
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

// ── Forward RMS norm (drops unused vjp_rms*) ──
#define instantiate_sushi_rms(name, itype)               \
  instantiate_kernel("rms" #name, rms_single_row, itype) \
  instantiate_kernel("rms_looped" #name, rms_looped, itype)

instantiate_sushi_rms(float32, float)
instantiate_sushi_rms(float16, half)
instantiate_sushi_rms(bfloat16, bfloat16_t)

// ── Whole-file small MLX kernels (softmax, dot, gather_mm_offsets) ──
#include "mlx/backend/metal/kernels/softmax.metal"
#include "mlx/backend/metal/kernels/dot.metal"
#include "mlx/backend/metal/kernels/gather_mm_offsets.metal"

// ── Steel dilated depthwise conv1d (1ch tile) ──
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"
#include "mlx/backend/metal/kernels/steel/conv/conv.h"
#include "mlx/backend/metal/kernels/steel/conv/params.h"
#include "mlx/backend/metal/kernels/steel/conv/kernels/steel_conv.h"

#define instantiate_sushi_conv_1ch(name, itype)                                       \
  template [[host_name("implicit_gemm_conv_2d_" #name                                 \
                       "_bm32_bn8_bk16_wm4_wn1_channel_1_filter_l")]] [[kernel]] void \
  implicit_gemm_conv_2d<itype, 32, 8, 16, 4, 1, 1, false>(                            \
      const device itype* A [[buffer(0)]],                                            \
      const device itype* B [[buffer(1)]],                                            \
      device itype* C [[buffer(2)]],                                                  \
      const constant MLXConvParams<2>* params [[buffer(3)]],                          \
      const constant ImplicitGemmConv2DParams* gemm_params [[buffer(4)]],             \
      uint3 tid [[threadgroup_position_in_grid]],                                     \
      uint3 lid [[thread_position_in_threadgroup]],                                   \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                               \
      uint simd_lid [[thread_index_in_simdgroup]]);

instantiate_sushi_conv_1ch(float32, float);
instantiate_sushi_conv_1ch(float16, half);
instantiate_sushi_conv_1ch(bfloat16, bfloat16_t);
// clang-format on

// ── Depthwise conv1d (adapted from MLX conv.metal; drops 2d/unfold/winograd/int64) ──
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

// ── Contiguous random bits (adapted from MLX random.metal; drops strided rbits) ──
static constexpr constant uint32_t rotations[2][4] = {
    {13, 15, 26, 6},
    {17, 29, 16, 24}};

union rbits {
  uint2 val;
  uchar4 bytes[2];
};

rbits threefry2x32_hash(const thread uint2& key, uint2 count) {
  uint4 ks = {key.x, key.y, key.x ^ key.y ^ 0x1BD11BDA};

  rbits v;
  v.val.x = count.x + ks[0];
  v.val.y = count.y + ks[1];

  for (int i = 0; i < 5; ++i) {
    for (auto r : rotations[i % 2]) {
      v.val.x += v.val.y;
      v.val.y = (v.val.y << r) | (v.val.y >> (32 - r));
      v.val.y ^= v.val.x;
    }
    v.val.x += ks[(i + 1) % 3];
    v.val.y += ks[(i + 2) % 3] + i + 1;
  }

  return v;
}

[[kernel]] void rbitsc(
    device const uint32_t* keys,
    device char* out,
    constant const bool& odd,
    constant const ulong& bytes_per_key,
    uint2 grid_dim [[threads_per_grid]],
    uint2 index [[thread_position_in_grid]]) {
  auto kidx = 2 * index.x;
  auto key = uint2(keys[kidx], keys[kidx + 1]);
  auto half_size = grid_dim.y - odd;
  out += index.x * bytes_per_key;
  bool drop_last = odd && (index.y == half_size);
  auto bits = threefry2x32_hash(
      key, uint2(index.y, drop_last ? 0 : index.y + grid_dim.y));
  size_t idx = size_t(index.y) << 2;
  for (int i = 0; i < 4; ++i) {
    out[idx + i] = bits.bytes[0][i];
  }
  if (!drop_last) {
    idx = (drop_last ? 0 : size_t(index.y) + grid_dim.y) << 2;
    if ((index.y + 1) == half_size && (bytes_per_key % 4) > 0) {
      int edge_bytes = (bytes_per_key % 4);
      for (int i = 0; i < edge_bytes; ++i) {
        out[idx + i] = bits.bytes[1][i];
      }
    } else {
      for (int i = 0; i < 4; ++i) {
        out[idx + i] = bits.bytes[1][i];
      }
    }
  }
}
