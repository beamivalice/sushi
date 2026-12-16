// Sushi Cooler function-constant SIMD affine quantized kernels — adapted from
// MLX's MIT-licensed mlx/backend/metal/kernels/quantized.h (Copyright (c)
// 2023-2024 Apple Inc., see NOTICE). Folds group_size in {32, 64, 128}, bits
// in {2, 3, 4, 5, 6, 8}, aligned_N, nv in {2..5}, and D in {64, 128} via Metal
// [[function_constant]] specialization while preserving exact arithmetic and
// threadgroup memory layout.

#pragma once

#include "affine_fc_common.h"

constant int FC_NV [[function_constant(3)]];
constant int FC_D [[function_constant(4)]];

// Single-pack load_vector_fc used by qmv_impl_fc (1 pack/thread). Inside each
// FC_BITS arm the trip count is a C++ constexpr, and always_inline preserves
// air-buffer-no-alias metadata and full SROA of x_thread.
template <typename T, typename U>
AFFINE_FC_INLINE U load_vector_fc(const device T* x, thread U* x_thread) {
  U sum = 0;

  if (FC_BITS == 2) {
    constexpr int vpt = 16;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (FC_BITS == 3) {
    constexpr int vpt = 8;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (FC_BITS == 4) {
    constexpr int vpt = 8;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (FC_BITS == 5) {
    constexpr int vpt = 8;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (FC_BITS == 6) {
    constexpr int vpt = 4;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (FC_BITS == 8) {
    constexpr int vpt = 4;
#pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename T, typename U>
AFFINE_FC_INLINE U load_vector_pow2_16_fc(
    const device T* x,
    thread U* x_thread,
    U sum = 0) {
  if (FC_BITS == 2) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (FC_BITS == 4) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (FC_BITS == 8) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename T, typename U>
AFFINE_FC_INLINE U load_vector_safe_fc(
    const device T* x,
    thread U* x_thread,
    int values_per_thread,
    int N) {
  U sum = 0;

  if (FC_BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (FC_BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (FC_BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (FC_BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (FC_BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (FC_BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }

  return sum;
}

template <typename U>
AFFINE_FC_INLINE U qdot_fc(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  U accum = 0;

  if (FC_BITS == 2) {
    constexpr int vpt = 16;
#pragma clang loop unroll(full)
    for (int i = 0; i < (vpt / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (FC_BITS == 3) {
    accum += (w[0] & 0x07) * x_thread[0];
    accum += (w[0] & 0x38) * x_thread[1];
    accum += (w[0] & 0xc0) * x_thread[2];
    accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);
    accum += (w[1] & 0x0e) * x_thread[3];
    accum += (w[1] & 0x70) * x_thread[4];
    accum += (w[1] & 0x80) * x_thread[5];
    accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);
    accum += (w[2] & 0x1c) * x_thread[6];
    accum += (w[2] & 0xe0) * x_thread[7];
  } else if (FC_BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (FC_BITS == 5) {
    accum += (w[0] & 0x1f) * x_thread[0];
    accum += (w[0] & 0xe0) * x_thread[1];
    accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
    accum += (w[1] & 0x7c) * x_thread[2];
    accum += (w[1] & 0x80) * x_thread[3];
    accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
    accum += (w[2] & 0xf0) * x_thread[4];
    accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
    accum += (w[3] & 0x3e) * x_thread[5];
    accum += (w[3] & 0xc0) * x_thread[6];
    accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
    accum += (w[4] & 0xf8) * x_thread[7];
  } else if (FC_BITS == 6) {
    accum += (w[0] & 0x3f) * x_thread[0];
    accum += (w[0] & 0xc0) * x_thread[1];
    accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);
    accum += (w[1] & 0xf0) * x_thread[2];
    accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);
    accum += (w[2] & 0xfc) * x_thread[3];
  } else if (FC_BITS == 8) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename U>
AFFINE_FC_INLINE U qdot_pow2_accum16_fc(
    const device uint8_t* w,
    const thread U* x_thread,
    U accum = 0) {
  if (FC_BITS == 2) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (FC_BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (FC_BITS == 8) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return accum;
}

template <typename U>
AFFINE_FC_INLINE U qdot_safe_fc(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum,
    int N) {
  U accum = 0;

  if (FC_BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (FC_BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      const thread U* xt = x_thread + 8 * i;
      const device uint8_t* wt = w + 3 * i;

      accum += (wt[0] & 0x07) * xt[0];
      accum += (wt[0] & 0x38) * xt[1];
      accum += (wt[0] & 0xc0) * xt[2];
      accum += (wt[1] & 0x01) * (xt[2] * 256.0f);

      accum += (wt[1] & 0x0e) * xt[3];
      accum += (wt[1] & 0x70) * xt[4];
      accum += (wt[1] & 0x80) * xt[5];
      accum += (wt[2] & 0x03) * (xt[5] * 256.0f);

      accum += (wt[2] & 0x1c) * xt[6];
      accum += (wt[2] & 0xe0) * xt[7];
    }
  } else if (FC_BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (FC_BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      const thread U* xt = x_thread + 8 * i;
      const device uint8_t* wt = w + 5 * i;

      accum += (wt[0] & 0x1f) * xt[0];
      accum += (wt[0] & 0xe0) * xt[1];
      accum += (wt[1] & 0x3) * (xt[1] * 256.0f);
      accum += (wt[1] & 0x7c) * xt[2];
      accum += (wt[1] & 0x80) * xt[3];
      accum += (wt[2] & 0xf) * (xt[3] * 256.0f);
      accum += (wt[2] & 0xf0) * xt[4];
      accum += (wt[3] & 0x1) * (xt[4] * 256.0f);
      accum += (wt[3] & 0x3e) * xt[5];
      accum += (wt[3] & 0xc0) * xt[6];
      accum += (wt[4] & 0x7) * (xt[6] * 256.0f);
      accum += (wt[4] & 0xf8) * xt[7];
    }
  } else if (FC_BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      const thread U* xt = x_thread + 4 * i;
      const device uint8_t* wt = w + 3 * i;

      accum += (wt[0] & 0x3f) * xt[0];

      accum += (wt[0] & 0xc0) * xt[1];
      accum += (wt[1] & 0x0f) * (xt[1] * 256.0f);

      accum += (wt[1] & 0xf0) * xt[2];
      accum += (wt[2] & 0x03) * (xt[2] * 256.0f);

      accum += (wt[2] & 0xfc) * xt[3];
    }
  } else if (FC_BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename T>
METAL_FUNC void adjust_matrix_offsets_gather(
    const device T*& x,
    const device uint32_t*& w,
    const device T*& scales,
    const device T*& biases,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    size_t output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid) {
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
    biases += w_idx * b_strides[0];
  } else {
    ulong3 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, b_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
    biases += idx.z;
  }
  y += size_t(tid.z) * output_stride;
}

template <typename T>
METAL_FUNC void qmv_quad_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint quad_gid,
    uint quad_lid) {
  constexpr int quads_per_simd = AFFINE_SIMD_SIZE / AFFINE_QUAD_SIZE;
  const int pack_factor = 32 / FC_BITS;
  const int values_per_thread = FC_D / AFFINE_QUAD_SIZE;
  const int packs_per_thread = values_per_thread / pack_factor;
  const int scale_step_per_thread = FC_GROUP_SIZE / values_per_thread;
  constexpr int results_per_quadgroup = 8;

  typedef float U;

  thread U x_thread[32];
  thread U result[results_per_quadgroup] = {0};

  const int in_vec_size_w = in_vec_size / pack_factor;
  const int in_vec_size_g = in_vec_size / FC_GROUP_SIZE;
  const int out_row = tid.y * quads_per_simd * results_per_quadgroup + quad_gid;

  w += int64_t(out_row) * in_vec_size_w + quad_lid * packs_per_thread;
  scales +=
      int64_t(out_row) * in_vec_size_g + quad_lid / uint(scale_step_per_thread);
  biases +=
      int64_t(out_row) * in_vec_size_g + quad_lid / uint(scale_step_per_thread);
  x += int64_t(tid.x) * in_vec_size + quad_lid * values_per_thread;
  y += int64_t(tid.x) * out_vec_size + out_row;

  U sum = load_vector_pow2_16_fc<T, U>(x, x_thread, U(0));
  if (FC_D == 128) {
    sum = load_vector_pow2_16_fc<T, U>(x + 16, x_thread + 16, sum);
  }

  const int w_half_bytes = 2 * FC_BITS; // 16 elements = 2 * bits bytes
#pragma clang loop unroll(full)
  for (int row = 0; row < results_per_quadgroup; row++) {
    if (row * quads_per_simd + out_row < out_vec_size) {
      auto wl =
          (const device uint8_t*)(w + row * in_vec_size_w * quads_per_simd);
      const device T* sl = scales + row * in_vec_size_g * quads_per_simd;
      const device T* bl = biases + row * in_vec_size_g * quads_per_simd;

      U s = sl[0];
      U b = bl[0];
      U acc = qdot_pow2_accum16_fc<U>(wl, x_thread, U(0));
      if (FC_D == 128) {
        acc = qdot_pow2_accum16_fc<U>(wl + w_half_bytes, x_thread + 16, acc);
      }
      result[row] += s * acc + sum * b;
    }
  }

#pragma clang loop unroll(full)
  for (int row = 0; row < results_per_quadgroup; row++) {
    result[row] = quad_sum(result[row]);
    if (quad_lid == 0 && row * quads_per_simd + out_row < out_vec_size) {
      y[row * quads_per_simd] = static_cast<T>(result[row]);
    }
  }
}

template <typename T>
AFFINE_FC_INLINE void load_t8_fc(const device T* p, thread metal::vec<T, 4>& lo, thread metal::vec<T, 4>& hi) {
  const uint4 raw = *reinterpret_cast<const device uint4*>(p);
  lo = as_type<metal::vec<T, 4>>(raw.xy);
  hi = as_type<metal::vec<T, 4>>(raw.zw);
}

template <typename T, typename U, bool FAST, int BITS>
AFFINE_FC_INLINE void qmv_fast_block_bits(
    const device uint8_t* ws,
    const device T* scales,
    const device T* biases,
    const device T* x,
    int in_vec_size_w,
    int in_vec_size_g,
    uint simd_lid,
    thread U* result) {
  constexpr int vpt = (BITS == 2) ? 16
      : ((BITS == 3 || BITS == 4 || BITS == 5) ? (FAST ? 16 : 8) : (FAST ? 8 : 4));
  thread U x_thread[vpt];
  U sum = 0;

  if constexpr (BITS == 2) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      metal::vec<T, 4> xv0, xv1;
      load_t8_fc(x + i, xv0, xv1);
      sum += xv0[0] + xv0[1] + xv0[2] + xv0[3];
      x_thread[i] = xv0[0];
      x_thread[i + 1] = xv0[1] / 4.0f;
      x_thread[i + 2] = xv0[2] / 16.0f;
      x_thread[i + 3] = xv0[3] / 64.0f;
      sum += xv1[0] + xv1[1] + xv1[2] + xv1[3];
      x_thread[i + 4] = xv1[0];
      x_thread[i + 5] = xv1[1] / 4.0f;
      x_thread[i + 6] = xv1[2] / 16.0f;
      x_thread[i + 7] = xv1[3] / 64.0f;
    }
  } else if constexpr (BITS == 3) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      metal::vec<T, 4> xv0, xv1;
      load_t8_fc(x + i, xv0, xv1);
      sum += xv0[0] + xv0[1] + xv0[2] + xv0[3] + xv1[0] + xv1[1] + xv1[2] + xv1[3];
      x_thread[i] = xv0[0];
      x_thread[i + 1] = xv0[1] / 8.0f;
      x_thread[i + 2] = xv0[2] / 64.0f;
      x_thread[i + 3] = xv0[3] / 2.0f;
      x_thread[i + 4] = xv1[0] / 16.0f;
      x_thread[i + 5] = xv1[1] / 128.0f;
      x_thread[i + 6] = xv1[2] / 4.0f;
      x_thread[i + 7] = xv1[3] / 32.0f;
    }
  } else if constexpr (BITS == 4) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      metal::vec<T, 4> xv0, xv1;
      load_t8_fc(x + i, xv0, xv1);
      sum += xv0[0] + xv0[1] + xv0[2] + xv0[3];
      x_thread[i] = xv0[0];
      x_thread[i + 1] = xv0[1] / 16.0f;
      x_thread[i + 2] = xv0[2] / 256.0f;
      x_thread[i + 3] = xv0[3] / 4096.0f;
      sum += xv1[0] + xv1[1] + xv1[2] + xv1[3];
      x_thread[i + 4] = xv1[0];
      x_thread[i + 5] = xv1[1] / 16.0f;
      x_thread[i + 6] = xv1[2] / 256.0f;
      x_thread[i + 7] = xv1[3] / 4096.0f;
    }
  } else if constexpr (BITS == 5) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < vpt; i += 8) {
      metal::vec<T, 4> xv0, xv1;
      load_t8_fc(x + i, xv0, xv1);
      sum += xv0[0] + xv0[1] + xv0[2] + xv0[3] + xv1[0] + xv1[1] + xv1[2] + xv1[3];
      x_thread[i] = xv0[0];
      x_thread[i + 1] = xv0[1] / 32.0f;
      x_thread[i + 2] = xv0[2] / 4.0f;
      x_thread[i + 3] = xv0[3] / 128.0f;
      x_thread[i + 4] = xv1[0] / 16.0f;
      x_thread[i + 5] = xv1[1] / 2.0f;
      x_thread[i + 6] = xv1[2] / 64.0f;
      x_thread[i + 7] = xv1[3] / 8.0f;
    }
  } else if constexpr (BITS == 6) {
    metal::vec<T, 4> xv0, xv1;
    load_t8_fc(x, xv0, xv1);
    sum += xv0[0] + xv0[1] + xv0[2] + xv0[3];
    x_thread[0] = xv0[0];
    x_thread[1] = xv0[1] / 64.0f;
    x_thread[2] = xv0[2] / 16.0f;
    x_thread[3] = xv0[3] / 4.0f;
    sum += xv1[0] + xv1[1] + xv1[2] + xv1[3];
    x_thread[4] = xv1[0];
    x_thread[5] = xv1[1] / 64.0f;
    x_thread[6] = xv1[2] / 16.0f;
    x_thread[7] = xv1[3] / 4.0f;
  } else if constexpr (BITS == 8) {
    metal::vec<T, 4> xv0, xv1;
    load_t8_fc(x, xv0, xv1);
    sum += xv0[0]; x_thread[0] = xv0[0];
    sum += xv0[1]; x_thread[1] = xv0[1];
    sum += xv0[2]; x_thread[2] = xv0[2];
    sum += xv0[3]; x_thread[3] = xv0[3];
    sum += xv1[0]; x_thread[4] = xv1[0];
    sum += xv1[1]; x_thread[5] = xv1[1];
    sum += xv1[2]; x_thread[6] = xv1[2];
    sum += xv1[3]; x_thread[7] = xv1[3];
  }

  const U xt2_256 = (BITS == 3) ? (x_thread[2] * 256.0f) : U(0);
  const U xt5_256 = (BITS == 3 || BITS == 6) ? (x_thread[5] * 256.0f) : U(0);
  const U xt10_256 = (BITS == 3) ? (x_thread[10] * 256.0f) : U(0);
  const U xt13_256 = (BITS == 3) ? (x_thread[13] * 256.0f) : U(0);
  const U xt1_256 = (BITS == 6) ? (x_thread[1] * 256.0f) : U(0);
  const U xt6_256 = (BITS == 6) ? (x_thread[6] * 256.0f) : U(0);
  const U xt2_6_256 = (BITS == 6) ? (x_thread[2] * 256.0f) : U(0);

  for (int row = 0; row < 4; row++) {
    const device uint8_t* w = ws + row * in_vec_size_w;
    U scale = scales[row * in_vec_size_g];
    U bias = biases[row * in_vec_size_g];
    U accum = 0;

    if constexpr (BITS == 2) {
      const uint32_t w32 = *reinterpret_cast<const device uint32_t*>(w);
      const uchar4 wb = as_type<uchar4>(w32);
      #pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        accum +=
            (x_thread[4 * i] * (wb[i] & 0x03) +
             x_thread[4 * i + 1] * (wb[i] & 0x0c) +
             x_thread[4 * i + 2] * (wb[i] & 0x30) +
             x_thread[4 * i + 3] * (wb[i] & 0xc0));
      }
    } else if constexpr (BITS == 3) {
      // 32 lanes x 6 B = 192 B (48 u32s). Align back by 2 B on odd lanes so every
      // lane fetches its 6 bytes in two 4B-aligned u32 loads instead of six 1B loads.
      const uint odd = simd_lid & 1u;
      const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(w - odd * 2u);
      const uint32_t w0 = wp[0];
      const uint32_t w1 = wp[1];
      const uint32_t lo = odd ? ((w0 >> 16) | (w1 << 16)) : w0;
      const uint32_t hi = odd ? (w1 >> 16) : (w1 & 0xffffu);
      const uchar4 b0 = as_type<uchar4>(lo);
      const uchar2 b1 = as_type<uchar2>(uint16_t(hi));
      accum += (b0[0] & 0x07) * x_thread[0];
      accum += (b0[0] & 0x38) * x_thread[1];
      accum += (b0[0] & 0xc0) * x_thread[2];
      accum += (b0[1] & 0x01) * xt2_256;
      accum += (b0[1] & 0x0e) * x_thread[3];
      accum += (b0[1] & 0x70) * x_thread[4];
      accum += (b0[1] & 0x80) * x_thread[5];
      accum += (b0[2] & 0x03) * xt5_256;
      accum += (b0[2] & 0x1c) * x_thread[6];
      accum += (b0[2] & 0xe0) * x_thread[7];
      accum += (b0[3] & 0x07) * x_thread[8];
      accum += (b0[3] & 0x38) * x_thread[9];
      accum += (b0[3] & 0xc0) * x_thread[10];
      accum += (b1[0] & 0x01) * xt10_256;
      accum += (b1[0] & 0x0e) * x_thread[11];
      accum += (b1[0] & 0x70) * x_thread[12];
      accum += (b1[0] & 0x80) * x_thread[13];
      accum += (b1[1] & 0x03) * xt13_256;
      accum += (b1[1] & 0x1c) * x_thread[14];
      accum += (b1[1] & 0xe0) * x_thread[15];
    } else if constexpr (BITS == 4) {
      const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
      const ushort2 h0 = as_type<ushort2>(w2.x);
      const ushort2 h1 = as_type<ushort2>(w2.y);
      const uint16_t w16[4] = { h0[0], h0[1], h1[0], h1[1] };
      #pragma clang loop unroll(full)
      for (int i = 0; i < 4; i++) {
        accum +=
            (x_thread[4 * i] * (w16[i] & 0x000f) +
             x_thread[4 * i + 1] * (w16[i] & 0x00f0) +
             x_thread[4 * i + 2] * (w16[i] & 0x0f00) +
             x_thread[4 * i + 3] * (w16[i] & 0xf000));
      }
    } else if constexpr (BITS == 5) {
      for (int i = 0; i < (vpt / 8); i++) {
        const thread U* xt = x_thread + 8 * i;
        const device uint8_t* wt = w + 5 * i;
        accum += (wt[0] & 0x1f) * xt[0];
        accum += (wt[0] & 0xe0) * xt[1];
        accum += (wt[1] & 0x3) * (xt[1] * 256.0f);
        accum += (wt[1] & 0x7c) * xt[2];
        accum += (wt[1] & 0x80) * xt[3];
        accum += (wt[2] & 0xf) * (xt[3] * 256.0f);
        accum += (wt[2] & 0xf0) * xt[4];
        accum += (wt[3] & 0x1) * (xt[4] * 256.0f);
        accum += (wt[3] & 0x3e) * xt[5];
        accum += (wt[3] & 0xc0) * xt[6];
        accum += (wt[4] & 0x7) * (xt[6] * 256.0f);
        accum += (wt[4] & 0xf8) * xt[7];
      }
    } else if constexpr (BITS == 6) {
      const uint odd = simd_lid & 1u;
      const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(w - odd * 2u);
      const uint32_t w0 = wp[0];
      const uint32_t w1 = wp[1];
      const uint32_t lo = odd ? ((w0 >> 16) | (w1 << 16)) : w0;
      const uint32_t hi = odd ? (w1 >> 16) : (w1 & 0xffffu);
      const uchar4 b0 = as_type<uchar4>(lo);
      const uchar2 b1 = as_type<uchar2>(uint16_t(hi));
      accum += (b0[0] & 0x3f) * x_thread[0];
      accum += (b0[0] & 0xc0) * x_thread[1];
      accum += (b0[1] & 0x0f) * xt1_256;
      accum += (b0[1] & 0xf0) * x_thread[2];
      accum += (b0[2] & 0x03) * xt2_6_256;
      accum += (b0[2] & 0xfc) * x_thread[3];
      accum += (b0[3] & 0x3f) * x_thread[4];
      accum += (b0[3] & 0xc0) * x_thread[5];
      accum += (b1[0] & 0x0f) * xt5_256;
      accum += (b1[0] & 0xf0) * x_thread[6];
      accum += (b1[1] & 0x03) * xt6_256;
      accum += (b1[1] & 0xfc) * x_thread[7];
    } else if constexpr (BITS == 8) {
      const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
      const uchar4 c0 = as_type<uchar4>(w2.x);
      const uchar4 c1 = as_type<uchar4>(w2.y);
      accum += x_thread[0] * c0[0];
      accum += x_thread[1] * c0[1];
      accum += x_thread[2] * c0[2];
      accum += x_thread[3] * c0[3];
      accum += x_thread[4] * c1[0];
      accum += x_thread[5] * c1[1];
      accum += x_thread[6] * c1[2];
      accum += x_thread[7] * c1[3];
    }

    result[row] += scale * accum + sum * bias;
  }
}

template <typename T>
METAL_FUNC void qmv_fast_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  const int packs_per_thread = (FC_BITS == 2) ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  const int pack_factor = fc_pack_factor_32(FC_BITS);
  const int bytes_per_pack = fc_bytes_per_pack_32(FC_BITS);
  const int values_per_thread = pack_factor * packs_per_thread;
  const int block_size = values_per_thread * AFFINE_SIMD_SIZE;
  const uint scale_step_per_thread = uint(FC_GROUP_SIZE / values_per_thread);

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U result[results_per_simdgroup] = {0};

  const int K = in_vec_size;
  const int in_vec_size_w = (K >> 3) * FC_BITS;
  const int in_vec_size_g = K / FC_GROUP_SIZE;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += int64_t(out_row) * in_vec_size_w +
      simd_lid * packs_per_thread * bytes_per_pack;
  scales += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += int64_t(tid.x) * K + simd_lid * values_per_thread;
  y += int64_t(tid.x) * out_vec_size + out_row;

  const int block_w_stride = (block_size >> 3) * FC_BITS;
  const int block_g_stride = block_size / FC_GROUP_SIZE;

  for (int k = 0; k < K; k += block_size) {
    if (FC_BITS == 2) {
      qmv_fast_block_bits<T, U, true, 2>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    } else if (FC_BITS == 3) {
      qmv_fast_block_bits<T, U, true, 3>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    } else if (FC_BITS == 4) {
      qmv_fast_block_bits<T, U, true, 4>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    } else if (FC_BITS == 5) {
      qmv_fast_block_bits<T, U, true, 5>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    } else if (FC_BITS == 6) {
      qmv_fast_block_bits<T, U, true, 6>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    } else if (FC_BITS == 8) {
      qmv_fast_block_bits<T, U, true, 8>(
          ws, scales, biases, x, in_vec_size_w, in_vec_size_g, simd_lid, result);
    }

    ws += block_w_stride;
    scales += block_g_stride;
    biases += block_g_stride;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

template <typename T>
METAL_FUNC void qmv_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  const int pack_factor = fc_pack_factor_32(FC_BITS);
  const int bytes_per_pack = fc_bytes_per_pack_32(FC_BITS);

  const int values_per_thread = pack_factor;
  const int block_size = values_per_thread * AFFINE_SIMD_SIZE;
  const int scale_step_per_thread = FC_GROUP_SIZE / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[16];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = (in_vec_size >> 3) * FC_BITS;
  const int in_vec_size_g = in_vec_size / FC_GROUP_SIZE;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  const int block_w_stride = (block_size >> 3) * FC_BITS;
  const int block_g_stride = block_size / FC_GROUP_SIZE;

  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws += int64_t(out_row) * in_vec_size_w + simd_lid * bytes_per_pack;
    scales += int64_t(out_row) * in_vec_size_g +
        simd_lid / uint(scale_step_per_thread);
    biases += int64_t(out_row) * in_vec_size_g +
        simd_lid / uint(scale_step_per_thread);
    x += int64_t(tid.x) * in_vec_size + simd_lid * values_per_thread;
    y += int64_t(tid.x) * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector_fc<T, U>(x, x_thread);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = ws + row * in_vec_size_w;
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_fc<U>(wl, x_thread, s, b, sum);
      }

      ws += block_w_stride;
      scales += block_g_stride;
      biases += block_g_stride;
      x += block_size;
    }
    const int remaining = clamp(
        in_vec_size - k - int(simd_lid) * values_per_thread,
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe_fc<T, U>(
          x, x_thread, values_per_thread, remaining);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = ws + row * in_vec_size_w;
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_safe_fc<U>(wl, x_thread, s, b, sum, remaining);
      }
    }

    for (int row = 0;
         row < results_per_simdgroup && out_row + row < out_vec_size;
         row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  } else {
    ws += int64_t(used_out_row) * in_vec_size_w + simd_lid * bytes_per_pack;
    scales += int64_t(used_out_row) * in_vec_size_g +
        simd_lid / uint(scale_step_per_thread);
    biases += int64_t(used_out_row) * in_vec_size_g +
        simd_lid / uint(scale_step_per_thread);
    x += int64_t(tid.x) * in_vec_size + simd_lid * values_per_thread;
    y += int64_t(tid.x) * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector_fc<T, U>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = ws + row * in_vec_size_w;
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_fc<U>(wl, x_thread, s, b, sum);
      }

      ws += block_w_stride;
      scales += block_g_stride;
      biases += block_g_stride;
      x += block_size;
    }
    const int remaining = clamp(
        in_vec_size - k - int(simd_lid) * values_per_thread,
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe_fc<T, U>(
          x, x_thread, values_per_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = ws + row * in_vec_size_w;
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;

        U s = sl[0];
        U b = bl[0];
        result[row] += qdot_safe_fc<U>(wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

template <typename T, typename U>
AFFINE_FC_INLINE U affine_dot8(const device T* xc, const thread U* w_dq) {
  U acc = 0;
#pragma clang loop unroll(full)
  for (int i = 0; i < 8; i++) {
    acc += static_cast<U>(xc[i]) * w_dq[i];
  }
  return acc;
}

template <typename U>
AFFINE_FC_INLINE U affine_reduce_k8(U val) {
  val += simd_shuffle_down(val, 4);
  val += simd_shuffle_down(val, 2);
  val += simd_shuffle_down(val, 1);
  return val;
}

template <typename T>
[[kernel]] void affine_qmv_quad_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  qmv_quad_impl_fc<T>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
}

template <typename T>
[[kernel]] void affine_qmv_fast_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qmv_fast_impl_fc<T>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T>
[[kernel]] void affine_qmv_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  qmv_impl_fc<T>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T>
[[kernel]] void affine_qmv_wide_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int k_lanes = 8;
  constexpr int results_per_simdgroup = AFFINE_SIMD_SIZE / k_lanes;
  constexpr int sub = 8;

  typedef float U;

  const short k_lane = simd_lid % k_lanes;
  const short sg_row = simd_lid / k_lanes;

  const int out_row = int(tid.y) * (results_per_simdgroup * num_simdgroups) +
      results_per_simdgroup * int(simd_gid) + sg_row;
  const int vec0 = int(tid.x) * FC_NV;

  const int row = min(out_row, out_vec_size - 1);

  const int in_vec_size_w = (in_vec_size >> 3) * FC_BITS;
  const int in_vec_size_g = in_vec_size / FC_GROUP_SIZE;
  const device uint8_t* wrow =
      (const device uint8_t*)w + int64_t(row) * in_vec_size_w;
  const device T* srow = scales + int64_t(row) * in_vec_size_g;
  const device T* brow = biases + int64_t(row) * in_vec_size_g;

  const device T* xv0 = x + int64_t(min(vec0 + 0, M - 1)) * in_vec_size;
  const device T* xv1 = x + int64_t(min(vec0 + 1, M - 1)) * in_vec_size;
  const device T* xv2 =
      (FC_NV > 2) ? (x + int64_t(min(vec0 + 2, M - 1)) * in_vec_size) : xv0;
  const device T* xv3 =
      (FC_NV > 3) ? (x + int64_t(min(vec0 + 3, M - 1)) * in_vec_size) : xv0;
  const device T* xv4 =
      (FC_NV > 4) ? (x + int64_t(min(vec0 + 4, M - 1)) * in_vec_size) : xv0;

  U r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;

  const int n_sub = FC_GROUP_SIZE / sub;
  for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
    U scale = srow[g];
    U bias = brow[g];
    const int g_k0 = g * FC_GROUP_SIZE;
    const device uint8_t* wg = wrow + (g_k0 >> 3) * FC_BITS;
    for (int sc = 0; sc < n_sub; sc++) {
      const int k0 = g_k0 + sc * sub;
      const device uint8_t* wc = wg + sc * FC_BITS;
      U w_dq[sub];
      dequantize_8_fc<U>(wc, scale, bias, w_dq);
      r0 += affine_dot8<T, U>(xv0 + k0, w_dq);
      r1 += affine_dot8<T, U>(xv1 + k0, w_dq);
      if (FC_NV > 2) r2 += affine_dot8<T, U>(xv2 + k0, w_dq);
      if (FC_NV > 3) r3 += affine_dot8<T, U>(xv3 + k0, w_dq);
      if (FC_NV > 4) r4 += affine_dot8<T, U>(xv4 + k0, w_dq);
    }
  }

  r0 = affine_reduce_k8(r0);
  r1 = affine_reduce_k8(r1);
  if (FC_NV > 2) r2 = affine_reduce_k8(r2);
  if (FC_NV > 3) r3 = affine_reduce_k8(r3);
  if (FC_NV > 4) r4 = affine_reduce_k8(r4);

  if (k_lane == 0 && out_row < out_vec_size) {
    if (vec0 + 0 < M)
      y[int64_t(vec0 + 0) * out_vec_size + out_row] = static_cast<T>(r0);
    if (vec0 + 1 < M)
      y[int64_t(vec0 + 1) * out_vec_size + out_row] = static_cast<T>(r1);
    if (FC_NV > 2 && vec0 + 2 < M)
      y[int64_t(vec0 + 2) * out_vec_size + out_row] = static_cast<T>(r2);
    if (FC_NV > 3 && vec0 + 3 < M)
      y[int64_t(vec0 + 3) * out_vec_size + out_row] = static_cast<T>(r3);
    if (FC_NV > 4 && vec0 + 4 < M)
      y[int64_t(vec0 + 4) * out_vec_size + out_row] = static_cast<T>(r4);
  }
}

template <typename T, int BM = 32, int BK = 32, int BN = 32>
METAL_FUNC void qmm_t_impl_fc(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_eff,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * AFFINE_SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoaderFC<
      T,
      BN,
      BK,
      BK_padded,
      WM * WN * AFFINE_SIMD_SIZE>;

  const int K_w = (K >> 3) * FC_BITS;
  const int K_g = K / FC_GROUP_SIZE;
  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * BN;

  auto wl = (const device uint8_t*)w;

  x += int64_t(y_row) * K;
  wl += int64_t(y_col) * K_w;
  scales += int64_t(y_col) * K_g;
  biases += int64_t(y_col) * K_g;
  y += int64_t(y_row) * N + y_col;

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if (!FC_ALIGNED && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!FC_ALIGNED && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <typename T, int BM = 32, int BK = 32, int BN = 32>
[[kernel]] void affine_qmm_t_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  qmm_t_impl_fc<T, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, K, tid, simd_gid, simd_lid);
}

template <typename T, int BM = 32, int BK = 32, int BN = 32>
[[kernel]] void affine_qmm_t_splitk_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition_size [[buffer(8)]],
    const constant int& split_k_partition_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  const int k_start = int(tid.z) * k_partition_size;
  x += k_start;

  auto wl = (const device uint8_t*)w;
  wl += (k_start >> 3) * FC_BITS;
  scales += k_start / FC_GROUP_SIZE;
  biases += k_start / FC_GROUP_SIZE;
  y += int64_t(tid.z) * split_k_partition_stride;

  qmm_t_impl_fc<T, BM, BK, BN>(
      (const device uint32_t*)wl,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T>
[[kernel]] void affine_gather_qmv_fast_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets_gather<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      size_t(out_vec_size) * size_t(M),
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_fast_impl_fc<T>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T>
[[kernel]] void affine_gather_qmv_fc(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets_gather<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      size_t(out_vec_size) * size_t(M),
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_impl_fc<T>(
      w, scales, biases, x, y, in_vec_size, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int BM, int BN, int BK, int WM, int WN>
[[kernel]] void affine_gather_qmm_rhs_fc_nt(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    const device int32_t* offsets [[buffer(4)]],
    device T* y [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const constant int& num_groups [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t = mlx::steel::
      BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * AFFINE_SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoaderFC<
      T,
      BN,
      BK,
      BK_padded,
      WM * WN * AFFINE_SIMD_SIZE>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  const int K_w = (K >> 3) * FC_BITS;
  const int K_g = K / FC_GROUP_SIZE;
  const int K_it = K / BK;
  const size_t stride_w = size_t(N) * K_w;
  const size_t stride_s = size_t(N) * K_g;

  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = int(tid.x) * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w = short2(k_remain, tgp_bn);

  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += y_col_long * K_w;
  scales += y_col_long * K_g;
  biases += y_col_long * K_g;

  thread mma_t mma_op(simd_group_id, simd_lane_id);
  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      biases + group * stride_s,
      K,
      Ws,
      simd_group_id,
      simd_lane_id);

  if (tgp_bm == BM && (align_N || tgp_bn == BN)) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result(y, N);
  } else if (align_N || tgp_bn == BN) {
    gemm_loop_unaligned<false, true, true>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(BN, tgp_bm));
  } else if (tgp_bm == BM) {
    gemm_loop_unaligned<true, false, true>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, BM));
  } else {
    gemm_loop_unaligned<false, false, true>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, tgp_bm));
  }
}

template <typename OutType>
AFFINE_FC_INLINE void affine_quantize_pack_fc(
    device uint8_t* out,
    const thread float* w_thread,
    float bias,
    float scale,
    float n_bins,
    size_t in_index,
    size_t out_index,
    int values_per_reduce,
    int pack_factor,
    int bytes_per_pack,
    int writes_per_reduce) {
  OutType output = 0;

  for (int i = 0; i < values_per_reduce; i++) {
    uint8_t val = 0u;
    const float v = w_thread[i];
    if (metal::isfinite(v)) {
      const float diff = v - bias;
      const float ratio =
          metal::isfinite(diff) ? (diff / scale) : (v / scale - bias / scale);
      const float qf = metal::isfinite(ratio)
          ? metal::clamp(round(ratio), 0.0f, n_bins)
          : 0.0f;
      val = static_cast<uint8_t>(qf);
    }
    if (FC_BITS == 8) {
      output = val;
    } else {
      output |= static_cast<OutType>(val) << (FC_BITS * (i % pack_factor));
    }

    if (pack_factor < values_per_reduce && i % pack_factor == pack_factor - 1) {
      out[out_index + size_t(i / pack_factor)] = static_cast<uint8_t>(output);
      output = 0;
    } else {
      for (int j = 1; j < writes_per_reduce; j++) {
        uint8_t sval = simd_shuffle_down(val, j);
        output |= static_cast<OutType>(sval)
            << (FC_BITS * (j * values_per_reduce + i));
      }
    }
  }

  if constexpr (sizeof(OutType) == 8) {
    if (in_index % size_t(pack_factor) == 0 &&
        out_index % size_t(bytes_per_pack) == 0) {
      out[out_index] = output & 0xff;
      out[out_index + 1] = (output & 0xff00) >> 8;
      out[out_index + 2] = (output & 0xff0000) >> 16;
      out[out_index + 3] = (output & 0xff000000) >> 24;
      out[out_index + 4] = (output & 0xff00000000ULL) >> 32;
    }
  } else {
    if (FC_BITS == 3 || FC_BITS == 6) {
      if (in_index % size_t(pack_factor) == 0 &&
          out_index % size_t(bytes_per_pack) == 0) {
        out[out_index] = output & 0xff;
        out[out_index + 1] = (output & 0xff00) >> 8;
        out[out_index + 2] = (output & 0xff0000) >> 16;
      }
    } else {
      if (writes_per_reduce > 0 &&
          out_index % size_t(writes_per_reduce) == 0) {
        out[out_index / size_t(writes_per_reduce)] =
            static_cast<uint8_t>(output);
      }
    }
  }
}

template <typename T>
[[kernel]] void affine_quantize_fc(
    const device T* w [[buffer(0)]],
    device uint8_t* out [[buffer(1)]],
    device T* scales [[buffer(2)]],
    device T* biases [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr float eps = 1e-7;
  constexpr int simd_size = 32;
  const float n_bins = float((1 << FC_BITS) - 1);
  const int pack_factor = fc_pack_factor_8(FC_BITS);
  const int bytes_per_pack = fc_bytes_per_pack_8(FC_BITS);
  const int values_per_reduce = FC_GROUP_SIZE / simd_size;
  const int writes_per_reduce = pack_factor / values_per_reduce;
  const int writes_per_pack =
      writes_per_reduce > 1 ? 1 : values_per_reduce / pack_factor;
  const bool power_of_2_bits = (FC_BITS & (FC_BITS - 1)) == 0;

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t in_index = offset * size_t(values_per_reduce);
  size_t out_index = power_of_2_bits
      ? offset * size_t(writes_per_pack)
      : offset * size_t(bytes_per_pack) / size_t(max(writes_per_reduce, 1));

  float w_thread[4];
  float w_min = metal::numeric_limits<float>::infinity();
  float w_max = 0.0f;

  for (int i = 0; i < values_per_reduce; i++) {
    float val = float(w[in_index + size_t(i)]);
    w_thread[i] = val;
    w_min = min(w_min, val);
    w_max = max(w_max, val);
  }

  w_min = simd_min(w_min);
  w_max = simd_max(w_max);

  const bool bounds_finite =
      metal::isfinite(w_min) && metal::isfinite(w_max) && (w_min <= w_max);
  float scale = eps;
  float bias = 0.0f;
  if (bounds_finite) {
    const float raw_range = w_max - w_min;
    const float span = metal::isfinite(raw_range)
        ? (raw_range / n_bins)
        : (w_max / n_bins - w_min / n_bins);
    scale = max(span, eps);
    bool side = abs(w_min) > abs(w_max);
    scale = side ? scale : -scale;
    float edge = side ? w_min : w_max;
    float q0 = round(edge / scale);
    bool at_zero = (q0 == 0.0f);
    if (at_zero) {
      bias = 0.0f;
    } else {
      bias = edge;
      if (metal::isfinite(q0)) {
        const float refined = edge / q0;
        if (metal::isfinite(refined) && refined != 0.0f) scale = refined;
      }
    }
  }

  size_t gindex = in_index / size_t(FC_GROUP_SIZE);
  if (in_index % size_t(FC_GROUP_SIZE) == 0) {
    scales[gindex] = static_cast<T>(scale);
    biases[gindex] = static_cast<T>(bias);
  }

  if (FC_BITS == 5) {
    affine_quantize_pack_fc<uint64_t>(
        out,
        w_thread,
        bias,
        scale,
        n_bins,
        in_index,
        out_index,
        values_per_reduce,
        pack_factor,
        bytes_per_pack,
        writes_per_reduce);
  } else {
    affine_quantize_pack_fc<uint32_t>(
        out,
        w_thread,
        bias,
        scale,
        n_bins,
        in_index,
        out_index,
        values_per_reduce,
        pack_factor,
        bytes_per_pack,
        writes_per_reduce);
  }
}

template <typename T>
[[kernel]] void affine_dequantize_fc(
    const device uint8_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  const int pack_factor = fc_pack_factor_8(FC_BITS);
  const int bytes_per_pack = fc_bytes_per_pack_8(FC_BITS);

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t oindex = offset * size_t(pack_factor);
  size_t gindex = oindex / size_t(FC_GROUP_SIZE);
  T scale = scales[gindex];
  T bias = biases[gindex];

  out += oindex;

  if (FC_BITS == 3) {
    w += offset * size_t(bytes_per_pack);
    out[0] = (w[0] & 0x7) * scale + bias;
    out[1] = ((w[0] & 0x38) >> 3) * scale + bias;
    out[2] = (((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * scale + bias;
    out[3] = ((w[1] & 0xe) >> 1) * scale + bias;
    out[4] = ((w[1] & 0x70) >> 4) * scale + bias;
    out[5] = (((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * scale + bias;
    out[6] = ((w[2] & 0x1c) >> 2) * scale + bias;
    out[7] = ((w[2] & 0xe0) >> 5) * scale + bias;
  } else if (FC_BITS == 5) {
    w += offset * size_t(bytes_per_pack);
    out[0] = (w[0] & 0x1f) * scale + bias;
    out[1] = (((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * scale + bias;
    out[2] = ((w[1] & 0x7c) >> 2) * scale + bias;
    out[3] = (((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * scale + bias;
    out[4] = (((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * scale + bias;
    out[5] = ((w[3] & 0x3e) >> 1) * scale + bias;
    out[6] = (((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * scale + bias;
    out[7] = ((w[4] & 0xf8) >> 3) * scale + bias;
  } else if (FC_BITS == 6) {
    w += offset * size_t(bytes_per_pack);
    out[0] = (w[0] & 0x3f) * scale + bias;
    out[1] = (((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * scale + bias;
    out[2] = (((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * scale + bias;
    out[3] = ((w[2] >> 2) & 0x3f) * scale + bias;
  } else if (FC_BITS == 2) {
    uint val = w[offset];
    out[0] = scale * uint8_t(val & 0x03) + bias;
    out[1] = scale * uint8_t((val >> 2) & 0x03) + bias;
    out[2] = scale * uint8_t((val >> 4) & 0x03) + bias;
    out[3] = scale * uint8_t((val >> 6) & 0x03) + bias;
  } else if (FC_BITS == 4) {
    uint val = w[offset];
    out[0] = scale * uint8_t(val & 0x0f) + bias;
    out[1] = scale * uint8_t((val >> 4) & 0x0f) + bias;
  } else if (FC_BITS == 8) {
    out[0] = scale * uint8_t(w[offset]) + bias;
  }
}
