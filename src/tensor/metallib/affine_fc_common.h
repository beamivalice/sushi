// Sushi Cooler function-constant affine quantized common helpers — adapted from
// MLX's MIT-licensed mlx/backend/metal/kernels/quantized.h and quantized_nax.h
// (Copyright (c) 2023-2025 Apple Inc., see NOTICE).

#pragma once

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

constant int FC_GROUP_SIZE [[function_constant(0)]];
constant int FC_BITS [[function_constant(1)]];
constant bool FC_ALIGNED [[function_constant(2)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

static constant constexpr const int AFFINE_SIMD_SIZE = 32;
static constant constexpr const int AFFINE_QUAD_SIZE = 4;

#define AFFINE_FC_INLINE __attribute__((always_inline)) inline

AFFINE_FC_INLINE short fc_pack_factor_8(int bits) {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : short(8 / bits));
}

AFFINE_FC_INLINE short fc_bytes_per_pack_8(int bits) {
  return ((bits & (bits - 1)) == 0) ? 1 : (bits == 5 ? 5 : 3);
}

AFFINE_FC_INLINE short fc_pack_factor_32(int bits) {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : short(32 / bits));
}

AFFINE_FC_INLINE short fc_bytes_per_pack_32(int bits) {
  return ((bits & (bits - 1)) == 0) ? 4 : (bits == 5 ? 5 : 3);
}

// Decode 8 contiguous affine quantized values (scale * q + bias) from FC_BITS
// packed bytes into w_local[0..7]. Only the active FC_BITS branch survives PSO
// specialization.
template <typename U, typename W>
AFFINE_FC_INLINE void dequantize_8_fc(
    const device uint8_t* w,
    U scale,
    U bias,
    W w_local) {
  const float s = float(scale);
  const float b = float(bias);

  if (FC_BITS == 2) {
    float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
    for (int i = 0; i < 2; i++) {
      w_local[4 * i] = static_cast<U>(sc[0] * (w[i] & 0x03) + b);
      w_local[4 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x0c) + b);
      w_local[4 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x30) + b);
      w_local[4 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0xc0) + b);
    }
  } else if (FC_BITS == 3) {
    w_local[0] = static_cast<U>((w[0] & 0x7) * s + b);
    w_local[1] = static_cast<U>(((w[0] & 0x38) >> 3) * s + b);
    w_local[2] =
        static_cast<U>((((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b);
    w_local[3] = static_cast<U>(((w[1] & 0xe) >> 1) * s + b);
    w_local[4] = static_cast<U>(((w[1] & 0x70) >> 4) * s + b);
    w_local[5] =
        static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b);
    w_local[6] = static_cast<U>(((w[2] & 0x1c) >> 2) * s + b);
    w_local[7] = static_cast<U>(((w[2] & 0xe0) >> 5) * s + b);
  } else if (FC_BITS == 4) {
    float sc[2] = {s, s / 16.0f};
    for (int i = 0; i < 4; i++) {
      w_local[2 * i] = static_cast<U>(sc[0] * (w[i] & 0x0f) + b);
      w_local[2 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0xf0) + b);
    }
  } else if (FC_BITS == 5) {
    w_local[0] = static_cast<U>((w[0] & 0x1f) * s + b);
    w_local[1] =
        static_cast<U>((((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b);
    w_local[2] = static_cast<U>(((w[1] & 0x7c) >> 2) * s + b);
    w_local[3] =
        static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b);
    w_local[4] =
        static_cast<U>((((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b);
    w_local[5] = static_cast<U>(((w[3] & 0x3e) >> 1) * s + b);
    w_local[6] =
        static_cast<U>((((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b);
    w_local[7] = static_cast<U>(((w[4] & 0xf8) >> 3) * s + b);
  } else if (FC_BITS == 6) {
    for (int i = 0; i < 2; i++) {
      const device uint8_t* wi = w + 3 * i;
      W wl = w_local + 4 * i;
      wl[0] = static_cast<U>((wi[0] & 0x3f) * s + b);
      wl[1] =
          static_cast<U>((((wi[0] >> 6) & 0x03) + ((wi[1] & 0x0f) << 2)) * s + b);
      wl[2] =
          static_cast<U>((((wi[1] >> 4) & 0x0f) + ((wi[2] & 0x03) << 4)) * s + b);
      wl[3] = static_cast<U>(((wi[2] >> 2) & 0x3f) * s + b);
    }
  } else if (FC_BITS == 8) {
    for (int i = 0; i < 8; i++) {
      w_local[i] = static_cast<U>(s * w[i] + b);
    }
  }
}

// Unified transposed (reduction_dim == 1) affine block loader for both SIMD
// (BCOLS=32) and NAX (BCOLS=64) tiles across FC_GROUP_SIZE in {32, 64, 128}
// and FC_BITS in {2, 3, 4, 5, 6, 8}.
// Every thread loads a constant ELEMS_PER_THREAD = BROWS * BCOLS / tgp_size
// (8, 16, or 32 elements, always a multiple of 8 and <= 32 <= min group_size),
// so thread mapping (bi, bj_elem) and dst layout are independent of FC_BITS.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size>
struct QuantizedBlockLoaderFC {
  static_assert(
      BCOLS == 32 || BCOLS == 64,
      "QuantizedBlockLoaderFC expects BCOLS in {32, 64}");
  static_assert(
      (BROWS * BCOLS) % tgp_size == 0,
      "Tile elements must divide evenly across threadgroup");

  static constant constexpr const short ELEMS_PER_THREAD =
      (BROWS * BCOLS) / tgp_size;
  static constant constexpr const short CHUNKS_8 = ELEMS_PER_THREAD / 8;
  static constant constexpr const short THREADS_PER_ROW =
      BCOLS / ELEMS_PER_THREAD;

  static_assert(
      ELEMS_PER_THREAD % 8 == 0 && ELEMS_PER_THREAD <= 32,
      "Each thread must load 8, 16, or 32 elements within one group");
  static_assert(
      BCOLS % ELEMS_PER_THREAD == 0,
      "BCOLS must be divisible by ELEMS_PER_THREAD");

  const int tile_stride;
  short group_step_cnt;

  const short thread_idx;
  const short bi;
  const short bj_elem;

  threadgroup T* dst;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;

  QuantizedBlockLoaderFC(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : tile_stride((BCOLS >> 3) * FC_BITS),
        group_step_cnt(0),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / THREADS_PER_ROW),
        bj_elem((thread_idx % THREADS_PER_ROW) * ELEMS_PER_THREAD),
        dst(dst_ + bi * dst_ld + bj_elem),
        src(src_ + int64_t(bi) * ((src_ld_ >> 3) * FC_BITS) +
            (bj_elem >> 3) * FC_BITS),
        scales(
            scales_ + int64_t(bi) * (src_ld_ / FC_GROUP_SIZE) +
            ((FC_GROUP_SIZE < BCOLS) ? (bj_elem / FC_GROUP_SIZE) : 0)),
        biases(
            biases_ + int64_t(bi) * (src_ld_ / FC_GROUP_SIZE) +
            ((FC_GROUP_SIZE < BCOLS) ? (bj_elem / FC_GROUP_SIZE) : 0)) {}

  void load_unsafe() const thread {
    T scale = *scales;
    T bias = *biases;
    for (int c = 0; c < CHUNKS_8; c++) {
      dequantize_8_fc<T>(src + c * FC_BITS, scale, bias, dst + c * 8);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi >= src_tile_dim.y || bj_elem >= src_tile_dim.x) {
      for (int i = 0; i < ELEMS_PER_THREAD; i++) {
        dst[i] = T(0);
      }
      return;
    }

    T scale = *scales;
    T bias = *biases;
    for (int c = 0; c < CHUNKS_8; c++) {
      dequantize_8_fc<T>(src + c * FC_BITS, scale, bias, dst + c * 8);
    }
  }

  void next() thread {
    src += tile_stride;
    if (FC_GROUP_SIZE < BCOLS) {
      scales += BCOLS / FC_GROUP_SIZE;
      biases += BCOLS / FC_GROUP_SIZE;
    } else if (FC_GROUP_SIZE > BCOLS) {
      group_step_cnt++;
      if (group_step_cnt == FC_GROUP_SIZE / BCOLS) {
        group_step_cnt = 0;
        scales++;
        biases++;
      }
    } else {
      scales++;
      biases++;
    }
  }
};
