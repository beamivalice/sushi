//! FP8/MXFP8 INT8 NAX MSL kernel sources (src/fp8_int8_nax.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const QUANT_SOURCE: [:0]const u8 =
    \\const short lanes = (GS == 128) ? 16 : 4;
    \\const int M = x_shape[1];
    \\const int K = x_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? ((K + 127) >> 7) : (K >> 5);
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int k = int(thread_position_in_grid.x) * 8;
    \\const int row = int(thread_position_in_grid.y);
    \\const int b = int(thread_position_in_grid.z);
    \\const bool valid = k < K;
    \\const int64_t in_off = (int64_t(b) * M + row) * K + k;
    \\const int64_t out_off = (int64_t(b) * RPAD + row) * K + k;
    \\const vec<T, 8> v = (valid && row < M)
    \\    ? *(const device vec<T, 8>*)(x + in_off)
    \\    : vec<T, 8>(0);
    \\float fv_arr[8];
    \\bool tiny_grp = false;
    \\bool nan_grp = false;
    \\bool finite_grp = false;
    \\float amax = 0.0f;
    \\if constexpr (metal::is_same_v<T, bfloat>) {
    \\  uint max_ab = 0u;
    \\  int has_nan = 0;
    \\  ushort raw_b[8];
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 0; j < 8; j++) {
    \\    const ushort rb = as_type<ushort>(v[j]);
    \\    raw_b[j] = rb;
    \\    const uint ab = uint(rb & 0x7FFFu);
    \\    has_nan |= int(ab > 0x7F80u);
    \\    max_ab = max(max_ab, ab);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short o = 1; o < lanes; o *= 2) {
    \\    max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(o)));
    \\    has_nan |= simd_shuffle_xor(has_nan, ushort(o));
    \\  }
    \\  nan_grp = has_nan != 0;
    \\  finite_grp = !nan_grp && (max_ab < 0x7F80u);
    \\  tiny_grp = finite_grp && (max_ab > 0u) && (max_ab < 0x0E00u);
    \\  if (tiny_grp) {
    \\    amax = (max_ab < 0x0080u)
    \\        ? (as_type<float>(0x1D000000u) * float(max_ab))
    \\        : as_type<float>((max_ab + 0x2000u) << 16);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const ushort rb = raw_b[j];
    \\      const uint ab = uint(rb & 0x7FFFu);
    \\      const uint sign32 = uint(rb & 0x8000u) << 16;
    \\      fv_arr[j] = (ab < 0x0080u)
    \\          ? (as_type<float>(sign32 | 0x1D000000u) * float(ab))
    \\          : as_type<float>((uint(rb) + 0x2000u) << 16);
    \\    }
    \\  } else {
    \\    amax = (max_ab == 0u) ? 0.0f : as_type<float>(max_ab << 16);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      fv_arr[j] = float(v[j]);
    \\    }
    \\  }
    \\} else {
    \\  int has_nan = 0;
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 0; j < 8; j++) {
    \\    const float fv = float(v[j]);
    \\    fv_arr[j] = fv;
    \\    has_nan |= int(isnan(fv));
    \\    amax = max(amax, abs(fv));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short o = 1; o < lanes; o *= 2) {
    \\    amax = max(amax, simd_shuffle_xor(amax, ushort(o)));
    \\    has_nan |= simd_shuffle_xor(has_nan, ushort(o));
    \\  }
    \\  nan_grp = has_nan != 0;
    \\  finite_grp = !nan_grp && isfinite(amax);
    \\}
    \\const float inv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
    \\char4 lo, hi;
    \\#pragma clang loop unroll(full)
    \\for (short j = 0; j < 4; j++) {
    \\  const float f0 = fv_arr[j];
    \\  const float f1 = fv_arr[4 + j];
    \\  const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : clamp(int(rint(f0 * inv)), -127, 127));
    \\  const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : clamp(int(rint(f1 * inv)), -127, 127));
    \\  lo[j] = static_cast<char>(q0);
    \\  hi[j] = static_cast<char>(q1);
    \\}
    \\if (!valid) return;
    \\((device uint2*)xq)[out_off / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
    \\const uint lane_mask = (GS == 128) ? 15u : 3u;
    \\if ((simd_lid & lane_mask) == 0u) {
    \\  const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
    \\  const int g = (GS == 128) ? (k >> 7) : (k >> 5);
    \\  xs[(int64_t(b) * RPAD + row) * KG + g] = scale;
    \\}
;
pub const QUANT_HEADER: [:0]const u8 =
    \\template <typename T>
    \\static inline void fp8_int8_quantize_vec8(
    \\    vec<T, 8> v,
    \\    bool valid,
    \\    int k,
    \\    int row,
    \\    int b,
    \\    int K,
    \\    int RPAD,
    \\    int KG,
    \\    int GS,
    \\    uint simd_lid,
    \\    device int8_t* xq,
    \\    device float* xs) {
    \\  const short lanes = (GS == 128) ? 16 : 4;
    \\  float fv_arr[8];
    \\  bool tiny_grp = false;
    \\  bool nan_grp = false;
    \\  bool finite_grp = false;
    \\  float amax = 0.0f;
    \\  if constexpr (metal::is_same_v<T, bfloat>) {
    \\    uint max_ab = 0u;
    \\    int has_nan = 0;
    \\    ushort raw_b[8];
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const ushort rb = as_type<ushort>(v[j]);
    \\      raw_b[j] = rb;
    \\      const uint ab = uint(rb & 0x7FFFu);
    \\      has_nan |= int(ab > 0x7F80u);
    \\      max_ab = max(max_ab, ab);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (short o = 1; o < lanes; o *= 2) {
    \\      max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(o)));
    \\      has_nan |= simd_shuffle_xor(has_nan, ushort(o));
    \\    }
    \\    nan_grp = has_nan != 0;
    \\    finite_grp = !nan_grp && (max_ab < 0x7F80u);
    \\    tiny_grp = finite_grp && (max_ab > 0u) && (max_ab < 0x0E00u);
    \\    if (tiny_grp) {
    \\      amax = (max_ab < 0x0080u)
    \\          ? (as_type<float>(0x1D000000u) * float(max_ab))
    \\          : as_type<float>((max_ab + 0x2000u) << 16);
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 8; j++) {
    \\        const ushort rb = raw_b[j];
    \\        const uint ab = uint(rb & 0x7FFFu);
    \\        const uint sign32 = uint(rb & 0x8000u) << 16;
    \\        fv_arr[j] = (ab < 0x0080u)
    \\            ? (as_type<float>(sign32 | 0x1D000000u) * float(ab))
    \\            : as_type<float>((uint(rb) + 0x2000u) << 16);
    \\      }
    \\    } else {
    \\      amax = (max_ab == 0u) ? 0.0f : as_type<float>(max_ab << 16);
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 8; j++) {
    \\        fv_arr[j] = float(v[j]);
    \\      }
    \\    }
    \\  } else {
    \\    int has_nan = 0;
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const float fv = float(v[j]);
    \\      fv_arr[j] = fv;
    \\      has_nan |= int(isnan(fv));
    \\      amax = max(amax, abs(fv));
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (short o = 1; o < lanes; o *= 2) {
    \\      amax = max(amax, simd_shuffle_xor(amax, ushort(o)));
    \\      has_nan |= simd_shuffle_xor(has_nan, ushort(o));
    \\    }
    \\    nan_grp = has_nan != 0;
    \\    finite_grp = !nan_grp && isfinite(amax);
    \\  }
    \\  const float inv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
    \\  char4 lo, hi;
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 0; j < 4; j++) {
    \\    const float f0 = fv_arr[j];
    \\    const float f1 = fv_arr[4 + j];
    \\    const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : clamp(int(rint(f0 * inv)), -127, 127));
    \\    const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : clamp(int(rint(f1 * inv)), -127, 127));
    \\    lo[j] = static_cast<char>(q0);
    \\    hi[j] = static_cast<char>(q1);
    \\  }
    \\  if (!valid) return;
    \\  const int64_t out_row = int64_t(b) * RPAD + row;
    \\  ((device uint2*)xq)[(out_row * K + k) / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
    \\  const uint lane_mask = (GS == 128) ? 15u : 3u;
    \\  if ((simd_lid & lane_mask) == 0u) {
    \\    const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
    \\    const int g = (GS == 128) ? (k >> 7) : (k >> 5);
    \\    xs[out_row * KG + g] = scale;
    \\  }
    \\}
;
pub const SWIGLU_QUANT_SOURCE: [:0]const u8 =
    \\const int M = gate_shape[1];
    \\const int K = gate_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? ((K + 127) >> 7) : (K >> 5);
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int k = int(thread_position_in_grid.x) * 8;
    \\const int row = int(thread_position_in_grid.y);
    \\const int b = int(thread_position_in_grid.z);
    \\const bool valid = k < K;
    \\vec<T, 8> v = vec<T, 8>(0);
    \\if (valid && row < M) {
    \\  const int64_t in_off = (int64_t(b) * M + row) * K + k;
    \\  const vec<T, 8> gv = *(const device vec<T, 8>*)(gate + in_off);
    \\  const vec<T, 8> uv = *(const device vec<T, 8>*)(up + in_off);
    \\  const T lim_hi = T(limit);
    \\  const T lim_lo = T(-limit);
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 0; j < 8; j++) {
    \\    T g = gv[j];
    \\    T u = uv[j];
    \\    if (CLAMP) {
    \\      const float gf = float(g);
    \\      const float uf = float(u);
    \\      if (!isnan(gf) && g > lim_hi) g = lim_hi;
    \\      if (!isnan(uf)) {
    \\        if (u > lim_hi) u = lim_hi;
    \\        if (u < lim_lo) u = lim_lo;
    \\      }
    \\    }
    \\    const T sig = sigtab[as_type<ushort>(g)];
    \\    const T act = g * sig;
    \\    v[j] = act * u;
    \\  }
    \\}
    \\fp8_int8_quantize_vec8<T>(v, valid, k, row, b, K, RPAD, KG, GS, simd_lid, xq, xs);
;
pub const RMSNORM_QUANT_SOURCE: [:0]const u8 =
    \\const int M = x_shape[1];
    \\const int K = x_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? ((K + 127) >> 7) : (K >> 5);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint tg_size = threads_per_threadgroup.x;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint lane_mask = (GS == 128) ? 15u : 3u;
    \\if (row >= M) {
    \\  const int64_t out_row = int64_t(b) * RPAD + row;
    \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
    \\    ((device uint2*)xq)[(out_row * K + k) / 8] = uint2(0u, 0u);
    \\    if ((simd_lid & lane_mask) == 0u) {
    \\      const int g = (GS == 128) ? (k >> 7) : (k >> 5);
    \\      xs[out_row * KG + g] = 0.0f;
    \\    }
    \\  }
    \\  return;
    \\}
    \\const int64_t in_row = int64_t(b) * M + row;
    \\threadgroup float local_sums[32];
    \\threadgroup float local_inv_mean[1];
    \\const bool single_pass = (K <= int(tg_size) * 8);
    \\vec<T, 8> x_reg = vec<T, 8>(0);
    \\float acc = 0.0f;
    \\if (single_pass) {
    \\  const int k = int(lid) * 8;
    \\  if (k < K) {
    \\    x_reg = *(const device vec<T, 8>*)(x + in_row * K + k);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const float fx = float(x_reg[j]);
    \\      acc += fx * fx;
    \\    }
    \\  }
    \\} else {
    \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
    \\    const vec<T, 8> xv = *(const device vec<T, 8>*)(x + in_row * K + k);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const float fx = float(xv[j]);
    \\      acc += fx * fx;
    \\    }
    \\  }
    \\}
    \\acc = simd_sum(acc);
    \\if (simd_gid == 0u) {
    \\  local_sums[simd_lid] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_lid == 0u) {
    \\  local_sums[simd_gid] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_gid == 0u) {
    \\  const float total = simd_sum(local_sums[simd_lid]);
    \\  if (simd_lid == 0u) {
    \\    local_inv_mean[0] = metal::precise::rsqrt(total / float(K) + eps);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float inv_rms = local_inv_mean[0];
    \\for (int base = 0; base < K; base += int(tg_size) * 8) {
    \\  const int k = base + int(lid) * 8;
    \\  const bool valid = k < K;
    \\  vec<T, 8> v = vec<T, 8>(0);
    \\  if (valid) {
    \\    const vec<T, 8> xv = single_pass ? x_reg : *(const device vec<T, 8>*)(x + in_row * K + k);
    \\    const vec<T, 8> wv = *(const device vec<T, 8>*)(w + k);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      v[j] = wv[j] * T(float(xv[j]) * inv_rms);
    \\    }
    \\  }
    \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, b, K, RPAD, KG, GS, simd_lid, xq, xs);
    \\}
;
pub const ADD_RMSNORM_QUANT_SOURCE: [:0]const u8 =
    \\const int M = a_shape[1];
    \\const int K = a_shape[2];
    \\const int RPAD = int(threads_per_grid.y);
    \\const int KG = (GS == 128) ? ((K + 127) >> 7) : (K >> 5);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int batch_idx = int(threadgroup_position_in_grid.z);
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint tg_size = threads_per_threadgroup.x;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint lane_mask = (GS == 128) ? 15u : 3u;
    \\if (row >= M) {
    \\  const int64_t out_row = int64_t(batch_idx) * RPAD + row;
    \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
    \\    ((device uint2*)xq)[(out_row * K + k) / 8] = uint2(0u, 0u);
    \\    if ((simd_lid & lane_mask) == 0u) {
    \\      const int g = (GS == 128) ? (k >> 7) : (k >> 5);
    \\      xs[out_row * KG + g] = 0.0f;
    \\    }
    \\  }
    \\  return;
    \\}
    \\const int64_t in_row = int64_t(batch_idx) * M + row;
    \\threadgroup float local_sums[32];
    \\threadgroup float local_inv_mean[1];
    \\const bool single_pass = (K <= int(tg_size) * 8);
    \\vec<T, 8> x_reg = vec<T, 8>(0);
    \\float acc = 0.0f;
    \\if (single_pass) {
    \\  const int k = int(lid) * 8;
    \\  if (k < K) {
    \\    const int64_t off = in_row * K + k;
    \\    const vec<T, 8> av = *(const device vec<T, 8>*)(a + off);
    \\    const vec<T, 8> bv = *(const device vec<T, 8>*)(b + off);
    \\    x_reg = av + bv;
    \\    *(device vec<T, 8>*)(sum + off) = x_reg;
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const float fx = float(x_reg[j]);
    \\      acc += fx * fx;
    \\    }
    \\  }
    \\} else {
    \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
    \\    const int64_t off = in_row * K + k;
    \\    const vec<T, 8> av = *(const device vec<T, 8>*)(a + off);
    \\    const vec<T, 8> bv = *(const device vec<T, 8>*)(b + off);
    \\    const vec<T, 8> sv = av + bv;
    \\    *(device vec<T, 8>*)(sum + off) = sv;
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      const float fx = float(sv[j]);
    \\      acc += fx * fx;
    \\    }
    \\  }
    \\}
    \\acc = simd_sum(acc);
    \\if (simd_gid == 0u) {
    \\  local_sums[simd_lid] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_lid == 0u) {
    \\  local_sums[simd_gid] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (simd_gid == 0u) {
    \\  const float total = simd_sum(local_sums[simd_lid]);
    \\  if (simd_lid == 0u) {
    \\    local_inv_mean[0] = metal::precise::rsqrt(total / float(K) + eps);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float inv_rms = local_inv_mean[0];
    \\for (int base = 0; base < K; base += int(tg_size) * 8) {
    \\  const int k = base + int(lid) * 8;
    \\  const bool valid = k < K;
    \\  vec<T, 8> v = vec<T, 8>(0);
    \\  if (valid) {
    \\    const vec<T, 8> xv = single_pass ? x_reg : *(const device vec<T, 8>*)(sum + in_row * K + k);
    \\    const vec<T, 8> wv = *(const device vec<T, 8>*)(w + k);
    \\    #pragma clang loop unroll(full)
    \\    for (short j = 0; j < 8; j++) {
    \\      v[j] = wv[j] * T(float(xv[j]) * inv_rms);
    \\    }
    \\  }
    \\  fp8_int8_quantize_vec8<T>(v, valid, k, row, batch_idx, K, RPAD, KG, GS, simd_lid, xq, xs);
    \\}
;
pub const GATHER_OFFSETS_SOURCE: [:0]const u8 =
    \\const uint g = thread_position_in_grid.x;
    \\if (int(g) >= E_size) return;
    \\const int M = M_size;
    \\int lo = 0;
    \\int hi = M;
    \\while (lo < hi) {
    \\  const int mid = lo + ((hi - lo) >> 1);
    \\  if (indices[mid] < g) {
    \\    lo = mid + 1;
    \\  } else {
    \\    hi = mid;
    \\  }
    \\}
    \\offsets[g] = lo;
;
pub const NAX_HEADER: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\
    \\// Exponent-cancelled half inverse LUT: for finite e4m3 mcode >= 0x30 (amax >= 0.5),
    \\// as_type<half>(ushort(mcode << 7)) == E4M3(mcode) / 256.0, so inv_h = half(127.0 / (E4M3(mcode) / 256.0))
    \\// cancels the * 256.0 factor completely with zero FP32 divides in the K-loop (<= 65024.0h).
    \\// Entries 0x01..0x2f use the exact FP32 fallback; 0x00 and 0x7f hold 0.0h.
    \\constant ushort SUSHI_FP8_INV_H_LUT[128] = {
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
    \\  0x7BF0u, 0x7B0Eu, 0x7A5Au, 0x79C6u, 0x794Bu, 0x78E2u, 0x7889u, 0x783Cu,
    \\  0x77F0u, 0x770Eu, 0x765Au, 0x75C6u, 0x754Bu, 0x74E2u, 0x7489u, 0x743Cu,
    \\  0x73F0u, 0x730Eu, 0x725Au, 0x71C6u, 0x714Bu, 0x70E2u, 0x7089u, 0x703Cu,
    \\  0x6FF0u, 0x6F0Eu, 0x6E5Au, 0x6DC6u, 0x6D4Bu, 0x6CE2u, 0x6C89u, 0x6C3Cu,
    \\  0x6BF0u, 0x6B0Eu, 0x6A5Au, 0x69C6u, 0x694Bu, 0x68E2u, 0x6889u, 0x683Cu,
    \\  0x67F0u, 0x670Eu, 0x665Au, 0x65C6u, 0x654Bu, 0x64E2u, 0x6489u, 0x643Cu,
    \\  0x63F0u, 0x630Eu, 0x625Au, 0x61C6u, 0x614Bu, 0x60E2u, 0x6089u, 0x603Cu,
    \\  0x5FF0u, 0x5F0Eu, 0x5E5Au, 0x5DC6u, 0x5D4Bu, 0x5CE2u, 0x5C89u, 0x5C3Cu,
    \\  0x5BF0u, 0x5B0Eu, 0x5A5Au, 0x59C6u, 0x594Bu, 0x58E2u, 0x5889u, 0x583Cu,
    \\  0x57F0u, 0x570Eu, 0x565Au, 0x55C6u, 0x554Bu, 0x54E2u, 0x5489u, 0x0000u,
    \\};
    \\
    \\constant float SUSHI_FP8_AMAX_DIV127_LUT[128] = {
    \\  0.0f, 1.537893695e-05f, 3.075787390e-05f, 4.613681085e-05f,
    \\  6.151574780e-05f, 7.689468475e-05f, 9.227362170e-05f, 1.076525587e-04f,
    \\  1.230314956e-04f, 1.384104398e-04f, 1.537893695e-04f, 1.691683137e-04f,
    \\  1.845472434e-04f, 1.999261876e-04f, 2.153051173e-04f, 2.306840615e-04f,
    \\  2.460629912e-04f, 2.768208797e-04f, 3.075787390e-04f, 3.383366275e-04f,
    \\  3.690944868e-04f, 3.998523753e-04f, 4.306102346e-04f, 4.613681231e-04f,
    \\  4.921259824e-04f, 5.536417593e-04f, 6.151574780e-04f, 6.766732549e-04f,
    \\  7.381889736e-04f, 7.997047505e-04f, 8.612204692e-04f, 9.227362461e-04f,
    \\  9.842519648e-04f, 1.107283519e-03f, 1.230314956e-03f, 1.353346510e-03f,
    \\  1.476377947e-03f, 1.599409501e-03f, 1.722440938e-03f, 1.845472492e-03f,
    \\  1.968503930e-03f, 2.214567037e-03f, 2.460629912e-03f, 2.706693020e-03f,
    \\  2.952755895e-03f, 3.198819002e-03f, 3.444881877e-03f, 3.690944985e-03f,
    \\  3.937007859e-03f, 4.429134075e-03f, 4.921259824e-03f, 5.413386039e-03f,
    \\  5.905511789e-03f, 6.397638004e-03f, 6.889763754e-03f, 7.381889969e-03f,
    \\  7.874015719e-03f, 8.858268149e-03f, 9.842519648e-03f, 1.082677208e-02f,
    \\  1.181102358e-02f, 1.279527601e-02f, 1.377952751e-02f, 1.476377994e-02f,
    \\  1.574803144e-02f, 1.771653630e-02f, 1.968503930e-02f, 2.165354416e-02f,
    \\  2.362204716e-02f, 2.559055202e-02f, 2.755905502e-02f, 2.952755988e-02f,
    \\  3.149606287e-02f, 3.543307260e-02f, 3.937007859e-02f, 4.330708832e-02f,
    \\  4.724409431e-02f, 5.118110403e-02f, 5.511811003e-02f, 5.905511975e-02f,
    \\  6.299212575e-02f, 7.086614519e-02f, 7.874015719e-02f, 8.661417663e-02f,
    \\  9.448818862e-02f, 1.023622081e-01f, 1.102362201e-01f, 1.181102395e-01f,
    \\  1.259842515e-01f, 1.417322904e-01f, 1.574803144e-01f, 1.732283533e-01f,
    \\  1.889763772e-01f, 2.047244161e-01f, 2.204724401e-01f, 2.362204790e-01f,
    \\  2.519685030e-01f, 2.834645808e-01f, 3.149606287e-01f, 3.464567065e-01f,
    \\  3.779527545e-01f, 4.094488323e-01f, 4.409448802e-01f, 4.724409580e-01f,
    \\  5.039370060e-01f, 5.669291615e-01f, 6.299212575e-01f, 6.929134130e-01f,
    \\  7.559055090e-01f, 8.188976645e-01f, 8.818897605e-01f, 9.448819160e-01f,
    \\  1.007874012e+00f, 1.133858323e+00f, 1.259842515e+00f, 1.385826826e+00f,
    \\  1.511811018e+00f, 1.637795329e+00f, 1.763779521e+00f, 1.889763832e+00f,
    \\  2.015748024e+00f, 2.267716646e+00f, 2.519685030e+00f, 2.771653652e+00f,
    \\  3.023622036e+00f, 3.275590658e+00f, 3.527559042e+00f, 0.0f,
    \\};
    \\
    \\static inline float4 sushi_fp8_e4m3_decode4(uint w) {
    \\  uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    \\  uint hs = w >> 8;
    \\  uint hi = ((hs & 0x007F007Fu) << 7) | ((hs & 0x00800080u) << 8);
    \\  half2 h02 = as_type<half2>(lo) * half2((half)256.0f);
    \\  half2 h13 = as_type<half2>(hi) * half2((half)256.0f);
    \\  return float4(float(h02.x), float(h13.x), float(h02.y), float(h13.y));
    \\}
    \\
    \\static inline uint32_t sushi_fp8_e4m3_quant4_h2(uint32_t w, half2 inv_h2) {
    \\  uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    \\  uint hs = w >> 8;
    \\  uint hi = ((hs & 0x007F007Fu) << 7) | ((hs & 0x00800080u) << 8);
    \\  short2 q02 = short2(metal::rint(as_type<half2>(lo) * inv_h2));
    \\  short2 q13 = short2(metal::rint(as_type<half2>(hi) * inv_h2));
    \\  return as_type<uint32_t>(char4(char(q02.x), char(q13.x), char(q02.y), char(q13.y)));
    \\}
    \\
    \\static inline float sushi_fp8_e8m0_decode(uint e) {
    \\  return (e == 255u) ? NAN : as_type<float>(e == 0u ? 0x400000u : (e << 23));
    \\}
    \\
    \\// MODE 0: fp8_block dense (f32 128x128 tile scales, 1 output, K=128 accumulation)
    \\// MODE 1: fp8_block 3-part QKV split (f32 128x128 tile scales, 3 outputs, K=128 accumulation)
    \\// MODE 2: mxfp8 (u8 e8m0 group-32 scales, 1 output, K=32 accumulation)
    \\// NTHREADS 128 (BM=64, WM=4, 64 B/thread per BK=128) or 256 (BM=128, WM=8, 32 B/thread per BK=128).
    \\template <int MODE, int NTHREADS, typename ScalePtr>
    \\struct Fp8Int8Loader {
    \\  enum : int {
    \\    BPT = (NTHREADS == 256) ? 32 : 64,
    \\    TPR = (NTHREADS == 256) ? 4 : 2,
    \\    BKP = 144,
    \\  };
    \\  short bi;
    \\  short bj;
    \\  bool row_ok;
    \\  const device uint8_t* src;
    \\  ScalePtr s_base;
    \\  uint4 raw0;
    \\  uint4 raw1;
    \\  uint4 raw2;
    \\  uint4 raw3;
    \\  uint mcode128;
    \\  half inv_h128;
    \\  float base_scale0;
    \\  float base_scale1;
    \\  float eff_scale128;
    \\
    \\  Fp8Int8Loader(
    \\      const device uint8_t* w,
    \\      ScalePtr scales,
    \\      int K,
    \\      int N,
    \\      int y_col,
    \\      uint simd_gid,
    \\      uint simd_lid,
    \\      bool aligned_n,
    \\      int RPR,
    \\      int BPR) thread {
    \\    const short tidx = short(simd_gid) * 32 + short(simd_lid);
    \\    if constexpr (NTHREADS == 256) {
    \\      bi = tidx >> 2;
    \\      bj = tidx & 3;
    \\    } else {
    \\      bi = tidx >> 1;
    \\      bj = tidx & 1;
    \\    }
    \\    const int nrow = y_col + bi;
    \\    row_ok = aligned_n || (nrow < N);
    \\    const int safe_row = row_ok ? nrow : 0;
    \\    src = w + int64_t(safe_row) * K + bj * BPT;
    \\    const int sk = (K + 127) >> 7;
    \\    if constexpr (MODE == 2) {
    \\      s_base = scales + int64_t(safe_row) * (K >> 5) + ((bj * BPT) >> 5);
    \\    } else if constexpr (MODE == 1) {
    \\      const uint o = uint(safe_row);
    \\      const uint rank = o / uint(RPR);
    \\      const uint srow = rank * uint(BPR) + (o - rank * uint(RPR)) / 128u;
    \\      s_base = scales + int64_t(srow) * sk;
    \\    } else {
    \\      s_base = scales + int64_t(safe_row >> 7) * sk;
    \\    }
    \\  }
    \\
    \\  void fetch(int k_off, int K) thread {
    \\    const bool in_k = row_ok && (k_off + bj * BPT < K);
    \\    if (in_k) {
    \\      const device uint4* p = (const device uint4*)(src + int64_t(k_off));
    \\      raw0 = p[0];
    \\      raw1 = p[1];
    \\      if constexpr (NTHREADS == 128) {
    \\        raw2 = p[2];
    \\        raw3 = p[3];
    \\      }
    \\      if constexpr (MODE == 2) {
    \\        base_scale0 = sushi_fp8_e8m0_decode(uint(s_base[k_off >> 5]));
    \\        if constexpr (NTHREADS == 128) {
    \\          base_scale1 = sushi_fp8_e8m0_decode(uint(s_base[(k_off >> 5) + 1]));
    \\        }
    \\      } else if (bj == 0) {
    \\        base_scale0 = s_base[k_off >> 7];
    \\      }
    \\    } else {
    \\      raw0 = uint4(0);
    \\      raw1 = uint4(0);
    \\      if constexpr (NTHREADS == 128) {
    \\        raw2 = uint4(0);
    \\        raw3 = uint4(0);
    \\      }
    \\      base_scale0 = 0.0f;
    \\      base_scale1 = 0.0f;
    \\    }
    \\    if constexpr (MODE != 2) {
    \\      const uint32_t w0[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
    \\      uchar4 m4 = as_type<uchar4>(w0[0] & 0x7F7F7F7Fu);
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 1; i < 8; i++) m4 = metal::max(m4, as_type<uchar4>(w0[i] & 0x7F7F7F7Fu));
    \\      if constexpr (NTHREADS == 128) {
    \\        const uint32_t w1[8] = {raw2.x, raw2.y, raw2.z, raw2.w, raw3.x, raw3.y, raw3.z, raw3.w};
    \\        #pragma clang loop unroll(full)
    \\        for (short i = 0; i < 8; i++) m4 = metal::max(m4, as_type<uchar4>(w1[i] & 0x7F7F7F7Fu));
    \\      }
    \\      uint m = uint(metal::max(metal::max(m4.x, m4.y), metal::max(m4.z, m4.w)));
    \\      m = metal::max(m, simd_shuffle_xor(m, 1));
    \\      if constexpr (NTHREADS == 256) {
    \\        m = metal::max(m, simd_shuffle_xor(m, 2));
    \\      }
    \\      mcode128 = m;
    \\      inv_h128 = as_type<half>(SUSHI_FP8_INV_H_LUT[m]);
    \\      if (bj == 0) {
    \\        eff_scale128 = (m == 127u) ? NAN : (base_scale0 * SUSHI_FP8_AMAX_DIV127_LUT[m]);
    \\      }
    \\    }
    \\  }
    \\
    \\  static inline void quant_store32(
    \\      uint4 r0,
    \\      uint4 r1,
    \\      uint mcode,
    \\      half inv_h,
    \\      threadgroup int8_t* dst) {
    \\    const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    \\    uint32_t q[8];
    \\    if (__builtin_expect(mcode - 1u < 0x2Fu, 0)) {
    \\      const float inv = 127.0f / (float(as_type<half>(ushort(mcode << 7))) * 256.0f);
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 8; i++) {
    \\        q[i] = as_type<uint32_t>(char4(int4(rint(sushi_fp8_e4m3_decode4(words[i]) * inv))));
    \\      }
    \\    } else {
    \\      const half2 inv_h2 = half2(inv_h);
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 8; i++) {
    \\        q[i] = sushi_fp8_e4m3_quant4_h2(words[i], inv_h2);
    \\      }
    \\    }
    \\    *(threadgroup uint4*)dst = uint4(q[0], q[1], q[2], q[3]);
    \\    *(threadgroup uint4*)(dst + 16) = uint4(q[4], q[5], q[6], q[7]);
    \\  }
    \\
    \\  static inline uint mcode32(uint4 r0, uint4 r1) {
    \\    const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    \\    uchar4 m4 = as_type<uchar4>(words[0] & 0x7F7F7F7Fu);
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 1; i < 8; i++) m4 = metal::max(m4, as_type<uchar4>(words[i] & 0x7F7F7F7Fu));
    \\    return uint(metal::max(metal::max(m4.x, m4.y), metal::max(m4.z, m4.w)));
    \\  }
    \\
    \\  void store(threadgroup int8_t* dst, threadgroup float* sb) const thread {
    \\    threadgroup int8_t* d = dst + bi * BKP + bj * BPT;
    \\    const short slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
    \\    if constexpr (MODE == 2) {
    \\      const uint m0 = mcode32(raw0, raw1);
    \\      quant_store32(raw0, raw1, m0, as_type<half>(SUSHI_FP8_INV_H_LUT[m0]), d);
    \\      sb[((bj * BPT) >> 5) * 64 + slot] = (m0 == 127u) ? NAN : (base_scale0 * SUSHI_FP8_AMAX_DIV127_LUT[m0]);
    \\      if constexpr (NTHREADS == 128) {
    \\        const uint m1 = mcode32(raw2, raw3);
    \\        quant_store32(raw2, raw3, m1, as_type<half>(SUSHI_FP8_INV_H_LUT[m1]), d + 32);
    \\        sb[(((bj * BPT) >> 5) + 1) * 64 + slot] = (m1 == 127u) ? NAN : (base_scale1 * SUSHI_FP8_AMAX_DIV127_LUT[m1]);
    \\      }
    \\    } else {
    \\      quant_store32(raw0, raw1, mcode128, inv_h128, d);
    \\      if constexpr (NTHREADS == 128) {
    \\        quant_store32(raw2, raw3, mcode128, inv_h128, d + 32);
    \\      }
    \\      if (bj == 0) {
    \\        sb[slot] = eff_scale128;
    \\      }
    \\    }
    \\  }
    \\};
    \\
    \\template <int BM, typename OffsetsPtr>
    \\inline bool fp8_int8_schedule_row_tile(
    \\    OffsetsPtr offsets,
    \\    int num_groups,
    \\    int M,
    \\    int tile,
    \\    uint simd_lane_id,
    \\    thread int& row,
    \\    thread int& group,
    \\    thread short& rows) {
    \\  int tiles_before = 0;
    \\  for (int e = 0; e < num_groups; e += 32) {
    \\    const int g = e + int(simd_lane_id);
    \\    int start = M;
    \\    int end = M;
    \\    if (g < num_groups) {
    \\      start = offsets[g];
    \\      end = (g + 1 < num_groups) ? offsets[g + 1] : M;
    \\    }
    \\    const int n = (end - start + BM - 1) / BM;
    \\    const int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    \\    const ushort owner_lane = ushort(simd_sum(int(tiles_through <= tile)));
    \\    if (owner_lane < 32) {
    \\      group = e + int(owner_lane);
    \\      row = simd_shuffle(start, owner_lane) +
    \\          (tile - simd_shuffle(tiles_through - n, owner_lane)) * BM;
    \\      rows = short(min(BM, simd_shuffle(end, owner_lane) - row));
    \\      return true;
    \\    }
    \\    tiles_before = simd_shuffle(tiles_through, 31);
    \\  }
    \\  return false;
    \\}
    \\
    \\template <typename CT>
    \\inline void fp8_int8_accum_step(
    \\    thread float4* d0,
    \\    thread float4* d1,
    \\    const thread CT& ct_c,
    \\    const threadgroup float4* sv,
    \\    float xg0,
    \\    float xg1) {
    \\  if (__builtin_expect(xg0 < 0.0f || xg1 < 0.0f, 0)) {
    \\    #pragma clang loop unroll(full)
    \\    for (short n = 0; n < 4; n++) {
    \\      const float4 sw = sv[n];
    \\      const float4 c0 = float4(ct_c[8 * n + 0], ct_c[8 * n + 1], ct_c[8 * n + 2], ct_c[8 * n + 3]);
    \\      const float4 c1 = float4(ct_c[8 * n + 4], ct_c[8 * n + 5], ct_c[8 * n + 6], ct_c[8 * n + 7]);
    \\      d0[n] = (xg0 < 0.0f) ? fma(ldexp(c0 * sw, -64), -xg0, d0[n]) : fma(c0, sw * xg0, d0[n]);
    \\      d1[n] = (xg1 < 0.0f) ? fma(ldexp(c1 * sw, -64), -xg1, d1[n]) : fma(c1, sw * xg1, d1[n]);
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(full)
    \\    for (short n = 0; n < 4; n++) {
    \\      const float4 sw = sv[n];
    \\      const float4 c0 = float4(ct_c[8 * n + 0], ct_c[8 * n + 1], ct_c[8 * n + 2], ct_c[8 * n + 3]);
    \\      const float4 c1 = float4(ct_c[8 * n + 4], ct_c[8 * n + 5], ct_c[8 * n + 6], ct_c[8 * n + 7]);
    \\      d0[n] = fma(c0, sw * xg0, d0[n]);
    \\      d1[n] = fma(c1, sw * xg1, d1[n]);
    \\    }
    \\  }
    \\}
    \\
    \\template <typename T, int MODE, int BM, typename ScalePtr>
    \\inline void fp8_int8_nax_gemm_tile(
    \\    const device int8_t* xq,
    \\    const device float* xs,
    \\    const device uint8_t* w,
    \\    ScalePtr scales,
    \\    device T* y_out,
    \\    device T* yq,
    \\    device T* yk,
    \\    device T* yv,
    \\    int K,
    \\    int N,
    \\    int y_row,
    \\    int y_col,
    \\    int rows,
    \\    uint simd_gid,
    \\    uint simd_lid,
    \\    threadgroup int8_t* Ws,
    \\    threadgroup float* Sb,
    \\    bool aligned_n,
    \\    int TP,
    \\    int P0,
    \\    int P1,
    \\    int P2,
    \\    int BPR,
    \\    uint VSB) {
    \\  constexpr int BK = 128;
    \\  constexpr int BN = 64;
    \\  constexpr int BK_padded = 144;
    \\  constexpr int tile_size = BN * BK_padded;
    \\  constexpr int NTHREADS = (BM == 128) ? 256 : 128;
    \\  constexpr int SB_STRIDE = (MODE == 2) ? (4 * BN) : BN;
    \\  const int KG = (MODE == 2) ? (K >> 5) : ((K + 127) >> 7);
    \\  const int sm = 16 * int(simd_gid);
    \\  const int RPR = P0 + P1 + P2;
    \\  using loader_t = Fp8Int8Loader<MODE, NTHREADS, ScalePtr>;
    \\  loader_t loader_w(w, scales, K, N, y_col, simd_gid, simd_lid, aligned_n, RPR, BPR);
    \\
    \\  const short qid = short(simd_lid) >> 2;
    \\  const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
    \\  const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    \\  const device int8_t* xq_row = xq + int64_t(y_row + sm) * K;
    \\  const device float* xs_row = xs + int64_t(y_row + sm + fm) * KG;
    \\
    \\  constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
    \\      16, 64, 32, false, true, false,
    \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\  constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
    \\      16, 64, 32, false, true, false,
    \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\  mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
    \\  mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
    \\  using a_extents = metal::extents<int, 32, 16>;
    \\  using a_tensor = metal::tensor<device int8_t, a_extents, metal::tensor_inline>;
    \\  using b_extents = metal::extents<int, 32, 64>;
    \\  using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
    \\  auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();
    \\
    \\  float4 d0[4];
    \\  float4 d1[4];
    \\  #pragma clang loop unroll(full)
    \\  for (short n = 0; n < 4; n++) {
    \\    d0[n] = float4(0.0f);
    \\    d1[n] = float4(0.0f);
    \\  }
    \\
    \\  loader_w.fetch(0, K);
    \\  loader_w.store(Ws, Sb);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  for (int k = 0, it = 0; k < K; k += BK, it++) {
    \\    const bool more = (k + BK) < K;
    \\    if (more) {
    \\      loader_w.fetch(k + BK, K);
    \\    }
    \\    if (rows > 0) {
    \\      threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
    \\      const threadgroup float* sb = Sb + (it & 1) * SB_STRIDE;
    \\      const bool full128 = (k + 64) < K;
    \\      if constexpr (MODE == 2) {
    \\        const int g32_0 = k >> 5;
    \\        const short ns = full128 ? 4 : 2;
    \\        // Prevent Clang from unrolling s=0..ns and doubling register live ranges (occupancy cliff).
    \\        #pragma clang loop unroll(disable)
    \\        for (short s = 0; s < ns; s++) {
    \\          b_tensor tB(ws + 32 * s, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\          a_tensor tA((device int8_t*)(xq_row + k + 32 * s), a_extents(), metal::array<int, 2>{1, K});
    \\          gemm_op_mul.run(tA, tB, ct_c);
    \\          const int g32 = g32_0 + s;
    \\          const threadgroup float4* sv = (const threadgroup float4*)(sb + s * BN + 4 * fn);
    \\          fp8_int8_accum_step(d0, d1, ct_c, sv, xs_row[g32], xs_row[8 * KG + g32]);
    \\        }
    \\      } else {
    \\        if (__builtin_expect(full128, 1)) {
    \\          #pragma clang loop unroll(full)
    \\          for (short s = 0; s < 4; s++) {
    \\            b_tensor tB(ws + 32 * s, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\            a_tensor tA((device int8_t*)(xq_row + k + 32 * s), a_extents(), metal::array<int, 2>{1, K});
    \\            if (s == 0) {
    \\              gemm_op_mul.run(tA, tB, ct_c);
    \\            } else {
    \\              gemm_op_acc.run(tA, tB, ct_c);
    \\            }
    \\          }
    \\        } else {
    \\          #pragma clang loop unroll(full)
    \\          for (short s = 0; s < 2; s++) {
    \\            b_tensor tB(ws + 32 * s, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\            a_tensor tA((device int8_t*)(xq_row + k + 32 * s), a_extents(), metal::array<int, 2>{1, K});
    \\            if (s == 0) {
    \\              gemm_op_mul.run(tA, tB, ct_c);
    \\            } else {
    \\              gemm_op_acc.run(tA, tB, ct_c);
    \\            }
    \\          }
    \\        }
    \\        const int g128 = k >> 7;
    \\        const threadgroup float4* sv = (const threadgroup float4*)(sb + 4 * fn);
    \\        fp8_int8_accum_step(d0, d1, ct_c, sv, xs_row[g128], xs_row[8 * KG + g128]);
    \\      }
    \\    }
    \\    if (more) {
    \\      loader_w.store(Ws + ((it + 1) & 1) * tile_size, Sb + ((it + 1) & 1) * SB_STRIDE);
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  if (rows <= 0 || (!aligned_n && y_col >= N)) {
    \\    return;
    \\  }
    \\  const int cols = aligned_n ? BN : min(BN, N - y_col);
    \\  if constexpr (MODE == 1) {
    \\    const float v_scale = as_type<float>(VSB);
    \\    #pragma clang loop unroll(full)
    \\    for (short n = 0; n < 4; n++) {
    \\      const float4 dv[2] = {d0[n], d1[n]};
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 2; i++) {
    \\        const int r = fm + i * 8;
    \\        if (r < rows) {
    \\          const int row = y_row + sm + r;
    \\          const int c0 = 16 * n + fn;
    \\          #pragma clang loop unroll(full)
    \\          for (short j = 0; j < 4; j++) {
    \\            if (c0 + j < cols) {
    \\              const uint o = uint(y_col + c0 + j);
    \\              const uint rank = o / uint(RPR);
    \\              const uint local = o - rank * uint(RPR);
    \\              const T val = static_cast<T>(dv[i][j]);
    \\              if (local < uint(P0)) {
    \\                yq[int64_t(row) * (TP * P0) + rank * P0 + local] = val;
    \\              } else if (local < uint(P0 + P1)) {
    \\                yk[int64_t(row) * (TP * P1) + rank * P1 + (local - uint(P0))] = val;
    \\              } else {
    \\                yv[int64_t(row) * (TP * P2) + rank * P2 + (local - uint(P0 + P1))] = static_cast<T>(float(val) * v_scale);
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    device T* y = y_out + int64_t(y_row + sm) * N + y_col;
    \\    if (rows == 16 && (aligned_n || (cols == BN && (N & 3) == 0))) {
    \\      #pragma clang loop unroll(full)
    \\      for (short n = 0; n < 4; n++) {
    \\        const int c0 = 16 * n + fn;
    \\        *(device vec<T, 4>*)(y + int64_t(fm) * N + c0) = vec<T, 4>(static_cast<T>(d0[n].x), static_cast<T>(d0[n].y), static_cast<T>(d0[n].z), static_cast<T>(d0[n].w));
    \\        *(device vec<T, 4>*)(y + int64_t(fm + 8) * N + c0) = vec<T, 4>(static_cast<T>(d1[n].x), static_cast<T>(d1[n].y), static_cast<T>(d1[n].z), static_cast<T>(d1[n].w));
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (short n = 0; n < 4; n++) {
    \\        const float4 dv[2] = {d0[n], d1[n]};
    \\        #pragma clang loop unroll(full)
    \\        for (short i = 0; i < 2; i++) {
    \\          const int r = fm + i * 8;
    \\          if (r < rows) {
    \\            const int c0 = 16 * n + fn;
    \\            #pragma clang loop unroll(full)
    \\            for (short j = 0; j < 4; j++) {
    \\              if (c0 + j < cols) {
    \\                y[int64_t(r) * N + c0 + j] = static_cast<T>(dv[i][j]);
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
;
pub const BLOCK_QMM_SOURCE: [:0]const u8 =
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * BN] __attribute__((aligned(16)));
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int M = M_size;
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int y_row = int(threadgroup_position_in_grid.y) * BM;
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\const int rows = min(16, M - y_row - 16 * int(simd_gid));
    \\fp8_int8_nax_gemm_tile<T, 0, BM>(
    \\    xq, xs, w, scales, y, nullptr, nullptr, nullptr, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, ALIGNED_N, 1, N, 0, 0, 0, 0u);
;
pub const BLOCK_QMM3_SOURCE: [:0]const u8 =
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * BN] __attribute__((aligned(16)));
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int M = M_size;
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int y_row = int(threadgroup_position_in_grid.y) * BM;
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\const int rows = min(16, M - y_row - 16 * int(simd_gid));
    \\fp8_int8_nax_gemm_tile<T, 1, BM>(
    \\    xq, xs, w, scales, nullptr, yq, yk, yv, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, ALIGNED_N, TP, P0, P1, P2, BPR, uint(VSB));
;
pub const BLOCK_GATHER_QMM_SOURCE: [:0]const u8 =
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * BN] __attribute__((aligned(16)));
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int M = M_size;
    \\const int K = xq_shape[2];
    \\const int N = w_shape[1];
    \\int y_row = 0;
    \\int group = 0;
    \\short tgp_bm = 0;
    \\if (!fp8_int8_schedule_row_tile<BM>(
    \\        offsets, E_size, M, int(threadgroup_position_in_grid.y), simd_lid, y_row, group, tgp_bm)) {
    \\  return;
    \\}
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\const int rows = min(16, int(tgp_bm) - 16 * int(simd_gid));
    \\const device uint8_t* w_g = w + int64_t(group) * int64_t(N) * K;
    \\auto sc_g = scales + int64_t(group) * int64_t(scales_shape[1]) * int64_t(scales_shape[2]);
    \\fp8_int8_nax_gemm_tile<T, 0, BM>(
    \\    xq, xs, w_g, sc_g, y, nullptr, nullptr, nullptr, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, ALIGNED_N, 1, N, 0, 0, 0, 0u);
;
pub const MXFP8_QMM_SOURCE: [:0]const u8 =
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * 4 * BN] __attribute__((aligned(16)));
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[w_ndim - 2];
    \\const int y_row = int(threadgroup_position_in_grid.y) * BM;
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\const int rows = min(16, M - y_row - 16 * int(simd_gid));
    \\const device int8_t* xq_b = xq + int64_t(b) * RPAD * K;
    \\const device float* xs_b = xs + int64_t(b) * RPAD * (K >> 5);
    \\const device uint8_t* w_b = (const device uint8_t*)w + int64_t(b) * N * K;
    \\auto sc_b = scales + int64_t(b) * N * (K >> 5);
    \\device T* y_b = y + int64_t(b) * M * N;
    \\fp8_int8_nax_gemm_tile<T, 2, BM>(
    \\    xq_b, xs_b, w_b, sc_b, y_b, nullptr, nullptr, nullptr, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, ALIGNED_N, 1, N, 0, 0, 0, 0u);
;
pub const MXFP8_GATHER_QMM_SOURCE: [:0]const u8 =
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * 4 * BN] __attribute__((aligned(16)));
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int M = M_size;
    \\const int K = xq_shape[2];
    \\const int N = w_shape[1];
    \\int y_row = 0;
    \\int group = 0;
    \\short tgp_bm = 0;
    \\if (!fp8_int8_schedule_row_tile<BM>(
    \\        offsets, E_size, M, int(threadgroup_position_in_grid.y), simd_lid, y_row, group, tgp_bm)) {
    \\  return;
    \\}
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\const int rows = min(16, int(tgp_bm) - 16 * int(simd_gid));
    \\const device uint8_t* w_g = (const device uint8_t*)w + int64_t(group) * int64_t(N) * K;
    \\auto sc_g = scales + int64_t(group) * int64_t(N) * (K >> 5);
    \\fp8_int8_nax_gemm_tile<T, 2, BM>(
    \\    xq, xs, w_g, sc_g, y, nullptr, nullptr, nullptr, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, ALIGNED_N, 1, N, 0, 0, 0, 0u);
;
