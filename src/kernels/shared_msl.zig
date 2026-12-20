//! Pure leaf containing shared Sushi Cooler MSL kernel source constants and
//! pure source builders. Imports ONLY `std` and `../metal_keys.zig` — ZERO
//! runtime `mlx.zig`, `metal.zig`, `trunk.zig`, or architecture imports.
const std = @import("std");
const metal_keys = @import("../metal_keys.zig");

// ── src/affine_int8_nax.zig ──
pub const affine_int8 = struct {
    pub const QUANT_SOURCE: [:0]const u8 =
        \\const int K = x_shape[1];
        \\const int KG = (GS == 128) ? (K >> 7) : (K >> 6);
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int k = int(thread_position_in_grid.x) * 8;
        \\const int row = int(thread_position_in_grid.y);
        \\const bool valid = k < K;
        \\const int64_t offset = int64_t(row) * K + k;
        \\const vec<T, 8> v = (valid && row < x_shape[0])
        \\    ? *(const device vec<T, 8>*)(x + offset)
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
        \\    const ushort b = as_type<ushort>(v[j]);
        \\    raw_b[j] = b;
        \\    const uint ab = uint(b & 0x7FFFu);
        \\    has_nan |= int(ab > 0x7F80u);
        \\    max_ab = max(max_ab, ab);
        \\  }
        \\  max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(1)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(1));
        \\  max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(2)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(2));
        \\  max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(4)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(4));
        \\  if (GS == 128) {
        \\    max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(8)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(8));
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
        \\      const ushort b = raw_b[j];
        \\      const uint ab = uint(b & 0x7FFFu);
        \\      const uint sign32 = uint(b & 0x8000u) << 16;
        \\      fv_arr[j] = (ab < 0x0080u)
        \\          ? (as_type<float>(sign32 | 0x1D000000u) * float(ab))
        \\          : as_type<float>((uint(b) + 0x2000u) << 16);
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
        \\  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(1));
        \\  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(2));
        \\  amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
        \\  has_nan |= simd_shuffle_xor(has_nan, ushort(4));
        \\  if (GS == 128) {
        \\    amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(8));
        \\  }
        \\  nan_grp = has_nan != 0;
        \\  finite_grp = !nan_grp && isfinite(amax);
        \\}
        \\const float inv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        \\char4 lo, hi;
        \\int qsum = 0;
        \\if (finite_grp) {
        \\  #pragma clang loop unroll(full)
        \\  for (short j = 0; j < 4; j++) {
        \\    const int q0 = clamp(int(rint(fv_arr[j] * inv)), -127, 127);
        \\    const int q1 = clamp(int(rint(fv_arr[4 + j] * inv)), -127, 127);
        \\    lo[j] = static_cast<char>(q0);
        \\    hi[j] = static_cast<char>(q1);
        \\    qsum += q0 + q1;
        \\  }
        \\} else {
        \\  #pragma clang loop unroll(full)
        \\  for (short j = 0; j < 4; j++) {
        \\    const float f0 = fv_arr[j];
        \\    const float f1 = fv_arr[4 + j];
        \\    const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : 0);
        \\    const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : 0);
        \\    lo[j] = static_cast<char>(q0);
        \\    hi[j] = static_cast<char>(q1);
        \\    qsum += q0 + q1;
        \\  }
        \\}
        \\qsum += simd_shuffle_xor(qsum, ushort(1));
        \\qsum += simd_shuffle_xor(qsum, ushort(2));
        \\qsum += simd_shuffle_xor(qsum, ushort(4));
        \\if (GS == 128) {
        \\  qsum += simd_shuffle_xor(qsum, ushort(8));
        \\}
        \\if (!valid) return;
        \\((device uint2*)xq)[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
        \\const uint lane_mask = (GS == 128) ? 15u : 7u;
        \\if ((simd_lid & lane_mask) == 0u) {
        \\  const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
        \\  const float qsum_f = nan_grp ? NAN : float(qsum);
        \\  const int g = (GS == 128) ? (k >> 7) : (k >> 6);
        \\  device float* row_xs = xs + int64_t(row) * (2 * KG);
        \\  row_xs[g] = scale;
        \\  row_xs[KG + g] = qsum_f;
        \\}
    ;
    pub const QUANT_HEADER: [:0]const u8 =
        \\template <typename T>
        \\static inline void affine_int8_quantize_vec8(
        \\    vec<T, 8> v,
        \\    bool valid,
        \\    int k,
        \\    int row,
        \\    int K,
        \\    int KG,
        \\    int GS,
        \\    uint simd_lid,
        \\    device int8_t* xq,
        \\    device float* xs) {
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
        \\      const ushort b = as_type<ushort>(v[j]);
        \\      raw_b[j] = b;
        \\      const uint ab = uint(b & 0x7FFFu);
        \\      has_nan |= int(ab > 0x7F80u);
        \\      max_ab = max(max_ab, ab);
        \\    }
        \\    max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(1)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(1));
        \\    max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(2)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(2));
        \\    max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(4)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(4));
        \\    if (GS == 128) {
        \\      max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(8)));
        \\      has_nan |= simd_shuffle_xor(has_nan, ushort(8));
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
        \\        const ushort b = raw_b[j];
        \\        const uint ab = uint(b & 0x7FFFu);
        \\        const uint sign32 = uint(b & 0x8000u) << 16;
        \\        fv_arr[j] = (ab < 0x0080u)
        \\            ? (as_type<float>(sign32 | 0x1D000000u) * float(ab))
        \\            : as_type<float>((uint(b) + 0x2000u) << 16);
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
        \\    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(1));
        \\    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(2));
        \\    amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
        \\    has_nan |= simd_shuffle_xor(has_nan, ushort(4));
        \\    if (GS == 128) {
        \\      amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        \\      has_nan |= simd_shuffle_xor(has_nan, ushort(8));
        \\    }
        \\    nan_grp = has_nan != 0;
        \\    finite_grp = !nan_grp && isfinite(amax);
        \\  }
        \\  const float inv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        \\  char4 lo, hi;
        \\  int qsum = 0;
        \\  if (finite_grp) {
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 4; j++) {
        \\      const int q0 = clamp(int(rint(fv_arr[j] * inv)), -127, 127);
        \\      const int q1 = clamp(int(rint(fv_arr[4 + j] * inv)), -127, 127);
        \\      lo[j] = static_cast<char>(q0);
        \\      hi[j] = static_cast<char>(q1);
        \\      qsum += q0 + q1;
        \\    }
        \\  } else {
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 4; j++) {
        \\      const float f0 = fv_arr[j];
        \\      const float f1 = fv_arr[4 + j];
        \\      const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : 0);
        \\      const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : 0);
        \\      lo[j] = static_cast<char>(q0);
        \\      hi[j] = static_cast<char>(q1);
        \\      qsum += q0 + q1;
        \\    }
        \\  }
        \\  qsum += simd_shuffle_xor(qsum, ushort(1));
        \\  qsum += simd_shuffle_xor(qsum, ushort(2));
        \\  qsum += simd_shuffle_xor(qsum, ushort(4));
        \\  if (GS == 128) {
        \\    qsum += simd_shuffle_xor(qsum, ushort(8));
        \\  }
        \\  if (!valid) return;
        \\  const int64_t offset = int64_t(row) * K + k;
        \\  ((device uint2*)xq)[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
        \\  const uint lane_mask = (GS == 128) ? 15u : 7u;
        \\  if ((simd_lid & lane_mask) == 0u) {
        \\    const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
        \\    const float qsum_f = nan_grp ? NAN : float(qsum);
        \\    const int g = (GS == 128) ? (k >> 7) : (k >> 6);
        \\    device float* row_xs = xs + int64_t(row) * (2 * KG);
        \\    row_xs[g] = scale;
        \\    row_xs[KG + g] = qsum_f;
        \\  }
        \\}
    ;
    pub const SWIGLU_QUANT_SOURCE: [:0]const u8 =
        \\const int M = gate_shape[0];
        \\const int K = gate_shape[1];
        \\const int KG = (GS == 128) ? (K >> 7) : (K >> 6);
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int k = int(thread_position_in_grid.x) * 8;
        \\const int row = int(thread_position_in_grid.y);
        \\const bool valid = k < K;
        \\vec<T, 8> v = vec<T, 8>(0);
        \\if (valid && row < M) {
        \\  const int64_t offset = int64_t(row) * K + k;
        \\  const vec<T, 8> gv = *(const device vec<T, 8>*)(gate + offset);
        \\  const vec<T, 8> uv = *(const device vec<T, 8>*)(up + offset);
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
        \\affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
    ;
    pub const RMSNORM_QUANT_SOURCE: [:0]const u8 =
        \\const int M = x_shape[0];
        \\const int K = x_shape[1];
        \\const int KG = (GS == 128) ? (K >> 7) : (K >> 6);
        \\const int row = int(threadgroup_position_in_grid.y);
        \\const uint lid = thread_position_in_threadgroup.x;
        \\const uint tg_size = threads_per_threadgroup.x;
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const uint simd_gid = simdgroup_index_in_threadgroup;
        \\const uint lane_mask = (GS == 128) ? 15u : 7u;
        \\if (row >= M) {
        \\  device float* row_xs = xs + int64_t(row) * (2 * KG);
        \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
        \\    ((device uint2*)xq)[(int64_t(row) * K + k) / 8] = uint2(0u, 0u);
        \\    if ((simd_lid & lane_mask) == 0u) {
        \\      const int g = (GS == 128) ? (k >> 7) : (k >> 6);
        \\      row_xs[g] = 0.0f;
        \\      row_xs[KG + g] = 0.0f;
        \\    }
        \\  }
        \\  return;
        \\}
        \\threadgroup float local_sums[32];
        \\threadgroup float local_inv_mean[1];
        \\const bool single_pass = (K <= int(tg_size) * 8);
        \\vec<T, 8> x_reg = vec<T, 8>(0);
        \\float acc = 0.0f;
        \\if (single_pass) {
        \\  const int k = int(lid) * 8;
        \\  if (k < K) {
        \\    x_reg = *(const device vec<T, 8>*)(x + int64_t(row) * K + k);
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 8; j++) {
        \\      const float fx = float(x_reg[j]);
        \\      acc += fx * fx;
        \\    }
        \\  }
        \\} else {
        \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
        \\    const vec<T, 8> xv = *(const device vec<T, 8>*)(x + int64_t(row) * K + k);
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
        \\    const vec<T, 8> xv = single_pass ? x_reg : *(const device vec<T, 8>*)(x + int64_t(row) * K + k);
        \\    const vec<T, 8> wv = *(const device vec<T, 8>*)(w + k);
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 8; j++) {
        \\      v[j] = wv[j] * T(float(xv[j]) * inv_rms);
        \\    }
        \\  }
        \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
        \\}
    ;
    pub const ADD_RMSNORM_QUANT_SOURCE: [:0]const u8 =
        \\const int M = a_shape[0];
        \\const int K = a_shape[1];
        \\const int KG = (GS == 128) ? (K >> 7) : (K >> 6);
        \\const int row = int(threadgroup_position_in_grid.y);
        \\const uint lid = thread_position_in_threadgroup.x;
        \\const uint tg_size = threads_per_threadgroup.x;
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const uint simd_gid = simdgroup_index_in_threadgroup;
        \\const uint lane_mask = (GS == 128) ? 15u : 7u;
        \\if (row >= M) {
        \\  device float* row_xs = xs + int64_t(row) * (2 * KG);
        \\  for (int k = int(lid) * 8; k < K; k += int(tg_size) * 8) {
        \\    ((device uint2*)xq)[(int64_t(row) * K + k) / 8] = uint2(0u, 0u);
        \\    if ((simd_lid & lane_mask) == 0u) {
        \\      const int g = (GS == 128) ? (k >> 7) : (k >> 6);
        \\      row_xs[g] = 0.0f;
        \\      row_xs[KG + g] = 0.0f;
        \\    }
        \\  }
        \\  return;
        \\}
        \\threadgroup float local_sums[32];
        \\threadgroup float local_inv_mean[1];
        \\const bool single_pass = (K <= int(tg_size) * 8);
        \\vec<T, 8> x_reg = vec<T, 8>(0);
        \\float acc = 0.0f;
        \\if (single_pass) {
        \\  const int k = int(lid) * 8;
        \\  if (k < K) {
        \\    const int64_t off = int64_t(row) * K + k;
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
        \\    const int64_t off = int64_t(row) * K + k;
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
        \\    const vec<T, 8> xv = single_pass ? x_reg : *(const device vec<T, 8>*)(sum + int64_t(row) * K + k);
        \\    const vec<T, 8> wv = *(const device vec<T, 8>*)(w + k);
        \\    #pragma clang loop unroll(full)
        \\    for (short j = 0; j < 8; j++) {
        \\      v[j] = wv[j] * T(float(xv[j]) * inv_rms);
        \\    }
        \\  }
        \\  affine_int8_quantize_vec8<T>(v, valid, k, row, K, KG, GS, simd_lid, xq, xs);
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
        \\template <typename T>
        \\struct AffineInt8Loader {
        \\  const int bits;
        \\  const int half_bytes;
        \\  const int group_bytes;
        \\  const short n_words;
        \\  const int offset;
        \\
        \\  short bi;
        \\  short bj;
        \\  bool row_ok;
        \\  const device uint8_t* src;
        \\  const device T* s_base;
        \\  const device T* b_base;
        \\  uint32_t raw[8];
        \\  T scale;
        \\  T bias;
        \\
        \\  AffineInt8Loader(
        \\      const device uint32_t* w,
        \\      const device T* scales,
        \\      const device T* biases,
        \\      int K,
        \\      int N,
        \\      int y_col,
        \\      uint simd_gid,
        \\      uint simd_lid,
        \\      bool aligned_n,
        \\      int GS,
        \\      int bits_) thread
        \\      : bits(bits_),
        \\        half_bytes((32 * bits_) >> 3),
        \\        group_bytes((64 * bits_) >> 3),
        \\        n_words(short(((32 * bits_) >> 3) / 4)),
        \\        offset(1 << (bits_ - 1)) {
        \\    const short tidx = short(simd_gid) * 32 + short(simd_lid);
        \\    bi = tidx >> 1;
        \\    bj = tidx & 1;
        \\    const int nrow = y_col + bi;
        \\    row_ok = aligned_n || (nrow < N);
        \\    const int K_bytes = (K * bits) >> 3;
        \\    const int KG_w = (GS == 128) ? (K >> 7) : (K >> 6);
        \\    const int safe_row = row_ok ? nrow : 0;
        \\    src = (const device uint8_t*)w + int64_t(safe_row) * K_bytes + bj * half_bytes;
        \\    s_base = scales + int64_t(safe_row) * KG_w;
        \\    b_base = biases + int64_t(safe_row) * KG_w;
        \\  }
        \\
        \\  void fetch_w(int g64) thread {
        \\    if (row_ok) {
        \\      const device uint32_t* p = (const device uint32_t*)(src + int64_t(g64) * group_bytes);
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 8; i++) {
        \\        raw[i] = (i < n_words) ? p[i] : 0u;
        \\      }
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 8; i++) {
        \\        raw[i] = 0u;
        \\      }
        \\    }
        \\  }
        \\
        \\  void fetch(int g64, int wg) thread {
        \\    fetch_w(g64);
        \\    if (bj == 0) {
        \\      if (row_ok) {
        \\        scale = s_base[wg];
        \\        bias = b_base[wg];
        \\      } else {
        \\        scale = T(0);
        \\        bias = T(0);
        \\      }
        \\    }
        \\  }
        \\
        \\  void store_w(threadgroup int8_t* dst) const thread {
        \\    dst += bi * 80 + bj * 32;
        \\    uint32_t q[8];
        \\    if (bits == 4) {
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 4; i++) {
        \\        const uint32_t u = raw[i];
        \\        const uint32_t v0 = (u & 0x000F000Fu) | ((u & 0x00F000F0u) << 4);
        \\        const uint32_t v1 = ((u >> 8) & 0x000F000Fu) | ((u & 0xF000F000u) >> 4);
        \\        const uint32_t lo = (v0 & 0x0000FFFFu) | (v1 << 16);
        \\        const uint32_t hi = (v0 >> 16) | (v1 & 0xFFFF0000u);
        \\        q[2 * i] = (lo + 0x78787878u) ^ 0x80808080u;
        \\        q[2 * i + 1] = (hi + 0x78787878u) ^ 0x80808080u;
        \\      }
        \\    } else if (bits == 5) {
        \\      const uint32_t w0 = raw[0];
        \\      const uint32_t w1 = raw[1];
        \\      const uint32_t w2 = raw[2];
        \\      const uint32_t w3 = raw[3];
        \\      const uint32_t w4 = raw[4];
        \\      const uint32_t seg[8] = {
        \\          w0 & 0xfffffu,
        \\          (w0 >> 20) | ((w1 & 0xffu) << 12),
        \\          (w1 >> 8) & 0xfffffu,
        \\          (w1 >> 28) | ((w2 & 0xffffu) << 4),
        \\          (w2 >> 16) | ((w3 & 0xfu) << 16),
        \\          (w3 >> 4) & 0xfffffu,
        \\          (w3 >> 24) | ((w4 & 0xfffu) << 8),
        \\          w4 >> 12};
        \\      #pragma clang loop unroll(full)
        \\      for (short j = 0; j < 8; j++) {
        \\        const uint32_t v = seg[j];
        \\        const uint32_t b = (v & 0x1fu) | ((v << 3) & 0x1f00u) | ((v << 6) & 0x1f0000u) | ((v << 9) & 0x1f000000u);
        \\        q[j] = (b + 0x70707070u) ^ 0x80808080u;
        \\      }
        \\    } else if (bits == 6) {
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 2; i++) {
        \\        const uint32_t w0 = raw[3 * i];
        \\        const uint32_t w1 = raw[3 * i + 1];
        \\        const uint32_t w2 = raw[3 * i + 2];
        \\        const uint32_t seg[4] = {
        \\            w0 & 0xffffffu,
        \\            (w0 >> 24) | ((w1 & 0xffffu) << 8),
        \\            (w1 >> 16) | ((w2 & 0xffu) << 16),
        \\            w2 >> 8};
        \\        #pragma clang loop unroll(full)
        \\        for (short j = 0; j < 4; j++) {
        \\          const uint32_t v = seg[j];
        \\          const uint32_t b = (v & 0x3fu) | ((v << 2) & 0x3f00u) | ((v << 4) & 0x3f0000u) | ((v << 6) & 0x3f000000u);
        \\          q[4 * i + j] = (b + 0x60606060u) ^ 0x80808080u;
        \\        }
        \\      }
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 8; i++) {
        \\        q[i] = raw[i] ^ 0x80808080u;
        \\      }
        \\    }
        \\    *(threadgroup uint4*)dst = uint4(q[0], q[2], q[4], q[6]);
        \\    *(threadgroup uint4*)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
        \\  }
        \\
        \\  void store(threadgroup int8_t* dst, threadgroup T* sb, threadgroup T* fb) const thread {
        \\    store_w(dst);
        \\    if (bj == 0) {
        \\      const short slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
        \\      sb[slot] = scale;
        \\      fb[slot] = bias;
        \\    }
        \\  }
        \\};
        \\
        \\template <int BM, typename OffsetsPtr>
        \\inline bool affine_int8_schedule_row_tile(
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
        \\template <typename CTA>
        \\inline void affine_int8_unpack_a(thread CTA& ct_a, const thread uint2 (&a_cur)[2]) {
        \\  #pragma clang loop unroll(full)
        \\  for (short r = 0; r < 2; r++) {
        \\    const char4 lo = as_type<char4>(a_cur[r].x);
        \\    const char4 hi = as_type<char4>(a_cur[r].y);
        \\    #pragma clang loop unroll(full)
        \\    for (short c = 0; c < 4; c++) {
        \\      ct_a[4 * r + c] = lo[c];
        \\      ct_a[8 + 4 * r + c] = hi[c];
        \\    }
        \\  }
        \\}
        \\
        \\template <typename T, typename CT>
        \\inline void affine_int8_accum_step(
        \\    thread float4* d0,
        \\    thread float4* d1,
        \\    const thread CT& ct_c,
        \\    const threadgroup T* sb_fn,
        \\    const threadgroup T* fb_fn,
        \\    float xg0,
        \\    float xg1,
        \\    float xs0,
        \\    float xs1,
        \\    int offset) {
        \\  const threadgroup vec<T, 4>* sv = (const threadgroup vec<T, 4>*)sb_fn;
        \\  const threadgroup vec<T, 4>* fv = (const threadgroup vec<T, 4>*)fb_fn;
        \\  const float off_f = float(offset);
        \\  const bool tiny0 = (xg0 < 0.0f);
        \\  const bool tiny1 = (xg1 < 0.0f);
        \\  const float m0 = tiny0 ? 0x1.0p-64f : 1.0f;
        \\  const float m1 = tiny1 ? 0x1.0p-64f : 1.0f;
        \\  const float g0 = tiny0 ? -xg0 : xg0;
        \\  const float g1 = tiny1 ? -xg1 : xg1;
        \\  #pragma clang loop unroll(full)
        \\  for (short n = 0; n < 4; n++) {
        \\    const float4 s4 = float4(sv[n]);
        \\    const float4 b4 = float4(fv[n]);
        \\    const float4 f4 = fma(float4(off_f), s4, b4);
        \\    const float4 c0 = float4(ct_c[8 * n + 0], ct_c[8 * n + 1], ct_c[8 * n + 2], ct_c[8 * n + 3]);
        \\    const float4 c1 = float4(ct_c[8 * n + 4], ct_c[8 * n + 5], ct_c[8 * n + 6], ct_c[8 * n + 7]);
        \\    const float4 coeff0 = fma(c0, s4, xs0 * f4);
        \\    const float4 coeff1 = fma(c1, s4, xs1 * f4);
        \\    d0[n] = fma(coeff0 * m0, g0, d0[n]);
        \\    d1[n] = fma(coeff1 * m1, g1, d1[n]);
        \\  }
        \\}
        \\
        \\template <typename T>
        \\inline void affine_int8_nax_gemm_tile(
        \\    const device int8_t* xq,
        \\    const device float* xs,
        \\    const device uint32_t* w,
        \\    const device T* scales,
        \\    const device T* biases,
        \\    device T* y_out,
        \\    int K,
        \\    int N,
        \\    int y_row,
        \\    int y_col,
        \\    int rows,
        \\    uint simd_gid,
        \\    uint simd_lid,
        \\    threadgroup int8_t* Ws,
        \\    threadgroup T* Sb,
        \\    threadgroup T* Fb,
        \\    bool aligned_n,
        \\    int GS,
        \\    int bits) {
        \\  constexpr int BK = 64;
        \\  constexpr int BN = 64;
        \\  constexpr int SM = 16;
        \\  constexpr int BK_padded = 80;
        \\  constexpr int tile_size = BN * BK_padded;
        \\  const int KG = (GS == 128) ? (K >> 7) : (K >> 6);
        \\  const int sm = SM * int(simd_gid);
        \\  using loader_t = AffineInt8Loader<T>;
        \\  loader_t loader_w(w, scales, biases, K, N, y_col, simd_gid, simd_lid, aligned_n, GS, bits);
        \\
        \\  const short qid = short(simd_lid) >> 2;
        \\  const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
        \\  const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
        \\  const device uint2* x0 = (const device uint2*)(xq + int64_t(y_row + sm + fm) * K + 2 * fn);
        \\  const device uint2* x1 = x0 + K;
        \\  const device float* xs_row = xs + int64_t(y_row + sm + fm) * 2 * int64_t(KG);
        \\
        \\  constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        \\      16, BN, 32, false, true, false,
        \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        \\  constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        \\      16, BN, 32, false, true, false,
        \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        \\  mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
        \\  mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
        \\  using b_extents = metal::extents<int, 32, BN>;
        \\  using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
        \\  auto ct_a = gemm_op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        \\  auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
        \\  #pragma clang loop unroll(full)
        \\  for (short i = 0; i < 32; i++) {
        \\    ct_c[i] = 0;
        \\  }
        \\  float4 d0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        \\  float4 d1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        \\  uint2 a_cur[2] = {uint2(0), uint2(0)};
        \\
        \\  loader_w.fetch(0, 0);
        \\  loader_w.store(Ws, Sb, Fb);
        \\  if (rows > 0) {
        \\    a_cur[0] = x0[0];
        \\    a_cur[1] = x1[0];
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\  if (GS == 128) {
        \\    for (int k = 0; k < K; k += 128) {
        \\      const int g128 = k >> 7;
        \\      const int g64 = k >> 6;
        \\      const int sb_cur = g128 & 1;
        \\      loader_w.fetch_w(g64 + 1);
        \\      if (rows > 0) {
        \\        {
        \\          const uint2 a_next[2] = {x0[(k + 32) >> 3], x1[(k + 32) >> 3]};
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(Ws, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_mul.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\        {
        \\          const uint2 a_next[2] = {x0[(k + 64) >> 3], x1[(k + 64) >> 3]};
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(Ws + 32, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_acc.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\      }
        \\      loader_w.store_w(Ws + tile_size);
        \\      threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\      const bool more = (k + 128) < K;
        \\      if (more) {
        \\        loader_w.fetch(g64 + 2, g128 + 1);
        \\      }
        \\      if (rows > 0) {
        \\        const float xg0 = xs_row[g128];
        \\        const float xg1 = xs_row[16 * KG + g128];
        \\        const float xs0 = xs_row[KG + g128];
        \\        const float xs1 = xs_row[16 * KG + KG + g128];
        \\        {
        \\          const uint2 a_next[2] = {x0[(k + 96) >> 3], x1[(k + 96) >> 3]};
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(Ws + tile_size, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_acc.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\        {
        \\          uint2 a_next[2] = {a_cur[0], a_cur[1]};
        \\          if (more) {
        \\            a_next[0] = x0[(k + 128) >> 3];
        \\            a_next[1] = x1[(k + 128) >> 3];
        \\          }
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(Ws + tile_size + 32, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_acc.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\        const threadgroup T* sb = Sb + sb_cur * BN;
        \\        const threadgroup T* fb = Fb + sb_cur * BN;
        \\        affine_int8_accum_step<T>(
        \\            d0, d1, ct_c, sb + 4 * fn, fb + 4 * fn, xg0, xg1, xs0, xs1, loader_w.offset);
        \\      }
        \\      if (more) {
        \\        const int sb_next = sb_cur ^ 1;
        \\        loader_w.store(Ws, Sb + sb_next * BN, Fb + sb_next * BN);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\      }
        \\    }
        \\  } else {
        \\    for (int k = 0, it = 0; k < K; k += BK, it++) {
        \\      const bool more = (k + BK) < K;
        \\      if (more) {
        \\        const int g_next = (k + BK) >> 6;
        \\        loader_w.fetch(g_next, g_next);
        \\      }
        \\      if (rows > 0) {
        \\        threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
        \\        const threadgroup T* sb = Sb + (it & 1) * BN;
        \\        const threadgroup T* fb = Fb + (it & 1) * BN;
        \\        const int g = k >> 6;
        \\        const float xg0 = xs_row[g];
        \\        const float xg1 = xs_row[16 * KG + g];
        \\        const float xs0 = xs_row[KG + g];
        \\        const float xs1 = xs_row[16 * KG + KG + g];
        \\        {
        \\          const uint2 a_next[2] = {x0[(k + 32) >> 3], x1[(k + 32) >> 3]};
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(ws, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_mul.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\        {
        \\          uint2 a_next[2] = {a_cur[0], a_cur[1]};
        \\          if (more) {
        \\            a_next[0] = x0[(k + BK) >> 3];
        \\            a_next[1] = x1[(k + BK) >> 3];
        \\          }
        \\          affine_int8_unpack_a(ct_a, a_cur);
        \\          b_tensor tB(ws + 32, b_extents(), metal::array<int, 2>{1, BK_padded});
        \\          gemm_op_acc.run(ct_a, tB, ct_c);
        \\          a_cur[0] = a_next[0];
        \\          a_cur[1] = a_next[1];
        \\        }
        \\        affine_int8_accum_step<T>(
        \\            d0, d1, ct_c, sb + 4 * fn, fb + 4 * fn, xg0, xg1, xs0, xs1, loader_w.offset);
        \\      }
        \\      if (more) {
        \\        const int next_buf = (it + 1) & 1;
        \\        loader_w.store(Ws + next_buf * tile_size, Sb + next_buf * BN, Fb + next_buf * BN);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\      }
        \\    }
        \\  }
        \\  if (rows <= 0) {
        \\    return;
        \\  }
        \\  device T* y = y_out + int64_t(y_row + sm) * N + y_col;
        \\  const int cols = aligned_n ? BN : min(BN, N - y_col);
        \\  if (rows == SM && (aligned_n || (cols == BN && (N & 3) == 0))) {
        \\    #pragma clang loop unroll(full)
        \\    for (short n = 0; n < 4; n++) {
        \\      const int c0 = 16 * n + fn;
        \\      *(device vec<T, 4>*)(y + int64_t(fm) * N + c0) = vec<T, 4>(
        \\          static_cast<T>(d0[n].x), static_cast<T>(d0[n].y), static_cast<T>(d0[n].z), static_cast<T>(d0[n].w));
        \\      *(device vec<T, 4>*)(y + int64_t(fm + 8) * N + c0) = vec<T, 4>(
        \\          static_cast<T>(d1[n].x), static_cast<T>(d1[n].y), static_cast<T>(d1[n].z), static_cast<T>(d1[n].w));
        \\    }
        \\  } else {
        \\    #pragma clang loop unroll(full)
        \\    for (short n = 0; n < 4; n++) {
        \\      const float4 dv[2] = {d0[n], d1[n]};
        \\      #pragma clang loop unroll(full)
        \\      for (short i = 0; i < 2; i++) {
        \\        const int r = fm + i * 8;
        \\        if (r < rows) {
        \\          const int c0 = 16 * n + fn;
        \\          #pragma clang loop unroll(full)
        \\          for (short j = 0; j < 4; j++) {
        \\            if (c0 + j < cols) {
        \\              y[int64_t(r) * N + c0 + j] = static_cast<T>(dv[i][j]);
        \\            }
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    pub const QMM_SOURCE: [:0]const u8 =
        \\constexpr int BM = 64;
        \\constexpr int BN = 64;
        \\constexpr int SM = 16;
        \\constexpr int BK_padded = 80;
        \\constexpr int tile_size = BN * BK_padded;
        \\threadgroup int8_t Ws[2 * tile_size];
        \\threadgroup T Sb[2 * BN] __attribute__((aligned(16)));
        \\threadgroup T Fb[2 * BN] __attribute__((aligned(16)));
        \\const uint simd_gid = simdgroup_index_in_threadgroup;
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int M = M_size;
        \\const int K = xq_shape[1];
        \\const int N = w_shape[0];
        \\const int y_row = int(threadgroup_position_in_grid.y) * BM;
        \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
        \\const int rows = min(SM, M - y_row - SM * int(simd_gid));
        \\affine_int8_nax_gemm_tile<T>(
        \\    xq, xs, w, scales, biases, y, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, Fb, ALIGNED_N, GS, BITS);
    ;
    pub const GATHER_QMM_SOURCE: [:0]const u8 =
        \\constexpr int BM = 64;
        \\constexpr int BN = 64;
        \\constexpr int SM = 16;
        \\constexpr int BK_padded = 80;
        \\constexpr int tile_size = BN * BK_padded;
        \\threadgroup int8_t Ws[2 * tile_size];
        \\threadgroup T Sb[2 * BN] __attribute__((aligned(16)));
        \\threadgroup T Fb[2 * BN] __attribute__((aligned(16)));
        \\const uint simd_gid = simdgroup_index_in_threadgroup;
        \\const uint simd_lid = thread_index_in_simdgroup;
        \\const int M = M_size;
        \\const int K = xq_shape[1];
        \\const int N = w_shape[1];
        \\int y_row = 0;
        \\int group = 0;
        \\short tgp_bm = 0;
        \\if (!affine_int8_schedule_row_tile<BM>(
        \\        offsets, E_size, M, int(threadgroup_position_in_grid.y), simd_lid, y_row, group, tgp_bm)) {
        \\  return;
        \\}
        \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
        \\const int rows = min(SM, int(tgp_bm) - SM * int(simd_gid));
        \\const int K_w = w_shape[2];
        \\const int KG_w = (GS == 128) ? (K >> 7) : (K >> 6);
        \\const device uint32_t* w_g = w + int64_t(group) * int64_t(N) * K_w;
        \\const device T* sc_g = scales + int64_t(group) * int64_t(N) * KG_w;
        \\const device T* bi_g = biases + int64_t(group) * int64_t(N) * KG_w;
        \\affine_int8_nax_gemm_tile<T>(
        \\    xq, xs, w_g, sc_g, bi_g, y, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, Fb, ALIGNED_N, GS, BITS);
    ;
};

// ── src/attn_kernels.zig ──
pub const attn = struct {
    pub const ATTN_PD_KERNEL_HEADER =
        \\#include <metal_simdgroup_matrix>
        \\
        \\// Fragment layout mirrors MLX steel BaseMMAFrag<float,8,8>: each thread
        \\// of a simdgroup holds 2 adjacent elements of an 8x8 tile; the hardware
        \\// mma runs on simdgroup_float8x8 built from those elements. The 4 threads
        \\// holding one row differ in lane bits 0 and 3 (see sushi_coord).
        \\inline short2 sushi_coord(ushort lane) {
        \\  const short qid = lane / 4;
        \\  const short fm = (qid & 4) + ((lane / 2) % 4);
        \\  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
        \\  return short2(fn, fm);
        \\}
        \\
        \\inline void sushi_mma(thread float2 &d, float2 a, float2 b) {
        \\  metal::simdgroup_float8x8 D, A, B, C;
        \\  A.thread_elements()[0] = a.x;
        \\  A.thread_elements()[1] = a.y;
        \\  B.thread_elements()[0] = b.x;
        \\  B.thread_elements()[1] = b.y;
        \\  C.thread_elements()[0] = d.x;
        \\  C.thread_elements()[1] = d.y;
        \\  simdgroup_multiply_accumulate(D, A, B, C);
        \\  d.x = D.thread_elements()[0];
        \\  d.y = D.thread_elements()[1];
        \\}
        \\
        \\inline float sushi_row_max(float2 v) {
        \\  float t = metal::max(v.x, v.y);
        \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
        \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
        \\  return t;
        \\}
        \\
        \\inline float sushi_row_sum(float2 v) {
        \\  float t = v.x + v.y;
        \\  t += metal::simd_shuffle_xor(t, ushort(1));
        \\  t += metal::simd_shuffle_xor(t, ushort(8));
        \\  return t;
        \\}
        \\
    ;
    pub const ATTN_PD_KERNEL_SOURCE =
        \\constexpr int BQ = 64;
        \\constexpr int BK = 32;
        \\constexpr int LDK = BK + 8;
        \\constexpr int LDV = BDV + 8;
        \\constexpr int NT = 256;
        \\// uint4 staging strides: 8 halves per instruction along each width.
        \\constexpr int NWK = BDK / 8;
        \\constexpr int NWV = BDV / 8;
        \\
        \\const int qL = q_shape[2];
        \\const int kL = k_shape[2];
        \\const int Hq = q_shape[1];
        \\const int Hk = k_shape[1];
        \\const int gqa = Hq / Hk;
        \\
        \\const int tqx = int(threadgroup_position_in_grid.x);
        \\const int hq = int(threadgroup_position_in_grid.y);
        \\const int bb = int(threadgroup_position_in_grid.z);
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
        \\
        \\// exp2-based softmax (steel convention): fold log2(e) into the scale.
        \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
        \\const int SW = win[0];
        \\
        \\// Budgeted kv-chunk dispatch (causal arm): this dispatch covers keys
        \\// [k_begin, k_end); online-softmax state (m/l/unnormalized O) rides fp32
        \\// carry buffers between dispatches — exact register precision, so the
        \\// chunked chain is bit-identical to one long dispatch. phase bit 0 =
        \\// carry-in present, bit 1 = final chunk (normalize + bf16 store).
        \\const int k_begin = kr[0];
        \\const int k_end = metal::min(kr[1], kL);
        \\// The buffer is not always the cache: a quantized cache hands each
        \\// dispatch a DEQUANTIZED SLICE, so `koff` is where this buffer's row 0
        \\// sits in the cache and `kL_abs` is the cache's own length. Every causal
        \\// and band comparison is in cache coordinates; staging is in buffer
        \\// coordinates. A dense caller passes {0, kL} and nothing below moves.
        \\const int koff = kr[2];
        \\const int kL_abs = kr[3];
        \\const bool has_carry = (phase[0] & 1) != 0;
        \\const bool is_final = (phase[0] & 2) != 0;
        \\
        \\// Bottom-right aligned causal: query row r of this chunk sits at
        \\// absolute KV position q_off + r.
        \\const int q_off = kL_abs - qL;
        \\
        \\const device T* Qp = q + bb * q_strides[0] + hq * q_strides[1]
        \\    + (long)(tqx * BQ) * q_strides[2];
        \\const device T* Kp = k + bb * k_strides[0] + (hq / gqa) * k_strides[1];
        \\const device T* Vp = v + bb * v_strides[0] + (hq / gqa) * v_strides[1];
        \\device T* Op = out + (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ)) * BDV;
        \\
        \\// K^T tile [BDK][LDK] (20.5 KB at qk 256) is strictly larger than the
        \\// V tile [BK][LDV] (16.9 KB at v 256) — share one buffer, steel-style
        \\// (barriers separate the K reads from the V staging).
        \\constexpr int SMEM = (LDK * BDK > BK * LDV) ? (LDK * BDK) : (BK * LDV);
        \\threadgroup T KVs[SMEM];
        \\threadgroup T* Ks = KVs;
        \\threadgroup T* Vs = KVs;
        \\
        \\const int q_rows = metal::min(BQ, qL - tqx * BQ);
        \\
        \\const short2 sc = sushi_coord(lane);
        \\const short sn = sc.x;
        \\const short sm = sc.y;
        \\const short tm = 8 * short(warp);
        \\const int Ks_off = sm * LDK + sn;
        \\const int Vs_off = sm * LDV + sn;
        \\
        \\// Q fragment straight from global into registers, once per threadgroup:
        \\// row (tm+sm), element pairs (dd*8+sn, +1). sn is always even, so the
        \\// vec2 load is 4B-aligned for any row whose stride is even (structural:
        \\// a q row strides BDK). Rows past the ragged tail read zero — their
        \\// outputs are discarded by the store guard.
        \\float2 Qfrag[NWK];
        \\{
        \\  const int qr = tm + sm;
        \\  if (qr < q_rows) {
        \\    const device T* Qrow = Qp + (long)qr * q_strides[2];
        \\    for (int dd = 0; dd < NWK; ++dd) {
        \\      const vec<T, 2> p = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
        \\      Qfrag[dd] = float2(float(p.x), float(p.y));
        \\    }
        \\  } else {
        \\    for (int dd = 0; dd < NWK; ++dd) Qfrag[dd] = float2(0.0f);
        \\  }
        \\}
        \\
        \\float2 Ofrag[NWV];
        \\for (int i = 0; i < NWV; ++i) Ofrag[i] = float2(0.0f);
        \\// Init max FINITE (not -inf) so the rescale factor exp2(old-new) can
        \\// never be exp2(nan); masked scores use true -INFINITY so a row whose
        \\// first blocks are fully banded out contributes exp2(-inf)=0, not 1.
        \\float max_score = -3.0e38f;
        \\float sum_score = 0.0f;
        \\
        \\// Resume carried softmax state from the previous kv chunk. Rows past
        \\// the ragged q tail never carry (their outputs are discarded anyway).
        \\// (m_in/l_in/o_in are indexed directly, never through a typed pointer:
        \\// MLX binds sub-4KB inputs — the no-carry dummies — in the `constant`
        \\// address space and real carries in `device`, and the source must
        \\// compile under both.)
        \\if (has_carry) {
        \\  const int qr = tm + sm;
        \\  if (qr < q_rows) {
        \\    const long crow = (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ + qr));
        \\    max_score = m_in[crow];
        \\    sum_score = l_in[crow];
        \\    const long obase = crow * (long)BDV;
        \\    for (int dd = 0; dd < NWV; ++dd) {
        \\      Ofrag[dd] = float2(o_in[obase + dd * 8 + sn], o_in[obase + dd * 8 + sn + 1]);
        \\    }
        \\  }
        \\}
        \\// Learned per-head sink (template SINK=1): one extra softmax column that
        \\// joins the max and the sum and carries no value row, so it is exactly a
        \\// running state of (max = sink, sum = 1, O = 0) before the first key.
        \\if (SINK && !has_carry) {
        \\  const float sink_val = sinks[hq] * 1.44269504088896340736f;
        \\  if (metal::isfinite(sink_val)) {
        \\    max_score = sink_val;
        \\    sum_score = 1.0f;
        \\  }
        \\}
        \\
        \\const int NK = (k_end + BK - 1) / BK;
        \\const int q_lo = tqx * BQ + q_off;
        \\const int q_hi = q_lo + BQ - 1;
        \\const int kb_lim = metal::min(NK, (q_hi - koff + BK) / BK);
        \\int kb = k_begin / BK;
        \\if (SW > 0) kb = metal::max(kb, metal::max(0, q_lo - SW + 1 - koff) / BK);
        \\const int kb_min_causal = metal::max(0, q_lo - koff) / BK;
        \\const int row_pos = q_lo + tm + sm;
        \\
        \\// QSA arm (template QSA=1): `mask` is the [B,1,qL,kL] bool visibility
        \\// (causal folded in), `skip` the [B, nq_tiles, NK] per-tile any-visible
        \\// table — a key block no row of this tile sees is never staged.
        \\const long skip_base = ((long)bb * ((qL + BQ - 1) / BQ) + tqx) * (long)((kL + BK - 1) / BK);
        \\const long mask_row0 = QSA ? ((long)bb * mask_strides[0] + (long)(tqx * BQ + tm + sm) * mask_strides[2]) : 0;
        \\const bool mask_row_ok = (tqx * BQ + tm + sm) < qL;
        \\
        \\for (; kb < kb_lim; kb++) {
        \\  if (QSA && !skip[skip_base + kb]) continue;
        \\  const int c0 = kb * BK;
        \\  const int rows_k = metal::min(BK, kL - c0);
        \\
        \\  // Stage K transposed (Ks[d][kk]): uint4 global loads (8 bf16 each),
        \\  // scalar transposed scatter into smem. Consecutive lanes take consecutive
        \\  // KEY rows, so a store lands on adjacent addresses of one Ks row; lanes
        \\  // spread over head-dim chunks would stride 8*LDK halves, one bank.
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * NWK; i += NT) {
        \\    const int r = i % BK;
        \\    const int c8 = i / BK;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\      w = *((const device uint4*)(Kp + (long)(c0 + r) * k_strides[2]) + c8);
        \\    }
        \\    thread T* e = (thread T*)&w;
        \\    const int cb = c8 * 8;
        \\    Ks[(cb + 0) * LDK + r] = e[0];
        \\    Ks[(cb + 1) * LDK + r] = e[1];
        \\    Ks[(cb + 2) * LDK + r] = e[2];
        \\    Ks[(cb + 3) * LDK + r] = e[3];
        \\    Ks[(cb + 4) * LDK + r] = e[4];
        \\    Ks[(cb + 5) * LDK + r] = e[5];
        \\    Ks[(cb + 6) * LDK + r] = e[6];
        \\    Ks[(cb + 7) * LDK + r] = e[7];
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  // S = Q @ K^T for this simdgroup's 8 query rows.
        \\  float2 Sfrag[BK / 8];
        \\  for (int i = 0; i < BK / 8; ++i) Sfrag[i] = float2(0.0f);
        \\  for (int dd = 0; dd < NWK; ++dd) {
        \\    const float2 qf = Qfrag[dd];
        \\    const int kbase = Ks_off + dd * 8 * LDK;
        \\    const float2 kf0 = float2(float(Ks[kbase]), float(Ks[kbase + 1]));
        \\    const float2 kf1 = float2(float(Ks[kbase + 8]), float(Ks[kbase + 9]));
        \\    const float2 kf2 = float2(float(Ks[kbase + 16]), float(Ks[kbase + 17]));
        \\    const float2 kf3 = float2(float(Ks[kbase + 24]), float(Ks[kbase + 25]));
        \\    sushi_mma(Sfrag[0], qf, kf0);
        \\    sushi_mma(Sfrag[1], qf, kf1);
        \\    sushi_mma(Sfrag[2], qf, kf2);
        \\    sushi_mma(Sfrag[3], qf, kf3);
        \\  }
        \\  Sfrag[0] *= scale_log2e;
        \\  Sfrag[1] *= scale_log2e;
        \\  Sfrag[2] *= scale_log2e;
        \\  Sfrag[3] *= scale_log2e;
        \\
        \\  // Masking: kL remainder + causal + sliding band, all element-wise.
        \\  const bool tail_k = (rows_k < BK);
        \\  const bool need_causal = (kb >= kb_min_causal);
        \\  const bool need_band = (SW > 0) && (koff + c0 <= q_hi - SW);
        \\  if (QSA || tail_k || need_causal || need_band) {
        \\    for (int kt = 0; kt < BK / 8; ++kt) {
        \\      for (int jj = 0; jj < 2; ++jj) {
        \\        const int col = c0 + kt * 8 + sn + jj;
        \\        const int col_abs = koff + col;
        \\        bool masked = false;
        \\        if (tail_k && col >= kL) masked = true;
        \\        if (need_causal && row_pos < col_abs) masked = true;
        \\        if (need_band && (row_pos - col_abs) >= SW) masked = true;
        \\        if (QSA && !masked && (!mask_row_ok || !mask[mask_row0 + (long)col_abs * mask_strides[3]])) masked = true;
        \\        if (masked) Sfrag[kt][jj] = -INFINITY;
        \\      }
        \\    }
        \\  }
        \\
        \\  // Stage V (same smem as K — K reads are done): uint4 on both sides.
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * NWV; i += NT) {
        \\    const int r = i / NWV;
        \\    const int c8 = i % NWV;
        \\    uint4 w = uint4(0);
        \\    if (r < rows_k) {
        \\      w = *((const device uint4*)(Vp + (long)(c0 + r) * v_strides[2]) + c8);
        \\    }
        \\    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
        \\  }
        \\
        \\  // Online softmax (registers only, overlaps the V staging above).
        \\  float new_max = max_score;
        \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[0]));
        \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[1]));
        \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[2]));
        \\  new_max = metal::max(new_max, sushi_row_max(Sfrag[3]));
        \\  Sfrag[0] = metal::exp2(Sfrag[0] - new_max);
        \\  Sfrag[1] = metal::exp2(Sfrag[1] - new_max);
        \\  Sfrag[2] = metal::exp2(Sfrag[2] - new_max);
        \\  Sfrag[3] = metal::exp2(Sfrag[3] - new_max);
        \\  const float factor = metal::exp2(max_score - new_max);
        \\  max_score = new_max;
        \\  const float rowsum = sushi_row_sum(Sfrag[0]) + sushi_row_sum(Sfrag[1])
        \\      + sushi_row_sum(Sfrag[2]) + sushi_row_sum(Sfrag[3]);
        \\  sum_score = sum_score * factor + rowsum;
        \\  for (int i = 0; i < NWV; ++i) Ofrag[i] *= factor;
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  // O += P @ V.
        \\  for (int id = 0; id < NWV; ++id) {
        \\    const int vbase = Vs_off + id * 8;
        \\    const float2 vf0 = float2(float(Vs[vbase]), float(Vs[vbase + 1]));
        \\    const float2 vf1 = float2(float(Vs[vbase + 8 * LDV]),
        \\                              float(Vs[vbase + 8 * LDV + 1]));
        \\    const float2 vf2 = float2(float(Vs[vbase + 16 * LDV]),
        \\                              float(Vs[vbase + 16 * LDV + 1]));
        \\    const float2 vf3 = float2(float(Vs[vbase + 24 * LDV]),
        \\                              float(Vs[vbase + 24 * LDV + 1]));
        \\    sushi_mma(Ofrag[id], Sfrag[0], vf0);
        \\    sushi_mma(Ofrag[id], Sfrag[1], vf1);
        \\    sushi_mma(Ofrag[id], Sfrag[2], vf2);
        \\    sushi_mma(Ofrag[id], Sfrag[3], vf3);
        \\  }
        \\}
        \\
        \\// Final chunk: normalize + store bf16 (output freshly allocated,
        \\// contiguous). Mid chunk: store the raw fp32 state for the next
        \\// dispatch (m/l written by all 4 lane-threads of a row — same value).
        \\const int local_row = tm + sm;
        \\if (local_row < q_rows) {
        \\  if (is_final) {
        \\    const float inv = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
        \\    device T* Optr = Op + (long)local_row * BDV + sn;
        \\    for (int id = 0; id < NWV; ++id) {
        \\      Optr[id * 8] = T(Ofrag[id].x * inv);
        \\      Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
        \\    }
        \\  } else {
        \\    const long crow = (((long)bb * Hq + hq) * (long)qL + (long)(tqx * BQ + local_row));
        \\    m_out[crow] = max_score;
        \\    l_out[crow] = sum_score;
        \\    device float* Orow = o_out + crow * (long)BDV;
        \\    for (int id = 0; id < NWV; ++id) {
        \\      Orow[id * 8 + sn] = Ofrag[id].x;
        \\      Orow[id * 8 + sn + 1] = Ofrag[id].y;
        \\    }
        \\  }
        \\}
    ;
    pub const ATTN_QSA256_KERNEL_HEADER = ATTN_PD_KERNEL_HEADER ++
        \\inline int sushi_qsa_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
        \\  const int b = vi / ratio;
        \\  return (vi < sel_len) ? (blk[b] * ratio + (vi - b * ratio)) : (tail_start + (vi - sel_len));
        \\}
        \\
    ;
    pub const KV_UNPACK_HEADER =
        \\template <typename T, int BITS>
        \\inline void sushi_kv_unpack8(const device uint32_t* wq, int c8, float sj, float bj, thread T* ev) {
        \\  constexpr uint MASKB = (1u << BITS) - 1u;
        \\  if constexpr (BITS == 2) {
        \\    const uint w = wq[c8 >> 1] >> ((c8 & 1) * 16);
        \\    for (int u = 0; u < 8; ++u) ev[u] = T(float((w >> (u * 2)) & MASKB) * sj + bj);
        \\  } else if constexpr (BITS == 3) {
        \\    const device uchar* p = ((const device uchar*)wq) + c8 * 3;
        \\    const uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        \\    for (int u = 0; u < 8; ++u) ev[u] = T(float((v >> (u * 3)) & MASKB) * sj + bj);
        \\  } else if constexpr (BITS == 6) {
        \\    const device uchar* p = ((const device uchar*)wq) + c8 * 6;
        \\    const uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        \\    const uint hi = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
        \\    #pragma clang loop unroll(full)
        \\    for (int u = 0; u < 4; ++u) {
        \\      ev[u] = T(float((lo >> (u * 6)) & MASKB) * sj + bj);
        \\      ev[4 + u] = T(float((hi >> (u * 6)) & MASKB) * sj + bj);
        \\    }
        \\  } else if constexpr (BITS == 8) {
        \\    const packed_uint2 w = *((const device packed_uint2*)(wq + c8 * 2));
        \\    #pragma clang loop unroll(full)
        \\    for (int u = 0; u < 4; ++u) {
        \\      ev[u] = T(float((w[0] >> (u * 8)) & MASKB) * sj + bj);
        \\      ev[4 + u] = T(float((w[1] >> (u * 8)) & MASKB) * sj + bj);
        \\    }
        \\  } else {
        \\    constexpr int VPW = 32 / BITS;
        \\    constexpr int NW = 8 / VPW;
        \\    #pragma clang loop unroll(full)
        \\    for (int wj = 0; wj < NW; ++wj) {
        \\      const uint w = wq[c8 * NW + wj];
        \\      #pragma clang loop unroll(full)
        \\      for (int u = 0; u < VPW; ++u) ev[wj * VPW + u] = T(float((w >> (u * BITS)) & MASKB) * sj + bj);
        \\    }
        \\  }
        \\}
        \\
        \\template <typename T>
        \\inline void sushi_kv_unpack8_fc(const device uint32_t* wq, int c8, float sj, float bj, thread T* ev, int bits) {
        \\  if (bits == 2)      sushi_kv_unpack8<T, 2>(wq, c8, sj, bj, ev);
        \\  else if (bits == 3) sushi_kv_unpack8<T, 3>(wq, c8, sj, bj, ev);
        \\  else if (bits == 4) sushi_kv_unpack8<T, 4>(wq, c8, sj, bj, ev);
        \\  else if (bits == 6) sushi_kv_unpack8<T, 6>(wq, c8, sj, bj, ev);
        \\  else if (bits == 8) sushi_kv_unpack8<T, 8>(wq, c8, sj, bj, ev);
        \\}
        \\
        \\// Sixteen 6-bit values from three words (96 bits), as the matmul2d kernels load them.
        \\template <typename T>
        \\inline void sushi_kv_store16_b6(uint w0, uint w1, uint w2, float sj, float bj, threadgroup T* dst) {
        \\  const uint ws[4] = {w0, w1, w2, 0u};
        \\  #pragma clang loop unroll(full)
        \\  for (int u = 0; u < 16; ++u) {
        \\    const int bit = u * 6;
        \\    const int wi = bit >> 5;
        \\    const int sh = bit & 31;
        \\    uint v = ws[wi] >> sh;
        \\    if (sh + 6 > 32) v |= ws[wi + 1] << (32 - sh);
        \\    dst[u] = T(float(v & 63u) * sj + bj);
        \\  }
        \\}
        \\
    ;
    pub const QSA_SCORE_KERNEL_HEADER =
        \\#include <metal_stdlib>
        \\#include <metal_simdgroup>
        \\#include <metal_simdgroup_matrix>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\
    ;
    pub const QSA_ATTN_CONSTS =
        \\const int KC = DK / 8;
        \\const int VC = DV / 8;
        \\// Power-of-two factor masks keep XOR swizzles bijective on [0, BK) and [0, VC) with zero row padding.
        \\const int SWZ_K_MASK = ((BK & 31) == 0) ? 30 : (((BK & 15) == 0) ? 14 : 6);
        \\const int SWZ_V_MASK = ((VC & 7) == 0) ? 7 : (((VC & 3) == 0) ? 3 : (((VC & 1) == 0) ? 1 : 0));
        \\// Simdgroups past NSG only stage tiles: who loads an element never changes its value.
        \\const int NT = 32 * NSGT;
        \\const int KT = BK / 8;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int KC_CAP = 32;
        \\constexpr int VC_CAP = 32;
        \\constexpr int KT_CAP = 4;
        \\#else
        \\constexpr int KC_CAP = DK / 8;
        \\constexpr int VC_CAP = DV / 8;
        \\constexpr int KT_CAP = BK / 8;
        \\constexpr int KV_ELEMS = (DK * BK > BK * DV) ? DK * BK : BK * DV;
        \\#endif
    ;
    pub const QSA_ATTN_SOLO_GRID =
        \\
        \\// Per-length split counts ride the grid, never a template.
        \\const int NSPLIT = int(threadgroups_per_grid.z);
        \\const int qL = q_shape[2];
        \\const int kL = kq_shape[2];
        \\const int Hq = q_shape[1];
        \\const int Hk = kq_shape[1];
        \\const int gqa = Hq / Hk;
        \\const int KB = blocks_shape[2];
        \\
        \\const int s = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\// The caller pins batch to 1 (qs[0] != 1 declines), so the grid's z is
        \\// free to carry the split index instead of the batch index.
        \\const int bb = 0;
        \\const int jsp = int(threadgroup_position_in_grid.z);
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
        \\
        \\const long qS[4] = {q_strides[0], q_strides[1], q_strides[2], q_strides[3]};
        \\const long blS[3] = {blocks_strides[0], blocks_strides[1], blocks_strides[2]};
        \\const long kqS[3] = {kq_strides[0], kq_strides[1], kq_strides[2]};
        \\const long kscS[3] = {ksc_strides[0], ksc_strides[1], ksc_strides[2]};
        \\const long kbiS[3] = {kbi_strides[0], kbi_strides[1], kbi_strides[2]};
        \\const long vqS[3] = {vq_strides[0], vq_strides[1], vq_strides[2]};
        \\const long vscS[3] = {vsc_strides[0], vsc_strides[1], vsc_strides[2]};
        \\const long vbiS[3] = {vbi_strides[0], vbi_strides[1], vbi_strides[2]};
    ;
    pub const QSA_ATTN_ROW =
        \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
        \\// Query s sits at absolute key position p (bottom-right aligned). Its
        \\// visible keys: `count` complete blocks, then the tail [tail_start, p].
        \\// SPARSE=0 has no block list: its whole causal range [0, p] is the tail.
        \\const int p = (kL - qL) + s;
        \\// Cooler registers only SPARSE=1 for slots. KB=0 makes the entire row a causal tail.
        \\const int complete = KB == 0 ? 0 : (p + 1) / RATIO;
        \\const int count = SPARSE ? metal::min(complete, KB) : 0;
        \\const int sel_len = count * RATIO;
        \\const int tail_start = SPARSE ? complete * RATIO : 0;
        \\const int L = sel_len + (p + 1 - tail_start);
        \\// Split-K. This threadgroup owns virtual keys [t_lo, t_hi) of the row's
        \\// own range [0, L). The virtual index already concatenates the row's
        \\// selected blocks and THEN its ragged tail, so a contiguous virtual
        \\// range is exactly a contiguous block range — plus, for the last
        \\// non-empty split, the tail. Boundaries are BK-aligned so every tile
        \\// but a split's last is full. A split starting past L is EMPTY and
        \\// writes the merge's identity.
        \\const int tiles = (L + BK - 1) / BK;
        \\// ceil(tiles/NSPLIT) per split, so the last splits can be short or empty; the
        \\// merge is exact over whatever the boundaries are.
        \\const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
        \\const int t_lo = jsp * tiles_per * BK;
        \\const int t_hi = metal::min(L, t_lo + tiles_per * BK);
    ;
    pub const QSA_ATTN_SOLO_BASES =
        \\
        \\const long block_base = (long)bb * blS[0] + (long)s * blS[1];
        \\const long kq_base  = (long)bb * kqS[0]  + (long)hk * kqS[1];
        \\const long ksc_base = (long)bb * kscS[0] + (long)hk * kscS[1];
        \\const long kbi_base = (long)bb * kbiS[0] + (long)hk * kbiS[1];
        \\const long vq_base  = (long)bb * vqS[0]  + (long)hk * vqS[1];
        \\const long vsc_base = (long)bb * vscS[0] + (long)hk * vscS[1];
        \\const long vbi_base = (long)bb * vbiS[0] + (long)hk * vbiS[1];
        \\
    ;
    pub const QSA_ATTN_BODY =
        \\#ifdef SUSHI_METALLIB
        \\alignas(16) threadgroup T KVs16[256 * 16];
        \\alignas(16) threadgroup T KVs32[256 * 32];
        \\threadgroup T* KVs = (BK <= 16) ? KVs16 : KVs32;
        \\#else
        \\alignas(16) threadgroup T KVs[KV_ELEMS];
        \\#endif
        \\threadgroup T* Ks = KVs;
        \\threadgroup T* Vs = KVs;
        \\
        \\const short2 sc = sushi_coord(lane);
        \\const short sn = sc.x;
        \\const short sm = sc.y;
        \\const short tm = 8 * short(warp);
        \\const int row = tm + sm;
        \\const bool row_ok = row < gqa;
        \\const bool mma_sg = int(warp) < NSG;
        \\const device T* Qrow = row_ok ? (q + (long)bb * qS[0] + (long)(hk * gqa + row) * qS[1] + (long)s * qS[2] + sn) : nullptr;
        \\
        \\float2 Ofrag[VC_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] = float2(0.0f); }
        \\float max_score = -3.0e38f;
        \\float sum_score = 0.0f;
        \\
        \\// Q fragments in registers, loaded ONCE before the KV-tile loop
        \\// (KC_CAP=32: 32 x float2 = 128 B, no L1 spill at DK=256 bf16).
        \\// Rows past the ragged tail hold zero — their scores are discarded.
        \\float2 q_reg[KC_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int dd = 0; dd < KC_CAP; ++dd) {
        \\  if (dd >= KC) break;
        \\  q_reg[dd] = float2(0.0f);
        \\  if (row_ok) {
        \\    const vec<T, 2> qp = *((const device vec<T, 2>*)(Qrow + dd * 8));
        \\    q_reg[dd] = float2(float(qp.x), float(qp.y));
        \\  }
        \\}
        \\
        \\for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
        \\  const int rows_k = metal::min(BK, t_hi - t0);
        \\
        \\  // K tile: transposed [DK][BK] with an even XOR swizzle so (sn, sn + 1) stays contiguous
        \\  // and 4B-aligned for conflict-free vec<T, 2> MMA loads across BK in {16, 32} without row padding.
        \\  if (t0 > t_lo) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * KC; i += NT) {
        \\    const int r = i / KC;
        \\    const int c8 = i % KC;
        \\    const int cb = c8 * 8;
        \\    alignas(16) T ev[8];
        \\    if (r < rows_k) {
        \\      const int vi = t0 + r;
        \\      const int bi = vi / RATIO;
        \\      const int pos = vi < sel_len ? blocks[block_base + bi] * RATIO + (vi - bi * RATIO) : tail_start + vi - sel_len;
        \\      if (QUANT) {
        \\      const long wrow = kq_base + (long)pos * kqS[2];
        \\      const int g = cb / GS;
        \\      const float sj = float(ksc[ksc_base + (long)pos * kscS[2] + (long)g]);
        \\      const float bj = float(kbi[kbi_base + (long)pos * kbiS[2] + (long)g]);
        \\      sushi_kv_unpack8_fc<T>((const device uint32_t*)(kq + wrow), c8, sj, bj, ev, BITS);
        \\      } else {
        \\        const long ko = kq_base + (long)pos * kqS[2] + cb;
        \\        if constexpr (sizeof(T) == 2) {
        \\          if (((ko & 7L) == 0)) {
        \\            *(thread uint4*)ev = *(const device uint4*)(kq + ko);
        \\          } else {
        \\            for (int j = 0; j < 8; ++j) ev[j] = T(kq[ko + j]);
        \\          }
        \\        } else {
        \\          for (int j = 0; j < 8; ++j) ev[j] = T(kq[ko + j]);
        \\        }
        \\      }
        \\    } else {
        \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 8; ++j) {
        \\      const int swz = ((c8 * 2) ^ ((j & 4) * 2) ^ ((j & 2) * 8)) & SWZ_K_MASK;
        \\      Ks[(cb + j) * BK + (r ^ swz)] = ev[j];
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  float2 Sfrag[KT_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KT_CAP; ++i) { if (i >= KT) break; Sfrag[i] = float2(0.0f); }
        \\  if (mma_sg) {
        \\  #pragma clang loop unroll(full)
        \\  for (int dd = 0; dd < KC_CAP; ++dd) {
        \\    if (dd >= KC) break;
        \\    const float2 qf = q_reg[dd];
        \\    const int krow_base = (dd * 8 + int(sm)) * BK;
        \\    const int swz = ((dd * 2) ^ ((int(sm) & 4) * 2) ^ ((int(sm) & 2) * 8)) & SWZ_K_MASK;
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      const vec<T, 2> kp = *((const threadgroup vec<T, 2>*)(Ks + krow_base + ((kt * 8 + int(sn)) ^ swz)));
        \\      sushi_mma(Sfrag[kt], qf, float2(float(kp.x), float(kp.y)));
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; Sfrag[kt] *= scale_log2e; }
        \\  if (rows_k < BK) {
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
        \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
        \\    }
        \\  }
        \\  }
        \\
        \\  // V tile: row-major [BK][DV] with 8-element chunk XOR swizzle for 128-bit vector writes.
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * VC; i += NT) {
        \\    const int r = i / VC;
        \\    const int c8 = i % VC;
        \\    const int cb = c8 * 8;
        \\    alignas(16) T ev[8];
        \\    if (r < rows_k) {
        \\      const int vi = t0 + r;
        \\      const int bi = vi / RATIO;
        \\      const int pos = vi < sel_len ? blocks[block_base + bi] * RATIO + (vi - bi * RATIO) : tail_start + vi - sel_len;
        \\      if (QUANT) {
        \\      const long wrow = vq_base + (long)pos * vqS[2];
        \\      const int g = cb / GS;
        \\      const float sj = float(vsc[vsc_base + (long)pos * vscS[2] + (long)g]);
        \\      const float bj = float(vbi[vbi_base + (long)pos * vbiS[2] + (long)g]);
        \\      sushi_kv_unpack8_fc<T>((const device uint32_t*)(vq + wrow), c8, sj, bj, ev, BITS);
        \\      } else {
        \\        const long vo = vq_base + (long)pos * vqS[2] + cb;
        \\        if constexpr (sizeof(T) == 2) {
        \\          if ((vo & 7L) == 0) {
        \\            *(thread uint4*)ev = *(const device uint4*)(vq + vo);
        \\          } else {
        \\            for (int j = 0; j < 8; ++j) ev[j] = T(vq[vo + j]);
        \\          }
        \\        } else {
        \\          for (int j = 0; j < 8; ++j) ev[j] = T(vq[vo + j]);
        \\        }
        \\      }
        \\    } else {
        \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
        \\    }
        \\    const int swz_c8 = c8 ^ (r & SWZ_V_MASK);
        \\    if constexpr (sizeof(T) == 2) {
        \\      *((threadgroup uint4*)(Vs + r * DV + swz_c8 * 8)) = *((const thread uint4*)ev);
        \\    } else {
        \\      for (int j = 0; j < 8; ++j) Vs[r * DV + swz_c8 * 8 + j] = ev[j];
        \\    }
        \\  }
        \\
        \\  if (mma_sg) {
        \\  float new_max = max_score;
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; new_max = metal::max(new_max, sushi_row_max(Sfrag[kt])); }
        \\  float rowsum = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) {
        \\    if (kt >= KT) break;
        \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
        \\    rowsum += sushi_row_sum(Sfrag[kt]);
        \\  }
        \\  const float factor = metal::exp2(max_score - new_max);
        \\  max_score = new_max;
        \\  sum_score = sum_score * factor + rowsum;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] *= factor; }
        \\  }
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (mma_sg) {
        \\  #pragma clang loop unroll(full)
        \\  for (int id = 0; id < VC_CAP; ++id) {
        \\    if (id >= VC) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      const int r = kt * 8 + int(sm);
        \\      const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(Vs + r * DV + (id ^ (r & SWZ_V_MASK)) * 8 + int(sn)));
        \\      sushi_mma(Ofrag[id], Sfrag[kt], float2(float(vp.x), float(vp.y)));
        \\    }
        \\  }
        \\  }
        \\}
        \\
        \\// Partials for the merge pass, UNNORMALIZED: the running max and the
        \\// running sum belong to this split alone, and only the merge knows the
        \\// row's global max. `sushi_row_max`/`sushi_row_sum` reduce across the four
        \\// lanes holding a row, so every lane of the row carries the same m/l
        \\// and exactly one of them (sn == 0) writes the pair.
        \\//
        \\// An empty split writes l = 0, which is the merge's skip flag: a
        \\// NON-empty split always has l >= 1, because its own maximum element
        \\// contributes exp2(max - max) = 1. So l == 0 identifies emptiness
        \\// exactly, and the merge never evaluates (-inf) - (-inf).
        \\if (row_ok) {
        \\  const int hq = hk * gqa + row;
        \\  const long pidx = ((long)hq * (long)qL + (long)s) * NSPLIT + jsp;
        \\  device float* Aptr = pacc + pidx * DV + sn;
        \\  #pragma clang loop unroll(full)
        \\  for (int id = 0; id < VC_CAP; ++id) {
        \\    if (id >= VC) break;
        \\    *(device float2*)(Aptr + id * 8) = Ofrag[id];
        \\  }
        \\  if (sn == 0) {
        \\    const bool empty = (t_lo >= t_hi) || !(sum_score > 0.0f);
        \\    pml[pidx * 2] = empty ? -INFINITY : max_score;
        \\    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
        \\  }
        \\}
        \\
    ;
    pub const QSA_ATTN_Q_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_SOLO_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
    pub const QSA_ATTN_SLOTS_GRID =
        \\
        \\const int NSPLIT = meta[11];
        \\const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
        \\const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
        \\const int s = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\const int qL = meta[12];
        \\const int Hq = meta[0];
        \\const int Hk = meta[1];
        \\const int gqa = Hq / Hk;
        \\const int KB = meta[2];
        \\const int kL = meta[3 + 2 * bb];
        \\const long cap = meta[4 + 2 * bb];
        \\const device auto* kq = bb == 1 ? kq1 : bb == 2 ? kq2 : bb == 3 ? kq3 : kq0;
        \\const device auto* ksc = bb == 1 ? ksc1 : bb == 2 ? ksc2 : bb == 3 ? ksc3 : ksc0;
        \\const device auto* kbi = bb == 1 ? kbi1 : bb == 2 ? kbi2 : bb == 3 ? kbi3 : kbi0;
        \\const device auto* vq = bb == 1 ? vq1 : bb == 2 ? vq2 : bb == 3 ? vq3 : vq0;
        \\const device auto* vsc = bb == 1 ? vsc1 : bb == 2 ? vsc2 : bb == 3 ? vsc3 : vsc0;
        \\const device auto* vbi = bb == 1 ? vbi1 : bb == 2 ? vbi2 : bb == 3 ? vbi3 : vbi0;
        \\const long qS[4] = {(long)Hq * qL * DK, (long)qL * DK, DK, 1};
        \\const long blS[3] = {(long)qL * KB, KB, 1};
        \\const long KW = (DK * BITS + 31) / 32;
        \\const long VW = (DV * BITS + 31) / 32;
        \\const long kqS[3] = {0, cap * KW, KW};
        \\const long kscS[3] = {0, cap * (DK / GS), DK / GS};
        \\const long kbiS[3] = {0, cap * (DK / GS), DK / GS};
        \\const long vqS[3] = {0, cap * VW, VW};
        \\const long vscS[3] = {0, cap * (DV / GS), DV / GS};
        \\const long vbiS[3] = {0, cap * (DV / GS), DV / GS};
        \\pacc += (long)bb * Hq * qL * NSPLIT * DV;
        \\pml += (long)bb * Hq * qL * NSPLIT * 2;
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
    ;
    pub const QSA_ATTN_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_SLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
    pub const QSA_BF16_SLOTS_GRID =
        \\
        \\const int NSPLIT = meta[19];
        \\const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
        \\const int jsp = int(threadgroup_position_in_grid.z) - bb * NSPLIT;
        \\const int s = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\const int qL = meta[20];
        \\const int Hq = meta[0];
        \\const int Hk = meta[1];
        \\const int gqa = Hq / Hk;
        \\const int KB = meta[2];
        \\const int kL = meta[3 + 2 * bb];
        \\const long cap = meta[4 + 2 * bb];
        \\const device auto* kq = bb == 1 ? k1 : bb == 2 ? k2 : bb == 3 ? k3 : bb == 4 ? k4 : bb == 5 ? k5 : bb == 6 ? k6 : bb == 7 ? k7 : k0;
        \\const device auto* ksc = kq;
        \\const device auto* kbi = kq;
        \\const device auto* vq = bb == 1 ? v1 : bb == 2 ? v2 : bb == 3 ? v3 : bb == 4 ? v4 : bb == 5 ? v5 : bb == 6 ? v6 : bb == 7 ? v7 : v0;
        \\const device auto* vsc = vq;
        \\const device auto* vbi = vq;
        \\const long qS[4] = {(long)Hq * qL * DK, (long)qL * DK, DK, 1};
        \\const long blS[3] = {(long)qL * KB, KB, 1};
        \\const long KW = DK;
        \\const long VW = DV;
        \\const long kqS[3] = {0, cap * KW, KW};
        \\const long kscS[3] = {0, cap * (DK / GS), DK / GS};
        \\const long kbiS[3] = {0, cap * (DK / GS), DK / GS};
        \\const long vqS[3] = {0, cap * VW, VW};
        \\const long vscS[3] = {0, cap * (DV / GS), DV / GS};
        \\const long vbiS[3] = {0, cap * (DV / GS), DV / GS};
        \\pacc += (long)bb * Hq * qL * NSPLIT * DV;
        \\pml += (long)bb * Hq * qL * NSPLIT * 2;
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
    ;
    pub const QSA_BF16_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_BF16_SLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_SOLO_BASES ++ QSA_ATTN_BODY;
    pub const QSA_ATTN_MERGE_SOURCE =
        \\const int DV = pacc_shape[3];
        \\const int d = int(thread_position_in_grid.x);
        \\const int tid = int(thread_index_in_threadgroup);
        \\const int tg_n = int(threads_per_threadgroup.x);
        \\const int lane = int(thread_index_in_simdgroup);
        \\const int sg = int(simdgroup_index_in_threadgroup);
        \\const int nsg = (tg_n + 31) >> 5;
        \\const int s = int(threadgroup_position_in_grid.y);
        \\const int hq = int(threadgroup_position_in_grid.z);
        \\const int qL = pacc_shape[1];
        \\const int NS = pacc_shape[2];
        \\const long pbase = ((long)hq * (long)qL + (long)s) * NS;
        \\
        \\threadgroup float sw[64];
        \\threadgroup float sm[8];
        \\threadgroup float sz[8];
        \\
        \\float local_m = -INFINITY;
        \\for (int j = tid; j < NS; j += tg_n) {
        \\  if (pml[(pbase + j) * 2 + 1] > 0.0f) local_m = metal::max(local_m, pml[(pbase + j) * 2]);
        \\}
        \\local_m = metal::simd_max(local_m);
        \\if (lane == 0) sm[sg] = local_m;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float M = -INFINITY;
        \\for (int k = 0; k < nsg; ++k) M = metal::max(M, sm[k]);
        \\
        \\float local_z = 0.0f;
        \\for (int j = tid; j < NS; j += tg_n) {
        \\  const float lj = pml[(pbase + j) * 2 + 1];
        \\  const float w = (lj > 0.0f) ? metal::exp2(pml[(pbase + j) * 2] - M) : 0.0f;
        \\  if (NS <= 64) sw[j] = w;
        \\  if (lj > 0.0f) local_z += w * lj;
        \\}
        \\local_z = metal::simd_sum(local_z);
        \\if (lane == 0) sz[sg] = local_z;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float Z = 0.0f;
        \\for (int k = 0; k < nsg; ++k) Z += sz[k];
        \\
        \\float acc = 0.0f;
        \\if (NS <= 64) {
        \\  for (int j = 0; j < NS; ++j) {
        \\    const float w = sw[j];
        \\    if (w > 0.0f) acc = metal::fma(w, pacc[(pbase + j) * DV + d], acc);
        \\  }
        \\} else {
        \\  for (int j = 0; j < NS; ++j) {
        \\    const float lj = pml[(pbase + j) * 2 + 1];
        \\    if (!(lj > 0.0f)) continue;
        \\    const float w = metal::exp2(pml[(pbase + j) * 2] - M);
        \\    if (w > 0.0f) acc = metal::fma(w, pacc[(pbase + j) * DV + d], acc);
        \\  }
        \\}
        \\out[((long)hq * (long)qL + (long)s) * DV + d] = T((Z > 0.0f) ? (acc / Z) : 0.0f);
    ;
    pub const QSA_ATTN_Q_SLAB_SOURCE =
        \\const int KC = DK / 8;
        \\const int VC = DV / 8;
        \\// Power-of-two factor masks keep XOR swizzles bijective on [0, BK) and [0, VC) with zero row padding.
        \\const int SWZ_K_MASK = ((BK & 31) == 0) ? 30 : (((BK & 15) == 0) ? 14 : 6);
        \\const int SWZ_V_MASK = ((VC & 7) == 0) ? 7 : (((VC & 3) == 0) ? 3 : (((VC & 1) == 0) ? 1 : 0));
        \\const int NT = 32 * NSGT;
        \\const int KT = BK / 8;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int KC_CAP = 32;
        \\constexpr int VC_CAP = 32;
        \\constexpr int KT_CAP = 4;
        \\#else
        \\constexpr int KC_CAP = DK / 8;
        \\constexpr int VC_CAP = DV / 8;
        \\constexpr int KT_CAP = BK / 8;
        \\constexpr int KV_ELEMS = (DK * BK > BK * DV) ? DK * BK : BK * DV;
        \\#endif
        \\const int B = q_shape[0];
        \\const int NSPLIT = int(threadgroups_per_grid.z) / B;
        \\
        \\const int qL = q_shape[2];
        \\const int n_slabs = meta[1];
        \\const int page_bytes = meta[2];
        \\const int blk_bytes = meta[3];
        \\const int off_kq = meta[4], off_ks = meta[5], off_kb = meta[6];
        \\const int off_vq = meta[7], off_vs = meta[8], off_vb = meta[9];
        \\const int Hq = q_shape[1];
        \\const int Hk = meta[10];
        \\const int gqa = Hq / Hk;
        \\const int KB = blocks_shape[2];
        \\
        \\const int s = int(threadgroup_position_in_grid.x);
        \\const int hk = int(threadgroup_position_in_grid.y);
        \\const int z = int(threadgroup_position_in_grid.z);
        \\const int bb = (B == 1) ? 0 : (z / NSPLIT);
        \\const int jsp = (B == 1) ? z : (z - bb * NSPLIT);
        \\const int kL = (B == 1) ? meta[0] : meta[11 + bb];
        \\const ushort lane = ushort(thread_index_in_simdgroup);
        \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
        \\const int tix = int(thread_index_in_threadgroup);
        \\
        \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
        \\const int p = (kL - qL) + s;
        \\const int complete = (p + 1) / RATIO;
        \\const int count = metal::min(complete, KB);
        \\const int sel_len = count * RATIO;
        \\const int tail_start = complete * RATIO;
        \\const int L = sel_len + (p + 1 - tail_start);
        \\const int tiles = (L + BK - 1) / BK;
        \\const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
        \\const int t_lo = jsp * tiles_per * BK;
        \\const int t_hi = metal::min(L, t_lo + tiles_per * BK);
        \\
        \\const long block_base = (long)bb * blocks_strides[0] + (long)s * blocks_strides[1];
        \\const int s_tail_phys = tail_phys[(long)bb * (long)qL + (long)s];
        \\const ulong k_q_row_bytes = QUANT ? ulong((DK * BITS) / 8) : ulong(DK * 2);
        \\const ulong k_s_row_bytes = ulong((DK / GS) * 2);
        \\const ulong v_q_row_bytes = QUANT ? ulong((DV * BITS) / 8) : ulong(DV * 2);
        \\const ulong v_s_row_bytes = ulong((DV / GS) * 2);
        \\
        \\#ifdef SUSHI_METALLIB
        \\alignas(16) threadgroup T KVs16[256 * 16];
        \\alignas(16) threadgroup T KVs32[256 * 32];
        \\threadgroup T* KVs = (BK <= 16) ? KVs16 : KVs32;
        \\#else
        \\alignas(16) threadgroup T KVs[KV_ELEMS];
        \\#endif
        \\threadgroup T* Ks = KVs;
        \\threadgroup T* Vs = KVs;
        \\
        \\const short2 sc = sushi_coord(lane);
        \\const short sn = sc.x;
        \\const short sm = sc.y;
        \\const short tm = 8 * short(warp);
        \\const int row = tm + sm;
        \\const bool row_ok = row < gqa;
        \\const bool mma_sg = int(warp) < NSG;
        \\const device T* Qrow = row_ok ? (q + (long)bb * q_strides[0] + (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2] + sn) : nullptr;
        \\
        \\float2 Ofrag[VC_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] = float2(0.0f); }
        \\float max_score = -3.0e38f;
        \\float sum_score = 0.0f;
        \\
        \\// Q fragments in registers, loaded ONCE before the KV-tile loop.
        \\float2 q_reg[KC_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int dd = 0; dd < KC_CAP; ++dd) {
        \\  if (dd >= KC) break;
        \\  q_reg[dd] = float2(0.0f);
        \\  if (row_ok) {
        \\    const vec<T, 2> qp = *((const device vec<T, 2>*)(Qrow + dd * 8));
        \\    q_reg[dd] = float2(float(qp.x), float(qp.y));
        \\  }
        \\}
        \\
        \\for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
        \\  const int rows_k = metal::min(BK, t_hi - t0);
        \\
        \\  // K tile: transposed [DK][BK] with an even XOR swizzle so (sn, sn + 1) stays contiguous
        \\  // and 4B-aligned for conflict-free vec<T, 2> MMA loads across BK in {16, 32} without row padding.
        \\  if (t0 > t_lo) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * KC; i += NT) {
        \\    const int r = i / KC;
        \\    const int c8 = i % KC;
        \\    const int cb = c8 * 8;
        \\    alignas(16) T ev[8];
        \\    bool loaded = false;
        \\    if (r < rows_k) {
        \\      const int vi = t0 + r;
        \\      const int bi = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
        \\      const int pb = (vi < sel_len) ? blocks[block_base + bi] : s_tail_phys;
        \\      const int in_blk = (vi < sel_len) ? ((RATIO == 4) ? (vi & 3) : (vi - bi * RATIO)) : (vi - sel_len);
        \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\        const ulong ridx = ulong(hk * RATIO + in_blk);
        \\        if (QUANT) {
        \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * k_q_row_bytes);
        \\          const device T* ksc_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * k_s_row_bytes);
        \\          const device T* kbi_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * k_s_row_bytes);
        \\          const int g = cb / GS;
        \\          sushi_kv_unpack8_fc<T>(wq, c8, float(ksc_p[g]), float(kbi_p[g]), ev, BITS);
        \\        } else {
        \\          const device T* kp = (const device T*)(slab + bbase + ulong(off_kq) + ridx * k_q_row_bytes) + cb;
        \\          if constexpr (sizeof(T) == 2) {
        \\            *(thread uint4*)ev = *(const device uint4*)kp;
        \\          } else {
        \\            for (int j = 0; j < 8; ++j) ev[j] = kp[j];
        \\          }
        \\        }
        \\        loaded = true;
        \\      }
        \\    }
        \\    if (!loaded) {
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 8; ++j) {
        \\      const int swz = ((c8 * 2) ^ ((j & 4) * 2) ^ ((j & 2) * 8)) & SWZ_K_MASK;
        \\      Ks[(cb + j) * BK + (r ^ swz)] = ev[j];
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\
        \\  float2 Sfrag[KT_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KT_CAP; ++i) { if (i >= KT) break; Sfrag[i] = float2(0.0f); }
        \\  if (mma_sg) {
        \\  #pragma clang loop unroll(full)
        \\  for (int dd = 0; dd < KC_CAP; ++dd) {
        \\    if (dd >= KC) break;
        \\    const float2 qf = q_reg[dd];
        \\    const int krow_base = (dd * 8 + int(sm)) * BK;
        \\    const int swz = ((dd * 2) ^ ((int(sm) & 4) * 2) ^ ((int(sm) & 2) * 8)) & SWZ_K_MASK;
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      const vec<T, 2> kp = *((const threadgroup vec<T, 2>*)(Ks + krow_base + ((kt * 8 + int(sn)) ^ swz)));
        \\      sushi_mma(Sfrag[kt], qf, float2(float(kp.x), float(kp.y)));
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; Sfrag[kt] *= scale_log2e; }
        \\  if (rows_k < BK) {
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
        \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
        \\    }
        \\  }
        \\  }
        \\
        \\  // V tile: row-major [BK][DV] with 8-element chunk XOR swizzle for 128-bit vector writes.
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = tix; i < BK * VC; i += NT) {
        \\    const int r = i / VC;
        \\    const int c8 = i % VC;
        \\    const int cb = c8 * 8;
        \\    alignas(16) T ev[8];
        \\    bool loaded = false;
        \\    if (r < rows_k) {
        \\      const int vi = t0 + r;
        \\      const int bi = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
        \\      const int pb = (vi < sel_len) ? blocks[block_base + bi] : s_tail_phys;
        \\      const int in_blk = (vi < sel_len) ? ((RATIO == 4) ? (vi & 3) : (vi - bi * RATIO)) : (vi - sel_len);
        \\      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        \\        const ulong bbase = ulong(uint(pb) >> 4) * ulong(page_bytes) + ulong(uint(pb) & 0xFu) * ulong(blk_bytes);
        \\        const ulong ridx = ulong(hk * RATIO + in_blk);
        \\        if (QUANT) {
        \\          const device uint32_t* wq = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * v_q_row_bytes);
        \\          const device T* vsc_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * v_s_row_bytes);
        \\          const device T* vbi_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * v_s_row_bytes);
        \\          const int g = cb / GS;
        \\          sushi_kv_unpack8_fc<T>(wq, c8, float(vsc_p[g]), float(vbi_p[g]), ev, BITS);
        \\        } else {
        \\          const device T* vp = (const device T*)(slab + bbase + ulong(off_vq) + ridx * v_q_row_bytes) + cb;
        \\          if constexpr (sizeof(T) == 2) {
        \\            *(thread uint4*)ev = *(const device uint4*)vp;
        \\          } else {
        \\            for (int j = 0; j < 8; ++j) ev[j] = vp[j];
        \\          }
        \\        }
        \\        loaded = true;
        \\      }
        \\    }
        \\    if (!loaded) {
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
        \\    }
        \\    const int swz_c8 = c8 ^ (r & SWZ_V_MASK);
        \\    if constexpr (sizeof(T) == 2) {
        \\      *((threadgroup uint4*)(Vs + r * DV + swz_c8 * 8)) = *((const thread uint4*)ev);
        \\    } else {
        \\      for (int j = 0; j < 8; ++j) Vs[r * DV + swz_c8 * 8 + j] = ev[j];
        \\    }
        \\  }
        \\
        \\  if (mma_sg) {
        \\  float new_max = max_score;
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) { if (kt >= KT) break; new_max = metal::max(new_max, sushi_row_max(Sfrag[kt])); }
        \\  float rowsum = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int kt = 0; kt < KT_CAP; ++kt) {
        \\    if (kt >= KT) break;
        \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
        \\    rowsum += sushi_row_sum(Sfrag[kt]);
        \\  }
        \\  const float factor = metal::exp2(max_score - new_max);
        \\  max_score = new_max;
        \\  sum_score = sum_score * factor + rowsum;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < VC_CAP; ++i) { if (i >= VC) break; Ofrag[i] *= factor; }
        \\  }
        \\
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (mma_sg) {
        \\  #pragma clang loop unroll(full)
        \\  for (int id = 0; id < VC_CAP; ++id) {
        \\    if (id >= VC) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int kt = 0; kt < KT_CAP; ++kt) {
        \\      if (kt >= KT) break;
        \\      const int r = kt * 8 + int(sm);
        \\      const vec<T, 2> vp = *((const threadgroup vec<T, 2>*)(Vs + r * DV + (id ^ (r & SWZ_V_MASK)) * 8 + int(sn)));
        \\      sushi_mma(Ofrag[id], Sfrag[kt], float2(float(vp.x), float(vp.y)));
        \\    }
        \\  }
        \\  }
        \\}
        \\
        \\if (row_ok) {
        \\  const int hq = hk * gqa + row;
        \\  const long pidx = (((long)bb * (long)Hq + (long)hq) * (long)qL + (long)s) * NSPLIT + jsp;
        \\  device float* Aptr = pacc + pidx * DV + sn;
        \\  #pragma clang loop unroll(full)
        \\  for (int id = 0; id < VC_CAP; ++id) {
        \\    if (id >= VC) break;
        \\    *(device float2*)(Aptr + id * 8) = Ofrag[id];
        \\  }
        \\  if (sn == 0) {
        \\    const bool empty = (t_lo >= t_hi) || !(sum_score > 0.0f);
        \\    pml[pidx * 2] = empty ? -INFINITY : max_score;
        \\    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
        \\  }
        \\}
    ;
};

// ── src/expert_bf16_kernels.zig ──
pub const expert_bf16 = struct {
    pub const ROUTE_PACK_SOURCE: [:0]const u8 =
        \\threadgroup uint keys[512];
        \\uint tid = thread_position_in_threadgroup.x;
        \\uint M = uint(M_size);
        \\if (M == 0u || M > 512u) {
        \\  if (tid == 0u && M == 0u) chunks[0] = 0u;
        \\  return;
        \\}
        \\uint P = 1u;
        \\while (P < M) P <<= 1u;
        \\for (uint i = tid; i < P; i += 256u) {
        \\  uint kv = 0xFFFFFFFFu;
        \\  if (i < M) {
        \\    uint e = uint(inds[i]);
        \\    if (e >= uint(EXPERTS)) e = uint(EXPERTS);
        \\    kv = (e << 10) | i;
        \\  }
        \\  keys[i] = kv;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for (uint k = 2u; k <= P; k <<= 1u) {
        \\  for (uint j = k >> 1u; j > 0u; j >>= 1u) {
        \\    for (uint i = tid; i < P; i += 256u) {
        \\      uint ixj = i ^ j;
        \\      if (ixj > i) {
        \\        uint a = keys[i];
        \\        uint b = keys[ixj];
        \\        bool asc = (i & k) == 0u;
        \\        if ((asc && a > b) || (!asc && a < b)) {
        \\          keys[i] = b;
        \\          keys[ixj] = a;
        \\        }
        \\      }
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\if (tid == 0u) {
        \\  uint ng = 0u;
        \\  uint i = 0u;
        \\  while (i < M) {
        \\    uint kv = keys[i];
        \\    if (kv == 0xFFFFFFFFu) break;
        \\    uint e = kv >> 10;
        \\    uint sl0 = kv & 1023u;
        \\    uint c = 1u;
        \\    uint sl1 = sl0, sl2 = sl0, sl3 = sl0;
        \\    if (i + 1u < M && keys[i + 1u] != 0xFFFFFFFFu && (keys[i + 1u] >> 10) == e) {
        \\      sl1 = keys[i + 1u] & 1023u;
        \\      c = 2u;
        \\      if (i + 2u < M && keys[i + 2u] != 0xFFFFFFFFu && (keys[i + 2u] >> 10) == e) {
        \\        sl2 = keys[i + 2u] & 1023u;
        \\        c = 3u;
        \\        if (i + 3u < M && keys[i + 3u] != 0xFFFFFFFFu && (keys[i + 3u] >> 10) == e) {
        \\          sl3 = keys[i + 3u] & 1023u;
        \\          c = 4u;
        \\        }
        \\      }
        \\    }
        \\    uint base = ng * 6u;
        \\    chunks[base + 0u] = e;
        \\    chunks[base + 1u] = c;
        \\    chunks[base + 2u] = sl0;
        \\    chunks[base + 3u] = sl1;
        \\    chunks[base + 4u] = sl2;
        \\    chunks[base + 5u] = sl3;
        \\    ng += 1u;
        \\    i += c;
        \\  }
        \\  chunks[M * 6u] = ng;
        \\}
    ;
    pub const RES_GATEUP_GROUPED_SOURCE: [:0]const u8 =
        \\constexpr int TM = 2;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tile = threadgroup_position_in_grid.x;
        \\const uint g = threadgroup_position_in_grid.z;
        \\const uint M = threadgroups_per_grid.z;
        \\if (g >= chunks[M * 6u]) return;
        \\
        \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
        \\if (row0 >= uint(NDIM)) return;
        \\
        \\const uint base = g * 6u;
        \\const uint eid = chunks[base + 0u];
        \\const uint count = chunks[base + 1u];
        \\const uint sl0 = chunks[base + 2u];
        \\const uint sl1 = chunks[base + 3u];
        \\const uint sl2 = chunks[base + 4u];
        \\const uint sl3 = chunks[base + 5u];
        \\if (eid >= uint(EXPERTS)) {
        \\  if (lane == 0u) {
        \\    uint sls[4] = { sl0, sl1, sl2, sl3 };
        \\    for (uint v = 0u; v < count; ++v) {
        \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
        \\      hp[0] = T(0);
        \\      if (row0 + 1u < uint(NDIM)) hp[1] = T(0);
        \\    }
        \\  }
        \\  return;
        \\}
        \\
        \\const uint K4 = uint(KDIM) / 4u;
        \\const uint n_iter = K4 / 32u;
        \\const device vec<T, 4>* gp = (const device vec<T, 4>*)gate + (size_t)eid * (size_t)GSTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\const device vec<T, 4>* pp = (const device vec<T, 4>*)up + (size_t)eid * (size_t)USTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\const device vec<T, 4>* xbase = (const device vec<T, 4>*)x;
        \\const size_t r1 = (row0 + 1u < uint(NDIM)) ? (size_t)K4 : 0u;
        \\
        \\if (count == 1u) {
        \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
        \\  float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 xv = float4(xp0[bn]);
        \\    g0 += dot(xv, float4(gp[bn]));
        \\    g1 += dot(xv, float4(gp[r1 + bn]));
        \\    u0 += dot(xv, float4(pp[bn]));
        \\    u1 += dot(xv, float4(pp[r1 + bn]));
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 xv = float4(xp0[bn]);
        \\    g0 += dot(xv, float4(gp[bn]));
        \\    g1 += dot(xv, float4(gp[r1 + bn]));
        \\    u0 += dot(xv, float4(pp[bn]));
        \\    u1 += dot(xv, float4(pp[r1 + bn]));
        \\  }
        \\  g0 = simd_sum(g0); u0 = simd_sum(u0);
        \\  g1 = simd_sum(g1); u1 = simd_sum(u1);
        \\  if (lane == 0u) {
        \\    device T* hp = h + (size_t)sl0 * (size_t)NDIM + (size_t)row0;
        \\    hp[0] = T((g0 / (1.0f + metal::exp(-g0))) * u0);
        \\    if (row0 + 1u < uint(NDIM)) hp[1] = T((g1 / (1.0f + metal::exp(-g1))) * u1);
        \\  }
        \\} else if (count == 2u) {
        \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
        \\  float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
        \\  float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g00 += dot(x0, gw0); g10 += dot(x1, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g01 += dot(x0, gw1); g11 += dot(x1, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u00 += dot(x0, uw0); u10 += dot(x1, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u01 += dot(x0, uw1); u11 += dot(x1, uw1);
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g00 += dot(x0, gw0); g10 += dot(x1, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g01 += dot(x0, gw1); g11 += dot(x1, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u00 += dot(x0, uw0); u10 += dot(x1, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u01 += dot(x0, uw1); u11 += dot(x1, uw1);
        \\  }
        \\  g00 = simd_sum(g00); u00 = simd_sum(u00);
        \\  g01 = simd_sum(g01); u01 = simd_sum(u01);
        \\  g10 = simd_sum(g10); u10 = simd_sum(u10);
        \\  g11 = simd_sum(g11); u11 = simd_sum(u11);
        \\  if (lane == 0u) {
        \\    device T* hp0 = h + (size_t)sl0 * (size_t)NDIM + (size_t)row0;
        \\    hp0[0] = T((g00 / (1.0f + metal::exp(-g00))) * u00);
        \\    if (row0 + 1u < uint(NDIM)) hp0[1] = T((g01 / (1.0f + metal::exp(-g01))) * u01);
        \\    device T* hp1 = h + (size_t)sl1 * (size_t)NDIM + (size_t)row0;
        \\    hp1[0] = T((g10 / (1.0f + metal::exp(-g10))) * u10);
        \\    if (row0 + 1u < uint(NDIM)) hp1[1] = T((g11 / (1.0f + metal::exp(-g11))) * u11);
        \\  }
        \\} else if (count == 3u) {
        \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp2 = xbase + (size_t)(sl2 / uint(TOPK)) * (size_t)K4;
        \\  float g_r[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        \\  float u_r[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 x2 = float4(xp2[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1);
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 x2 = float4(xp2[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1);
        \\  }
        \\  uint sls[3] = { sl0, sl1, sl2 };
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < 3; ++v) {
        \\    float ag0 = simd_sum(g_r[v][0]); float au0 = simd_sum(u_r[v][0]);
        \\    float ag1 = simd_sum(g_r[v][1]); float au1 = simd_sum(u_r[v][1]);
        \\    if (lane == 0u) {
        \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
        \\      hp[0] = T((ag0 / (1.0f + metal::exp(-ag0))) * au0);
        \\      if (row0 + 1u < uint(NDIM)) hp[1] = T((ag1 / (1.0f + metal::exp(-ag1))) * au1);
        \\    }
        \\  }
        \\} else {
        \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp2 = xbase + (size_t)(sl2 / uint(TOPK)) * (size_t)K4;
        \\  const device vec<T, 4>* xp3 = xbase + (size_t)(sl3 / uint(TOPK)) * (size_t)K4;
        \\  float g_r[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        \\  float u_r[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 x2 = float4(xp2[bn]);
        \\    float4 x3 = float4(xp3[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0); g_r[3][0] += dot(x3, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1); g_r[3][1] += dot(x3, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0); u_r[3][0] += dot(x3, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1); u_r[3][1] += dot(x3, uw1);
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 x0 = float4(xp0[bn]);
        \\    float4 x1 = float4(xp1[bn]);
        \\    float4 x2 = float4(xp2[bn]);
        \\    float4 x3 = float4(xp3[bn]);
        \\    float4 gw0 = float4(gp[bn]);
        \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0); g_r[3][0] += dot(x3, gw0);
        \\    float4 gw1 = float4(gp[r1 + bn]);
        \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1); g_r[3][1] += dot(x3, gw1);
        \\    float4 uw0 = float4(pp[bn]);
        \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0); u_r[3][0] += dot(x3, uw0);
        \\    float4 uw1 = float4(pp[r1 + bn]);
        \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1); u_r[3][1] += dot(x3, uw1);
        \\  }
        \\  uint sls[4] = { sl0, sl1, sl2, sl3 };
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < 4; ++v) {
        \\    float ag0 = simd_sum(g_r[v][0]); float au0 = simd_sum(u_r[v][0]);
        \\    float ag1 = simd_sum(g_r[v][1]); float au1 = simd_sum(u_r[v][1]);
        \\    if (lane == 0u) {
        \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
        \\      hp[0] = T((ag0 / (1.0f + metal::exp(-ag0))) * au0);
        \\      if (row0 + 1u < uint(NDIM)) hp[1] = T((ag1 / (1.0f + metal::exp(-ag1))) * au1);
        \\    }
        \\  }
        \\}
    ;
    pub const RES_DOWN_GROUPED_SOURCE: [:0]const u8 =
        \\constexpr int TM = 4;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tile = threadgroup_position_in_grid.x;
        \\const uint g = threadgroup_position_in_grid.z;
        \\const uint M = threadgroups_per_grid.z;
        \\if (g >= chunks[M * 6u]) return;
        \\
        \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
        \\if (row0 >= uint(NDIM)) return;
        \\
        \\const uint base = g * 6u;
        \\const uint eid = chunks[base + 0u];
        \\const uint count = chunks[base + 1u];
        \\const uint sl0 = chunks[base + 2u];
        \\const uint sl1 = chunks[base + 3u];
        \\const uint sl2 = chunks[base + 4u];
        \\const uint sl3 = chunks[base + 5u];
        \\if (eid >= uint(EXPERTS)) {
        \\  if (lane == 0u) {
        \\    uint sls[4] = { sl0, sl1, sl2, sl3 };
        \\    for (uint v = 0u; v < count; ++v) {
        \\      device T* op = out + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) {
        \\        if (row0 + uint(tm) < uint(NDIM)) op[tm] = T(0);
        \\      }
        \\    }
        \\  }
        \\  return;
        \\}
        \\
        \\const uint K4 = uint(KDIM) / 4u;
        \\const uint n_iter = K4 / 32u;
        \\const device vec<T, 4>* dp = (const device vec<T, 4>*)down + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\const device vec<T, 4>* hbase = (const device vec<T, 4>*)h;
        \\size_t roff[TM];
        \\#pragma clang loop unroll(full)
        \\for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
        \\
        \\if (count == 1u) {
        \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
        \\  float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(h0, float4(dp[roff[tm] + bn]));
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(h0, float4(dp[roff[tm] + bn]));
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) {
        \\    float s_acc = simd_sum(acc[tm]);
        \\    if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sl0 * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
        \\  }
        \\} else if (count == 2u) {
        \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
        \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
        \\  float acc[2][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\    }
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\    }
        \\  }
        \\  uint sls[2] = { sl0, sl1 };
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < 2; ++v) {
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float s_acc = simd_sum(acc[v][tm]);
        \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
        \\    }
        \\  }
        \\} else if (count == 3u) {
        \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
        \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
        \\  const device vec<T, 4>* hp2 = hbase + (size_t)sl2 * (size_t)K4;
        \\  float acc[3][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    float4 h2 = float4(hp2[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\      acc[2][tm] += dot(h2, dv);
        \\    }
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    float4 h2 = float4(hp2[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\      acc[2][tm] += dot(h2, dv);
        \\    }
        \\  }
        \\  uint sls[3] = { sl0, sl1, sl2 };
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < 3; ++v) {
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float s_acc = simd_sum(acc[v][tm]);
        \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
        \\    }
        \\  }
        \\} else {
        \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
        \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
        \\  const device vec<T, 4>* hp2 = hbase + (size_t)sl2 * (size_t)K4;
        \\  const device vec<T, 4>* hp3 = hbase + (size_t)sl3 * (size_t)K4;
        \\  float acc[4][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        \\  uint bn = lane;
        \\  for (uint i = 0u; i < n_iter; ++i) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    float4 h2 = float4(hp2[bn]);
        \\    float4 h3 = float4(hp3[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\      acc[2][tm] += dot(h2, dv);
        \\      acc[3][tm] += dot(h3, dv);
        \\    }
        \\    bn += 32u;
        \\  }
        \\  if ((K4 % 32u) != 0u && bn < K4) {
        \\    float4 h0 = float4(hp0[bn]);
        \\    float4 h1 = float4(hp1[bn]);
        \\    float4 h2 = float4(hp2[bn]);
        \\    float4 h3 = float4(hp3[bn]);
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float4 dv = float4(dp[roff[tm] + bn]);
        \\      acc[0][tm] += dot(h0, dv);
        \\      acc[1][tm] += dot(h1, dv);
        \\      acc[2][tm] += dot(h2, dv);
        \\      acc[3][tm] += dot(h3, dv);
        \\    }
        \\  }
        \\  uint sls[4] = { sl0, sl1, sl2, sl3 };
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < 4; ++v) {
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float s_acc = simd_sum(acc[v][tm]);
        \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
        \\    }
        \\  }
        \\}
    ;
    pub const WEIGHTED_SUM_SOURCE: [:0]const u8 =
        \\uint idx = thread_position_in_grid.x;
        \\uint r = thread_position_in_grid.y;
        \\uint n4 = uint(NDIM) / 4u;
        \\if (idx >= n4) return;
        \\const device vec<T, 4>* dbase = (const device vec<T, 4>*)(down_tmp + (size_t)r * (size_t)TOPK * (size_t)NDIM) + idx;
        \\float4 acc = float4(0.0f);
        \\for (uint k = 0u; k < uint(TOPK); ++k) {
        \\  float wk = float(weights[r * uint(TOPK) + k]);
        \\  acc += wk * float4(dbase[(size_t)k * (size_t)n4]);
        \\}
        \\((device vec<T, 4>*)(y + (size_t)r * (size_t)NDIM))[idx] = vec<T, 4>(acc);
    ;
    pub const RES_GATEUP_SOURCE: [:0]const u8 =
        \\constexpr int TM = 4;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tile = threadgroup_position_in_grid.x;
        \\const uint pair = threadgroup_position_in_grid.z;
        \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
        \\if (row0 >= uint(NDIM)) return;
        \\const uint r = pair / uint(TOPK);
        \\const uint eid = uint(inds[pair]);
        \\if (eid >= uint(EXPERTS)) {
        \\  if (lane == 0u) {
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      if (row0 + uint(tm) < uint(NDIM)) h[(size_t)pair * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(0);
        \\    }
        \\  }
        \\  return;
        \\}
        \\const uint K4 = uint(KDIM) / 4u;
        \\const uint n_iter = K4 / 32u;
        \\const device vec<T, 4>* gp = (const device vec<T, 4>*)gate + (size_t)eid * (size_t)GSTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\const device vec<T, 4>* pp = (const device vec<T, 4>*)up + (size_t)eid * (size_t)USTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\const device vec<T, 4>* xp = (const device vec<T, 4>*)x + (size_t)r * (size_t)K4;
        \\size_t roff[TM];
        \\#pragma clang loop unroll(full)
        \\for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
        \\float g_res[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\float u_res[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\uint bn = lane;
        \\for (uint i = 0u; i < n_iter; ++i) {
        \\  float4 xv = float4(xp[bn]);
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) g_res[tm] += dot(xv, float4(gp[roff[tm] + bn]));
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) u_res[tm] += dot(xv, float4(pp[roff[tm] + bn]));
        \\  bn += 32u;
        \\}
        \\if ((K4 % 32u) != 0u && bn < K4) {
        \\  float4 xv = float4(xp[bn]);
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) g_res[tm] += dot(xv, float4(gp[roff[tm] + bn]));
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) u_res[tm] += dot(xv, float4(pp[roff[tm] + bn]));
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int tm = 0; tm < TM; ++tm) {
        \\  float ag = simd_sum(g_res[tm]);
        \\  float au = simd_sum(u_res[tm]);
        \\  if (lane == 0u && row0 + uint(tm) < uint(NDIM)) {
        \\    float act = ag / (1.0f + metal::exp(-ag));
        \\    h[(size_t)pair * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(act * au);
        \\  }
        \\}
    ;
    pub const DOWNRED_REG_SOURCE: [:0]const u8 =
        \\constexpr int TM = 4;
        \\threadgroup float partial[32 * TM];
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint tile = threadgroup_position_in_grid.x;
        \\const uint r = threadgroup_position_in_grid.z;
        \\const uint K4 = uint(KDIM) / 4u;
        \\const uint n_iter = K4 / 32u;
        \\const device vec<T, 4>* hbase = (const device vec<T, 4>*)h + (size_t)r * (size_t)TOPK * (size_t)K4;
        \\const device vec<T, 4>* dbase = (const device vec<T, 4>*)down;
        \\if (SSG == 1) {
        \\  const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
        \\  if (row0 >= uint(NDIM)) return;
        \\  size_t roff[TM];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
        \\  float total[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\  for (uint k = 0u; k < uint(TOPK); ++k) {
        \\    uint eid = uint(slots[r * uint(TOPK) + k]);
        \\    if (EXPERTS > 0 && eid >= uint(EXPERTS)) continue;
        \\    float wk = float(weights[r * uint(TOPK) + k]);
        \\    const device vec<T, 4>* dp = dbase + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\    const device vec<T, 4>* hp = hbase + (size_t)k * (size_t)K4;
        \\    float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\    uint bn = lane;
        \\    for (uint i = 0u; i < n_iter; ++i) {
        \\      float4 hv = float4(hp[bn]);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
        \\      bn += 32u;
        \\    }
        \\    if ((K4 % 32u) != 0u && bn < K4) {
        \\      float4 hv = float4(hp[bn]);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float s_acc = simd_sum(acc[tm]);
        \\      if (lane == 0u) total[tm] += wk * s_acc;
        \\    }
        \\  }
        \\  if (lane == 0u) {
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      if (row0 + uint(tm) < uint(NDIM)) y[(size_t)r * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(total[tm]);
        \\    }
        \\  }
        \\} else {
        \\  const uint row0 = tile * uint(TM);
        \\  if (row0 >= uint(NDIM)) return;
        \\  size_t roff[TM];
        \\  #pragma clang loop unroll(full)
        \\  for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
        \\  for (uint k = sg; k < uint(TOPK); k += uint(SSG)) {
        \\    uint eid = uint(slots[r * uint(TOPK) + k]);
        \\    if (EXPERTS > 0 && eid >= uint(EXPERTS)) {
        \\      if (lane == 0u) {
        \\        #pragma clang loop unroll(full)
        \\        for (int tm = 0; tm < TM; ++tm) partial[k * uint(TM) + uint(tm)] = 0.0f;
        \\      }
        \\      continue;
        \\    }
        \\    const device vec<T, 4>* dp = dbase + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
        \\    const device vec<T, 4>* hp = hbase + (size_t)k * (size_t)K4;
        \\    float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        \\    uint bn = lane;
        \\    for (uint i = 0u; i < n_iter; ++i) {
        \\      float4 hv = float4(hp[bn]);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
        \\      bn += 32u;
        \\    }
        \\    if ((K4 % 32u) != 0u && bn < K4) {
        \\      float4 hv = float4(hp[bn]);
        \\      #pragma clang loop unroll(full)
        \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int tm = 0; tm < TM; ++tm) {
        \\      float s_acc = simd_sum(acc[tm]);
        \\      if (lane == 0u) partial[k * uint(TM) + uint(tm)] = s_acc;
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (sg == 0u && lane < uint(TM) && row0 + lane < uint(NDIM)) {
        \\    float total = 0.0f;
        \\    for (uint k = 0u; k < uint(TOPK); ++k) {
        \\      total += float(weights[r * uint(TOPK) + k]) * partial[k * uint(TM) + lane];
        \\    }
        \\    y[(size_t)r * (size_t)NDIM + (size_t)(row0 + lane)] = T(total);
        \\  }
        \\}
    ;
    pub const GATEUP_SOURCE: [:0]const u8 =
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint tile = threadgroup_position_in_grid.x;
        \\uint pair = threadgroup_position_in_grid.z;
        \\
        \\const uint ROWS = 32u / uint(LPR);
        \\const uint KV = uint(KDIM) / 8u;
        \\const int IT = int((KV + uint(LPR) - 1u) / uint(LPR));
        \\
        \\uint sub = lane % uint(LPR);
        \\uint rl = lane / uint(LPR);
        \\uint n0 = ((tile * uint(SGS) + sg) * ROWS + rl) * uint(NPT);
        \\uint r = pair / uint(TOPK);
        \\
        \\uint eid = uint(slots[pair]);
        \\size_t gbase = (size_t)eid * (size_t)(2 * NDIM) * (size_t)KDIM + (size_t)n0 * (size_t)KDIM;
        \\const device uint4* gp = (const device uint4*)(slab + gbase);
        \\const device uint4* pp = (const device uint4*)(slab + gbase + (size_t)NDIM * (size_t)KDIM);
        \\const device uint4* xp = (const device uint4*)(x + (size_t)r * (size_t)KDIM);
        \\const uint RSTRIDE = uint(KDIM) / 8u;
        \\
        \\#ifdef SUSHI_METALLIB
        \\constexpr int NPT_CAP = 8;
        \\#else
        \\constexpr int NPT_CAP = NPT;
        \\#endif
        \\float4 gl[NPT_CAP], gh[NPT_CAP], ul[NPT_CAP], uh[NPT_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int t = 0; t < NPT_CAP; ++t) { if (t >= NPT) break; gl[t] = float4(0.0f); gh[t] = float4(0.0f); ul[t] = float4(0.0f); uh[t] = float4(0.0f); }
        \\for (int i = 0; i < IT; ++i) {
        \\  uint vi = sub + uint(LPR) * uint(i);
        \\  bool ok = vi < KV;
        \\  uint vs = ok ? vi : 0u;
        \\  uint4 xw = ok ? xp[vs] : uint4(0u);
        \\  float4 xlo = as_type<float4>(xw << 16);
        \\  float4 xhi = as_type<float4>(xw & 0xffff0000u);
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < NPT_CAP; ++t) {
        \\    if (t >= NPT) break;
        \\    uint4 gw = ok ? gp[uint(t) * RSTRIDE + vs] : uint4(0u);
        \\    uint4 uw = ok ? pp[uint(t) * RSTRIDE + vs] : uint4(0u);
        \\    gl[t] += xlo * as_type<float4>(gw << 16);
        \\    gh[t] += xhi * as_type<float4>(gw & 0xffff0000u);
        \\    ul[t] += xlo * as_type<float4>(uw << 16);
        \\    uh[t] += xhi * as_type<float4>(uw & 0xffff0000u);
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int t = 0; t < NPT_CAP; ++t) {
        \\  if (t >= NPT) break;
        \\  float4 gt = gl[t] + gh[t];
        \\  float4 ut = ul[t] + uh[t];
        \\  float acc_g = (gt.x + gt.y) + (gt.z + gt.w);
        \\  float acc_u = (ut.x + ut.y) + (ut.z + ut.w);
        \\  for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) {
        \\    acc_g += simd_shuffle_xor(acc_g, ushort(d));
        \\    acc_u += simd_shuffle_xor(acc_u, ushort(d));
        \\  }
        \\  if (sub == 0u) {
        \\    float act = acc_g / (1.0f + metal::exp(-acc_g));
        \\    h[(size_t)pair * (size_t)NDIM + (size_t)(n0 + uint(t))] = T(act * acc_u);
        \\  }
        \\}
    ;
    pub const DOWNRED_SOURCE: [:0]const u8 =
        \\threadgroup float partial[1024];
        \\#ifdef SUSHI_METALLIB
        \\threadgroup uint4 hstage[512];
        \\#else
        \\threadgroup uint4 hstage[STAGE ? 512 : 1];
        \\#endif
        \\#ifdef SUSHI_METALLIB
        \\constexpr int NPT_CAP = 8;
        \\#else
        \\constexpr int NPT_CAP = NPT;
        \\#endif
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint tile = threadgroup_position_in_grid.x;
        \\uint r = threadgroup_position_in_grid.z;
        \\
        \\const uint ROWS = 32u / uint(LPR);
        \\const uint BLK = ROWS * uint(NPT);
        \\const uint KV = uint(KDIM) / 8u;
        \\const int IT = int((KV + uint(LPR) - 1u) / uint(LPR));
        \\const uint SPS = uint(TOPK) / uint(SSG);
        \\const uint RSTRIDE = uint(KDIM) / 8u;
        \\
        \\uint sub = lane % uint(LPR);
        \\uint rl = lane / uint(LPR);
        \\uint n0 = tile * BLK + rl * uint(NPT);
        \\const device uint4* hbase = (const device uint4*)(h + (size_t)r * (size_t)TOPK * (size_t)KDIM);
        \\
        \\for (uint c = 0; c < SPS; ++c) {
        \\  uint slot = sg * SPS + c;
        \\  uint eid = uint(slots[r * uint(TOPK) + slot]);
        \\  const device uint4* dp = (const device uint4*)(down + (size_t)eid * (size_t)NDIM * (size_t)KDIM + (size_t)n0 * (size_t)KDIM);
        \\  const device uint4* hp = hbase + (size_t)slot * (size_t)RSTRIDE;
        \\  if (STAGE) {
        \\    threadgroup uint4* hs = hstage + sg * KV;
        \\    for (uint v = lane; v < KV; v += 32u) hs[v] = hp[v];
        \\    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\  }
        \\  float4 al[NPT_CAP], ah[NPT_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < NPT_CAP; ++t) { if (t >= NPT) break; al[t] = float4(0.0f); ah[t] = float4(0.0f); }
        \\  for (int i = 0; i < IT; ++i) {
        \\    uint vi = sub + uint(LPR) * uint(i);
        \\    bool ok = vi < KV;
        \\    uint vs = ok ? vi : 0u;
        \\    uint4 hw = ok ? (STAGE ? hstage[sg * KV + vs] : hp[vs]) : uint4(0u);
        \\    float4 hlo = as_type<float4>(hw << 16);
        \\    float4 hhi = as_type<float4>(hw & 0xffff0000u);
        \\    #pragma clang loop unroll(full)
        \\    for (int t = 0; t < NPT_CAP; ++t) {
        \\      if (t >= NPT) break;
        \\      uint4 dw = ok ? dp[uint(t) * RSTRIDE + vs] : uint4(0u);
        \\      al[t] += hlo * as_type<float4>(dw << 16);
        \\      ah[t] += hhi * as_type<float4>(dw & 0xffff0000u);
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < NPT_CAP; ++t) {
        \\    if (t >= NPT) break;
        \\    float4 at = al[t] + ah[t];
        \\    float acc = (at.x + at.y) + (at.z + at.w);
        \\    for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
        \\    if (sub == 0u) partial[slot * BLK + rl * uint(NPT) + uint(t)] = acc;
        \\  }
        \\  if (STAGE && SPS > 1) simdgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (sg == 0u && lane < BLK) {
        \\  float total = 0.0f;
        \\  for (uint k = 0; k < uint(TOPK); ++k) {
        \\    total += weights[r * uint(TOPK) + k] * partial[k * BLK + lane];
        \\  }
        \\  y[(size_t)r * (size_t)NDIM + (size_t)(tile * BLK + lane)] = T(total);
        \\}
    ;
};

// ── src/fp8_block.zig ──
pub const fp8 = struct {
    pub const E4M3_HEADER =
        \\static inline float4 sushi_e4m3_decode4(uint w) {
        \\    uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
        \\    uint hs = w >> 8;
        \\    uint hi = ((hs & 0x007F007Fu) << 7) | ((hs & 0x00800080u) << 8);
        \\    half2 h02 = as_type<half2>(lo) * half2((half)256.0f);
        \\    half2 h13 = as_type<half2>(hi) * half2((half)256.0f);
        \\    return float4(float(h02.x), float(h13.x), float(h02.y), float(h13.y));
        \\}
    ;
    pub const GEOMETRY =
        \\const uint RPR = uint(P0 + P1 + P2);
        \\const uint NROWS = uint(TP) * RPR;
        \\const uint KC = uint(K) / 16u;
        \\const uint KB = uint(K) / 128u;
        \\
    ;
    pub const GEMV_DIRECT_CAP =
        \\#ifdef SUSHI_METALLIB
        \\constexpr int FP8_M_CAP = 8;
        \\constexpr int FP8_NR_CAP = 4;
        \\#else
        \\constexpr int FP8_M_CAP = M;
        \\constexpr int FP8_NR_CAP = NR;
        \\#endif
        \\
    ;
    pub const GEMV_STAGED_CAP =
        \\#ifdef SUSHI_METALLIB
        \\constexpr int FP8_M_CAP = 16;
        \\constexpr int FP8_NR_CAP = 4;
        \\#else
        \\constexpr int FP8_M_CAP = M;
        \\constexpr int FP8_NR_CAP = NR;
        \\#endif
        \\
    ;
    pub const GEMV_HEAD = GEOMETRY ++
        \\uint lane = thread_index_in_simdgroup;
        \\uint row0 = (threadgroup_position_in_grid.x * uint(SGS) + simdgroup_index_in_threadgroup) * uint(NR);
        \\const device uint4* wp[FP8_NR_CAP];
        \\uint srow[FP8_NR_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < FP8_NR_CAP; ++r) {
        \\  if (r >= NR) break;
        \\  uint o = metal::min(row0 + uint(r), NROWS - 1u);
        \\  uint rank = o / RPR;
        \\  srow[r] = (rank * uint(BPR) + (o - rank * RPR) / 128u) * KB;
        \\  wp[r] = (const device uint4*)(w + (size_t)o * (size_t)K);
        \\}
        \\float acc[FP8_M_CAP][FP8_NR_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int m = 0; m < FP8_M_CAP; ++m) {
        \\  if (m >= M) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] = 0.0f; }
        \\}
        \\
    ;
    pub const GEMV_DIRECT =
        \\for (uint c = lane; c < KC; c += 32u) {
        \\  uint4 wr[FP8_NR_CAP];
        \\  float sc[FP8_NR_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
        \\    if (r >= NR) break;
        \\    wr[r] = wp[r][c];
        \\    sc[r] = scales[srow[r] + (c >> 3)];
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 4; ++i) {
        \\    float4 wv[FP8_NR_CAP];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; wv[r] = sushi_e4m3_decode4(wr[r][i]) * sc[r]; }
        \\    #pragma clang loop unroll(full)
        \\    for (int m = 0; m < FP8_M_CAP; ++m) {
        \\      if (m >= M) break;
        \\      float4 xv = float4(*((const device vec<T, 4>*)(x + (size_t)m * (size_t)K + c * 16u + uint(i) * 4u)));
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
        \\    }
        \\  }
        \\}
        \\
    ;
    pub const GEMV_STAGED =
        \\threadgroup float xs[FP8_M_CAP * 128 * S];
        \\uint tid = simdgroup_index_in_threadgroup * 32u + lane;
        \\for (uint k0 = 0; k0 < uint(K); k0 += 128u * uint(S)) {
        \\  for (uint i = tid; i < uint(M) * 128u * uint(S); i += 32u * uint(SGS)) {
        \\    uint m = i / (128u * uint(S));
        \\    xs[i] = float(x[(size_t)m * (size_t)K + k0 + (i - m * 128u * uint(S))]);
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  #pragma clang loop unroll(full)
        \\  for (int b = 0; b < S; ++b) {
        \\    uint col = k0 + uint(b) * 128u + lane * 4u;
        \\    float4 wv[FP8_NR_CAP];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < FP8_NR_CAP; ++r) {
        \\      if (r >= NR) break;
        \\      wv[r] = sushi_e4m3_decode4(((const device uint*)wp[r])[col >> 2]) * scales[srow[r] + (col >> 7)];
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int m = 0; m < FP8_M_CAP; ++m) {
        \\      if (m >= M) break;
        \\      float4 xv = *((threadgroup const float4*)(xs + m * 128 * S + b * 128) + lane);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\
    ;
    pub const GEMV_TAIL =
        \\#pragma clang loop unroll(full)
        \\for (int m = 0; m < FP8_M_CAP; ++m) {
        \\  if (m >= M) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
        \\    if (r >= NR) break;
        \\    float total = simd_sum(acc[m][r]);
        \\    uint o = row0 + uint(r);
        \\    if (lane == 0u && o < NROWS) {
        \\      uint rank = o / RPR;
        \\      uint local = o - rank * RPR;
        \\
    ;
    pub const GEMV_STORE_1 =
        \\      y[(size_t)m * NROWS + o] = T(total);
        \\    }
        \\  }
        \\}
    ;
    pub const GEMV_STORE_3 =
        \\      if (local < uint(P0)) yq[(size_t)m * (TP * P0) + rank * P0 + local] = T(total);
        \\      else if (local < uint(P0 + P1)) yk[(size_t)m * (TP * P1) + rank * P1 + (local - P0)] = T(total);
        \\      else yv[(size_t)m * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(total)) * as_type<float>(uint(VSB)));
        \\    }
        \\  }
        \\}
    ;
    pub const DEQUANT_BODY = GEOMETRY ++
        \\uint c = thread_position_in_grid.x;
        \\uint o = thread_position_in_grid.y;
        \\if (c >= KC || o >= NROWS) return;
        \\uint rank = o / RPR;
        \\uint local = o - rank * RPR;
        \\float sc = scales[(rank * uint(BPR) + local / 128u) * KB + (c >> 3)];
        \\uint4 wr = ((const device uint4*)(w + (size_t)o * (size_t)K))[c];
        \\
    ;
    pub const DEQUANT_DST_1 =
        \\device T* dst = y + (size_t)o * (size_t)K;
        \\
    ;
    pub const DEQUANT_DST_3 =
        \\device T* dst = local < uint(P0) ? yq + (size_t)(rank * P0 + local) * (size_t)K
        \\    : local < uint(P0 + P1) ? yk + (size_t)(rank * P1 + local - P0) * (size_t)K
        \\    : yv + (size_t)(rank * P2 + local - P0 - P1) * (size_t)K;
        \\
    ;
    pub const DEQUANT_TAIL =
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 4; ++i) {
        \\  *((device vec<T, 4>*)(dst + c * 16u + uint(i) * 4u)) = vec<T, 4>(sushi_e4m3_decode4(wr[i]) * sc);
        \\}
    ;
    pub const TILE_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" ++ E4M3_HEADER;
    pub const TILE_ROW_TILES = 8;
    pub const TILE_BODY = GEOMETRY ++
        \\using namespace mpp::tensor_ops;
        \\constexpr uint NSG = 8u;
        \\constexpr uint BN = 32u;
        \\const uint KCH = uint(K) / NSG;
        \\uint tid = thread_position_in_threadgroup.x;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\uint lane = thread_index_in_simdgroup;
        \\uint n0 = threadgroup_position_in_grid.y * BN;
        \\threadgroup T b_tile[NSG][16 * BN];
        \\threadgroup float partial[NSG][16 * BN];
        \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc, metal::execution_simdgroup> op;
        \\uint mb = threadgroup_position_in_grid.z * uint(MT) * 16u;
        \\tensor<device T, dextents<int, 2>, tensor_inline> A((device T*)x + (size_t)mb * (size_t)K, dextents<int, 2>{K, MT * 16}, array<int, 2>{1, K});
        \\tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(b_tile[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
        \\tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(partial[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
        \\#define SUSHI_FP8_CT op.template get_destination_cooperative_tensor<tensor<device T, extents<int, 16, 16>, tensor_inline>, tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>, float>()
        \\
    ++ tileRepeat(
        \\auto c$ = SUSHI_FP8_CT;
        \\if (MT > $) { for (uint16_t i = 0; i < c$.get_capacity(); ++i) c$[i] = 0.0f; }
        \\
    ) ++
        \\uint o_read = metal::min(n0 + lane, NROWS - 1u);
        \\uint rank_read = o_read / RPR;
        \\const device uint4* wrow = (const device uint4*)(w + (size_t)o_read * (size_t)K);
        \\auto srow = scales + (rank_read * uint(BPR) + (o_read - rank_read * RPR) / 128u) * KB;
        \\for (uint k0 = sg * KCH; k0 < (sg + 1u) * KCH; k0 += 16u) {
        \\  uint4 wr = wrow[k0 >> 4];
        \\  float sc = srow[k0 >> 7];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 4; ++i) {
        \\    float4 v = sushi_e4m3_decode4(wr[i]) * sc;
        \\    b_tile[sg][(i * 4 + 0) * BN + lane] = T(v.x);
        \\    b_tile[sg][(i * 4 + 1) * BN + lane] = T(v.y);
        \\    b_tile[sg][(i * 4 + 2) * BN + lane] = T(v.z);
        \\    b_tile[sg][(i * 4 + 3) * BN + lane] = T(v.w);
        \\  }
        \\  simdgroup_barrier(mem_flags::mem_threadgroup);
        \\  auto tb = B.template slice<32, 16>(0, 0);
        \\
    ++ tileRepeat(
        \\  if (MT > $) { auto ta = A.template slice<16, 16>(int(k0), $ * 16); op.run(ta, tb, c$); }
        \\
    ) ++
        \\  simdgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\
    ;
    pub const TILE_REDUCE_HEAD =
        \\if (MT > $) {
        \\  c$.store(C.template slice<32, 16>(0, 0));
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint off = tid; off < 16u * BN; off += 32u * NSG) {
        \\    float acc = ((partial[0][off] + partial[1][off]) + (partial[2][off] + partial[3][off])) +
        \\        ((partial[4][off] + partial[5][off]) + (partial[6][off] + partial[7][off]));
        \\    uint row = mb + $u * 16u + off / BN;
        \\    uint o = n0 + off % BN;
        \\    if (row < uint(M) && o < NROWS) {
        \\      uint rank = o / RPR;
        \\      uint local = o - rank * RPR;
        \\
    ;
    pub const TILE_STORE_1 =
        \\      y[(size_t)row * NROWS + o] = T(acc);
        \\
    ;
    pub const TILE_STORE_3 =
        \\      if (local < uint(P0)) yq[(size_t)row * (TP * P0) + rank * P0 + local] = T(acc);
        \\      else if (local < uint(P0 + P1)) yk[(size_t)row * (TP * P1) + rank * P1 + (local - P0)] = T(acc);
        \\      else yv[(size_t)row * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(acc)) * as_type<float>(uint(VSB)));
        \\
    ;
    pub const TILE_REDUCE_TAIL =
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\
    ;
    pub fn tileRepeat(comptime text: []const u8) []const u8 {
        comptime {
            @setEvalBranchQuota(100_000);
            // Split once and join per tile: a comptime loop over every byte costs seconds of Sema.
            var pieces: []const []const u8 = &.{};
            var rest = text;
            while (std.mem.indexOfScalar(u8, rest, '$')) |i| : (rest = rest[i + 1 ..]) pieces = pieces ++ .{rest[0..i]};
            var out: []const u8 = "";
            for (0..TILE_ROW_TILES) |t| {
                for (pieces) |p| out = out ++ p ++ &[_]u8{'0' + t};
                out = out ++ rest;
            }
            return out;
        }
    }
    pub fn tileSource(comptime three: bool) [:0]const u8 {
        comptime {
            const store = if (three) TILE_STORE_3 else TILE_STORE_1;
            const text = TILE_BODY ++ tileRepeat(TILE_REDUCE_HEAD ++ store ++ TILE_REDUCE_TAIL);
            var buf: [text.len:0]u8 = undefined;
            @memcpy(buf[0..text.len], text);
            const final = buf;
            return &final;
        }
    }
};

// ── src/fp8_int8_nax.zig ──
pub const fp8_int8 = struct {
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
};

// ── src/hc_kernels.zig ──
pub const hc = struct {
    pub const HC_HEADER =
        \\inline int sushi_scale_at(int m, int hc) { return m < hc ? 0 : (m < 2 * hc ? 1 : 2); }
    ;
    pub const HC_MIX_SOURCE =
        \\#pragma clang fp contract(off)
        \\const int m0 = threadgroup_position_in_grid.x * M, l0 = threadgroup_position_in_grid.y * R;
        \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
        \\#ifdef SUSHI_METALLIB
        \\constexpr int R_CAP = 4;
        \\constexpr int M_CAP = 12;
        \\#else
        \\constexpr int R_CAP = R;
        \\constexpr int M_CAP = M;
        \\#endif
        \\float d[R_CAP][M_CAP], ss[R_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < R_CAP; ++r) {
        \\  if (r >= R) break;
        \\  ss[r] = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; d[r][j] = 0.0f; }
        \\}
        \\for (int k = tid; k < N; k += TG) {
        \\  float fv[M_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; fv[j] = fn[size_t(m0 + j) * N + k]; }
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < R_CAP; ++r) {
        \\    if (r >= R) break;
        \\    const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; d[r][j] = metal::fma(v, fv[j], d[r][j]); }
        \\    ss[r] = metal::fma(v, v, ss[r]);
        \\  }
        \\}
        \\threadgroup float t_d[R_CAP][M_CAP][32], t_s[R_CAP][32];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < R_CAP; ++r) {
        \\  if (r >= R) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; const float v = metal::simd_sum(d[r][j]); if (lane == 0) t_d[r][j][sg] = v; }
        \\  const float v = metal::simd_sum(ss[r]);
        \\  if (lane == 0) t_s[r][sg] = v;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (int(tid) < R * M) {
        \\  const int r = int(tid) / M, j = int(tid) % M;
        \\  float a = 0.0f, b = 0.0f;
        \\  for (int g = 0; g < TG / 32; ++g) { a += t_d[r][j][g]; b += t_s[r][g]; }
        \\  if (l0 + r < L) z[(l0 + r) * MIX + m0 + j] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[sushi_scale_at(m0 + j, HC)] + base[m0 + j];
        \\}
    ;
    pub const HC_MIX_NAX_SOURCE =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int MIX = fn_shape[0], L = x_shape[0];
        \\const int l0 = threadgroup_position_in_grid.x * 16;
        \\const int STEPS = NK / 16 / NSG;
        \\const int k0 = int(sg) * STEPS * 16;
        \\const int ra = metal::min(l0 + int(sushi_nax_r(lane, 0)), L - 1), rb = metal::min(l0 + int(sushi_nax_r(lane, 4)), L - 1);
        \\const device T* xa = x + size_t(ra) * NK + k0 + sushi_nax_c(lane, 0);
        \\const device T* xb = x + size_t(rb) * NK + k0 + sushi_nax_c(lane, 0);
        \\float d[16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) d[i] = 0.0f;
        \\float ssa = 0.0f, ssb = 0.0f;
        \\for (int s = 0; s < STEPS; ++s) {
        \\  T a[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 4; ++j) { a[j] = xa[s * 16 + j]; a[4 + j] = xb[s * 16 + j]; }
        \\  half bh[16], bl[16];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) {
        \\    const int mix = (i / 8) * 16 + sushi_nax_c(lane, i % 8);
        \\    const float f = mix < MIXN ? fn[size_t(mix) * NK + k0 + s * 16 + sushi_nax_r(lane, i % 8)] * 1024.0f : 0.0f;
        \\    const half hi = half(f);
        \\    bh[i] = hi;
        \\    bl[i] = half(f - float(hi));
        \\  }
        \\  sushi_nax_mma<32, 16>(d, a, bl);
        \\  sushi_nax_mma<32, 16>(d, a, bh);
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 4; ++j) {
        \\    const float va = float(a[j]), vb = float(a[4 + j]);
        \\    ssa = metal::fma(va, va, ssa);
        \\    ssb = metal::fma(vb, vb, ssb);
        \\  }
        \\}
        \\ssa += metal::simd_shuffle_xor(ssa, ushort(1));
        \\ssa += metal::simd_shuffle_xor(ssa, ushort(8));
        \\ssb += metal::simd_shuffle_xor(ssb, ushort(1));
        \\ssb += metal::simd_shuffle_xor(ssb, ushort(8));
        \\threadgroup float t_d[NSG][16][MIXN], t_s[NSG][16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) {
        \\  const int col = (i / 8) * 16 + sushi_nax_c(lane, i % 8);
        \\  if (col < MIXN) t_d[sg][sushi_nax_r(lane, i % 8)][col] = d[i];
        \\}
        \\if ((lane & 9) == 0) { t_s[sg][sushi_nax_r(lane, 0)] = ssa; t_s[sg][sushi_nax_r(lane, 4)] = ssb; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (tid < 16 * MIXN) {
        \\  const int r = tid / MIXN, j = tid % MIXN;
        \\  float a = 0.0f, b = 0.0f;
        \\  for (int g = 0; g < NSG; ++g) { a += t_d[g][r][j]; b += t_s[g][r]; }
        \\  if (l0 + r < L) z[(l0 + r) * MIX + j] = (a * (1.0f / 1024.0f)) * metal::precise::rsqrt(b / float(NK) + eps[0]) * scale[sushi_scale_at(j, HC)] + base[j];
        \\}
    ;
    pub const HC_SPLIT_BODY =
        \\const float e = eps[1];
        \\if (lane < HC) {
        \\  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
        \\  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
        \\}
        \\const bool act = lane < HC * HC;
        \\const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
        \\float v = zr[2 * HC + a * HC + b];
        \\float mx = metal::simd_shuffle(v, a * HC);
        \\for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
        \\v = metal::precise::exp(v - mx);
        \\float sm = 0.0f;
        \\for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
        \\v = v / sm + e;
        \\for (int t = 0; t < 2 * ITERS - 1; ++t) {
        \\  const bool rows = t % 2 == 1;
        \\  sm = 0.0f;
        \\  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
        \\  v = v / (sm + e);
        \\}
        \\if (act) HC_SPLIT_COMB(lane, v);
    ;
    pub const HC_SPLIT_GLOBAL =
        \\const uint lane = thread_index_in_simdgroup;
        \\const device float* zr = z + l * ((2 + HC) * HC);
        \\#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
        \\#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
        \\#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
        \\
    ;
    pub const HC_SPLIT_SOURCE = "#pragma clang fp contract(off)\nconst int l = threadgroup_position_in_grid.y;\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;
    pub fn identitySplit(comptime with_post: bool) []const u8 {
        return
            \\#pragma clang fp contract(off)
            \\const int l = threadgroup_position_in_grid.y;
            \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\const int D = x_shape[2];
            \\threadgroup float t_pre[8];
            \\if (tid < HC) {
            \\  const float pv = 1.0f / (1.0f + metal::precise::exp(-z[l * ZW + tid])) + eps[1];
            \\  t_pre[tid] = pv;
            \\  pre[l * HC + tid] = pv;
            \\
        ++ (if (with_post)
            \\  post[l * HC + tid] = (1.0f / (1.0f + metal::precise::exp(-z[l * ZW + HC + tid]))) * eps[2] + eps[1];
            \\
        else "") ++
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\float cp[8];
            \\for (int j = 0; j < HC; ++j) cp[j] = t_pre[j];
            \\
        ;
    }
    pub const HC_COLLAPSE_NORM =
        \\float ss = 0.0f;
        \\for (int d = tid; d < D; d += TG) {
        \\  float h = 0.0f;
        \\  for (int j = 0; j < HC; ++j) h += cp[j] * float(x[(size_t(l) * HC + j) * D + d]);
        \\  const T hb = T(h);
        \\  h_out[size_t(l) * D + d] = hb;
        \\  ss += float(hb) * float(hb);
        \\}
        \\threadgroup float t_s[32];
        \\ss = metal::simd_sum(ss);
        \\if (thread_index_in_simdgroup == 0) t_s[sg] = ss;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\float tot = 0.0f;
        \\for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
        \\const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
        \\for (int d = tid; d < D; d += TG) {
        \\  const size_t o = size_t(l) * D + d;
        \\  h_out[o] = w[d] * T(float(h_out[o]) * inv);
        \\}
    ;
    pub const HC_IDENT_NORM_SOURCE = identitySplit(true) ++ HC_COLLAPSE_NORM;
    pub const HC_IDENT_HEAD_SOURCE = identitySplit(false) ++ HC_COLLAPSE_NORM;
    pub const HC_IDENT_EXPAND_SOURCE =
        \\#pragma clang fp contract(off)
        \\const int d = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y), k = int(thread_position_in_grid.z);
        \\const int D = h_shape[2];
        \\if (d >= D) return;
        \\const size_t o = (size_t(l) * HC + k) * D + d;
        \\out[o] = post[l * HC + k] * float(y[size_t(l) * D + d]) + float(h[o]);
    ;
    pub fn sub(comptime src: []const u8, comptime old: []const u8, comptime new: []const u8) [:0]const u8 {
        const at = std.mem.indexOf(u8, src, old) orelse @compileError("kernel text not found: " ++ old);
        return src[0..at] ++ new ++ src[at + old.len ..] ++ "";
    }
    pub const HC_IDENT_MIX_EXPAND_SOURCE = sub(sub(HC_MIX_SOURCE, "L = x_shape[0];", "L = h_shape[0], D = h_shape[2];"),
        "const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;",
        \\float v = 0.0f;
        \\    if (l0 + r < L) {
        \\      const size_t o = size_t(l0 + r) * N + k;
        \\      v = post[(l0 + r) * HC + k / D] * float(y[size_t(l0 + r) * D + k % D]) + float(h[o]);
        \\      if (threadgroup_position_in_grid.x == 0) m[o] = v;
        \\    }
    );
};

// ── src/kv_quant.zig ──
pub const kv_quant = struct {
    pub const APPEND_AFFINE_SOURCE: [:0]const u8 =
        \\const uint tid = thread_position_in_grid.x;
        \\const uint row_flat = thread_position_in_grid.y;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint g_global = tid >> 5;
        \\
        \\const uint H = uint(src_k_shape[1]);
        \\const uint S = uint(src_k_shape[2]);
        \\const uint k_dim = uint(src_k_shape[3]);
        \\const uint v_dim = uint(src_v_shape[3]);
        \\const uint k_groups = k_dim / uint(GS);
        \\const uint v_groups = v_dim / uint(GS);
        \\
        \\const uint s_idx = row_flat % S;
        \\const uint bh = row_flat / S;
        \\const uint h_idx = bh % H;
        \\const uint b_idx = bh / H;
        \\
        \\const uint dst_off = uint(meta[0]);
        \\const uint dst_cap = uint(meta[1]);
        \\const uint dst_t = dst_off + s_idx;
        \\
        \\const bool is_v = g_global >= k_groups;
        \\const uint g = is_v ? (g_global - k_groups) : g_global;
        \\const uint n_groups = is_v ? v_groups : k_groups;
        \\const uint dim = is_v ? v_dim : k_dim;
        \\if (g >= n_groups) return;
        \\
        \\const size_t src_base = is_v
        \\    ? (size_t(b_idx) * size_t(src_v_strides[0]) + size_t(h_idx) * size_t(src_v_strides[1]) + size_t(s_idx) * size_t(src_v_strides[2]))
        \\    : (size_t(b_idx) * size_t(src_k_strides[0]) + size_t(h_idx) * size_t(src_k_strides[1]) + size_t(s_idx) * size_t(src_k_strides[2]));
        \\const device T* src_row = (is_v ? src_v : src_k) + src_base;
        \\
        \\constexpr float eps = 1e-7f;
        \\const float n_bins = float((1 << BITS) - 1);
        \\const int vpr = GS / 32;
        \\const size_t in_off = size_t(g) * size_t(GS) + size_t(lane) * size_t(vpr);
        \\
        \\float w_thread[4];
        \\float w_min = metal::numeric_limits<float>::infinity();
        \\float w_max = 0.0f;
        \\for (int i = 0; i < vpr; ++i) {
        \\  float val = float(src_row[in_off + size_t(i)]);
        \\  w_thread[i] = val;
        \\  w_min = min(w_min, val);
        \\  w_max = max(w_max, val);
        \\}
        \\w_min = simd_min(w_min);
        \\w_max = simd_max(w_max);
        \\
        \\const bool bounds_finite = metal::isfinite(w_min) && metal::isfinite(w_max) && (w_min <= w_max);
        \\float scale = eps;
        \\float bias = 0.0f;
        \\if (bounds_finite) {
        \\  const float raw_range = w_max - w_min;
        \\  const float span = metal::isfinite(raw_range) ? (raw_range / n_bins) : (w_max / n_bins - w_min / n_bins);
        \\  scale = max(span, eps);
        \\  bool side = abs(w_min) > abs(w_max);
        \\  scale = side ? scale : -scale;
        \\  float edge = side ? w_min : w_max;
        \\  float q0 = round(edge / scale);
        \\  bool at_zero = (q0 == 0.0f);
        \\  if (at_zero) {
        \\    bias = 0.0f;
        \\  } else {
        \\    bias = edge;
        \\    if (metal::isfinite(q0)) {
        \\      const float refined = edge / q0;
        \\      if (metal::isfinite(refined) && refined != 0.0f) scale = refined;
        \\    }
        \\  }
        \\}
        \\
        \\const size_t dst_row_idx = (size_t(b_idx) * size_t(H) + size_t(h_idx)) * size_t(dst_cap) + size_t(dst_t);
        \\device T* sc_dst = is_v ? v_sc : k_sc;
        \\device T* bi_dst = is_v ? v_bi : k_bi;
        \\if (lane == 0u) {
        \\  const size_t sg_idx = dst_row_idx * size_t(n_groups) + size_t(g);
        \\  sc_dst[sg_idx] = static_cast<T>(scale);
        \\  bi_dst[sg_idx] = static_cast<T>(bias);
        \\}
        \\
        \\uint8_t q_val[4];
        \\for (int i = 0; i < vpr; ++i) {
        \\  const float v = w_thread[i];
        \\  if (!metal::isfinite(v)) {
        \\    q_val[i] = 0u;
        \\    continue;
        \\  }
        \\  const float diff = v - bias;
        \\  const float ratio = metal::isfinite(diff) ? (diff / scale) : (v / scale - bias / scale);
        \\  const float qf = metal::isfinite(ratio) ? metal::clamp(round(ratio), 0.0f, n_bins) : 0.0f;
        \\  q_val[i] = static_cast<uint8_t>(qf);
        \\}
        \\
        \\const size_t row_words = (size_t(dim) * size_t(BITS)) / 32;
        \\const size_t g_words = (size_t(GS) * size_t(BITS)) / 32;
        \\device uint32_t* q_u32 = (is_v ? v_q : k_q) + dst_row_idx * row_words + size_t(g) * g_words;
        \\if (BITS == 8) {
        \\  if (GS == 32) {
        \\    uint32_t b0 = uint32_t(q_val[0]);
        \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
        \\    uint32_t h1 = simd_shuffle_down(h0, 2);
        \\    if ((lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
        \\  } else if (GS == 64) {
        \\    uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8);
        \\    uint32_t h1 = simd_shuffle_down(h0, 1);
        \\    if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
        \\  } else {
        \\    q_u32[lane] = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 8) | (uint32_t(q_val[2]) << 16) | (uint32_t(q_val[3]) << 24);
        \\  }
        \\} else if (BITS == 4) {
        \\  if (GS == 32) {
        \\    uint32_t n0 = uint32_t(q_val[0]);
        \\    uint32_t b0 = n0 | (simd_shuffle_down(n0, 1) << 4);
        \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 2) << 8);
        \\    uint32_t h1 = simd_shuffle_down(h0, 4);
        \\    if ((lane & 7u) == 0u) q_u32[lane >> 3] = h0 | (h1 << 16);
        \\  } else if (GS == 64) {
        \\    uint32_t b0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 4);
        \\    uint32_t h0 = b0 | (simd_shuffle_down(b0, 1) << 8);
        \\    uint32_t h1 = simd_shuffle_down(h0, 2);
        \\    if ((lane & 3u) == 0u) q_u32[lane >> 2] = h0 | (h1 << 16);
        \\  } else {
        \\    uint32_t h0 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 4) | (uint32_t(q_val[2]) << 8) | (uint32_t(q_val[3]) << 12);
        \\    uint32_t h1 = simd_shuffle_down(h0, 1);
        \\    if ((lane & 1u) == 0u) q_u32[lane >> 1] = h0 | (h1 << 16);
        \\  }
        \\} else {
        \\  device uint8_t* g_out = reinterpret_cast<device uint8_t*>(q_u32);
        \\  if (GS == 32) {
        \\    uint32_t a0 = uint32_t(q_val[0]);
        \\    uint32_t a12 = a0 | (simd_shuffle_down(a0, 1) << 6);
        \\    uint32_t p = a12 | (simd_shuffle_down(a12, 2) << 12);
        \\    if ((lane & 3u) == 0u) {
        \\      size_t o = size_t(lane >> 2) * 3;
        \\      g_out[o] = p & 0xffu;
        \\      g_out[o + 1] = (p >> 8) & 0xffu;
        \\      g_out[o + 2] = (p >> 16) & 0xffu;
        \\    }
        \\  } else if (GS == 64) {
        \\    uint32_t a12 = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 6);
        \\    uint32_t p = a12 | (simd_shuffle_down(a12, 1) << 12);
        \\    if ((lane & 1u) == 0u) {
        \\      size_t o = size_t(lane >> 1) * 3;
        \\      g_out[o] = p & 0xffu;
        \\      g_out[o + 1] = (p >> 8) & 0xffu;
        \\      g_out[o + 2] = (p >> 16) & 0xffu;
        \\    }
        \\  } else {
        \\    uint32_t p = uint32_t(q_val[0]) | (uint32_t(q_val[1]) << 6) | (uint32_t(q_val[2]) << 12) | (uint32_t(q_val[3]) << 18);
        \\    size_t o = size_t(lane) * 3;
        \\    g_out[o] = p & 0xffu;
        \\    g_out[o + 1] = (p >> 8) & 0xffu;
        \\    g_out[o + 2] = (p >> 16) & 0xffu;
        \\  }
        \\}
    ;
};

// ── src/metal_def.zig ──
pub const metal_def = struct {
    pub const NAX_HEADER =
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\inline short sushi_nax_r(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 4) | ((short(lane) >> 1) & 3)) + (i >> 2) * 8; }
        \\inline short sushi_nax_c(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 2) | (short(lane) & 1)) * 4 + (i & 3); }
        \\template <int N, int KK, typename AT, typename BT>
        \\inline void sushi_nax_mma(thread float* c, thread const AT* a, thread const BT* b) {
        \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, N, KK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        \\  auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
        \\  auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
        \\  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KK / 2; ++i) ca[i] = a[i];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < KK * N / 32; ++i) cb[i] = b[i];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < N / 2; ++i) cc[i] = c[i];
        \\  op.run(ca, cb, cc);
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < N / 2; ++i) c[i] = cc[i];
        \\}
        \\
    ;
};

// ── src/moe_gqmv.zig ──
pub const gqmv = struct {
    pub fn gatherQmvSource(comptime x_per_expert: bool) [:0]const u8 {
        // Everything is indexed off the raw buffer names rather than through
        // explicitly address-spaced pointers: MLX generates the signature from each
        // input's ACTUAL dtype and puts arrays with fewer than 8 elements in
        // `constant` instead of `device` (backend/common/metal_kernel.cpp), so a
        // hand-declared `const device T*` would mismatch on both counts. `x` in
        // particular can arrive as float32 while scales/biases are bf16.
        //
        // A uint4 (128-bit) load variant was measured and is NOT kept: 38.9 us vs
        // 37.3 for the scalar form. At ~5 ALU ops per dequantized value this loop
        // is ALU-bound, not load-width bound, so widening the loads only adds code.
        return std.fmt.comptimePrint(
            \\auto lane = thread_index_in_simdgroup;
            \\uint n = thread_position_in_grid.y;      // output row within the expert
            \\uint e = thread_position_in_grid.z;      // top-K slot
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;  // values per pack: a word, or 3 bytes at 3-bit
            \\int K_by_p = K / VPW;                    // packs per row
            \\int K_by_w = K * BITS / 32;              // words per row
            \\int K_by_gs = K / GS;                    // quant groups per row
            \\uint mask = (1u << BITS) - 1u;
            \\
            \\uint eid = inds[e];                      // bank row for this slot
            \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
            \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
            \\size_t xoff = {s};
            \\
            \\// Four independent accumulators so the per-lane FMA chain is not one
            \\// serial dependency; VPW is 16/8/4 for bits 2/4/8, always a multiple of 4.
            \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            \\for (int pack = int(lane); pack < K_by_p; pack += 32) {{
            \\  uint32_t packed = sushi_qpack(w_q, wbase, pack, BITS);
            \\  int k_base = pack * VPW;
            \\  int gi = k_base / GS;                  // GS >= VPW, so one group per word
            \\{s}
            \\}}
            \\float acc = simd_sum((a0 + a1) + (a2 + a3));
            \\if (lane == 0) {{
            \\  y[(size_t)e * (size_t)N + (size_t)n] = T(acc);
            \\}}
        , .{
            if (x_per_expert) "(size_t)e * (size_t)K" else "0",
            GQMV_BODY_AFFINE,
        });
    }
    pub const GQMV_BODY_AFFINE =
        \\  float sj = float(scales[gbase + (size_t)gi]);
        \\  float bj = float(biases[gbase + (size_t)gi]);
        \\  #pragma clang loop unroll(full)
        \\  for (int ki = 0; ki < 16; ki += 4) {
        \\    if (ki >= VPW) break;
        \\    size_t xi = xoff + (size_t)(k_base + ki);
        \\    uint32_t q = packed >> (ki * BITS);
        \\    a0 += float(x[xi + 0]) * (float((q >> (0 * BITS)) & mask) * sj + bj);
        \\    a1 += float(x[xi + 1]) * (float((q >> (1 * BITS)) & mask) * sj + bj);
        \\    a2 += float(x[xi + 2]) * (float((q >> (2 * BITS)) & mask) * sj + bj);
        \\    a3 += float(x[xi + 3]) * (float((q >> (3 * BITS)) & mask) * sj + bj);
        \\  }
    ;
    pub const GQMV_AFFINE_HEADER =
        \\inline uint32_t sushi_qpack(const device uint32_t* w, size_t wbase_words, int pack, int bits) {
        \\  if (bits == 3) {
        \\    const device uchar* wb = (const device uchar*)w + wbase_words * 4 + (size_t)pack * 3;
        \\    return uint32_t(wb[0]) | (uint32_t(wb[1]) << 8) | (uint32_t(wb[2]) << 16);
        \\  }
        \\  return w[wbase_words + (size_t)pack];
        \\}
    ;
    pub fn gatherQmvGateUpSource() [:0]const u8 {
        return std.fmt.comptimePrint(
            \\auto lane = thread_index_in_simdgroup;
            \\uint n = thread_position_in_grid.y;      // output row within the expert
            \\uint e = thread_position_in_grid.z;      // top-K slot
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
            \\int K_by_p = K / VPW;
            \\int K_by_w = K * BITS / 32;
            \\int K_by_gs = K / GS;
            \\uint mask = (1u << BITS) - 1u;
            \\
            \\uint eid = inds[e];
            \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
            \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
            \\size_t xrow = 0;
            \\
            \\// Every lane's packed words are issued up front (KP = K_by_p is a
            \\// template constant): −0.7% per forward in idle same-boot pairs vs
            \\// the runtime-count loop. Same per-lane accumulation order.
            \\const int IT = (KP + 31) / 32;
            \\uint32_t pg[64];
            \\uint32_t pu[64];
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(lane) + 32 * i;
            \\  pg[i] = (pack < KP) ? sushi_qpack(wg_q, wbase, pack, BITS) : 0u;
            \\  pu[i] = (pack < KP) ? sushi_qpack(wu_q, wbase, pack, BITS) : 0u;
            \\}}
            \\// Two independent 4-way accumulator sets: the gate chain and the up
            \\// chain never wait on each other.
            \\float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            \\float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(lane) + 32 * i;
            \\  if (pack >= KP) break;
            \\  uint32_t packed_g = pg[i];
            \\  uint32_t packed_u = pu[i];
            \\  int k_base = pack * VPW;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\float acc_g = simd_sum((g0 + g1) + (g2 + g3));
            \\float acc_u = simd_sum((u0 + u1) + (u2 + u3));
            \\if (lane == 0) {{
            \\  // Round exactly where the unfused path's two kernels wrote T(acc),
            \\  // then the same table-lookup SwiGLU.
            \\  T gt = T(acc_g);
            \\  T ut = T(acc_u);
            \\  T sig = sigtab[as_type<ushort>(gt)];
            \\  y[(size_t)e * (size_t)N + (size_t)n] = (gt * sig) * ut;
            \\}}
        , .{
            GQMV_GATEUP_BODY_AFFINE,
        });
    }
    pub const GQMV_GATEUP_BODY_AFFINE =
        \\  float sjg = float(g_scales[gbase + (size_t)gi]);
        \\  float bjg = float(g_biases[gbase + (size_t)gi]);
        \\  float sju = float(u_scales[gbase + (size_t)gi]);
        \\  float bju = float(u_biases[gbase + (size_t)gi]);
        \\  #pragma clang loop unroll(full)
        \\  for (int ki = 0; ki < 16; ki += 4) {
        \\    if (ki >= VPW) break;
        \\    size_t xi = xrow + (size_t)(k_base + ki);
        \\    uint32_t qg = packed_g >> (ki * BITS);
        \\    uint32_t qu = packed_u >> (ki * BITS);
        \\    float x0 = float(x[xi + 0]);
        \\    float x1 = float(x[xi + 1]);
        \\    float x2 = float(x[xi + 2]);
        \\    float x3 = float(x[xi + 3]);
        \\    g0 += x0 * (float((qg >> (0 * BITS)) & mask) * sjg + bjg);
        \\    g1 += x1 * (float((qg >> (1 * BITS)) & mask) * sjg + bjg);
        \\    g2 += x2 * (float((qg >> (2 * BITS)) & mask) * sjg + bjg);
        \\    g3 += x3 * (float((qg >> (3 * BITS)) & mask) * sjg + bjg);
        \\    u0 += x0 * (float((qu >> (0 * BITS)) & mask) * sju + bju);
        \\    u1 += x1 * (float((qu >> (1 * BITS)) & mask) * sju + bju);
        \\    u2 += x2 * (float((qu >> (2 * BITS)) & mask) * sju + bju);
        \\    u3 += x3 * (float((qu >> (3 * BITS)) & mask) * sju + bju);
        \\  }
    ;
    pub const GQMV_GATEUP_SOURCE = gatherQmvGateUpSource();
    pub fn gatherQmvGateUpRowsSource() [:0]const u8 {
        return std.fmt.comptimePrint(
            \\auto lane = thread_index_in_simdgroup;
            \\uint n = thread_position_in_grid.y;
            \\uint combo = thread_position_in_grid.z;
            \\uint e = combo % uint(TOPK);
            \\uint row = combo / uint(TOPK);
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
            \\int K_by_p = K / VPW;
            \\int K_by_w = K * BITS / 32;
            \\int K_by_gs = K / GS;
            \\uint mask = (1u << BITS) - 1u;
            \\
            \\uint eid = inds[(size_t)row * (size_t)TOPK + e];
            \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
            \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
            \\size_t xrow = (size_t)row * (size_t)K;
            \\
            \\const int IT = (KP + 31) / 32;
            \\uint32_t pg[64];
            \\uint32_t pu[64];
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(lane) + 32 * i;
            \\  pg[i] = (pack < KP) ? sushi_qpack(wg_q, wbase, pack, BITS) : 0u;
            \\  pu[i] = (pack < KP) ? sushi_qpack(wu_q, wbase, pack, BITS) : 0u;
            \\}}
            \\float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            \\float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(lane) + 32 * i;
            \\  if (pack >= KP) break;
            \\  uint32_t packed_g = pg[i];
            \\  uint32_t packed_u = pu[i];
            \\  int k_base = pack * VPW;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\float acc_g = simd_sum((g0 + g1) + (g2 + g3));
            \\float acc_u = simd_sum((u0 + u1) + (u2 + u3));
            \\if (lane == 0) {{
            \\  T gt = T(acc_g);
            \\  T ut = T(acc_u);
            \\  T sig = sigtab[as_type<ushort>(gt)];
            \\  y[(((size_t)row * (size_t)TOPK) + e) * (size_t)N + (size_t)n] = (gt * sig) * ut;
            \\}}
        , .{
            GQMV_GATEUP_BODY_AFFINE,
        });
    }
    pub const GQMV_GATEUP_ROWS_SOURCE = gatherQmvGateUpRowsSource();
    pub const GQMV_SOURCES = [2][:0]const u8{ gatherQmvSource(false), gatherQmvSource(true) };
    pub fn gatherQmvDownReduceSource() [:0]const u8 {
        // LPR lanes share one output row and ROWS = 32 / LPR rows ride one simdgroup
        // in parallel: K is short (the MoE intermediate), so one 32-lane reduction
        // per row cost more than the dot product it reduced, and K/8 packs over 32
        // lanes left a third of them idle. Every row's packs split exactly over LPR
        // lanes, and one log2(LPR)-step shuffle reduces all ROWS rows at once.
        return std.fmt.comptimePrint(
            \\auto lane = thread_index_in_simdgroup;
            \\uint slot = simdgroup_index_in_threadgroup;   // top-K slot
            \\uint tile = threadgroup_position_in_grid.x;   // block of ROWS output rows
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
            \\int K_by_w = K * BITS / 32;
            \\int K_by_gs = K / GS;
            \\uint mask = (1u << BITS) - 1u;
            \\
            \\uint eid = inds[slot];
            \\size_t xoff = (size_t)slot * (size_t)K;
            \\threadgroup T slot_vals[32 * 4];
            \\uint r = lane / uint(LPR);
            \\uint sub = lane % uint(LPR);
            \\uint n = tile * uint(ROWS) + r;
            \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
            \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
            \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            \\const int IT = (KP + LPR - 1) / LPR;
            \\uint32_t pw[64];
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(sub) + LPR * i;
            \\  pw[i] = (pack < KP) ? sushi_qpack(w_q, wbase, pack, BITS) : 0u;
            \\}}
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(sub) + LPR * i;
            \\  if (pack >= KP) break;
            \\  uint32_t packed = pw[i];
            \\  int k_base = pack * VPW;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\float acc = (a0 + a1) + (a2 + a3);
            \\for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
            \\if (sub == 0u) {{
            \\  slot_vals[slot * uint(ROWS) + r] = T(acc);
            \\}}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\// Composed-pair replica: T-rounded per-slot product, ascending T sum.
            \\if (slot == 0 && lane < uint(ROWS)) {{
            \\  T total = T(0.0f);
            \\  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {{
            \\    T p = slot_vals[s2 * uint(ROWS) + lane] * scores[s2];
            \\    total = total + p;
            \\  }}
            \\  y[(size_t)tile * (size_t)ROWS + (size_t)lane] = total;
            \\}}
        , .{
            GQMV_BODY_AFFINE,
        });
    }
    pub const GQMV_DOWNRED_SOURCE = gatherQmvDownReduceSource();
    pub fn gatherQmvDownReduceRowsSource() [:0]const u8 {
        // The solo kernel's layout with a batch row on grid.y; per-row output must
        // stay bit-identical to the solo call (the rows-vs-solo test pins it).
        return std.fmt.comptimePrint(
            \\auto lane = thread_index_in_simdgroup;
            \\uint slot = simdgroup_index_in_threadgroup;
            \\uint tile = threadgroup_position_in_grid.x;
            \\uint row = threadgroup_position_in_grid.y;
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
            \\int K_by_w = K * BITS / 32;
            \\int K_by_gs = K / GS;
            \\uint mask = (1u << BITS) - 1u;
            \\
            \\uint eid = inds[(size_t)row * (size_t)TOPK + slot];
            \\size_t xoff = ((size_t)row * (size_t)TOPK + (size_t)slot) * (size_t)K;
            \\threadgroup T slot_vals[32 * 4];
            \\uint r = lane / uint(LPR);
            \\uint sub = lane % uint(LPR);
            \\uint n = tile * uint(ROWS) + r;
            \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
            \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
            \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            \\const int IT = (KP + LPR - 1) / LPR;
            \\uint32_t pw[64];
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(sub) + LPR * i;
            \\  pw[i] = (pack < KP) ? sushi_qpack(w_q, wbase, pack, BITS) : 0u;
            \\}}
            \\for (int i = 0; i < IT; ++i) {{
            \\  int pack = int(sub) + LPR * i;
            \\  if (pack >= KP) break;
            \\  uint32_t packed = pw[i];
            \\  int k_base = pack * VPW;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\float acc = (a0 + a1) + (a2 + a3);
            \\for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
            \\if (sub == 0u) {{
            \\  slot_vals[slot * uint(ROWS) + r] = T(acc);
            \\}}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if (slot == 0 && lane < uint(ROWS)) {{
            \\  T total = T(0.0f);
            \\  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {{
            \\    T p = slot_vals[s2 * uint(ROWS) + lane] * scores[(size_t)row * (size_t)TOPK + s2];
            \\    total = total + p;
            \\  }}
            \\  y[(size_t)row * (size_t)N + (size_t)tile * (size_t)ROWS + (size_t)lane] = total;
            \\}}
        , .{
            GQMV_BODY_AFFINE,
        });
    }
    pub const GQMV_DOWNRED_ROWS_SOURCE = gatherQmvDownReduceRowsSource();
    pub const SUSHI_QMV_ROWS_SOURCE =
        \\using U = float;
        \\auto simd_lid = thread_position_in_threadgroup.x;
        \\auto simd_gid = thread_position_in_threadgroup.y;
        \\auto tg = threadgroup_position_in_grid;
        \\const int in_vec_size = int(K_size);
        \\const int out_vec_size = int(N_size);
        \\constexpr int packs_per_thread = 2;
        \\const int pack_factor = BITS == 3 ? 8 : 32 / BITS;
        \\const int bytes_per_pack = BITS == 3 ? 3 : 4;
        \\const int values_per_thread = pack_factor * packs_per_thread;
        \\const int block_size = values_per_thread * 32;
        \\const int scale_step_per_thread = GS / values_per_thread;
        \\const device uint8_t* ws = (const device uint8_t*)w_q;
        \\const int in_vec_size_w = (in_vec_size / pack_factor) * bytes_per_pack;
        \\const int in_vec_size_g = in_vec_size / GS;
        \\const int out_row = int(tg.y) * 8 + int(simd_gid) * 4;
        \\ws += size_t(out_row) * size_t(in_vec_size_w) + size_t(simd_lid) * packs_per_thread * bytes_per_pack;
        \\const device T* scales_p = scales + size_t(out_row) * size_t(in_vec_size_g) + int(simd_lid) / scale_step_per_thread;
        \\const device T* biases_p = biases + size_t(out_row) * size_t(in_vec_size_g) + int(simd_lid) / scale_step_per_thread;
        \\const int nrows = x_shape[0];
        \\const int row0 = int(tg.z) * RPT;
        \\const bool x_aligned = (ulong(x) & 7u) == 0u;
        \\const bool w_aligned = (ulong(w_q) & 7u) == 0u;
        \\const device T* xp_base = x + size_t(row0) * size_t(in_vec_size) + int(simd_lid) * values_per_thread;
        \\device T* yp = y + size_t(row0) * size_t(out_vec_size) + out_row;
        \\thread U result[4][4];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 4; r++) {
        \\  if (r >= RPT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < 4; c++) result[r][c] = 0;
        \\}
        \\if (BITS == 3) {
        \\  if (RPT == 2) {
        \\    for (int k = 0; k < in_vec_size; k += block_size) {
        \\      thread U x_thread[2][16];
        \\      thread U sumv[2];
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 2; r++) {
        \\        const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
        \\        U sum = 0;
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 2; i++) {
        \\          const device T* xi = xp + 8 * i;
        \\          const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xi) : vec<T, 4>(xi[0], xi[1], xi[2], xi[3]);
        \\          const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xi + 4) : vec<T, 4>(xi[4], xi[5], xi[6], xi[7]);
        \\          sum += x0[0] + x0[1] + x0[2] + x0[3] + x1[0] + x1[1] + x1[2] + x1[3];
        \\          x_thread[r][8 * i]     = U(x0[0]);
        \\          x_thread[r][8 * i + 1] = U(x0[1]) / 8.0f;
        \\          x_thread[r][8 * i + 2] = U(x0[2]) / 64.0f;
        \\          x_thread[r][8 * i + 3] = U(x0[3]) / 2.0f;
        \\          x_thread[r][8 * i + 4] = U(x1[0]) / 16.0f;
        \\          x_thread[r][8 * i + 5] = U(x1[1]) / 128.0f;
        \\          x_thread[r][8 * i + 6] = U(x1[2]) / 4.0f;
        \\          x_thread[r][8 * i + 7] = U(x1[3]) / 32.0f;
        \\        }
        \\        sumv[r] = sum;
        \\      }
        \\      for (int rr = 0; rr < 4; rr++) {
        \\        const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
        \\        const device uint16_t* w16p = (const device uint16_t*)wl;
        \\        const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
        \\        const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
        \\        const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
        \\        const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
        \\        #pragma clang loop unroll(full)
        \\        for (int r = 0; r < 2; r++) {
        \\          U accum = 0;
        \\          #pragma clang loop unroll(full)
        \\          for (int i = 0; i < 2; i++) {
        \\            const U t2 = x_thread[r][8 * i + 2];
        \\            const U t5 = x_thread[r][8 * i + 5];
        \\            accum += (wb[3 * i] & 0x07u) * x_thread[r][8 * i];
        \\            accum += (wb[3 * i] & 0x38u) * x_thread[r][8 * i + 1];
        \\            accum += (wb[3 * i] & 0xc0u) * t2;
        \\            accum += (wb[3 * i + 1] & 0x01u) * (t2 * 256.0f);
        \\            accum += (wb[3 * i + 1] & 0x0eu) * x_thread[r][8 * i + 3];
        \\            accum += (wb[3 * i + 1] & 0x70u) * x_thread[r][8 * i + 4];
        \\            accum += (wb[3 * i + 1] & 0x80u) * t5;
        \\            accum += (wb[3 * i + 2] & 0x03u) * (t5 * 256.0f);
        \\            accum += (wb[3 * i + 2] & 0x1cu) * x_thread[r][8 * i + 6];
        \\            accum += (wb[3 * i + 2] & 0xe0u) * x_thread[r][8 * i + 7];
        \\          }
        \\          result[r][rr] += scv * accum + sumv[r] * biv;
        \\        }
        \\      }
        \\      ws += (block_size / pack_factor) * bytes_per_pack;
        \\      scales_p += block_size / GS;
        \\      biases_p += block_size / GS;
        \\      xp_base += block_size;
        \\    }
        \\  } else {
        \\    for (int k = 0; k < in_vec_size; k += block_size) {
        \\      thread vec<T, 4> x_raw[4][4];
        \\      thread U sumv[4];
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; r++) {
        \\        const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
        \\        U sum = 0;
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 2; i++) {
        \\          const device T* xi = xp + 8 * i;
        \\          const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xi) : vec<T, 4>(xi[0], xi[1], xi[2], xi[3]);
        \\          const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xi + 4) : vec<T, 4>(xi[4], xi[5], xi[6], xi[7]);
        \\          sum += x0[0] + x0[1] + x0[2] + x0[3] + x1[0] + x1[1] + x1[2] + x1[3];
        \\          x_raw[r][2 * i] = x0;
        \\          x_raw[r][2 * i + 1] = x1;
        \\        }
        \\        sumv[r] = sum;
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (int rr = 0; rr < 4; rr++) {
        \\        const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
        \\        const device uint16_t* w16p = (const device uint16_t*)wl;
        \\        const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
        \\        const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
        \\        const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
        \\        const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
        \\        #pragma clang loop unroll(full)
        \\        for (int r = 0; r < 4; r++) {
        \\          U accum = 0;
        \\          #pragma clang loop unroll(full)
        \\          for (int i = 0; i < 2; i++) {
        \\            const vec<T, 4> x0 = x_raw[r][2 * i];
        \\            const vec<T, 4> x1 = x_raw[r][2 * i + 1];
        \\            const U t2 = U(x0[2]) / 64.0f;
        \\            const U t5 = U(x1[1]) / 128.0f;
        \\            accum += (wb[3 * i] & 0x07u) * U(x0[0]);
        \\            accum += (wb[3 * i] & 0x38u) * (U(x0[1]) / 8.0f);
        \\            accum += (wb[3 * i] & 0xc0u) * t2;
        \\            accum += (wb[3 * i + 1] & 0x01u) * (t2 * 256.0f);
        \\            accum += (wb[3 * i + 1] & 0x0eu) * (U(x0[3]) / 2.0f);
        \\            accum += (wb[3 * i + 1] & 0x70u) * (U(x1[0]) / 16.0f);
        \\            accum += (wb[3 * i + 1] & 0x80u) * t5;
        \\            accum += (wb[3 * i + 2] & 0x03u) * (t5 * 256.0f);
        \\            accum += (wb[3 * i + 2] & 0x1cu) * (U(x1[2]) / 4.0f);
        \\            accum += (wb[3 * i + 2] & 0xe0u) * (U(x1[3]) / 32.0f);
        \\          }
        \\          result[r][rr] += scv * accum + sumv[r] * biv;
        \\        }
        \\      }
        \\      ws += (block_size / pack_factor) * bytes_per_pack;
        \\      scales_p += block_size / GS;
        \\      biases_p += block_size / GS;
        \\      xp_base += block_size;
        \\    }
        \\  }
        \\} else if (BITS == 4) {
        \\  for (int k = 0; k < in_vec_size; k += block_size) {
        \\    thread U x_thread[4][16];
        \\    thread U sumv[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 4; r++) {
        \\      if (r >= RPT) break;
        \\      const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
        \\      U sum = 0;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 16; i += 4) {
        \\        sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
        \\        x_thread[r][i] = xp[i];
        \\        x_thread[r][i + 1] = xp[i + 1] / 16.0f;
        \\        x_thread[r][i + 2] = xp[i + 2] / 256.0f;
        \\        x_thread[r][i + 3] = xp[i + 3] / 4096.0f;
        \\      }
        \\      sumv[r] = sum;
        \\    }
        \\    for (int rr = 0; rr < 4; rr++) {
        \\      const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
        \\      const device uint16_t* w16p = (const device uint16_t*)wl;
        \\      thread uint16_t w16[4];
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; i++) w16[i] = w16p[i];
        \\      const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
        \\      const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; r++) {
        \\        if (r >= RPT) break;
        \\        U accum = 0;
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 4; i++) {
        \\          accum += (x_thread[r][4 * i] * (w16[i] & 0x000f) + x_thread[r][4 * i + 1] * (w16[i] & 0x00f0) + x_thread[r][4 * i + 2] * (w16[i] & 0x0f00) + x_thread[r][4 * i + 3] * (w16[i] & 0xf000));
        \\        }
        \\        result[r][rr] += scv * accum + sumv[r] * biv;
        \\      }
        \\    }
        \\    ws += (block_size / pack_factor) * bytes_per_pack;
        \\    scales_p += block_size / GS;
        \\    biases_p += block_size / GS;
        \\    xp_base += block_size;
        \\  }
        \\} else {
        \\  for (int k = 0; k < in_vec_size; k += block_size) {
        \\    thread U x_thread[4][8];
        \\    thread U sumv[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 4; r++) {
        \\      if (r >= RPT) break;
        \\      const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
        \\      const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xp) : vec<T, 4>(xp[0], xp[1], xp[2], xp[3]);
        \\      const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xp + 4) : vec<T, 4>(xp[4], xp[5], xp[6], xp[7]);
        \\      U sum = 0;
        \\      sum += x0[0]; sum += x0[1]; sum += x0[2]; sum += x0[3];
        \\      sum += x1[0]; sum += x1[1]; sum += x1[2]; sum += x1[3];
        \\      x_thread[r][0] = x0[0]; x_thread[r][1] = x0[1]; x_thread[r][2] = x0[2]; x_thread[r][3] = x0[3];
        \\      x_thread[r][4] = x1[0]; x_thread[r][5] = x1[1]; x_thread[r][6] = x1[2]; x_thread[r][7] = x1[3];
        \\      sumv[r] = sum;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int rr = 0; rr < 4; rr++) {
        \\      const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
        \\      const uint2 wp = w_aligned ? *(const device uint2*)wl : uint2(((const device uint32_t*)wl)[0], ((const device uint32_t*)wl)[1]);
        \\      const uint8_t w8[8] = {
        \\        uint8_t(wp.x & 0xffu), uint8_t((wp.x >> 8) & 0xffu), uint8_t((wp.x >> 16) & 0xffu), uint8_t((wp.x >> 24) & 0xffu),
        \\        uint8_t(wp.y & 0xffu), uint8_t((wp.y >> 8) & 0xffu), uint8_t((wp.y >> 16) & 0xffu), uint8_t((wp.y >> 24) & 0xffu),
        \\      };
        \\      const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
        \\      const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < 4; r++) {
        \\        if (r >= RPT) break;
        \\        U accum = 0;
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 8; i++) accum += x_thread[r][i] * w8[i];
        \\        result[r][rr] += scv * accum + sumv[r] * biv;
        \\      }
        \\    }
        \\    ws += (block_size / pack_factor) * bytes_per_pack;
        \\    scales_p += block_size / GS;
        \\    biases_p += block_size / GS;
        \\    xp_base += block_size;
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 4; r++) {
        \\  if (r >= RPT) break;
        \\  const bool valid = row0 + r < nrows;
        \\  #pragma clang loop unroll(full)
        \\  for (int rr = 0; rr < 4; rr++) {
        \\    U v = simd_sum(result[r][rr]);
        \\    if (valid && simd_lid == 0) {
        \\      yp[size_t(r) * size_t(out_vec_size) + rr] = static_cast<T>(v);
        \\    }
        \\  }
        \\}
    ;
};

// ── src/moe_router.zig ──
pub const router = struct {
    pub const RouterMode = enum(u8) { softmax = 0, sigmoid_bias = 1, sigmoid_bias_grouped = 2, softmax_gate = 3 };
    pub fn moeRouterSource(comptime mode: RouterMode) [:0]const u8 {
        const sigmoid = mode == .sigmoid_bias or mode == .sigmoid_bias_grouped;
        const grouped = mode == .sigmoid_bias_grouped;
        const gate = mode == .softmax_gate;
        const fc_macros =
            \\#ifdef SUSHI_METALLIB
            \\#define MR_LD(p, idx, dt) ((dt) == SUSHI_DT_BF16 ? float(reinterpret_cast<const device bfloat16_t*>(p)[idx]) : ((dt) == SUSHI_DT_F16 ? float(reinterpret_cast<const device float16_t*>(p)[idx]) : reinterpret_cast<const device float*>(p)[idx]))
            \\#define MR_RND(v, dt) ((dt) == SUSHI_DT_BF16 ? float(bfloat16_t(v)) : ((dt) == SUSHI_DT_F16 ? float(float16_t(v)) : (v)))
            \\#define MR_ST(p, idx, v, dt) do { if ((dt) == SUSHI_DT_BF16) reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v); else if ((dt) == SUSHI_DT_F16) reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v); else reinterpret_cast<device float*>(p)[idx] = (v); } while (0)
            \\#define MR_LD4(p, idx, dt) ((dt) == SUSHI_DT_BF16 ? float4(*reinterpret_cast<const device metal::vec<bfloat16_t, 4>*>(reinterpret_cast<const device bfloat16_t*>(p) + (idx))) : float4(*reinterpret_cast<const device metal::vec<float16_t, 4>*>(reinterpret_cast<const device float16_t*>(p) + (idx))))
            \\#else
            \\#define MR_LD(p, idx, dt) float((p)[idx])
            \\#define MR_RND(v, dt) float(TOUT(v))
            \\#define MR_ST(p, idx, v, dt) ((p)[idx] = TOUT(v))
            \\#define MR_LD4(p, idx, dt) float4(*reinterpret_cast<const device metal::vec<TX, 4>*>((p) + (idx)))
            \\#endif
            \\
        ;
        if (!sigmoid) {
            return fc_macros ++ std.fmt.comptimePrint(
                \\uint row = thread_position_in_grid.y;
                \\uint tid = thread_position_in_threadgroup.x;
                \\uint lane = thread_index_in_simdgroup;
                \\
                \\threadgroup float rk[2048];
                \\{s}
                \\size_t rbase = (size_t)row * (size_t)NE;
                \\if (NE <= 256) {{
                \\{s}
                \\  if (tid < 32) {{
                \\    const uint e0 = lane * 4u;
                \\    const uint e1 = (32u + lane) * 4u;
                \\    float v0 = (e0 + 0u < uint(NE)) ? MR_LD(logits, rbase + e0 + 0u, LT_DT) : -INFINITY;
                \\    float v1 = (e0 + 1u < uint(NE)) ? MR_LD(logits, rbase + e0 + 1u, LT_DT) : -INFINITY;
                \\    float v2 = (e0 + 2u < uint(NE)) ? MR_LD(logits, rbase + e0 + 2u, LT_DT) : -INFINITY;
                \\    float v3 = (e0 + 3u < uint(NE)) ? MR_LD(logits, rbase + e0 + 3u, LT_DT) : -INFINITY;
                \\    float v4 = (e1 + 0u < uint(NE)) ? MR_LD(logits, rbase + e1 + 0u, LT_DT) : -INFINITY;
                \\    float v5 = (e1 + 1u < uint(NE)) ? MR_LD(logits, rbase + e1 + 1u, LT_DT) : -INFINITY;
                \\    float v6 = (e1 + 2u < uint(NE)) ? MR_LD(logits, rbase + e1 + 2u, LT_DT) : -INFINITY;
                \\    float v7 = (e1 + 3u < uint(NE)) ? MR_LD(logits, rbase + e1 + 3u, LT_DT) : -INFINITY;
                \\    uint avail = 0u;
                \\    if (e0 + 0u < uint(NE)) avail |= 1u;
                \\    if (e0 + 1u < uint(NE)) avail |= 2u;
                \\    if (e0 + 2u < uint(NE)) avail |= 4u;
                \\    if (e0 + 3u < uint(NE)) avail |= 8u;
                \\    if (e1 + 0u < uint(NE)) avail |= 16u;
                \\    if (e1 + 1u < uint(NE)) avail |= 32u;
                \\    if (e1 + 2u < uint(NE)) avail |= 64u;
                \\    if (e1 + 3u < uint(NE)) avail |= 128u;
                \\    float m0 = metal::max(metal::max(v0, v1), metal::max(v2, v3));
                \\    const float mg0 = simd_max(m0);
                \\    float smax = mg0;
                \\    if (NE > 128) {{
                \\      float m1 = metal::max(metal::max(v4, v5), metal::max(v6, v7));
                \\      smax = metal::max(mg0, simd_max(m1));
                \\    }}
                \\    const bool all_ninf = (smax == -INFINITY);
                \\    float snorm = 0.0f;
                \\    if (!all_ninf) {{
                \\      float acc0 = 0.0f;
                \\      if (e0 + 0u < uint(NE)) acc0 += fast::exp(v0 - smax);
                \\      if (e0 + 1u < uint(NE)) acc0 += fast::exp(v1 - smax);
                \\      if (e0 + 2u < uint(NE)) acc0 += fast::exp(v2 - smax);
                \\      if (e0 + 3u < uint(NE)) acc0 += fast::exp(v3 - smax);
                \\      const float pg0 = simd_sum(acc0);
                \\      float psum = pg0;
                \\      if (NE > 128) {{
                \\        float acc1 = 0.0f;
                \\        if (e1 + 0u < uint(NE)) acc1 += fast::exp(v4 - smax);
                \\        if (e1 + 1u < uint(NE)) acc1 += fast::exp(v5 - smax);
                \\        if (e1 + 2u < uint(NE)) acc1 += fast::exp(v6 - smax);
                \\        if (e1 + 3u < uint(NE)) acc1 += fast::exp(v7 - smax);
                \\        psum = pg0 + simd_sum(acc1);
                \\      }}
                \\      snorm = 1.0f / psum;
                \\    }}
                \\    uint myidx = 0;
                \\    for (uint r = 0; r < uint(NK); ++r) {{
                \\      float best = -INFINITY;
                \\      uint bidx = 0xFFFFFFFFu;
                \\      if ((avail & 1u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v0) && (metal::isnan(best) || v0 > best)))) {{ best = v0; bidx = e0 + 0u; }}
                \\      if ((avail & 2u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v1) && (metal::isnan(best) || v1 > best)))) {{ best = v1; bidx = e0 + 1u; }}
                \\      if ((avail & 4u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v2) && (metal::isnan(best) || v2 > best)))) {{ best = v2; bidx = e0 + 2u; }}
                \\      if ((avail & 8u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v3) && (metal::isnan(best) || v3 > best)))) {{ best = v3; bidx = e0 + 3u; }}
                \\      if ((avail & 16u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v4) && (metal::isnan(best) || v4 > best)))) {{ best = v4; bidx = e1 + 0u; }}
                \\      if ((avail & 32u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v5) && (metal::isnan(best) || v5 > best)))) {{ best = v5; bidx = e1 + 1u; }}
                \\      if ((avail & 64u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v6) && (metal::isnan(best) || v6 > best)))) {{ best = v6; bidx = e1 + 2u; }}
                \\      if ((avail & 128u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v7) && (metal::isnan(best) || v7 > best)))) {{ best = v7; bidx = e1 + 3u; }}
                \\      const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
                \\      const float gmax = simd_max(has_ord ? best : -INFINITY);
                \\      const bool any_ord = simd_any(has_ord);
                \\      const uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
                \\      const uint gidx = metal::min(simd_min(cand), uint(NE - 1));
                \\      if (lane == r) myidx = gidx;
                \\      if (e0 + 0u == gidx) avail &= ~1u;
                \\      if (e0 + 1u == gidx) avail &= ~2u;
                \\      if (e0 + 2u == gidx) avail &= ~4u;
                \\      if (e0 + 3u == gidx) avail &= ~8u;
                \\      if (e1 + 0u == gidx) avail &= ~16u;
                \\      if (e1 + 1u == gidx) avail &= ~32u;
                \\      if (e1 + 2u == gidx) avail &= ~64u;
                \\      if (e1 + 3u == gidx) avail &= ~128u;
                \\    }}
                \\    float w = 0.0f;
                \\    if (all_ninf) {{
                \\      if (lane < uint(NK)) w = 1.0f / float(NK);
                \\    }} else {{
                \\      if (lane < uint(NK)) {{
                \\        w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
                \\      }}
                \\      float tot = 0.0f;
                \\      for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
                \\      const float denom = MR_RND(tot, TOUT_DT);
                \\      w = (denom > 0.0f) ? (w / denom) : ((lane < uint(NK)) ? (1.0f / float(NK)) : 0.0f);
                \\    }}
                \\    if (lane < uint(NK)) {{
                \\      inds[(size_t)row * (size_t)NK + lane] = myidx;
                \\      MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
                \\    }}
                \\  }}
                \\{s}
                \\  return;
                \\}}
                \\for (uint e = tid; e < NE; e += TG) {{
                \\  rk[e] = MR_LD(logits, rbase + e, LT_DT);
                \\}}
                \\threadgroup_barrier(mem_flags::mem_threadgroup);
                \\{s}
                \\if (tid < 32) {{
                \\  const int VT = (NE + 3) / 4;
                \\  const int SIMDS = (VT + 31) / 32;
                \\  float lane_max = -INFINITY;
                \\  for (int g = 0; g < SIMDS; ++g) {{
                \\    int vt = g * 32 + int(lane);
                \\    float m = -INFINITY;
                \\    for (int i = 0; i < 4; ++i) {{
                \\      int e = vt * 4 + i;
                \\      if (e < NE) m = metal::max(m, rk[e]);
                \\    }}
                \\    float mg = simd_max(m);
                \\    if (int(lane) == g) lane_max = mg;
                \\  }}
                \\  float smax = simd_max(lane_max);
                \\  const bool all_ninf = (smax == -INFINITY);
                \\  float snorm = 0.0f;
                \\  if (!all_ninf) {{
                \\    float lane_sum = 0.0f;
                \\    for (int g = 0; g < SIMDS; ++g) {{
                \\      int vt = g * 32 + int(lane);
                \\      float acc = 0.0f;
                \\      for (int i = 0; i < 4; ++i) {{
                \\        int e = vt * 4 + i;
                \\        acc += (e < NE) ? fast::exp(rk[e] - smax) : 0.0f;
                \\      }}
                \\      float pg = simd_sum(acc);
                \\      if (int(lane) == g) lane_sum = pg;
                \\    }}
                \\    snorm = 1.0f / simd_sum(lane_sum);
                \\  }}
                \\  uint picked_lo = 0u, picked_hi = 0u;
                \\  uint myidx = 0;
                \\  for (uint r = 0; r < uint(NK); ++r) {{
                \\    float best = -INFINITY;
                \\    uint bidx = 0xFFFFFFFFu;
                \\    for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {{
                \\      const bool is_picked = (s < 32u) ? ((picked_lo & (1u << s)) != 0u) : ((picked_hi & (1u << (s - 32u))) != 0u);
                \\      if (is_picked) continue;
                \\      float v = rk[e];
                \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) {{ best = v; bidx = e; }}
                \\    }}
                \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
                \\    float gmax = simd_max(has_ord ? best : -INFINITY);
                \\    const bool any_ord = simd_any(has_ord);
                \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
                \\    uint gidx = metal::min(simd_min(cand), uint(NE - 1));
                \\    if (lane == r) myidx = gidx;
                \\    if ((gidx & 31u) == lane) {{
                \\      const uint slot_idx = gidx >> 5;
                \\      if (slot_idx < 32u) picked_lo |= (1u << slot_idx); else picked_hi |= (1u << (slot_idx - 32u));
                \\    }}
                \\  }}
                \\  float w = 0.0f;
                \\  if (all_ninf) {{
                \\    if (lane < uint(NK)) w = 1.0f / float(NK);
                \\  }} else {{
                \\    if (lane < uint(NK)) {{
                \\      w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
                \\    }}
                \\    float tot = 0.0f;
                \\    for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
                \\    const float denom = MR_RND(tot, TOUT_DT);
                \\    w = (denom > 0.0f) ? (w / denom) : ((lane < uint(NK)) ? (1.0f / float(NK)) : 0.0f);
                \\  }}
                \\  if (lane < uint(NK)) {{
                \\    inds[(size_t)row * (size_t)NK + lane] = myidx;
                \\    MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
                \\  }}
                \\}}
                \\{s}
            , .{
                if (gate) "threadgroup float gp[16];" else "",
                if (gate)
                    \\  const uint GSG = (GK + 1023) / 1024;
                    \\  if (tid >= 32 && tid < 32 * (1 + GSG)) {
                    \\    const uint vs = tid / 32 - 1;
                    \\    float4 c = 0.0f;
                    \\    for (uint i = 0; i < 32; i += 8) {
                    \\      const uint idx = vs * 1024 + lane * 8 + i * 32;
                    \\      if (idx + 8 <= uint(GK)) {
                    \\        for (uint j = 0; j < 8; j += 4) {
                    \\          c += MR_LD4(gx, (size_t)row * (size_t)GK + idx + j, TX_DT) *
                    \\               MR_LD4(gw, idx + j, TX_DT);
                    \\        }
                    \\      }
                    \\    }
                    \\    float ga = c[0] + c[1] + c[2] + c[3];
                    \\    ga = simd_sum(ga);
                    \\    if (lane == 0) gp[vs] = ga;
                    \\  }
                else
                    "",
                if (gate)
                    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
                    \\  if (tid < 16) {
                    \\    float gt = (tid < GSG) ? gp[tid] : 0.0f;
                    \\    gt = simd_sum(gt);
                    \\    if (tid == 0) MR_ST(glogit, row, gt, TOUT_DT);
                    \\  }
                else
                    "",
                if (gate)
                    \\const uint GSG = (GK + 1023) / 1024;
                    \\if (tid >= 32 && tid < 32 * (1 + GSG)) {
                    \\  const uint vs = tid / 32 - 1;
                    \\  float4 c = 0.0f;
                    \\  for (uint i = 0; i < 32; i += 8) {
                    \\    const uint idx = vs * 1024 + lane * 8 + i * 32;
                    \\    if (idx + 8 <= uint(GK)) {
                    \\      for (uint j = 0; j < 8; j += 4) {
                    \\        c += MR_LD4(gx, (size_t)row * (size_t)GK + idx + j, TX_DT) *
                    \\             MR_LD4(gw, idx + j, TX_DT);
                    \\      }
                    \\    }
                    \\  }
                    \\  float ga = c[0] + c[1] + c[2] + c[3];
                    \\  ga = simd_sum(ga);
                    \\  if (lane == 0) gp[vs] = ga;
                    \\}
                else
                    "",
                if (gate)
                    \\threadgroup_barrier(mem_flags::mem_threadgroup);
                    \\if (tid < 16) {
                    \\  float gt = (tid < GSG) ? gp[tid] : 0.0f;
                    \\  gt = simd_sum(gt);
                    \\  if (tid == 0) MR_ST(glogit, row, gt, TOUT_DT);
                    \\}
                else
                    "",
            });
        }
        return fc_macros ++ std.fmt.comptimePrint(
            \\uint row = thread_position_in_grid.y;
            \\uint tid = thread_position_in_threadgroup.x;
            \\uint lane = thread_index_in_simdgroup;
            \\
            \\threadgroup float rk[2048];
            \\{s}
            \\{s}
            \\size_t rbase = (size_t)row * (size_t)NE;
            \\for (uint e = tid; e < NE; e += TG) {{
            \\{s}
            \\}}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\{s}
            \\// Selection runs on simdgroup 0 only: K rounds of "max, then mask".
            \\// simd_min over the candidate indices makes the tie-break the LOWEST
            \\// expert id, so the pick is a pure function of the keys.
            \\if (tid < 32) {{
            \\  uint picked_lo = 0u, picked_hi = 0u;
            \\{s}
            \\{s}
            \\  uint myidx = 0;
            \\  for (uint r = 0; r < uint(NK); ++r) {{
            \\    float best = -INFINITY;
            \\    uint bidx = 0xFFFFFFFFu;
            \\    for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {{
            \\      const bool is_picked = (s < 32u) ? ((picked_lo & (1u << s)) != 0u) : ((picked_hi & (1u << (s - 32u))) != 0u);
            \\      if (is_picked) continue;
            \\      float v = rk[e];
            \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) {{ best = v; bidx = e; }}
            \\    }}
            \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
            \\    float gmax = simd_max(has_ord ? best : -INFINITY);
            \\    const bool any_ord = simd_any(has_ord);
            \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
            \\    uint gidx = metal::min(simd_min(cand), uint(NE - 1));
            \\    if (lane == r) myidx = gidx;
            \\    if ((gidx & 31u) == lane) {{
            \\      const uint slot_idx = gidx >> 5;
            \\      if (slot_idx < 32u) picked_lo |= (1u << slot_idx); else picked_hi |= (1u << (slot_idx - 32u));
            \\    }}
            \\  }}
            \\
            \\  float w = 0.0f;
            \\  if (lane < uint(NK)) {{
            \\{s}
            \\  }}
            \\  // MLX's `row_reduce_small` owns an 8-wide row in ONE thread and
            \\  // folds it in ASCENDING order in the reduce's accumulator type —
            \\  // which for a bf16 input is bf16, rounding after every add. A simd
            \\  // butterfly over the same values is a different number.
            \\  float tot = 0.0f;
            \\{s}
            \\{s}
            \\  if (lane < NK) {{
            \\    inds[(size_t)row * (size_t)NK + lane] = myidx;
            \\    MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
            \\  }}
            \\}}
            \\{s}
        , .{
            if (grouped)
                "threadgroup float rw[2048];\nthreadgroup float gs[32];"
            else if (sigmoid)
                "threadgroup float rw[2048];"
            else
                "",
            if (gate) "threadgroup float gp[16];" else "",
            if (sigmoid)
                // MLX's `Sigmoid` unary op, verbatim (unary_ops.h): the two-sided
                // form, not 1/(1+exp(-x)) — they differ in the last ulp. `exp` is
                // spelled PRECISE because copying upstream's TEXT is not copying
                // its ARITHMETIC: MLX's metallib is built `-fno-fast-math`
                // (kernels/CMakeLists.txt), so its bare `metal::exp` is the precise
                // one, while this source is JIT-compiled at MathMode::Safe where
                // the same spelling lowers to the fast variant. Measured 13.8% of
                // 1M random f32 sigmoids 1 ulp apart, and 6.1% of the routing
                // weights that come out of them; precise is 0/1M. The softmax arm
                // below spells `fast::exp` for the mirror-image reason (softmax.h
                // asks for fast explicitly). Costs ~1% of the kernel at an 8192-row
                // prefill width and nothing measurable at decode.
                \\  float l = MR_LD(logits, rbase + e, LT_DT);
                \\  float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
                \\  float sg = (l < 0.0f) ? sy : (1.0f - sy);
                \\  rk[e] = sg + MR_LD(bias, e, BT_DT);
                \\  rw[e] = sg;
            else
                \\  rk[e] = MR_LD(logits, rbase + e, LT_DT);
            ,
            if (gate)
                // MLX's `dot_product` for a bf16/f16 [1,K]x[K,1] matmul, reproduced lane for lane: one
                // virtual simdgroup per 1024 elements, a float4 accumulator over four strided 8-element
                // chunks, then c0+c1+c2+c3 and a simd_sum. Any other order changes the rounded logit.
                \\const uint GSG = (GK + 1023) / 1024;
                \\if (tid >= 32 && tid < 32 * (1 + GSG)) {
                \\  const uint vs = tid / 32 - 1;
                \\  float4 c = 0.0f;
                \\  for (uint i = 0; i < 32; i += 8) {
                \\    const uint idx = vs * 1024 + lane * 8 + i * 32;
                \\    if (idx + 8 <= uint(GK)) {
                \\      for (uint j = 0; j < 8; j += 4) {
                \\        c += float4(*reinterpret_cast<const device metal::vec<TX, 4>*>(gx + (size_t)row * (size_t)GK + idx + j)) *
                \\             float4(*reinterpret_cast<const device metal::vec<TX, 4>*>(gw + idx + j));
                \\      }
                \\    }
                \\  }
                \\  float ga = c[0] + c[1] + c[2] + c[3];
                \\  ga = simd_sum(ga);
                \\  if (lane == 0) gp[vs] = ga;
                \\}
            else
                "",
            if (grouped)
                // The group limit (`group_limited_topk` shape). One lane per group scores
                // it by the SUM OF ITS TOP TWO biased experts, then TOPKG rounds pick the
                // surviving groups into `keep_mask`, and experts outside `keep_mask` are
                // pre-marked ineligible in `picked_lo`/`picked_hi` rather than overwritten
                // with a finite penalty (proof/dsv41-route/MoeRouterInvariants.lean:
                // penalty_hazard, route_winner).
                \\  for (uint g = lane; g < uint(NG); g += 32u) {
                \\    float m1 = -INFINITY, m2 = -INFINITY;
                \\    for (uint j = 0; j < uint(GSZ); ++j) {
                \\      float v = rk[g * uint(GSZ) + j];
                \\      if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
                \\    }
                \\    gs[g] = m1 + m2;
                \\  }
                \\  simdgroup_barrier(mem_flags::mem_threadgroup);
                \\  uint keep_mask = 0u;
                \\  for (uint r = 0; r < uint(TOPKG); ++r) {
                \\    float best = -INFINITY;
                \\    uint bidx = 0xFFFFFFFFu;
                \\    for (uint g = lane; g < uint(NG); g += 32u) {
                \\      if ((keep_mask & (1u << g)) != 0u) continue;
                \\      float v = gs[g];
                \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) { best = v; bidx = g; }
                \\    }
                \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
                \\    float gmax = simd_max(has_ord ? best : -INFINITY);
                \\    const bool any_ord = simd_any(has_ord);
                \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
                \\    uint gidx = metal::min(simd_min(cand), uint(NG - 1));
                \\    keep_mask |= (1u << gidx);
                \\  }
                \\  for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {
                \\    if ((keep_mask & (1u << (e / uint(GSZ)))) == 0u) {
                \\      if (s < 32u) picked_lo |= (1u << s); else picked_hi |= (1u << (s - 32u));
                \\    }
                \\  }
            else
                "",
            if (sigmoid)
                ""
            else
                // MLX's `softmax_single_row`, reduction tree included. It launches
                // ceil(NE/4) threads, each summing FOUR consecutive elements in
                // order, then one `simd_sum` per simdgroup, then a final `simd_sum`
                // over the per-simdgroup partials sitting in lanes 0..SIMDS-1 with
                // zeros above. Emulating those virtual threads 32 at a time
                // reproduces the identical butterfly on identical values, which is
                // what makes the rounded bf16 probability bit-equal; a plain
                // strided sum over the same data was 1 ulp off on real inputs.
                \\  const int VT = (NE + 3) / 4;
                \\  const int SIMDS = (VT + 31) / 32;
                \\  float lane_max = -INFINITY;
                \\  for (int g = 0; g < SIMDS; ++g) {
                \\    int vt = g * 32 + int(lane);
                \\    float m = -INFINITY;
                \\    for (int i = 0; i < 4; ++i) {
                \\      int e = vt * 4 + i;
                \\      if (e < NE) m = metal::max(m, rk[e]);
                \\    }
                \\    float mg = simd_max(m);
                \\    if (int(lane) == g) lane_max = mg;
                \\  }
                \\  float smax = simd_max(lane_max);
                \\  float lane_sum = 0.0f;
                \\  for (int g = 0; g < SIMDS; ++g) {
                \\    int vt = g * 32 + int(lane);
                \\    float acc = 0.0f;
                \\    for (int i = 0; i < 4; ++i) {
                \\      int e = vt * 4 + i;
                \\      acc += (e < NE) ? fast::exp(rk[e] - smax) : 0.0f;
                \\    }
                \\    float pg = simd_sum(acc);
                \\    if (int(lane) == g) lane_sum = pg;
                \\  }
                \\  float snorm = 1.0f / simd_sum(lane_sum);
            ,
            if (sigmoid)
                \\    w = rw[myidx];
            else
                // softmax(...) writes probabilities in the OUTPUT dtype, so the
                // per-expert rounding happens here, before the top-K sum.
                \\    w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
            ,
            if (sigmoid)
                // The chain sums FLOAT32 sigmoid scores, so the accumulator is
                // float — but still ascending, still sequential.
                \\  for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
            else
                \\  for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
            ,
            if (sigmoid)
                \\  if (NORM != 0 && NK > 1) {
                \\    w = w / (tot + 1e-20f);
                \\  }
                \\  // `scale` is a 0-dim array, which MLX binds as `const constant
                \\  // float&` — a reference, not a subscriptable pointer.
                \\  w = w * scale;
            else
                // `sum` over the K probabilities lands back in the output dtype
                // before the divide, exactly as mlx_sum_axis + mlx_divide do.
                \\  w = w / MR_RND(tot, TOUT_DT);
            ,
            if (gate)
                // MLX folds the per-simdgroup sums with a second simd_sum over 16 lanes, zeros past the last.
                \\threadgroup_barrier(mem_flags::mem_threadgroup);
                \\if (tid < 16) {
                \\  float gt = (tid < GSG) ? gp[tid] : 0.0f;
                \\  gt = simd_sum(gt);
                \\  if (tid == 0) glogit[row] = TOUT(gt);
                \\}
            else
                "",
        });
    }
    pub const ROUTER_SOURCES = [4][:0]const u8{ moeRouterSource(.softmax), moeRouterSource(.sigmoid_bias), moeRouterSource(.sigmoid_bias_grouped), moeRouterSource(.softmax_gate) };
};

// ── src/moe_stream_compute.zig ──
pub const stream_compute = struct {
    pub const EXPERT_PICK_SOURCE =
        \\uint t = thread_position_in_threadgroup.x;
        \\uint T = threads_per_threadgroup.x;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\threadgroup bool taken[1024];
        \\threadgroup int sel[32];
        \\threadgroup int order[32];
        \\threadgroup int nmiss;
        \\threadgroup float red_v[32];
        \\threadgroup int red_i[32];
        \\for (uint e = t; e < uint(E); e += T) taken[e] = false;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (t == 0) {
        \\  int n = 0;
        \\  for (int p = 0; p < K; ++p) {
        \\    int e = ids[p];
        \\    sel[p] = e;
        \\    taken[e] = true;
        \\    if (map[e] >= 0) continue;
        \\    int at = n;
        \\    while (at > 0 && logits[ids[order[at - 1]]] < logits[e]) { order[at] = order[at - 1]; at -= 1; }
        \\    order[at] = p;
        \\    n += 1;
        \\  }
        \\  nmiss = n;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float g = gap[0];
        \\for (int i = 0; i < nmiss; ++i) {
        \\  int pos = order[i];
        \\  int missed = sel[pos];
        \\  if (int(starved[missed]) >= LIMIT) continue;
        \\  float lm = logits[missed];
        \\  float best_v = -INFINITY;
        \\  int best_i = -1;
        \\  for (uint e = t; e < uint(E); e += T) {
        \\    if (taken[e] || map[e] < 0) continue;
        \\    float v = logits[e];
        \\    if (!(v - lm >= g) || !(v > best_v)) continue;
        \\    best_v = v;
        \\    best_i = int(e);
        \\  }
        \\  for (uint off = 16; off > 0; off >>= 1) {
        \\    float ov = simd_shuffle_down(best_v, off);
        \\    int oi = simd_shuffle_down(best_i, off);
        \\    if (lane + off < 32 && oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        \\  }
        \\  if (lane == 0) { red_v[sg] = best_v; red_i[sg] = best_i; }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (t == 0) {
        \\    float bv = -INFINITY;
        \\    int bi = -1;
        \\    for (uint s2 = 0; s2 < (T + 31) / 32; ++s2) {
        \\      int oi = red_i[s2];
        \\      float ov = red_v[s2];
        \\      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        \\    }
        \\    if (bi >= 0) { sel[pos] = bi; taken[bi] = true; }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\if (t < uint(K)) {
        \\  int e = sel[t];
        \\  picked[t] = e;
        \\  slots[t] = max(map[e], 0);
        \\}
    ;
};

// ── src/mtp.zig ──
pub const mtp = struct {
    pub const TOP32_ORDINAL_HEADER =
        \\inline uint sushi_top32_ordinal(float v) {
        \\    if (isnan(v))  { return 0xFFFFFFFFu; }
        \\    if (v == 0.0f) { return 0x80000000u; }
        \\    uint u = as_type<uint>(v);
        \\    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
        \\}
    ;
    pub const TOP32_PARTIAL_SRC =
        \\const uint REAL_COUNT = (uint)RC;
        \\constexpr uint TG_SIZE    = 256;
        \\constexpr uint STRIDE     = 64u * 256u;
        \\const uint PER_THREAD = (REAL_COUNT + STRIDE - 1u) / STRIDE;
        \\constexpr uint TOPK       = 32;
        \\constexpr uint SIMD_SIZE  = 32;
        \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
        \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
        \\#ifndef SUSHI_METALLIB
        \\static_assert(PB <= 32, "PB exceeds tk2-bitmask width");
        \\#endif
        \\
        \\uint tile = threadgroup_position_in_grid.x;
        \\uint tid  = thread_position_in_threadgroup.x;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg   = simdgroup_index_in_threadgroup;
        \\
        \\uint ord[32];
        \\uint idx[32];
        \\for (uint t = 0; t < PER_THREAD; ++t) { ord[t] = 0u; idx[t] = 0u; }
        \\uint n = 0;
        \\for (uint i = tile * TG_SIZE + tid; i < REAL_COUNT; i += STRIDE) {
        \\    ord[n] = sushi_top32_ordinal(float(logits[i]));
        \\    idx[n] = i;
        \\    n++;
        \\}
        \\
        \\threadgroup uint sc_ord[NSIMD * TOPK];
        \\threadgroup uint sc_idx[NSIMD * TOPK];
        \\
        \\uint taken = 0u;
        \\for (uint r = 0; r < TOPK; ++r) {
        \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
        \\    for (uint t = 0; t < PER_THREAD; ++t) {
        \\        if ((taken & (1u << t)) != 0u) { continue; }
        \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
        \\            bo = ord[t]; bi = idx[t]; bs = t;
        \\        }
        \\    }
        \\    uint mo = simd_max(bo);
        \\    uint mi = simd_max((bo == mo) ? bi : 0u);
        \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
        \\        taken |= (1u << bs);
        \\    }
        \\    if (lane == 0) {
        \\        sc_ord[sg * TOPK + r] = mo;
        \\        sc_idx[sg * TOPK + r] = mi;
        \\    }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\if (sg == 0) {
        \\    uint o2[PB];
        \\    uint i2[PB];
        \\    for (uint t = 0; t < PB; ++t) {
        \\        uint p = t * SIMD_SIZE + lane;
        \\        o2[t] = sc_ord[p];
        \\        i2[t] = sc_idx[p];
        \\    }
        \\    uint tk2 = 0u;
        \\    for (uint r = 0; r < TOPK; ++r) {
        \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
        \\        for (uint t = 0; t < PB; ++t) {
        \\            if ((tk2 & (1u << t)) != 0u) { continue; }
        \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
        \\                bo = o2[t]; bi = i2[t]; bs = t;
        \\            }
        \\        }
        \\        uint mo = simd_max(bo);
        \\        uint mi = simd_max((bo == mo) ? bi : 0u);
        \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
        \\            tk2 |= (1u << bs);
        \\        }
        \\        if (lane == 0) {
        \\            cand_ord[tile * TOPK + r] = mo;
        \\            cand_idx[tile * TOPK + r] = mi;
        \\        }
        \\    }
        \\}
    ;
    pub const TOP32_FINAL_SRC =
        \\constexpr uint TG_SIZE    = 256;
        \\constexpr uint PER_THREAD = 8;
        \\constexpr uint TOPK       = 32;
        \\constexpr uint SIMD_SIZE  = 32;
        \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
        \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
        \\
        \\uint tid  = thread_position_in_threadgroup.x;
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg   = simdgroup_index_in_threadgroup;
        \\
        \\uint ord[PER_THREAD];
        \\uint idx[PER_THREAD];
        \\for (uint t = 0; t < PER_THREAD; ++t) {
        \\    uint p = t * TG_SIZE + tid;
        \\    ord[t] = cand_ord[p];
        \\    idx[t] = cand_idx[p];
        \\}
        \\
        \\threadgroup uint sc_ord[NSIMD * TOPK];
        \\threadgroup uint sc_idx[NSIMD * TOPK];
        \\
        \\uint taken = 0u;
        \\for (uint r = 0; r < TOPK; ++r) {
        \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
        \\    for (uint t = 0; t < PER_THREAD; ++t) {
        \\        if ((taken & (1u << t)) != 0u) { continue; }
        \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
        \\            bo = ord[t]; bi = idx[t]; bs = t;
        \\        }
        \\    }
        \\    uint mo = simd_max(bo);
        \\    uint mi = simd_max((bo == mo) ? bi : 0u);
        \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
        \\        taken |= (1u << bs);
        \\    }
        \\    if (lane == 0) {
        \\        sc_ord[sg * TOPK + r] = mo;
        \\        sc_idx[sg * TOPK + r] = mi;
        \\    }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\if (sg == 0) {
        \\    uint o2[PB];
        \\    uint i2[PB];
        \\    for (uint t = 0; t < PB; ++t) {
        \\        uint p = t * SIMD_SIZE + lane;
        \\        o2[t] = sc_ord[p];
        \\        i2[t] = sc_idx[p];
        \\    }
        \\    uint tk2 = 0u;
        \\    for (uint r = 0; r < TOPK; ++r) {
        \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
        \\        for (uint t = 0; t < PB; ++t) {
        \\            if ((tk2 & (1u << t)) != 0u) { continue; }
        \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
        \\                bo = o2[t]; bi = i2[t]; bs = t;
        \\            }
        \\        }
        \\        uint mo = simd_max(bo);
        \\        uint mi = simd_max((bo == mo) ? bi : 0u);
        \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
        \\            tk2 |= (1u << bs);
        \\        }
        \\        if (lane == 0) { token_ids[TOPK - 1u - r] = mi; }
        \\    }
        \\}
    ;
};

// ── src/mtp_dense_rows.zig ──
pub const mtp_dense = struct {
    pub const ROUTER_SOURCE =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint rows = uint(x_shape[0]);
        \\const int K = x_shape[1];
        \\const int N = w_shape[1];
        \\const uint row0 = threadgroup_position_in_grid.y * 4u;
        \\const uint nr = min(4u, rows - row0);
        \\const uint out_row = threadgroup_position_in_grid.x * 16u + sg * 4u;
        \\const int nblocks = K / 128;
        \\const size_t x_s0 = size_t(x_strides[0]);
        \\const size_t x_s1 = size_t(x_strides[1]);
        \\const bool x_unit = (x_s1 == 1u) && ((x_s0 & 3u) == 0u) && ((ulong(x) & 7u) == 0u);
        \\int bn = int(lane) * 4;
        \\if (nr == 1u) {
        \\  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        \\  const device bfloat* xr0 = x + size_t(row0) * x_s0;
        \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
        \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
        \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
        \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
        \\  for (int block = 0; block < nblocks; ++block) {
        \\    float4 v;
        \\    if (x_unit) {
        \\      const vec<bfloat, 4> x4 = *((const device vec<bfloat, 4>*)(xr0 + bn));
        \\      v = float4(float(x4.x), float(x4.y), float(x4.z), float(x4.w));
        \\    } else {
        \\      v = float4(float(xr0[size_t(bn + 0) * x_s1]), float(xr0[size_t(bn + 1) * x_s1]),
        \\                 float(xr0[size_t(bn + 2) * x_s1]), float(xr0[size_t(bn + 3) * x_s1]));
        \\    }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
        \\      a0 += float(w4.x) * v.x; a0 += float(w4.y) * v.y; a0 += float(w4.z) * v.z; a0 += float(w4.w) * v.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
        \\      a1 += float(w4.x) * v.x; a1 += float(w4.y) * v.y; a1 += float(w4.z) * v.z; a1 += float(w4.w) * v.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
        \\      a2 += float(w4.x) * v.x; a2 += float(w4.y) * v.y; a2 += float(w4.z) * v.z; a2 += float(w4.w) * v.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
        \\      a3 += float(w4.x) * v.x; a3 += float(w4.y) * v.y; a3 += float(w4.z) * v.z; a3 += float(w4.w) * v.w; }
        \\    bn += 128;
        \\  }
        \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
        \\    a0 += simd_shuffle_down(a0, offset);
        \\    a1 += simd_shuffle_down(a1, offset);
        \\    a2 += simd_shuffle_down(a2, offset);
        \\    a3 += simd_shuffle_down(a3, offset);
        \\  }
        \\  if (lane == 0) {
        \\    device bfloat* y0 = y + size_t(row0) * size_t(N) + size_t(out_row);
        \\    y0[0] = bfloat(a0); y0[1] = bfloat(a1); y0[2] = bfloat(a2); y0[3] = bfloat(a3);
        \\  }
        \\} else {
        \\  const uint rr0 = row0;
        \\  const uint rr1 = min(row0 + 1u, rows - 1u);
        \\  const uint rr2 = min(row0 + 2u, rows - 1u);
        \\  const uint rr3 = min(row0 + 3u, rows - 1u);
        \\  const device bfloat* xr0 = x + size_t(rr0) * x_s0;
        \\  const device bfloat* xr1 = x + size_t(rr1) * x_s0;
        \\  const device bfloat* xr2 = x + size_t(rr2) * x_s0;
        \\  const device bfloat* xr3 = x + size_t(rr3) * x_s0;
        \\  const device bfloat* wr0 = w + size_t(out_row + 0u) * size_t(K);
        \\  const device bfloat* wr1 = w + size_t(out_row + 1u) * size_t(K);
        \\  const device bfloat* wr2 = w + size_t(out_row + 2u) * size_t(K);
        \\  const device bfloat* wr3 = w + size_t(out_row + 3u) * size_t(K);
        \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        \\  for (int block = 0; block < nblocks; ++block) {
        \\    float4 v0, v1, v2, v3;
        \\    if (x_unit) {
        \\      const vec<bfloat, 4> x0 = *((const device vec<bfloat, 4>*)(xr0 + bn));
        \\      const vec<bfloat, 4> x1 = *((const device vec<bfloat, 4>*)(xr1 + bn));
        \\      const vec<bfloat, 4> x2 = *((const device vec<bfloat, 4>*)(xr2 + bn));
        \\      const vec<bfloat, 4> x3 = *((const device vec<bfloat, 4>*)(xr3 + bn));
        \\      v0 = float4(float(x0.x), float(x0.y), float(x0.z), float(x0.w));
        \\      v1 = float4(float(x1.x), float(x1.y), float(x1.z), float(x1.w));
        \\      v2 = float4(float(x2.x), float(x2.y), float(x2.z), float(x2.w));
        \\      v3 = float4(float(x3.x), float(x3.y), float(x3.z), float(x3.w));
        \\    } else {
        \\      v0 = float4(float(xr0[size_t(bn+0)*x_s1]), float(xr0[size_t(bn+1)*x_s1]), float(xr0[size_t(bn+2)*x_s1]), float(xr0[size_t(bn+3)*x_s1]));
        \\      v1 = float4(float(xr1[size_t(bn+0)*x_s1]), float(xr1[size_t(bn+1)*x_s1]), float(xr1[size_t(bn+2)*x_s1]), float(xr1[size_t(bn+3)*x_s1]));
        \\      v2 = float4(float(xr2[size_t(bn+0)*x_s1]), float(xr2[size_t(bn+1)*x_s1]), float(xr2[size_t(bn+2)*x_s1]), float(xr2[size_t(bn+3)*x_s1]));
        \\      v3 = float4(float(xr3[size_t(bn+0)*x_s1]), float(xr3[size_t(bn+1)*x_s1]), float(xr3[size_t(bn+2)*x_s1]), float(xr3[size_t(bn+3)*x_s1]));
        \\    }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr0 + bn));
        \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
        \\      acc0.x += wx * v0.x; acc0.x += wy * v0.y; acc0.x += wz * v0.z; acc0.x += ww * v0.w;
        \\      acc1.x += wx * v1.x; acc1.x += wy * v1.y; acc1.x += wz * v1.z; acc1.x += ww * v1.w;
        \\      acc2.x += wx * v2.x; acc2.x += wy * v2.y; acc2.x += wz * v2.z; acc2.x += ww * v2.w;
        \\      acc3.x += wx * v3.x; acc3.x += wy * v3.y; acc3.x += wz * v3.z; acc3.x += ww * v3.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr1 + bn));
        \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
        \\      acc0.y += wx * v0.x; acc0.y += wy * v0.y; acc0.y += wz * v0.z; acc0.y += ww * v0.w;
        \\      acc1.y += wx * v1.x; acc1.y += wy * v1.y; acc1.y += wz * v1.z; acc1.y += ww * v1.w;
        \\      acc2.y += wx * v2.x; acc2.y += wy * v2.y; acc2.y += wz * v2.z; acc2.y += ww * v2.w;
        \\      acc3.y += wx * v3.x; acc3.y += wy * v3.y; acc3.y += wz * v3.z; acc3.y += ww * v3.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr2 + bn));
        \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
        \\      acc0.z += wx * v0.x; acc0.z += wy * v0.y; acc0.z += wz * v0.z; acc0.z += ww * v0.w;
        \\      acc1.z += wx * v1.x; acc1.z += wy * v1.y; acc1.z += wz * v1.z; acc1.z += ww * v1.w;
        \\      acc2.z += wx * v2.x; acc2.z += wy * v2.y; acc2.z += wz * v2.z; acc2.z += ww * v2.w;
        \\      acc3.z += wx * v3.x; acc3.z += wy * v3.y; acc3.z += wz * v3.z; acc3.z += ww * v3.w; }
        \\    { const vec<bfloat, 4> w4 = *((const device vec<bfloat, 4>*)(wr3 + bn));
        \\      const float wx = float(w4.x), wy = float(w4.y), wz = float(w4.z), ww = float(w4.w);
        \\      acc0.w += wx * v0.x; acc0.w += wy * v0.y; acc0.w += wz * v0.z; acc0.w += ww * v0.w;
        \\      acc1.w += wx * v1.x; acc1.w += wy * v1.y; acc1.w += wz * v1.z; acc1.w += ww * v1.w;
        \\      acc2.w += wx * v2.x; acc2.w += wy * v2.y; acc2.w += wz * v2.z; acc2.w += ww * v2.w;
        \\      acc3.w += wx * v3.x; acc3.w += wy * v3.y; acc3.w += wz * v3.z; acc3.w += ww * v3.w; }
        \\    bn += 128;
        \\  }
        \\  for (ushort offset = 16; offset >= 1; offset >>= 1) {
        \\    acc0 += simd_shuffle_down(acc0, offset);
        \\    acc1 += simd_shuffle_down(acc1, offset);
        \\    acc2 += simd_shuffle_down(acc2, offset);
        \\    acc3 += simd_shuffle_down(acc3, offset);
        \\  }
        \\  if (lane == 0) {
        \\    device bfloat* y0 = y + size_t(row0 + 0u) * size_t(N) + size_t(out_row);
        \\    y0[0] = bfloat(acc0.x); y0[1] = bfloat(acc0.y); y0[2] = bfloat(acc0.z); y0[3] = bfloat(acc0.w);
        \\    if (nr > 1u) {
        \\      device bfloat* y1 = y + size_t(row0 + 1u) * size_t(N) + size_t(out_row);
        \\      y1[0] = bfloat(acc1.x); y1[1] = bfloat(acc1.y); y1[2] = bfloat(acc1.z); y1[3] = bfloat(acc1.w);
        \\    }
        \\    if (nr > 2u) {
        \\      device bfloat* y2 = y + size_t(row0 + 2u) * size_t(N) + size_t(out_row);
        \\      y2[0] = bfloat(acc2.x); y2[1] = bfloat(acc2.y); y2[2] = bfloat(acc2.z); y2[3] = bfloat(acc2.w);
        \\    }
        \\    if (nr > 3u) {
        \\      device bfloat* y3 = y + size_t(row0 + 3u) * size_t(N) + size_t(out_row);
        \\      y3[0] = bfloat(acc3.x); y3[1] = bfloat(acc3.y); y3[2] = bfloat(acc3.z); y3[3] = bfloat(acc3.w);
        \\    }
        \\  }
        \\}
    ;
    pub const GATE_SOURCE =
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint row = threadgroup_position_in_grid.y;
        \\const int K = x_shape[1];
        \\const int start = int(sg * 32) * 32 + int(lane) * 8;
        \\float4 c = 0.0f;
        \\for (int i = 0; i < 32; i += 8) {
        \\  const int idx = start + i * 32;
        \\  if (idx + 8 <= K) {
        \\    for (int j = 0; j < 8; j += 4) {
        \\      float4 a, b;
        \\      for (int t = 0; t < 4; ++t) {
        \\        a[t] = float(x[row * x_strides[0] + (idx + j + t) * x_strides[1]]);
        \\        b[t] = float(w[idx + j + t]);
        \\      }
        \\      c += a * b;
        \\    }
        \\  }
        \\}
        \\threadgroup float smem[16];
        \\float value = c[0] + c[1] + c[2] + c[3];
        \\value = simd_sum(value);
        \\if (lane == 0) smem[sg] = value;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (tid < 16) {
        \\  value = simd_sum(smem[tid]);
        \\  if (tid == 0) y[row] = bfloat(value);
        \\}
    ;
};

// ── src/mtp_qmv.zig ──
pub const mtp_qmv = struct {
    pub const SOURCE =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint vec0 = threadgroup_position_in_grid.x * NV;
        \\const uint out_row = threadgroup_position_in_grid.y * (2u * RPS) + sg * RPS;
        \\const int K = int(K_size);
        \\const int N = int(N_size);
        \\const int VPT = FAST ? 8 : 4;
        \\const int BLOCK = VPT * 32;
        \\const int groups = K / GS;
        \\const device uchar* ws = (const device uchar*)w + size_t(out_row) * K + lane * VPT;
        \\const device T* sp = sc + size_t(out_row) * groups + lane / (GS / VPT);
        \\const device T* bp = bi + size_t(out_row) * groups + lane / (GS / VPT);
        \\#ifdef SUSHI_METALLIB
        \\constexpr int NV_CAP = 4;
        \\constexpr int RPS_CAP = 4;
        \\#else
        \\constexpr int NV_CAP = NV;
        \\constexpr int RPS_CAP = RPS;
        \\#endif
        \\float result[NV_CAP][RPS_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV_CAP; ++v) {
        \\  if (v >= NV) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int row = 0; row < RPS_CAP; ++row) { if (row >= RPS) break; result[v][row] = 0.0f; }
        \\}
        \\for (int k = 0; k < K; k += BLOCK) {
        \\  // Packed affine8 K is a multiple of four, so a tail lane owns four values or none.
        \\  if (!FAST && k + int(lane) * VPT >= K) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < NV_CAP; ++v) {
        \\    if (v >= NV) break;
        \\    const device T* xp = x + size_t(min(vec0 + uint(v), uint(M - 1))) * K + lane * VPT + k;
        \\    const float4 lo = float4(*reinterpret_cast<const device metal::vec<T, 4>*>(xp));
        \\    const float4 hi = FAST ? float4(*reinterpret_cast<const device metal::vec<T, 4>*>(xp + 4)) : float4(0);
        \\    float sum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) sum += lo[i];
        \\    if (FAST) {
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) sum += hi[i];
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int row = 0; row < RPS_CAP; ++row) {
        \\      if (row >= RPS) break;
        \\      const device uchar4* q = reinterpret_cast<const device uchar4*>(ws + size_t(row) * K);
        \\      float accum = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) accum += lo[i] * q[0][i];
        \\      if (FAST) {
        \\        #pragma clang loop unroll(full)
        \\        for (int i = 0; i < 4; ++i) accum += hi[i] * q[1][i];
        \\      }
        \\      result[v][row] += float(sp[row * groups]) * accum + sum * float(bp[row * groups]);
        \\    }
        \\  }
        \\  ws += BLOCK;
        \\  sp += BLOCK / GS;
        \\  bp += BLOCK / GS;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < NV_CAP; ++v) {
        \\  if (v >= NV) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int row = 0; row < RPS_CAP; ++row) {
        \\    if (row >= RPS) break;
        \\    const float value = simd_sum(result[v][row]);
        \\    if (lane == 0 && vec0 + uint(v) < uint(M)) y[size_t(vec0 + uint(v)) * N + out_row + row] = T(value);
        \\  }
        \\}
    ;
    pub const STREAM_SOURCE =
        \\const int lane = int(thread_index_in_simdgroup);
        \\const int sgi = int(simdgroup_index_in_threadgroup);
        \\const int output0 = (int(threadgroup_position_in_grid.x) * (SPLIT ? SG / 2 : SG) + (SPLIT ? sgi / 2 : sgi)) * O;
        \\const int row0 = SPLIT ? (sgi % 2) * MT : 0;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int O_CAP = 4;
        \\constexpr int MT_CAP = 7;
        \\#else
        \\constexpr int O_CAP = O;
        \\constexpr int MT_CAP = MT;
        \\#endif
        \\float result[MT_CAP][O_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int m = 0; m < MT_CAP; ++m) {
        \\  if (m >= MT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int o = 0; o < O_CAP; ++o) { if (o >= O) break; result[m][o] = 0.0f; }
        \\}
        \\for (int k = 0; k < K; k += 256) {
        \\  #pragma clang loop unroll(full)
        \\  for (int m = 0; m < MT_CAP; ++m) {
        \\    if (m >= MT) break;
        \\    if (row0 + m >= M) break;
        \\    const device bfloat16_t* xp = x + size_t(row0 + m) * K + k + lane * 8;
        \\    const uint4 raw = *reinterpret_cast<const device uint4*>(xp);
        \\    const metal::vec<bfloat16_t, 4> v0 = as_type<metal::vec<bfloat16_t, 4>>(raw.xy);
        \\    const metal::vec<bfloat16_t, 4> v1 = as_type<metal::vec<bfloat16_t, 4>>(raw.zw);
        \\    float xt[8];
        \\    float sum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) { const float x0 = v0[i]; sum += x0; xt[i] = x0; }
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) { const float x1 = v1[i]; sum += x1; xt[4 + i] = x1; }
        \\    #pragma clang loop unroll(full)
        \\    for (int o = 0; o < O_CAP; ++o) {
        \\      if (o >= O) break;
        \\      const device uchar4* q = reinterpret_cast<const device uchar4*>(w) + (size_t(output0 + o) * K + k + lane * 8) / 4;
        \\      const int group = (output0 + o) * (K / GS) + (k + lane * 8) / GS;
        \\      float accum = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) accum += xt[i] * float(q[0][i]);
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) accum += xt[4 + i] * float(q[1][i]);
        \\      result[m][o] += float(scales[group]) * accum + sum * float(biases[group]);
        \\    }
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int m = 0; m < MT_CAP; ++m) {
        \\  if (m >= MT) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int o = 0; o < O_CAP; ++o) {
        \\    if (o >= O) break;
        \\    const float value = simd_sum(result[m][o]);
        \\    if (lane == 0 && row0 + m < M) y[(row0 + m) * N + output0 + o] = bfloat16_t(value);
        \\  }
        \\}
    ;
    pub const F32_GEMV_ROWS_SOURCE =
        \\constexpr int BN = 8;
        \\constexpr int SN = 32;
        \\constexpr int TM = 4;
        \\constexpr int TN = 4;
        \\constexpr int blockM = TM;
        \\constexpr int blockN = BN * SN * TN;
        \\const int thrN = int(thread_index_in_simdgroup);
        \\const int sgN = int(simdgroup_index_in_threadgroup) % BN;
        \\const int simdN = SN * sgN;
        \\const int K = int(K_size);
        \\const int N = int(N_size);
        \\const uint row = threadgroup_position_in_grid.z;
        \\threadgroup float tgp_memory[BN * (blockM + TM)];
        \\float result[TM] = {0};
        \\float inter[TN];
        \\float v_coeff[TN];
        \\int bn = (simdN + thrN) * TN;
        \\const int out_row = int(threadgroup_position_in_grid.x) * blockM;
        \\const device float* mat = w + size_t(out_row) * K;
        \\const device float* in_vec = x + size_t(row) * K;
        \\for (int i = 0; i < K / blockN; ++i) {
        \\  for (int tn = 0; tn < TN; tn++) v_coeff[tn] = in_vec[bn + tn];
        \\  int mat_offset = 0;
        \\  for (int tm = 0; tm < TM; tm++) {
        \\    for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
        \\    for (int tn = 0; tn < TN; tn++) result[tm] += inter[tn] * v_coeff[tn];
        \\    mat_offset += K;
        \\  }
        \\  bn += blockN;
        \\}
        \\for (int tm = 0; tm < TM; tm++) {
        \\  for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
        \\}
        \\threadgroup float* tgp_results = tgp_memory + sgN * (blockM + TM);
        \\if (thrN == 0) {
        \\  for (int tm = 0; tm < TM; tm++) tgp_results[tm] = result[tm];
        \\  threadgroup_barrier(mem_flags::mem_none);
        \\  if (sgN == 0) {
        \\    for (int sgn = 1; sgn < BN; sgn++) {
        \\      for (int tm = 0; tm < TM; tm++) result[tm] += tgp_results[sgn * (blockM + TM) + tm];
        \\    }
        \\  }
        \\}
        \\if (simdN == 0 && thrN == 0) {
        \\  for (int tm = 0; tm < TM; tm++) y[size_t(row) * N + out_row + tm] = result[tm];
        \\}
    ;
};

// ── src/sampler_draw.zig ──
pub const sampler = struct {
    pub const HEADER = metal_keys.HEADER ++
        \\static inline uint sushi_draw_key(float x) { return sushi_float_key(x); }
        \\static inline float sushi_draw_unkey(uint k) {
        \\  return as_type<float>((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
        \\}
        \\static inline float sushi_draw_val(float x) { return x == x ? metal::min(x, FLT_MAX) : -INFINITY; }
        \\static inline uint sushi_draw_mix(uint h) {
        \\  h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
        \\  return h;
        \\}
        \\static inline float sushi_draw_gumbel(uint id, uint k0, uint k1) {
        \\  const uint h = sushi_draw_mix(sushi_draw_mix(id * 0x9E3779B1u + k0) + k1);
        \\  // 23 bits: the half step is then exact in a float, so u is inside (0, 1) and the noise is finite.
        \\  const float u = (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
        \\  return -metal::precise::log(-metal::precise::log(u));
        \\}
        \\static inline float sushi_draw_unif(uint k0, uint k1) {
        \\  const uint h = sushi_draw_mix(sushi_draw_mix(k0) + k1);
        \\  return (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
        \\}
        \\static inline float sushi_filter_prob(float raw_logit, uint id, float inv_t, float m, float inv_z, uint last_k, uint last_i) {
        \\  if (!(m > -INFINITY)) return (id == last_i) ? 1.0f : 0.0f;
        \\  const float v = sushi_draw_val(raw_logit * inv_t);
        \\  if (!(v > -INFINITY)) return 0.0f;
        \\  const uint k = sushi_draw_key(v);
        \\  if (k > last_k || (k == last_k && id <= last_i)) {
        \\    return metal::precise::exp(v - m) * inv_z;
        \\  }
        \\  return 0.0f;
        \\}
        \\// Whole nats below the row's top value, the last bin taking everything from 31 down.
        \\static inline uint sushi_draw_bin(float m, float v) { return uint(metal::min(m - v, 31.0f)); }
        \\// Vector indexing lowers to AIR extract/insert operations instead of private array allocas.
        \\typedef uint sushi_draw_counts __attribute__((ext_vector_type(32)));
        \\typedef float sushi_draw_masses __attribute__((ext_vector_type(32)));
        \\// Keep every id in the retired histogram. Cache keys and masses for the common short
        \\// lists only. Longer lists reload the same logits without changing rank or sum order.
        \\#define SD_CACHE 440u
        \\#define SD_APPEND(id) do { \
        \\  ci2[at] = (id); \
        \\  if (at < SD_CACHE) { ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); } \
        \\  ++at; \
        \\} while (false)
        \\#define SD_LOGIT(id) sushi_draw_val(float(row_x[id]) * inv_t)
        \\#define SD_KEY(q, id) ((q) < SD_CACHE ? ck[q] : sushi_draw_key(SD_LOGIT(id)))
        \\#define SD_MASS(q, id) ((q) < SD_CACHE ? ce2[q] : metal::precise::exp(SD_LOGIT(id) - m))
        \\#define SD_CAP uint(TG)
        \\#define SD_VAL(j) sushi_draw_val(float(x[j]) * inv_t)
        \\#define SD_INK ((!do_k) || k > kth || (k == kth && (base_k + ko++) < tk))
        \\#define SD_BARRIER threadgroup_barrier(metal::mem_flags::mem_threadgroup)
        \\#define SD_SHIFT(r) ((r) < 6u ? 27u - 5u * (r) : 0u)
        \\#define SD_BINS(r) ((r) < 6u ? 32u : 4u)
        \\#define SD_UP(r) ((r) < 6u ? 32u - 5u * (r) : 2u)
        \\static inline void sushi_neumaier_add(thread float& sum, thread float& comp, float x) {
        \\  const float t = sum + x;
        \\  comp += (metal::fabs(sum) >= metal::fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
        \\  sum = t;
        \\}
        \\static inline void sushi_neumaier_simd(thread float& sum, thread float& comp) {
        \\  for (uint off = 16u; off > 0u; off >>= 1u) {
        \\    const float os = metal::simd_shuffle_down(sum, off);
        \\    const float oc = metal::simd_shuffle_down(comp, off);
        \\    sushi_neumaier_add(sum, comp, os);
        \\    sushi_neumaier_add(sum, comp, oc);
        \\  }
        \\}
        \\#define SD_FOREACH_V4(ptr_, V_, start_, step_, v4_, var_v, var_id, body_) do { \
        \\  if (v4_) { \
        \\    for (uint j_ = (start_) * 4u; j_ + 3u < uint(V_); j_ += (step_) * 4u) { \
        \\      const vec<T, 4> q_ = *(const device vec<T, 4>*)((ptr_) + j_); \
        \\      for (uint c_ = 0u; c_ < 4u; ++c_) { const uint var_id = j_ + c_; (void)var_id; const float var_v = sushi_draw_val(float(q_[c_]) * inv_t); body_ } \
        \\    } \
        \\    for (uint j_ = (uint(V_) & ~3u) + (start_); j_ < uint(V_); j_ += (step_)) { \
        \\      const uint var_id = j_; (void)var_id; const float var_v = sushi_draw_val(float((ptr_)[j_]) * inv_t); body_ \
        \\    } \
        \\  } else { \
        \\    for (uint j_ = (start_); j_ < uint(V_); j_ += (step_)) { \
        \\      const uint var_id = j_; (void)var_id; const float var_v = sushi_draw_val(float((ptr_)[j_]) * inv_t); body_ \
        \\    } \
        \\  } \
        \\} while (false)
        \\#define SD_BASE(out, expr, with_ink) { uint c_ = 0u; uint ko = 0u; for (uint j = 0u; j < n; ++j) { const uint k = sushi_draw_key(SD_VAL(j)); const bool ink = with_ink && SD_INK; c_ += (expr) ? 1u : 0u; } \
        \\  const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
        \\  uint b_ = pre_; for (uint g = 0u; g < sg; ++g) b_ += pu[g][32]; out = b_; SD_BARRIER; }
        \\// Fallback when every scaled value is -inf/NaN: highest raw finite logit (low-id tie),
        \\// else lowest non-`-inf` id (so suppressed `-inf` id 0 is not chosen over an unsuppressed token), else 0.
        \\#define SD_FALLBACK(out_id, ptr) do { \
        \\  float rb_ = -INFINITY; \
        \\  uint rfi_ = 0xFFFFFFFFu, rni_ = 0xFFFFFFFFu; \
        \\  for (uint j_ = 0u; j_ < uint(V); ++j_) { \
        \\    const float raw_ = float((ptr)[j_]); \
        \\    if (raw_ == raw_) { \
        \\      if (raw_ > -INFINITY && (rfi_ == 0xFFFFFFFFu || raw_ > rb_)) { rb_ = raw_; rfi_ = j_; } \
        \\    } else if (rni_ == 0xFFFFFFFFu) { rni_ = j_; } \
        \\  } \
        \\  (out_id) = (rfi_ != 0xFFFFFFFFu) ? rfi_ : ((rni_ != 0xFFFFFFFFu) ? rni_ : 0u); \
        \\} while (false)
        \\// Shared rejected-row residual Gumbel-max scan with deferred P_r fallback when residual mass is empty.
        \\#define SD_REJECT_RESIDUAL_AND_FALLBACK(v_row_, d_row_, v4v_, v4d_, m_p_, iz_p_, lk_p_, li_p_, m_q_, iz_q_, lk_q_, li_q_) do { \
        \\  float best_r_ = -INFINITY; uint bi_r_ = 0xFFFFFFFFu; \
        \\  if ((v4v_) && (v4d_)) { \
        \\    for (uint j_ = tid * 4u; j_ + 3u < uint(V); j_ += uint(TG) * 4u) { \
        \\      const vec<T, 4> qv_ = *(const device vec<T, 4>*)((v_row_) + j_); \
        \\      const vec<T, 4> qd_ = *(const device vec<T, 4>*)((d_row_) + j_); \
        \\      for (uint c_ = 0u; c_ < 4u; ++c_) { \
        \\        const float p_i_ = sushi_filter_prob(float(qv_[c_]), j_ + c_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\        if (p_i_ > 0.0f) { \
        \\          const float q_i_ = sushi_filter_prob(float(qd_[c_]), j_ + c_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
        \\          const float w_ = p_i_ - q_i_; \
        \\          if (w_ > 0.0f) { \
        \\            const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_ + c_, rk0, rk1); \
        \\            if (sr_ > best_r_ || (sr_ == best_r_ && (j_ + c_) < bi_r_)) { best_r_ = sr_; bi_r_ = j_ + c_; } \
        \\          } \
        \\        } \
        \\      } \
        \\    } \
        \\    for (uint j_ = (uint(V) & ~3u) + tid; j_ < uint(V); j_ += uint(TG)) { \
        \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\      if (p_i_ > 0.0f) { \
        \\        const float q_i_ = sushi_filter_prob(float((d_row_)[j_]), j_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
        \\        const float w_ = p_i_ - q_i_; \
        \\        if (w_ > 0.0f) { \
        \\          const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_, rk0, rk1); \
        \\          if (sr_ > best_r_ || (sr_ == best_r_ && j_ < bi_r_)) { best_r_ = sr_; bi_r_ = j_; } \
        \\        } \
        \\      } \
        \\    } \
        \\  } else { \
        \\    for (uint j_ = tid; j_ < uint(V); j_ += uint(TG)) { \
        \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\      if (p_i_ > 0.0f) { \
        \\        const float q_i_ = sushi_filter_prob(float((d_row_)[j_]), j_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
        \\        const float w_ = p_i_ - q_i_; \
        \\        if (w_ > 0.0f) { \
        \\          const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_, rk0, rk1); \
        \\          if (sr_ > best_r_ || (sr_ == best_r_ && j_ < bi_r_)) { best_r_ = sr_; bi_r_ = j_; } \
        \\        } \
        \\      } \
        \\    } \
        \\  } \
        \\  const float sbr_ = metal::simd_max(best_r_); \
        \\  const uint cand_r_ = metal::simd_min(best_r_ == sbr_ ? bi_r_ : 0xFFFFFFFFu); \
        \\  threadgroup uint* pu_r_ = (threadgroup uint*)psr; \
        \\  if (lane == 0u) { pf[sg][32] = sbr_; pu_r_[sg] = cand_r_; } \
        \\  SD_BARRIER; \
        \\  uint fir_ = 0xFFFFFFFFu; \
        \\  if (sg == 0u && lane == 0u) { \
        \\    float fbr_ = -INFINITY; \
        \\    for (uint g_ = 0u; g_ < NSG; ++g_) { \
        \\      const float sr_ = pf[g_][32]; const uint cr_ = pu_r_[g_]; \
        \\      if (cr_ != 0xFFFFFFFFu && (fir_ == 0xFFFFFFFFu || sr_ > fbr_ || (sr_ == fbr_ && cr_ < fir_))) { fbr_ = sr_; fir_ = cr_; } \
        \\    } \
        \\    su[0] = fir_; \
        \\  } \
        \\  SD_BARRIER; \
        \\  fir_ = su[0]; \
        \\  if (fir_ != 0xFFFFFFFFu) { \
        \\    if (sg == 0u && lane == 0u) { out[row * 2u + 0u] = 0u; out[row * 2u + 1u] = fir_; } \
        \\    return; \
        \\  } \
        \\  float best_p_ = -INFINITY; uint bi_p_ = 0xFFFFFFFFu; \
        \\  if (v4v_) { \
        \\    for (uint j_ = tid * 4u; j_ + 3u < uint(V); j_ += uint(TG) * 4u) { \
        \\      const vec<T, 4> qv_ = *(const device vec<T, 4>*)((v_row_) + j_); \
        \\      for (uint c_ = 0u; c_ < 4u; ++c_) { \
        \\        const float p_i_ = sushi_filter_prob(float(qv_[c_]), j_ + c_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\        if (p_i_ > 0.0f) { \
        \\          const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_ + c_, bk0, bk1); \
        \\          if (sp_ > best_p_ || (sp_ == best_p_ && (j_ + c_) < bi_p_)) { best_p_ = sp_; bi_p_ = j_ + c_; } \
        \\        } \
        \\      } \
        \\    } \
        \\    for (uint j_ = (uint(V) & ~3u) + tid; j_ < uint(V); j_ += uint(TG)) { \
        \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\      if (p_i_ > 0.0f) { \
        \\        const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_, bk0, bk1); \
        \\        if (sp_ > best_p_ || (sp_ == best_p_ && j_ < bi_p_)) { best_p_ = sp_; bi_p_ = j_; } \
        \\      } \
        \\    } \
        \\  } else { \
        \\    for (uint j_ = tid; j_ < uint(V); j_ += uint(TG)) { \
        \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
        \\      if (p_i_ > 0.0f) { \
        \\        const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_, bk0, bk1); \
        \\        if (sp_ > best_p_ || (sp_ == best_p_ && j_ < bi_p_)) { best_p_ = sp_; bi_p_ = j_; } \
        \\      } \
        \\    } \
        \\  } \
        \\  const float sbp_ = metal::simd_max(best_p_); \
        \\  const uint cand_p_ = metal::simd_min(best_p_ == sbp_ ? bi_p_ : 0xFFFFFFFFu); \
        \\  if (lane == 0u) { ps_z[sg] = sbp_; pi[sg] = cand_p_; } \
        \\  SD_BARRIER; \
        \\  if (sg == 0u && lane == 0u) { \
        \\    float fbp_ = -INFINITY; uint fip_ = 0xFFFFFFFFu; \
        \\    for (uint g_ = 0u; g_ < NSG; ++g_) { \
        \\      const float sp_ = ps_z[g_]; const uint cp_ = pi[g_]; \
        \\      if (cp_ != 0xFFFFFFFFu && (fip_ == 0xFFFFFFFFu || sp_ > fbp_ || (sp_ == fbp_ && cp_ < fip_))) { fbp_ = sp_; fip_ = cp_; } \
        \\    } \
        \\    out[row * 2u + 0u] = 0u; \
        \\    out[row * 2u + 1u] = (fip_ != 0xFFFFFFFFu) ? fip_ : (li_p_); \
        \\  } \
        \\} while (false)
    ;

    /// A threadgroup of `TG` threads, `TG / 32` simdgroups. One thread owns `STRIPE` consecutive ids, in simdgroup then lane
    /// order, so "lower id first" is "earlier thread first". A filtered row takes one of two routes to the same rule:
    /// - the shortlist: one walk counts the ids by whole nats below the row's top value, the bins from the top that hold
    ///   the top-k's count (or, by the bins' bounds, surely the nucleus's mass) are collected in id order, at most
    ///   `SD_CAP` (one a thread) ids, and every thread ranks one of them against the rest;
    /// - the descents, when the shortlist would not fit: a level (the top-k's last key, the nucleus's last key) is found
    ///   five key bits a round, every thread binning its ids of the live bucket.
    /// A barrier follows every shared write and every shared read.
    pub const SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint row = threadgroup_position_in_grid.x;
        \\const uint NSG = uint(TG) / 32u;
        \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
        \\const uint i0 = (sg * 32u + lane) * STRIPE;
        \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
        \\const uint tid = sg * 32u + lane;
        \\const device T* row_x = logits + size_t(row) * V;
        \\const bool v4 = ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\const device T* x = row_x + i0;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const uint top_k = uparams[0];
        \\const float lmp = fparams[2];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint key0 = keys[row * 2u], key1 = keys[row * 2u + 1u];
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[3];
        \\threadgroup float sf[2];
        \\threadgroup float psf[64];
        \\threadgroup uint* pi = (threadgroup uint*)psf;
        \\threadgroup float* ps_z = psf + 32u;
        \\threadgroup float psr[32];
        \\threadgroup float* ps_z2 = psr;
        \\threadgroup float ps_zc[32];
        \\threadgroup float ps_z2c[32];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[SD_CACHE];
        \\threadgroup float ce2[SD_CACHE];
        \\threadgroup float pfc[32][32];
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\
        \\// The row's top value, which only a filter reads.
        \\float m = -INFINITY;
        \\if (do_k || do_p || do_m) {
        \\  float s = -INFINITY;
        \\  if (v4) {
        \\    for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\      const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\      s = metal::max(s, sushi_draw_val(float(q.x) * inv_t));
        \\      s = metal::max(s, sushi_draw_val(float(q.y) * inv_t));
        \\      s = metal::max(s, sushi_draw_val(float(q.z) * inv_t));
        \\      s = metal::max(s, sushi_draw_val(float(q.w) * inv_t));
        \\    }
        \\    for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
        \\  } else {
        \\    for (uint j = tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
        \\  }
        \\  s = metal::simd_max(s);
        \\  if (lane == 0u) pf[sg][32] = s;
        \\  SD_BARRIER;
        \\  for (uint g = 0u; g < NSG; ++g) m = metal::max(m, pf[g][32]);
        \\  SD_BARRIER;
        \\}
        \\
        \\float best = -INFINITY;
        \\uint bi = 0xFFFFFFFFu;
        \\uint route = 0u;
        \\if (m > -INFINITY) {
        \\  sushi_draw_counts lc = {};
        \\  if (v4) {
        \\    for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\      const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.x) * inv_t))] += 1u;
        \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.y) * inv_t))] += 1u;
        \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.z) * inv_t))] += 1u;
        \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.w) * inv_t))] += 1u;
        \\    }
        \\    for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) lc[sushi_draw_bin(m, sushi_draw_val(float(row_x[j]) * inv_t))] += 1u;
        \\  } else {
        \\    for (uint j = tid; j < uint(V); j += uint(TG)) lc[sushi_draw_bin(m, sushi_draw_val(float(row_x[j]) * inv_t))] += 1u;
        \\  }
        \\  for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[sg][d] = c; }
        \\  SD_BARRIER;
        \\  if (sg == 0u) {
        \\    // Lane d holds bin d. Top-k cuts at the first bin down to which the count is the k. A nucleus cuts where the
        \\    // bins above surely hold its mass: an id of bin d weighs between e^-(d+1) and e^-d of the top one.
        \\    uint c = 0u;
        \\    for (uint g = 0u; g < NSG; ++g) c += pu[g][lane];
        \\    const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
        \\    const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
        \\    const float up = float(c) * metal::precise::exp(-float(lane));
        \\    const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
        \\    const float all = metal::simd_sum(up);
        \\    const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
        \\    const float p = metal::max(top_p, 1.17549435e-38f);
        \\    const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
        \\    const uint cut = metal::simd_min(enough ? lane : 0xFFu);
        \\    const uint total = metal::simd_sum(lane == cut ? cc : 0u);
        \\    if (lane == 0u) { su[0] = cut; su[1] = total; }
        \\  }
        \\  SD_BARRIER;
        \\  const uint cut = su[0];
        \\  const uint total = su[1];
        \\  route = (cut < 31u && total <= SD_CAP) ? 1u : 2u;
        \\  if (route == 1u) {
        \\    uint mine = 0u;
        \\    for (uint d = 0u; d <= cut; ++d) mine += lc[d];
        \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\    const uint tot = metal::simd_sum(mine);
        \\    if (lane == 0u) pu[sg][32] = tot;
        \\    SD_BARRIER;
        \\    uint at = pre;
        \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\    SD_BARRIER;
        \\    // The shortlist (order-independent: ties rank by ci2[q] < ci2[t] below), and for a nucleus alone the mass
        \\    // of every id left out of it.
        \\    float rest_s = 0.0f, rest_c = 0.0f;
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      if (sushi_draw_bin(m, v) <= cut) { SD_APPEND(id_); }
        \\      else if (!do_k) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
        \\    });
        \\    sushi_neumaier_simd(rest_s, rest_c);
        \\    if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
        \\    SD_BARRIER;
        \\    // Thread t ranks the shortlist's t-th id: how many come before it, and their mass.
        \\    const uint t = sg * 32u + lane;
        \\    const bool have = t < total;
        \\    const uint it = have ? ci2[t] : 0u;
        \\    const uint kt = have ? SD_KEY(t, it) : 0u;
        \\    uint rank = 0u;
        \\    uint tie_before = 0u;
        \\    float s_gt = 0.0f, s_gt_c = 0.0f;
        \\    if (have) for (uint q = 0u; q < total; ++q) {
        \\      const uint kq = SD_KEY(q, ci2[q]);
        \\      if (kq > kt) {
        \\        ++rank;
        \\        if (do_p) sushi_neumaier_add(s_gt, s_gt_c, SD_MASS(q, ci2[q]));
        \\      } else if (kq == kt && ci2[q] < it) {
        \\        ++rank;
        \\        if (do_p) ++tie_before;
        \\      }
        \\    }
        \\    const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
        \\    const bool ink = have && (!do_k || rank < top_k);
        \\    float zs = 0.0f;
        \\    if (do_p) {
        \\      float ss = ink ? SD_MASS(t, it) : 0.0f, sc = 0.0f;
        \\      sushi_neumaier_simd(ss, sc);
        \\      if (lane == 0u) { ps_z2[sg] = ss; ps_z2c[sg] = sc; }
        \\      SD_BARRIER;
        \\      float z_sum = 0.0f, z_comp = 0.0f;
        \\      for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z2c[g]);
        \\      }
        \\      if (!do_k) for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z[g]);
        \\        sushi_neumaier_add(z_sum, z_comp, ps_zc[g]);
        \\      }
        \\      zs = z_sum + z_comp;
        \\    } else { SD_BARRIER; }
        \\    if (ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
        \\      best = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
        \\      bi = it;
        \\    }
        \\  }
        \\}
        \\
        \\if (route != 1u) {
        \\  // Top-k: the key of the k-th value, how many ids sit above it, and how many of its ties the k takes.
        \\  uint kth = 0u, tk = 0u, base_k = 0u;
        \\  if (do_k) {
        \\    uint above = 0u;
        \\    for (uint r = 0u; r < 7u; ++r) {
        \\      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\      sushi_draw_counts bins = {};
        \\      if (v4) {
        \\        for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\          const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.x) * inv_t));
        \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.y) * inv_t));
        \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.z) * inv_t));
        \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.w) * inv_t));
        \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\        }
        \\        for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
        \\          const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
        \\          if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\        }
        \\      } else {
        \\        for (uint j = tid; j < uint(V); j += uint(TG)) {
        \\          const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
        \\          if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\        }
        \\      }
        \\      for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
        \\      SD_BARRIER;
        \\      if (sg == 0u) {
        \\        uint t = 0u;
        \\        if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
        \\        const uint exc = above + metal::simd_prefix_exclusive_sum(t);
        \\        const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
        \\        above = metal::simd_sum(lane == sel ? exc : 0u);
        \\        const uint eq = metal::simd_sum(lane == sel ? t : 0u);
        \\        if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
        \\      }
        \\      SD_BARRIER;
        \\      kth |= su[0] << shift;
        \\    }
        \\    tk = top_k - su[1];
        \\    if (tk < su[2]) SD_BASE(base_k, k == kth, false);
        \\  }
        \\
        \\  // Nucleus: the last key whose ids, with all above them, hold the threshold's mass; its ties are kept one by
        \\  // one while the mass above each stays under.
        \\  const bool nuc = do_p && m > -INFINITY;
        \\  uint tau = 0u, base_p = 0u;
        \\  float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
        \\  if (nuc) {
        \\    float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
        \\    for (uint r = 0u; r < 7u; ++r) {
        \\      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\      sushi_draw_masses bins = {};
        \\      sushi_draw_masses bins_c = {};
        \\      float zr_s = 0.0f, zr_c = 0.0f;
        \\      if (!do_k && v4) {
        \\        SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
        \\          const uint k = sushi_draw_key(v);
        \\          if (r == 0u || (k >> up) == (tau >> up)) {
        \\            const float e = metal::precise::exp(v - m);
        \\            const uint b_ = (k >> shift) & (nb - 1u);
        \\            float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\            sushi_neumaier_add(bs_, bc_, e);
        \\            bins[b_] = bs_; bins_c[b_] = bc_;
        \\            if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\          }
        \\        });
        \\      } else {
        \\        uint ko = 0u;
        \\        for (uint j = 0u; j < n; ++j) {
        \\          const float v = SD_VAL(j);
        \\          const uint k = sushi_draw_key(v);
        \\          const bool ink = SD_INK;
        \\          if (ink && (r == 0u || (k >> up) == (tau >> up))) {
        \\            const float e = metal::precise::exp(v - m);
        \\            const uint b_ = (k >> shift) & (nb - 1u);
        \\            float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\            sushi_neumaier_add(bs_, bc_, e);
        \\            bins[b_] = bs_; bins_c[b_] = bc_;
        \\            if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\          }
        \\        }
        \\      }
        \\      if (r == 0u) {
        \\        sushi_neumaier_simd(zr_s, zr_c);
        \\        if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
        \\      }
        \\      for (uint d = 0u; d < nb; ++d) {
        \\        float bs_ = bins[d], bc_ = bins_c[d];
        \\        sushi_neumaier_simd(bs_, bc_);
        \\        if (lane == 0u) { pf[sg][d] = bs_; pfc[sg][d] = bc_; }
        \\      }
        \\      SD_BARRIER;
        \\      if (sg == 0u) {
        \\        float t_s = 0.0f, t_c = 0.0f;
        \\        if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
        \\          sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
        \\          sushi_neumaier_add(t_s, t_c, pfc[g][nb - 1u - lane]);
        \\        }
        \\        if (r == 0u) {
        \\          if (lane == 0u) {
        \\            float zs = 0.0f, zc = 0.0f;
        \\            for (uint g = 0u; g < NSG; ++g) {
        \\              sushi_neumaier_add(zs, zc, ps_z[g]);
        \\              sushi_neumaier_add(zs, zc, ps_zc[g]);
        \\            }
        \\            lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
        \\          }
        \\          lim = metal::simd_shuffle(lim, 0u);
        \\        }
        \\        float exc_s = above_s, exc_c = above_c;
        \\        for (uint q = 0u; q < nb; ++q) {
        \\          const float qs = metal::simd_shuffle(t_s, q);
        \\          const float qc = metal::simd_shuffle(t_c, q);
        \\          if (q < lane) {
        \\            sushi_neumaier_add(exc_s, exc_c, qs);
        \\            sushi_neumaier_add(exc_s, exc_c, qc);
        \\          }
        \\        }
        \\        float inc_s = exc_s, inc_c = exc_c;
        \\        sushi_neumaier_add(inc_s, inc_c, t_s);
        \\        sushi_neumaier_add(inc_s, inc_c, t_c);
        \\        const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
        \\        above_s = metal::simd_shuffle(exc_s, sel);
        \\        above_c = metal::simd_shuffle(exc_c, sel);
        \\        if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
        \\      }
        \\      SD_BARRIER;
        \\      tau |= su[0] << shift;
        \\    }
        \\    s_gt = sf[0];
        \\    pz = sf[1];
        \\    e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
        \\    SD_BASE(base_p, ink && k == tau, true);
        \\  }
        \\
        \\  if (!do_k && !nuc && !do_m && v4) {
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
        \\      if (v > -INFINITY) {
        \\        const float s = v + sushi_draw_gumbel(id_, key0, key1);
        \\        if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
        \\      }
        \\    });
        \\  } else {
        \\    uint ko = 0u, po = 0u;
        \\    for (uint j = 0u; j < n; ++j) {
        \\      const float v = SD_VAL(j);
        \\      const uint k = sushi_draw_key(v);
        \\      const bool ink = SD_INK;
        \\      const bool keep = ink && (!nuc || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
        \\      if (keep && v > -INFINITY) {
        \\        const float s = v + sushi_draw_gumbel(i0 + j, key0, key1);
        \\        if (s > best) { best = s; bi = i0 + j; }
        \\      }
        \\    }
        \\  }
        \\}
        \\
        \\const float sb = metal::simd_max(best);
        \\const uint cand = metal::simd_min(best == sb ? bi : 0xFFFFFFFFu);
        \\if (lane == 0u) { pf[sg][32] = sb; pi[sg] = cand; }
        \\SD_BARRIER;
        \\if (sg == 0u && lane == 0u) {
        \\  float fb = -INFINITY;
        \\  uint fi = 0xFFFFFFFFu;
        \\  for (uint g = 0u; g < NSG; ++g) {
        \\    const float s = pf[g][32];
        \\    const uint c = pi[g];
        \\    if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
        \\  }
        \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\  tok[row] = fi;
        \\  route_of[row] = route;
        \\}
    ;

    pub const REJECT_SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint row = threadgroup_position_in_grid.x;
        \\const uint NSG = uint(TG) / 32u;
        \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
        \\const uint i0 = (sg * 32u + lane) * STRIPE;
        \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const float lmp = fparams[2];
        \\const uint top_k = uparams[0];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint draft_q_rows = uparams[2];
        \\const uint total_rows = uparams[3];
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\const bool is_stoch = row < draft_q_rows;
        \\const uint tid = sg * 32u + lane;
        \\const device T* v_row = v_logits + size_t(row) * V;
        \\const device T* d_row = is_stoch ? (d_logits + size_t(row) * V) : v_row;
        \\const bool v4v = ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(v_row) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\const bool v4d = is_stoch && ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(d_row) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\const device T* vx = v_row + i0;
        \\const device T* dx = is_stoch ? (d_row + i0) : vx;
        \\const uint d_id = draft_ids[row];
        \\const uint ak0 = keys[row * 6u + 0u], ak1 = keys[row * 6u + 1u];
        \\const uint rk0 = keys[row * 6u + 2u], rk1 = keys[row * 6u + 3u];
        \\const uint bk0 = keys[row * 6u + 4u], bk1 = keys[row * 6u + 5u];
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[4];
        \\threadgroup float sf[2];
        \\threadgroup float psf[64];
        \\threadgroup uint* pi = (threadgroup uint*)psf;
        \\threadgroup float* ps_z = psf + 32u;
        \\threadgroup float psr[32];
        \\threadgroup float* ps_z2 = psr;
        \\threadgroup float ps_zc[32];
        \\threadgroup float ps_z2c[32];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[SD_CACHE];
        \\threadgroup float ce2[SD_CACHE];
        \\threadgroup float pfc[32][32];
        \\
        \\float m_p = -INFINITY, inv_z_p = 0.0f;
        \\uint last_k_p = 0u, last_i_p = 0u;
        \\float m_q = -INFINITY, inv_z_q = 0.0f;
        \\uint last_k_q = 0u, last_i_q = 0u;
        \\
        \\const uint n_sides = is_stoch ? 2u : 1u;
        \\for (uint side = 0u; side < n_sides; ++side) {
        \\  const device T* x = (side == 0u) ? vx : dx;
        \\  const device T* row_x = (side == 0u) ? v_row : d_row;
        \\  const bool v4 = (side == 0u) ? v4v : v4d;
        \\  float m = -INFINITY;
        \\  {
        \\    float s = -INFINITY;
        \\    if (v4) {
        \\      for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\        const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\        s = metal::max(s, sushi_draw_val(float(q.x) * inv_t));
        \\        s = metal::max(s, sushi_draw_val(float(q.y) * inv_t));
        \\        s = metal::max(s, sushi_draw_val(float(q.z) * inv_t));
        \\        s = metal::max(s, sushi_draw_val(float(q.w) * inv_t));
        \\      }
        \\      for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
        \\    } else {
        \\      for (uint j = tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
        \\    }
        \\    s = metal::simd_max(s);
        \\    if (lane == 0u) pf[sg][32] = s;
        \\    SD_BARRIER;
        \\    for (uint g = 0u; g < NSG; ++g) m = metal::max(m, pf[g][32]);
        \\    SD_BARRIER;
        \\  }
        \\  float f_m = -INFINITY, f_inv_z = 0.0f;
        \\  uint f_last_k = 0u, f_last_i = 0u;
        \\  if (m > -INFINITY) {
        \\    if (!do_k && !do_p && !do_m) {
        \\      float lz_s = 0.0f, lz_c = 0.0f;
        \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\        if (v > -INFINITY) sushi_neumaier_add(lz_s, lz_c, metal::precise::exp(v - m));
        \\      });
        \\      sushi_neumaier_simd(lz_s, lz_c);
        \\      if (lane == 0u) { ps_z[sg] = lz_s; ps_zc[sg] = lz_c; }
        \\      SD_BARRIER;
        \\      float z_s = 0.0f, z_c = 0.0f;
        \\      for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_s, z_c, ps_z[g]);
        \\        sushi_neumaier_add(z_s, z_c, ps_zc[g]);
        \\      }
        \\      const float z_tot = z_s + z_c;
        \\      SD_BARRIER;
        \\      f_m = m;
        \\      f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
        \\      f_last_k = 0u;
        \\      f_last_i = 0xFFFFFFFFu;
        \\    } else {
        \\      uint route = 2u;
        \\      if (do_k || do_p) {
        \\        sushi_draw_counts lc = {};
        \\        if (v4) {
        \\          for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\            const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\            { const float v = sushi_draw_val(float(q.x) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
        \\            { const float v = sushi_draw_val(float(q.y) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
        \\            { const float v = sushi_draw_val(float(q.z) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
        \\            { const float v = sushi_draw_val(float(q.w) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
        \\          }
        \\          for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
        \\            const float v = sushi_draw_val(float(row_x[j]) * inv_t);
        \\            if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u;
        \\          }
        \\        } else {
        \\          for (uint j = tid; j < uint(V); j += uint(TG)) {
        \\            const float v = sushi_draw_val(float(row_x[j]) * inv_t);
        \\            if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u;
        \\          }
        \\        }
        \\        for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[sg][d] = c; }
        \\        SD_BARRIER;
        \\        if (sg == 0u) {
        \\          uint c = 0u;
        \\          for (uint g = 0u; g < NSG; ++g) c += pu[g][lane];
        \\          const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
        \\          const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
        \\          const float up = float(c) * metal::precise::exp(-float(lane));
        \\          const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
        \\          const float all = metal::simd_sum(up);
        \\          const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
        \\          const float p = metal::max(top_p, 1.17549435e-38f);
        \\          const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
        \\          const uint cut = metal::simd_min(enough ? lane : 0xFFu);
        \\          const uint total = metal::simd_sum(lane == cut ? cc : 0u);
        \\          if (lane == 0u) { su[0] = cut; su[1] = total; }
        \\        }
        \\        SD_BARRIER;
        \\        const uint cut = su[0];
        \\        const uint total = su[1];
        \\        route = (cut < 31u && total > 0u && total <= SD_CAP) ? 1u : 2u;
        \\        if (route == 1u) {
        \\          uint mine = 0u;
        \\          for (uint d = 0u; d <= cut; ++d) mine += lc[d];
        \\          const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\          const uint tot = metal::simd_sum(mine);
        \\          if (lane == 0u) pu[sg][32] = tot;
        \\          SD_BARRIER;
        \\          uint at = pre;
        \\          for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\          SD_BARRIER;
        \\          float rest_s = 0.0f, rest_c = 0.0f;
        \\          SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\            if (v > -INFINITY) {
        \\              if (sushi_draw_bin(m, v) <= cut) { SD_APPEND(id_); }
        \\              else if (!do_k) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
        \\            }
        \\          });
        \\          sushi_neumaier_simd(rest_s, rest_c);
        \\          if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
        \\          SD_BARRIER;
        \\          const uint t = sg * 32u + lane;
        \\          const bool have = t < total;
        \\          const uint it = have ? ci2[t] : 0u;
        \\          const uint kt = have ? SD_KEY(t, it) : 0u;
        \\          uint rank = 0u;
        \\          uint tie_before = 0u;
        \\          float s_gt = 0.0f, s_gt_c = 0.0f;
        \\          if (have) for (uint q = 0u; q < total; ++q) {
        \\            const uint kq = SD_KEY(q, ci2[q]);
        \\            if (kq > kt) {
        \\              ++rank;
        \\              if (do_p) sushi_neumaier_add(s_gt, s_gt_c, SD_MASS(q, ci2[q]));
        \\            } else if (kq == kt && ci2[q] < it) {
        \\              ++rank;
        \\              if (do_p) ++tie_before;
        \\            }
        \\          }
        \\          const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
        \\          const bool ink = have && (!do_k || rank < top_k);
        \\          float zs = 0.0f;
        \\          if (do_p) {
        \\            float ss = ink ? SD_MASS(t, it) : 0.0f, sc = 0.0f;
        \\            sushi_neumaier_simd(ss, sc);
        \\            if (lane == 0u) { ps_z2[sg] = ss; ps_z2c[sg] = sc; }
        \\            SD_BARRIER;
        \\            float z_sum = 0.0f, z_comp = 0.0f;
        \\            for (uint g = 0u; g < NSG; ++g) {
        \\              sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
        \\              sushi_neumaier_add(z_sum, z_comp, ps_z2c[g]);
        \\            }
        \\            if (!do_k) for (uint g = 0u; g < NSG; ++g) {
        \\              sushi_neumaier_add(z_sum, z_comp, ps_z[g]);
        \\              sushi_neumaier_add(z_sum, z_comp, ps_zc[g]);
        \\            }
        \\            zs = z_sum + z_comp;
        \\          }
        \\          SD_BARRIER;
        \\          const bool keep = ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp);
        \\          const float kz = metal::simd_sum(keep ? SD_MASS(t, it) : 0.0f);
        \\          const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
        \\          if (lane == 0u) { pf[sg][32] = kz; pi[sg] = mr1; }
        \\          SD_BARRIER;
        \\          float z_tot = 0.0f;
        \\          uint max_r1 = 0u;
        \\          for (uint g = 0u; g < NSG; ++g) {
        \\            z_tot += pf[g][32];
        \\            max_r1 = metal::max(max_r1, pi[g]);
        \\          }
        \\          if (sg == 0u && lane == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
        \\          SD_BARRIER;
        \\          if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
        \\          SD_BARRIER;
        \\          f_m = m;
        \\          f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
        \\          f_last_k = su[0];
        \\          f_last_i = su[1];
        \\        }
        \\      }
        \\      if (route != 1u) {
        \\        uint kth = 0u, tk = 0u, base_k = 0u;
        \\        if (do_k) {
        \\          uint above = 0u;
        \\          for (uint r = 0u; r < 7u; ++r) {
        \\            const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\            sushi_draw_counts bins = {};
        \\            if (v4) {
        \\              for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
        \\                const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
        \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.x) * inv_t));
        \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.y) * inv_t));
        \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.z) * inv_t));
        \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.w) * inv_t));
        \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
        \\              }
        \\              for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
        \\                const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
        \\                if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\              }
        \\            } else {
        \\              for (uint j = tid; j < uint(V); j += uint(TG)) {
        \\                const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
        \\                if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\              }
        \\            }
        \\            for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
        \\            SD_BARRIER;
        \\            if (sg == 0u) {
        \\              uint t = 0u;
        \\              if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
        \\              const uint exc = above + metal::simd_prefix_exclusive_sum(t);
        \\              const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
        \\              above = metal::simd_sum(lane == sel ? exc : 0u);
        \\              const uint eq = metal::simd_sum(lane == sel ? t : 0u);
        \\              if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
        \\            }
        \\            SD_BARRIER;
        \\            kth |= su[0] << shift;
        \\          }
        \\          tk = top_k - su[1];
        \\          if (tk < su[2]) SD_BASE(base_k, k == kth, false);
        \\        }
        \\        const bool nuc = do_p;
        \\        uint tau = 0u, base_p = 0u;
        \\        float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
        \\        if (nuc) {
        \\          float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
        \\          for (uint r = 0u; r < 7u; ++r) {
        \\            const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\            sushi_draw_masses bins = {};
        \\            sushi_draw_masses bins_c = {};
        \\            float zr_s = 0.0f, zr_c = 0.0f;
        \\            if (!do_k && v4) {
        \\              SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
        \\                const uint k = sushi_draw_key(v);
        \\                if (v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
        \\                  const float e = metal::precise::exp(v - m);
        \\                  const uint b_ = (k >> shift) & (nb - 1u);
        \\                  float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\                  sushi_neumaier_add(bs_, bc_, e);
        \\                  bins[b_] = bs_; bins_c[b_] = bc_;
        \\                  if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\                }
        \\              });
        \\            } else {
        \\              uint ko = 0u;
        \\              for (uint j = 0u; j < n; ++j) {
        \\                const float v = SD_VAL(j);
        \\                const uint k = sushi_draw_key(v);
        \\                const bool ink = SD_INK;
        \\                if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
        \\                  const float e = metal::precise::exp(v - m);
        \\                  const uint b_ = (k >> shift) & (nb - 1u);
        \\                  float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\                  sushi_neumaier_add(bs_, bc_, e);
        \\                  bins[b_] = bs_; bins_c[b_] = bc_;
        \\                  if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\                }
        \\              }
        \\            }
        \\            if (r == 0u) {
        \\              sushi_neumaier_simd(zr_s, zr_c);
        \\              if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
        \\            }
        \\            for (uint d = 0u; d < nb; ++d) {
        \\              float bs_ = bins[d], bc_ = bins_c[d];
        \\              sushi_neumaier_simd(bs_, bc_);
        \\              if (lane == 0u) { pf[sg][d] = bs_; pfc[sg][d] = bc_; }
        \\            }
        \\            SD_BARRIER;
        \\            if (sg == 0u) {
        \\              float t_s = 0.0f, t_c = 0.0f;
        \\              if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
        \\                sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
        \\                sushi_neumaier_add(t_s, t_c, pfc[g][nb - 1u - lane]);
        \\              }
        \\              if (r == 0u) {
        \\                if (lane == 0u) {
        \\                  float zs = 0.0f, zc = 0.0f;
        \\                  for (uint g = 0u; g < NSG; ++g) {
        \\                    sushi_neumaier_add(zs, zc, ps_z[g]);
        \\                    sushi_neumaier_add(zs, zc, ps_zc[g]);
        \\                  }
        \\                  lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
        \\                }
        \\                lim = metal::simd_shuffle(lim, 0u);
        \\              }
        \\              float exc_s = above_s, exc_c = above_c;
        \\              for (uint q = 0u; q < nb; ++q) {
        \\                const float qs = metal::simd_shuffle(t_s, q);
        \\                const float qc = metal::simd_shuffle(t_c, q);
        \\                if (q < lane) {
        \\                  sushi_neumaier_add(exc_s, exc_c, qs);
        \\                  sushi_neumaier_add(exc_s, exc_c, qc);
        \\                }
        \\              }
        \\              float inc_s = exc_s, inc_c = exc_c;
        \\              sushi_neumaier_add(inc_s, inc_c, t_s);
        \\              sushi_neumaier_add(inc_s, inc_c, t_c);
        \\              const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
        \\              above_s = metal::simd_shuffle(exc_s, sel);
        \\              above_c = metal::simd_shuffle(exc_c, sel);
        \\              if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
        \\            }
        \\            SD_BARRIER;
        \\            tau |= su[0] << shift;
        \\          }
        \\          s_gt = sf[0];
        \\          pz = sf[1];
        \\          e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
        \\          SD_BASE(base_p, ink && k == tau, true);
        \\        }
        \\        uint ko = 0u, po = 0u;
        \\        float lz = 0.0f;
        \\        uint lk = 0xFFFFFFFFu;
        \\        uint li = 0u;
        \\        for (uint j = 0u; j < n; ++j) {
        \\          const float v = SD_VAL(j);
        \\          const uint k = sushi_draw_key(v);
        \\          const bool ink = SD_INK;
        \\          const bool keep = ink && (!nuc || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
        \\          if (keep && v > -INFINITY) {
        \\            lz += metal::precise::exp(v - m);
        \\            const uint id = i0 + j;
        \\            if (k < lk || (k == lk && id > li)) { lk = k; li = id; }
        \\          }
        \\        }
        \\        const float sz = metal::simd_sum(lz);
        \\        const uint sk = metal::simd_min(lk);
        \\        const uint si = metal::simd_max(lk == sk ? li : 0u);
        \\        if (lane == 0u) { ps_z[sg] = sz; pu[sg][32] = sk; pi[sg] = si; }
        \\        SD_BARRIER;
        \\        float z_tot = 0.0f;
        \\        uint bk = 0xFFFFFFFFu;
        \\        uint bi_l = 0u;
        \\        for (uint g = 0u; g < NSG; ++g) {
        \\          z_tot += ps_z[g];
        \\          const uint gk = pu[g][32];
        \\          const uint gi = pi[g];
        \\          if (gk < bk || (gk == bk && gi > bi_l)) { bk = gk; bi_l = gi; }
        \\        }
        \\        SD_BARRIER;
        \\        f_m = m;
        \\        f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
        \\        f_last_k = bk;
        \\        f_last_i = bi_l;
        \\      }
        \\    }
        \\  } else {
        \\    if (sg == 0u && lane == 0u) { SD_FALLBACK(su[0], row_x); }
        \\    SD_BARRIER;
        \\    f_last_i = su[0];
        \\  }
        \\  if (side == 0u) {
        \\    m_p = f_m; inv_z_p = f_inv_z; last_k_p = f_last_k; last_i_p = f_last_i;
        \\  } else {
        \\    m_q = f_m; inv_z_q = f_inv_z; last_k_q = f_last_k; last_i_q = f_last_i;
        \\  }
        \\  SD_BARRIER;
        \\}
        \\
        \\if (!is_stoch) {
        \\  float best_p = -INFINITY;
        \\  uint bi_p = 0xFFFFFFFFu;
        \\  if (m_p > -INFINITY) {
        \\    SD_FOREACH_V4(v_row, V, tid, uint(TG), v4v, v, id, {
        \\      if (v > -INFINITY) {
        \\        const uint k = sushi_draw_key(v);
        \\        if (k > last_k_p || (k == last_k_p && id <= last_i_p)) {
        \\          const float sp = v + sushi_draw_gumbel(id, bk0, bk1);
        \\          if (sp > best_p || (sp == best_p && id < bi_p)) { best_p = sp; bi_p = id; }
        \\        }
        \\      }
        \\    });
        \\  }
        \\  const float sb = metal::simd_max(best_p);
        \\  const uint cand = metal::simd_min(best_p == sb ? bi_p : 0xFFFFFFFFu);
        \\  if (lane == 0u) { pf[sg][32] = sb; pi[sg] = cand; }
        \\  SD_BARRIER;
        \\  if (sg == 0u && lane == 0u) {
        \\    float fb = -INFINITY;
        \\    uint fi = 0xFFFFFFFFu;
        \\    for (uint g = 0u; g < NSG; ++g) {
        \\      const float s = pf[g][32];
        \\      const uint c = pi[g];
        \\      if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
        \\    }
        \\    const uint tok = (fi == 0xFFFFFFFFu) ? last_i_p : fi;
        \\    const bool is_pm = (row >= draft_q_rows) && (row + 1u < total_rows);
        \\    out[row * 2u + 0u] = (is_pm && tok == d_id) ? 1u : 0u;
        \\    out[row * 2u + 1u] = tok;
        \\  }
        \\  return;
        \\}
        \\
        \\if (sg == 0u && lane == 0u) {
        \\  const float p_d = (d_id < uint(V)) ? sushi_filter_prob(float(v_logits[size_t(row) * V + d_id]), d_id, inv_t, m_p, inv_z_p, last_k_p, last_i_p) : 0.0f;
        \\  const float q_d = (d_id < uint(V)) ? sushi_filter_prob(float(d_logits[size_t(row) * V + d_id]), d_id, inv_t, m_q, inv_z_q, last_k_q, last_i_q) : 0.0f;
        \\  const float u_acc = sushi_draw_unif(ak0, ak1);
        \\  const bool acc = (p_d > 0.0f) && (q_d <= 0.0f || u_acc * q_d <= p_d);
        \\  su[0] = acc ? 1u : 0u;
        \\}
        \\SD_BARRIER;
        \\if (su[0] != 0u) {
        \\  if (sg == 0u && lane == 0u) {
        \\    out[row * 2u + 0u] = 1u;
        \\    out[row * 2u + 1u] = d_id;
        \\  }
        \\  return;
        \\}
        \\
        \\// Rejected row: exact Gumbel-max sample from norm(max(0, P_r - Q_r)); defer P_r fallback scan unless residual is empty.
        \\SD_REJECT_RESIDUAL_AND_FALLBACK(v_row, d_row, v4v, v4d, m_p, inv_z_p, last_k_p, last_i_p, m_q, inv_z_q, last_k_q, last_i_q);
    ;

    pub const SD1_HEADER = HEADER ++ "\n" ++
        \\#define SD1_G 64u
        \\#define SD1_TG 256u
        \\#define SD1_NB 64u
        \\#define SD1_SUB 256u
        \\#define SD1_SCALE 16384.0f
        \\#define SD1_INV_SCALE (1.0f / 16384.0f)
        \\static inline uint sd1_bin(float m, float v) { return uint(metal::clamp((m - v) * 2.0f, 0.0f, 63.0f)); }
        \\static inline uint sd1_sub(float m, float v, uint cut) {
        \\  return uint(metal::clamp(((m - v) - float(cut) * 0.5f) * 512.0f, 0.0f, 255.0f));
        \\}
        \\#define SD_BASE_P(out, expr) { uint c_ = 0u; for (uint j_ = 0u; j_ < n; ++j_) { const uint k = sushi_draw_key(SD_VAL(j_)); c_ += (expr) ? 1u : 0u; } \
        \\  const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
        \\  uint b_ = pre_; for (uint g_ = 0u; g_ < sg; ++g_) b_ += pu[g_][32]; out = b_; SD_BARRIER; }
        \\#define SD1_ARGMAX_REDUCE(best_, bi_, sm_, si_, nsg_, fb_, fi_) do { \
        \\  const float sb_ = metal::simd_max(best_); \
        \\  const uint cand_ = metal::simd_min((best_) == sb_ ? (bi_) : 0xFFFFFFFFu); \
        \\  if (lane == 0u) { (sm_)[sg] = sb_; (si_)[sg] = cand_; } \
        \\  SD_BARRIER; \
        \\  if (tid == 0u) { \
        \\    (fb_) = -INFINITY; (fi_) = 0xFFFFFFFFu; \
        \\    for (uint g_ = 0u; g_ < (nsg_); ++g_) { \
        \\      const uint cg_ = (si_)[g_]; \
        \\      if (cg_ != 0xFFFFFFFFu && ((fi_) == 0xFFFFFFFFu || (sm_)[g_] > (fb_) || ((sm_)[g_] == (fb_) && cg_ < (fi_)))) { \
        \\        (fb_) = (sm_)[g_]; (fi_) = cg_; \
        \\      } \
        \\    } \
        \\  } \
        \\} while (false)
        \\#define SD1_NUCLEUS_DESCENT(row_x_, ps_b_, ps_i_, fb_, fi_) do { \
        \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2; \
        \\  uint tau = 0u; \
        \\  float above_s = 0.0f, above_c = 0.0f; \
        \\  for (uint r = 0u; r < 7u; ++r) { \
        \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r); \
        \\    sushi_draw_masses bins = {}; \
        \\    sushi_draw_masses bins_c = {}; \
        \\    SD_FOREACH_V4((row_x_), V, tid, uint(TG), v4, v, id_, { \
        \\      const uint k = sushi_draw_key(v); \
        \\      if (r == 0u || (k >> up) == (tau >> up)) { \
        \\        const uint b_ = (k >> shift) & (nb - 1u); \
        \\        float bs_ = bins[b_]; float bc_ = bins_c[b_]; \
        \\        sushi_neumaier_add(bs_, bc_, metal::precise::exp(v - m)); \
        \\        bins[b_] = bs_; bins_c[b_] = bc_; \
        \\      } \
        \\    }); \
        \\    for (uint d = 0u; d < nb; ++d) { \
        \\      float bs_ = bins[d], bc_ = bins_c[d]; \
        \\      sushi_neumaier_simd(bs_, bc_); \
        \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; } \
        \\    } \
        \\    SD_BARRIER; \
        \\    if (sg == 0u) { \
        \\      float t_s = 0.0f, t_c = 0.0f; \
        \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) { \
        \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]); \
        \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]); \
        \\      } \
        \\      float exc_s = above_s, exc_c = above_c; \
        \\      for (uint q = 0u; q < nb; ++q) { \
        \\        const float qs = metal::simd_shuffle(t_s, q); \
        \\        const float qc = metal::simd_shuffle(t_c, q); \
        \\        if (q < lane) { \
        \\          sushi_neumaier_add(exc_s, exc_c, qs); \
        \\          sushi_neumaier_add(exc_s, exc_c, qc); \
        \\        } \
        \\      } \
        \\      float inc_s = exc_s, inc_c = exc_c; \
        \\      sushi_neumaier_add(inc_s, inc_c, t_s); \
        \\      sushi_neumaier_add(inc_s, inc_c, t_c); \
        \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= pz) ? lane : 0xFFu), nb - 1u); \
        \\      above_s = metal::simd_shuffle(exc_s, sel); \
        \\      above_c = metal::simd_shuffle(exc_c, sel); \
        \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; } \
        \\    } \
        \\    SD_BARRIER; \
        \\    tau |= su[0] << shift; \
        \\  } \
        \\  const float s_gt = sf[0]; \
        \\  const float e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m); \
        \\  const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG); \
        \\  const uint i0 = tid * STRIPE; \
        \\  const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u; \
        \\  const device T* x = (row_x_) + i0; \
        \\  uint base_p = 0u; \
        \\  SD_BASE_P(base_p, k == tau); \
        \\  uint po = 0u; \
        \\  float best = -INFINITY; uint bi = 0xFFFFFFFFu; \
        \\  for (uint j = 0u; j < n; ++j) { \
        \\    const float v = SD_VAL(j); \
        \\    const uint k = sushi_draw_key(v); \
        \\    const bool keep = (k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp); \
        \\    if (keep && v > -INFINITY) { \
        \\      const float s = v + sushi_draw_gumbel(i0 + j, key0, key1); \
        \\      if (s > best) { best = s; bi = i0 + j; } \
        \\    } \
        \\  } \
        \\  SD1_ARGMAX_REDUCE(best, bi, (ps_b_), (ps_i_), NSG, (fb_), (fi_)); \
        \\} while (false)
    ;

    pub const SD1_P1_SOURCE =
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const uint top_k = uparams[0];
        \\const bool do_m = uparams[1] != 0u;
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\const bool filtered = do_k || do_p || do_m;
        \\const uint key0 = keys[0], key1 = keys[1];
        \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\const uint gtid = gid * SD1_TG + tid;
        \\const uint gstep = SD1_G * SD1_TG;
        \\float best = -INFINITY;
        \\uint bi = 0xFFFFFFFFu;
        \\if (!filtered) {
        \\  SD_FOREACH_V4(logits, V, gtid, gstep, v4, v, id_, {
        \\    if (v > -INFINITY) {
        \\      const float s = v + sushi_draw_gumbel(id_, key0, key1);
        \\      if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
        \\    }
        \\  });
        \\  threadgroup float sm[8];
        \\  threadgroup uint si[8];
        \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\  SD1_ARGMAX_REDUCE(best, bi, sm, si, 8u, fb, fi);
        \\  if (tid == 0u) { pm[gid] = fb; pi[gid] = fi; }
        \\} else {
        \\  SD_FOREACH_V4(logits, V, gtid, gstep, v4, v, id_, { best = metal::max(best, v); });
        \\  best = metal::simd_max(best);
        \\  threadgroup float sm[8];
        \\  if (lane == 0u) sm[sg] = best;
        \\  SD_BARRIER;
        \\  if (tid == 0u) {
        \\    float fb = sm[0];
        \\    for (uint g = 1u; g < 8u; ++g) fb = metal::max(fb, sm[g]);
        \\    pm[gid] = fb; pi[gid] = 0u;
        \\  }
        \\}
    ;

    pub const SD1_P2_SOURCE =
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const uint top_k = uparams[0];
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\if (!do_k && !do_p) return;
        \\float m = -INFINITY;
        \\for (uint g = 0u; g < SD1_G; ++g) m = metal::max(m, pm[g]);
        \\if (!(m > -INFINITY)) return;
        \\threadgroup atomic_uint th[SD1_NB];
        \\threadgroup atomic_uint tm[SD1_NB];
        \\if (tid < SD1_NB) {
        \\  atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
        \\  atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
        \\}
        \\SD_BARRIER;
        \\const bool want_m = !do_k && do_p;
        \\float z_sum = 0.0f, z_comp = 0.0f;
        \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\SD_FOREACH_V4(logits, V, gid * SD1_TG + tid, SD1_G * SD1_TG, v4, v, id_, {
        \\  if (v > -INFINITY) {
        \\    const uint b = sd1_bin(m, v);
        \\    atomic_fetch_add_explicit(&th[b], 1u, memory_order_relaxed);
        \\    if (want_m) {
        \\      const float e = metal::precise::exp(v - m);
        \\      sushi_neumaier_add(z_sum, z_comp, e);
        \\      const float bs = (b < 63u) ? metal::precise::exp(float(b) * 0.5f) : 1.0f;
        \\      atomic_fetch_add_explicit(&tm[b], uint(metal::min(e * bs * SD1_SCALE, SD1_SCALE)), memory_order_relaxed);
        \\    }
        \\  }
        \\});
        \\if (want_m) {
        \\  sushi_neumaier_simd(z_sum, z_comp);
        \\  if (lane == 0u) {
        \\    gz[gid * 16u + sg * 2u + 0u] = z_sum;
        \\    gz[gid * 16u + sg * 2u + 1u] = z_comp;
        \\  }
        \\}
        \\SD_BARRIER;
        \\if (tid < SD1_NB) {
        \\  gh[gid * SD1_NB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
        \\  if (want_m) gm[gid * SD1_NB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
        \\}
    ;

    pub const SD1_P3_SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint NSG = uint(TG) / 32u;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const float lmp = fparams[2];
        \\const uint top_k = uparams[0];
        \\const bool do_m = uparams[1] != 0u;
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\const uint key0 = keys[0], key1 = keys[1];
        \\const device T* row_x = logits;
        \\const bool v4 = ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\if (!do_k && !do_p && !do_m) {
        \\  if (tid == 0u) {
        \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\    for (uint g = 0u; g < SD1_G; ++g) {
        \\      const uint cg = pi[g];
        \\      if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || pm[g] > fb || (pm[g] == fb && cg < fi))) { fb = pm[g]; fi = cg; }
        \\    }
        \\    if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\    tok[0] = fi; route_of[0] = 0u; meta[0] = 0u;
        \\  }
        \\  return;
        \\}
        \\float m = -INFINITY;
        \\for (uint g = 0u; g < SD1_G; ++g) m = metal::max(m, pm[g]);
        \\if (!(m > -INFINITY)) {
        \\  if (tid == 0u) { uint fi = 0u; SD_FALLBACK(fi, row_x); tok[0] = fi; route_of[0] = 0u; meta[0] = 0u; }
        \\  return;
        \\}
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[3];
        \\threadgroup float sf[2];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[1024];
        \\threadgroup float ce2[1024];
        \\threadgroup float ps_z2[32];
        \\threadgroup float ps_c[32];
        \\threadgroup uint p_id[32];
        \\if (do_k || do_p) {
        \\  if (tid < SD1_NB) {
        \\    uint c = 0u; ulong sum_m = 0ul;
        \\    for (uint g = 0u; g < SD1_G; ++g) {
        \\      c += gh[g * SD1_NB + tid];
        \\      if (!do_k) sum_m += ulong(gm[g * SD1_NB + tid]);
        \\    }
        \\    ci2[tid] = c;
        \\    if (!do_k) {
        \\      const float lo = float(sum_m) * SD1_INV_SCALE;
        \\      const float inv_bs = (tid < 63u) ? metal::precise::exp(-float(tid) * 0.5f) : 1.0f;
        \\      ce2[tid] = lo * inv_bs;
        \\      ce2[SD1_NB + tid] = (lo + float(c) * SD1_INV_SCALE) * inv_bs;
        \\    }
        \\  }
        \\  SD_BARRIER;
        \\  if (tid == 0u) {
        \\    uint cut_lo = 63u, cut_hi = 63u, total = 0u;
        \\    float pz = 0.0f;
        \\    uint run_c = 0u;
        \\    if (do_k) {
        \\      for (uint b = 0u; b < SD1_NB; ++b) {
        \\        run_c += ci2[b];
        \\        if (run_c >= top_k) { cut_hi = b; total = run_c; break; }
        \\      }
        \\    } else {
        \\      float z_sum = 0.0f, z_comp = 0.0f;
        \\      for (uint g = 0u; g < SD1_G * 8u; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, gz[g * 2u + 0u]);
        \\        sushi_neumaier_add(z_sum, z_comp, gz[g * 2u + 1u]);
        \\      }
        \\      const float total_z = z_sum + z_comp;
        \\      pz = metal::max(top_p, 1.17549435e-38f) * total_z;
        \\      const float pad = total_z * 1e-4f;
        \\      float s_lo_s = 0.0f, s_lo_c = 0.0f;
        \\      float s_hi_s = 0.0f, s_hi_c = 0.0f;
        \\      for (uint b = 0u; b < SD1_NB; ++b) {
        \\        sushi_neumaier_add(s_lo_s, s_lo_c, ce2[b]);
        \\        sushi_neumaier_add(s_hi_s, s_hi_c, ce2[SD1_NB + b]);
        \\        run_c += ci2[b];
        \\        if (cut_lo == 63u && (s_hi_s + s_hi_c) + pad >= pz) cut_lo = b;
        \\        if (cut_hi == 63u && (s_lo_s + s_lo_c) - pad >= pz) { cut_hi = b; total = run_c; break; }
        \\      }
        \\    }
        \\    su[0] = cut_lo; su[1] = cut_hi; su[2] = total;
        \\    sf[1] = pz;
        \\  }
        \\  SD_BARRIER;
        \\  const uint cut_lo = su[0], cut_hi = su[1], total = su[2];
        \\  const float pz = sf[1];
        \\  if ((do_k || cut_hi < 63u) && total > 0u && total <= uint(TG)) {
        \\    uint mine = 0u;
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      if (v > -INFINITY && sd1_bin(m, v) <= cut_hi) ++mine;
        \\    });
        \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\    const uint tot = metal::simd_sum(mine);
        \\    if (lane == 0u) pu[sg][32] = tot;
        \\    SD_BARRIER;
        \\    uint at = pre;
        \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\    SD_BARRIER;
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      if (v > -INFINITY && sd1_bin(m, v) <= cut_hi) {
        \\        ci2[at] = id_; ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); ++at;
        \\      }
        \\    });
        \\    SD_BARRIER;
        \\    const bool have = tid < total;
        \\    const uint it = have ? ci2[tid] : 0u;
        \\    const uint kt = have ? ck[tid] : 0u;
        \\    uint rank = 0u;
        \\    uint tie_before = 0u;
        \\    float s_gt = 0.0f, s_gt_c = 0.0f;
        \\    if (have) for (uint q = 0u; q < total; ++q) {
        \\      const uint kq = ck[q];
        \\      if (kq > kt) {
        \\        if (do_k) ++rank;
        \\        if (do_p) sushi_neumaier_add(s_gt, s_gt_c, ce2[q]);
        \\      } else if (kq == kt && ci2[q] < it) {
        \\        if (do_k) ++rank;
        \\        if (do_p) ++tie_before;
        \\      }
        \\    }
        \\    const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * ce2[tid]) : 0.0f;
        \\    const bool ink = have && (!do_k || rank < top_k);
        \\    float lim = pz;
        \\    if (do_k && do_p) {
        \\      float ss = ink ? ce2[tid] : 0.0f, sc = 0.0f;
        \\      sushi_neumaier_simd(ss, sc);
        \\      if (lane == 0u) { ps_z2[sg] = ss; ps_c[sg] = sc; }
        \\      SD_BARRIER;
        \\      float z_sum = 0.0f, z_comp = 0.0f;
        \\      for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
        \\        sushi_neumaier_add(z_sum, z_comp, ps_c[g]);
        \\      }
        \\      lim = metal::max(top_p, 1.17549435e-38f) * (z_sum + z_comp);
        \\      SD_BARRIER;
        \\    }
        \\    float best = -INFINITY; uint bi = 0xFFFFFFFFu;
        \\    if (ink && (!do_p || above < lim) && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
        \\      best = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
        \\      bi = it;
        \\    }
        \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\    SD1_ARGMAX_REDUCE(best, bi, ps_z2, p_id, NSG, fb, fi);
        \\    if (tid == 0u) {
        \\      if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\      tok[0] = fi; route_of[0] = 1u; meta[0] = 0u;
        \\    }
        \\    return;
        \\  }
        \\  if (!do_k) {
        \\    if (cut_lo == cut_hi && cut_lo < 63u) {
        \\      if (tid == 0u) {
        \\        route_of[0] = 2u;
        \\        meta[0] = 2u; meta[1] = cut_lo; meta[2] = as_type<uint>(m); meta[3] = as_type<uint>(pz);
        \\      }
        \\      return;
        \\    }
        \\    // Boundary spans >1 bin or bin 63: exact coalesced radix descent inside p3.
        \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\    SD1_NUCLEUS_DESCENT(row_x, ps_z2, p_id, fb, fi);
        \\    if (tid == 0u) {
        \\      if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\      tok[0] = fi; route_of[0] = 2u; meta[0] = 0u;
        \\    }
        \\    return;
        \\  }
        \\}
        \\// Rare do_k or do_m-only path (kept inside SD1 so dry-plan envelopes match live draws).
        \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
        \\const uint i0 = tid * STRIPE;
        \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
        \\const device T* x = row_x + i0;
        \\float best = -INFINITY; uint bi = 0xFFFFFFFFu;
        \\uint kth = 0u, tk = 0u, base_k = 0u;
        \\if (do_k) {
        \\  uint above = 0u;
        \\  for (uint r = 0u; r < 7u; ++r) {
        \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\    sushi_draw_counts bins = {};
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      const uint k = sushi_draw_key(v);
        \\      if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\    });
        \\    for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
        \\    SD_BARRIER;
        \\    if (sg == 0u) {
        \\      uint t = 0u;
        \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
        \\      const uint exc = above + metal::simd_prefix_exclusive_sum(t);
        \\      const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
        \\      above = metal::simd_sum(lane == sel ? exc : 0u);
        \\      const uint eq = metal::simd_sum(lane == sel ? t : 0u);
        \\      if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
        \\    }
        \\    SD_BARRIER;
        \\    kth |= su[0] << shift;
        \\  }
        \\  tk = top_k - su[1];
        \\  if (tk < su[2]) SD_BASE(base_k, k == kth, false);
        \\}
        \\uint tau = 0u, base_p = 0u;
        \\float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
        \\if (do_p) {
        \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2;
        \\  float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
        \\  for (uint r = 0u; r < 7u; ++r) {
        \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\    sushi_draw_masses bins = {};
        \\    sushi_draw_masses bins_c = {};
        \\    float zr_s = 0.0f, zr_c = 0.0f;
        \\    uint ko = 0u;
        \\    for (uint j = 0u; j < n; ++j) {
        \\      const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
        \\      if (ink && (r == 0u || (k >> up) == (tau >> up))) {
        \\        const float e = metal::precise::exp(v - m);
        \\        const uint b_ = (k >> shift) & (nb - 1u);
        \\        float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\        sushi_neumaier_add(bs_, bc_, e);
        \\        bins[b_] = bs_; bins_c[b_] = bc_;
        \\        if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\      }
        \\    }
        \\    if (r == 0u) {
        \\      sushi_neumaier_simd(zr_s, zr_c);
        \\      if (lane == 0u) { ps_z2[sg] = zr_s; ps_c[sg] = zr_c; }
        \\    }
        \\    for (uint d = 0u; d < nb; ++d) {
        \\      float bs_ = bins[d], bc_ = bins_c[d];
        \\      sushi_neumaier_simd(bs_, bc_);
        \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; }
        \\    }
        \\    SD_BARRIER;
        \\    if (sg == 0u) {
        \\      float t_s = 0.0f, t_c = 0.0f;
        \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
        \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]);
        \\      }
        \\      if (r == 0u) {
        \\        if (lane == 0u) {
        \\          float zs = 0.0f, zc = 0.0f;
        \\          for (uint g = 0u; g < NSG; ++g) {
        \\            sushi_neumaier_add(zs, zc, ps_z2[g]);
        \\            sushi_neumaier_add(zs, zc, ps_c[g]);
        \\          }
        \\          lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
        \\        }
        \\        lim = metal::simd_shuffle(lim, 0u);
        \\      }
        \\      float exc_s = above_s, exc_c = above_c;
        \\      for (uint q = 0u; q < nb; ++q) {
        \\        const float qs = metal::simd_shuffle(t_s, q);
        \\        const float qc = metal::simd_shuffle(t_c, q);
        \\        if (q < lane) {
        \\          sushi_neumaier_add(exc_s, exc_c, qs);
        \\          sushi_neumaier_add(exc_s, exc_c, qc);
        \\        }
        \\      }
        \\      float inc_s = exc_s, inc_c = exc_c;
        \\      sushi_neumaier_add(inc_s, inc_c, t_s);
        \\      sushi_neumaier_add(inc_s, inc_c, t_c);
        \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
        \\      above_s = metal::simd_shuffle(exc_s, sel);
        \\      above_c = metal::simd_shuffle(exc_c, sel);
        \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
        \\    }
        \\    SD_BARRIER;
        \\    tau |= su[0] << shift;
        \\  }
        \\  s_gt = sf[0]; pz = sf[1]; e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
        \\  SD_BASE(base_p, ink && k == tau, true);
        \\}
        \\uint ko = 0u, po = 0u;
        \\for (uint j = 0u; j < n; ++j) {
        \\  const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
        \\  const bool keep = ink && (!do_p || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
        \\  if (keep && v > -INFINITY) { const float s = v + sushi_draw_gumbel(i0 + j, key0, key1); if (s > best) { best = s; bi = i0 + j; } }
        \\}
        \\float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\SD1_ARGMAX_REDUCE(best, bi, ps_z2, p_id, NSG, fb, fi);
        \\if (tid == 0u) {
        \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\  tok[0] = fi; route_of[0] = 2u; meta[0] = 0u;
        \\}
    ;

    pub const SD1_P4_SOURCE =
        \\if (meta[0] != 2u) return;
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint cut = meta[1];
        \\const float m = as_type<float>(meta[2]);
        \\const float inv_t = fparams[0];
        \\const float lmp = fparams[2];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint key0 = keys[0], key1 = keys[1];
        \\threadgroup atomic_uint th[SD1_SUB];
        \\threadgroup atomic_uint tm[SD1_SUB];
        \\atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
        \\atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
        \\SD_BARRIER;
        \\float s_ab = 0.0f, s_ab_c = 0.0f;
        \\float best = -INFINITY;
        \\uint bi = 0xFFFFFFFFu;
        \\const float b_scale = metal::precise::exp(float(cut) * 0.5f);
        \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\SD_FOREACH_V4(logits, V, gid * SD1_TG + tid, SD1_G * SD1_TG, v4, v, id_, {
        \\  if (v > -INFINITY) {
        \\    const uint b = sd1_bin(m, v);
        \\    if (b < cut) {
        \\      sushi_neumaier_add(s_ab, s_ab_c, metal::precise::exp(v - m));
        \\      if (!do_m || v - m >= lmp) {
        \\        const float s = v + sushi_draw_gumbel(id_, key0, key1);
        \\        if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
        \\      }
        \\    } else if (b == cut) {
        \\      const uint sb = sd1_sub(m, v, cut);
        \\      const float e = metal::precise::exp(v - m);
        \\      atomic_fetch_add_explicit(&th[sb], 1u, memory_order_relaxed);
        \\      atomic_fetch_add_explicit(&tm[sb], uint(metal::min(e * b_scale * SD1_SCALE, SD1_SCALE)), memory_order_relaxed);
        \\    }
        \\  }
        \\});
        \\sushi_neumaier_simd(s_ab, s_ab_c);
        \\const float sg_b = metal::simd_max(best);
        \\const uint sg_i = metal::simd_min(best == sg_b ? bi : 0xFFFFFFFFu);
        \\threadgroup float sf_s[8]; threadgroup float sf_sc[8]; threadgroup float sf_b[8]; threadgroup uint su_i[8];
        \\if (lane == 0u) { sf_s[sg] = s_ab; sf_sc[sg] = s_ab_c; sf_b[sg] = sg_b; su_i[sg] = sg_i; }
        \\SD_BARRIER;
        \\sub_c[gid * SD1_SUB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
        \\sub_f[gid * SD1_SUB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
        \\if (tid == 0u) {
        \\  float tot_s = 0.0f, tot_c = 0.0f; float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\  for (uint g = 0u; g < 8u; ++g) {
        \\    sushi_neumaier_add(tot_s, tot_c, sf_s[g]);
        \\    sushi_neumaier_add(tot_s, tot_c, sf_sc[g]);
        \\    const uint cg = su_i[g];
        \\    if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || sf_b[g] > fb || (sf_b[g] == fb && cg < fi))) { fb = sf_b[g]; fi = cg; }
        \\  }
        \\  s_above[gid * 2u + 0u] = tot_s; s_above[gid * 2u + 1u] = tot_c; pm_a[gid] = fb; pi_a[gid] = fi;
        \\}
    ;

    pub const SD1_P5_SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint NSG = uint(TG) / 32u;
        \\if (meta[0] != 2u) { if (tid == 0u) tok_out[0] = tok_in[0]; return; }
        \\const uint cut = meta[1];
        \\const float m = as_type<float>(meta[2]);
        \\const float pz = as_type<float>(meta[3]);
        \\const float inv_t = fparams[0];
        \\const float lmp = fparams[2];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint key0 = keys[0], key1 = keys[1];
        \\const device T* row_x = logits;
        \\const bool v4 = ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[4];
        \\threadgroup float sf[3];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[1024];
        \\threadgroup float ce2[1024];
        \\threadgroup float ps_b[32];
        \\threadgroup uint ps_i[32];
        \\threadgroup float ps_s[32];
        \\threadgroup float ps_sc[32];
        \\uint c_sub = 0u; ulong sum_sub = 0ul;
        \\if (tid < SD1_SUB) {
        \\  for (uint g = 0u; g < SD1_G; ++g) {
        \\    c_sub += sub_c[g * SD1_SUB + tid];
        \\    sum_sub += ulong(sub_f[g * SD1_SUB + tid]);
        \\  }
        \\  const float lo_sub = float(sum_sub) * SD1_INV_SCALE;
        \\  const float inv_bs = metal::precise::exp(-float(cut) * 0.5f);
        \\  ci2[tid] = c_sub;
        \\  ce2[tid] = lo_sub * inv_bs;
        \\  ce2[SD1_SUB + tid] = (lo_sub + float(c_sub) * SD1_INV_SCALE) * inv_bs;
        \\}
        \\SD_BARRIER;
        \\if (tid == 0u) {
        \\  float ab_s = 0.0f, ab_c = 0.0f;
        \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\  for (uint g = 0u; g < SD1_G; ++g) {
        \\    sushi_neumaier_add(ab_s, ab_c, s_above[g * 2u + 0u]);
        \\    sushi_neumaier_add(ab_s, ab_c, s_above[g * 2u + 1u]);
        \\    const uint cg = pi_a[g];
        \\    if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || pm_a[g] > fb || (pm_a[g] == fb && cg < fi))) { fb = pm_a[g]; fi = cg; }
        \\  }
        \\  const float ab = ab_s + ab_c;
        \\  const float rem_need = pz - ab;
        \\  const float pad = pz * 1e-4f;
        \\  uint sub_lo = 255u, sub_hi = 255u;
        \\  float sl_s = 0.0f, sl_c = 0.0f;
        \\  float sh_s = 0.0f, sh_c = 0.0f;
        \\  for (uint s = 0u; s < SD1_SUB; ++s) {
        \\    sushi_neumaier_add(sl_s, sl_c, ce2[s]);
        \\    sushi_neumaier_add(sh_s, sh_c, ce2[SD1_SUB + s]);
        \\    if (sub_lo == 255u && (sh_s + sh_c) + pad >= rem_need) sub_lo = s;
        \\    if (sub_hi == 255u && (sl_s + sl_c) - pad >= rem_need) { sub_hi = s; break; }
        \\  }
        \\  uint span_cnt = 0u;
        \\  if (rem_need <= 0.0f || (sh_s + sh_c) + pad < rem_need) {
        \\    // P4's `b < cut` either already reached/exceeded `pz` (pm_a/pi_a could include excluded tokens)
        \\    // or `b <= cut` failed to reach `pz`: discard P4 state and fall back to exact radix descent.
        \\    span_cnt = uint(TG) + 1u;
        \\  } else {
        \\    for (uint s = sub_lo; s <= sub_hi; ++s) span_cnt += ci2[s];
        \\  }
        \\  su[0] = sub_lo; su[1] = sub_hi; su[2] = span_cnt; su[3] = fi;
        \\  sf[0] = ab_s; sf[1] = fb; sf[2] = ab_c;
        \\}
        \\SD_BARRIER;
        \\const uint sub_lo = su[0], sub_hi = su[1], span_cnt = su[2];
        \\const float ab_s = sf[0], ab_c = sf[2];
        \\float best = sf[1]; uint bi = su[3];
        \\if (span_cnt <= uint(TG)) {
        \\  uint mine = 0u; float s_below = 0.0f, s_below_c = 0.0f;
        \\  SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\    if (v > -INFINITY && sd1_bin(m, v) == cut) {
        \\      const uint sb = sd1_sub(m, v, cut);
        \\      if (sb < sub_lo) {
        \\        sushi_neumaier_add(s_below, s_below_c, metal::precise::exp(v - m));
        \\        if (!do_m || v - m >= lmp) {
        \\          const float s = v + sushi_draw_gumbel(id_, key0, key1);
        \\          if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
        \\        }
        \\      } else if (sb <= sub_hi) ++mine;
        \\    }
        \\  });
        \\  sushi_neumaier_simd(s_below, s_below_c);
        \\  const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\  const uint tot = metal::simd_sum(mine);
        \\  if (lane == 0u) { ps_s[sg] = s_below; ps_sc[sg] = s_below_c; pu[sg][32] = tot; }
        \\  SD_BARRIER;
        \\  uint at = pre; for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\  float s_bel_s = ab_s, s_bel_c = ab_c;
        \\  for (uint g = 0u; g < NSG; ++g) {
        \\    sushi_neumaier_add(s_bel_s, s_bel_c, ps_s[g]);
        \\    sushi_neumaier_add(s_bel_s, s_bel_c, ps_sc[g]);
        \\  }
        \\  SD_BARRIER;
        \\  SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\    if (v > -INFINITY && sd1_bin(m, v) == cut) {
        \\      const uint sb = sd1_sub(m, v, cut);
        \\      if (sb >= sub_lo && sb <= sub_hi) {
        \\        ci2[at] = id_; ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); ++at;
        \\      }
        \\    }
        \\  });
        \\  SD_BARRIER;
        \\  const bool have = tid < span_cnt;
        \\  const uint it = have ? ci2[tid] : 0u;
        \\  const uint kt = have ? ck[tid] : 0u;
        \\  uint tie_before = 0u;
        \\  float s_gt = 0.0f, s_gt_c = 0.0f;
        \\  if (have) for (uint q = 0u; q < span_cnt; ++q) {
        \\    const uint kq = ck[q];
        \\    if (kq > kt) {
        \\      sushi_neumaier_add(s_gt, s_gt_c, ce2[q]);
        \\    } else if (kq == kt && ci2[q] < it) {
        \\      ++tie_before;
        \\    }
        \\  }
        \\  float pre_s = s_bel_s, pre_c = s_bel_c;
        \\  sushi_neumaier_add(pre_s, pre_c, s_gt);
        \\  sushi_neumaier_add(pre_s, pre_c, s_gt_c);
        \\  const float above = have ? ((pre_s + pre_c) + float(tie_before) * ce2[tid]) : 0.0f;
        \\  if (have && above < pz && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
        \\    const float s = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
        \\    if (s > best || (s == best && it < bi)) { best = s; bi = it; }
        \\  }
        \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\  SD1_ARGMAX_REDUCE(best, bi, ps_b, ps_i, NSG, fb, fi);
        \\  if (tid == 0u) {
        \\    if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\    tok_out[0] = fi;
        \\  }
        \\  return;
        \\}
        \\// More than TG items across sub_lo..sub_hi: exact coalesced tau radix fallback.
        \\float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\SD1_NUCLEUS_DESCENT(row_x, ps_b, ps_i, fb, fi);
        \\if (tid == 0u) {
        \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
        \\  tok_out[0] = fi;
        \\}
    ;

    pub const REJ_PAR_HEADER = SD1_HEADER ++ "\n" ++
        \\#define REJ_G 16u
        \\#define REJ_TG 256u
        \\#define REJ_NB 64u
        \\#define REJ_SUB 256u
        \\#define REJ_SCALE 16384.0f
        \\#define REJ_INV_SCALE (1.0f / 16384.0f)
        \\#define REJ_CE2 1024u
        \\static_assert(2u * REJ_SUB <= REJ_CE2, "ce2 must hold 2 * REJ_SUB");
        \\static_assert(32u * 32u <= REJ_CE2, "ce2 must hold 32x32 pfc_");
        \\static inline uint rej_side_row(uint sid, uint total_rows) { return (sid < total_rows) ? sid : (sid - total_rows); }
        \\static inline bool rej_is_v4(uint r, uint v, ulong addr, ulong sz4) { return ((size_t(r) * v) & 3u) == 0u && ((addr & (sz4 - 1u)) == 0u); }
        \\#define REJ_SIDE_PTR(vp_, dp_, sid_, rows_) (((sid_) < (rows_)) ? ((vp_) + size_t(sid_) * V) : ((dp_) + size_t((sid_) - (rows_)) * V))
        \\#define REJ_NEUMAIER_DESCENT(row_x_, ps_z_, ps_zc_, m_, pz_, do_m_, lmp_, f_inv_z_, f_lk_, f_li_) do { \
        \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2; \
        \\  uint tau_ = 0u; \
        \\  float above_s_ = 0.0f, above_c_ = 0.0f; \
        \\  for (uint r_ = 0u; r_ < 7u; ++r_) { \
        \\    const uint shift_ = SD_SHIFT(r_), nb_ = SD_BINS(r_), up_ = SD_UP(r_); \
        \\    sushi_draw_masses bins_ = {}; \
        \\    sushi_draw_masses bins_c_ = {}; \
        \\    SD_FOREACH_V4((row_x_), V, tid, uint(TG), v4, v, id_, { \
        \\      const uint k_ = sushi_draw_key(v); \
        \\      if (v > -INFINITY && (r_ == 0u || (k_ >> up_) == (tau_ >> up_))) { \
        \\        const float e_ = metal::precise::exp(v - (m_)); \
        \\        const uint b_ = (k_ >> shift_) & (nb_ - 1u); \
        \\        float bs_ = bins_[b_]; float bc_ = bins_c_[b_]; \
        \\        sushi_neumaier_add(bs_, bc_, e_); \
        \\        bins_[b_] = bs_; bins_c_[b_] = bc_; \
        \\      } \
        \\    }); \
        \\    for (uint d_ = 0u; d_ < nb_; ++d_) { \
        \\      float bs_ = bins_[d_], bc_ = bins_c_[d_]; \
        \\      sushi_neumaier_simd(bs_, bc_); \
        \\      if (lane == 0u) { pf[sg][d_] = bs_; pfc_[sg][d_] = bc_; } \
        \\    } \
        \\    SD_BARRIER; \
        \\    if (sg == 0u) { \
        \\      float t_s_ = 0.0f, t_c_ = 0.0f; \
        \\      if (lane < nb_) for (uint g_ = 0u; g_ < NSG; ++g_) { \
        \\        sushi_neumaier_add(t_s_, t_c_, pf[g_][nb_ - 1u - lane]); \
        \\        sushi_neumaier_add(t_s_, t_c_, pfc_[g_][nb_ - 1u - lane]); \
        \\      } \
        \\      float exc_s_ = above_s_, exc_c_ = above_c_; \
        \\      for (uint q_ = 0u; q_ < nb_; ++q_) { \
        \\        const float qs_ = metal::simd_shuffle(t_s_, q_); \
        \\        const float qc_ = metal::simd_shuffle(t_c_, q_); \
        \\        if (q_ < lane) { sushi_neumaier_add(exc_s_, exc_c_, qs_); sushi_neumaier_add(exc_s_, exc_c_, qc_); } \
        \\      } \
        \\      float inc_s_ = exc_s_, inc_c_ = exc_c_; \
        \\      sushi_neumaier_add(inc_s_, inc_c_, t_s_); sushi_neumaier_add(inc_s_, inc_c_, t_c_); \
        \\      const uint sel_ = metal::min(metal::simd_min((lane < nb_ && (inc_s_ + inc_c_) >= (pz_)) ? lane : 0xFFu), nb_ - 1u); \
        \\      above_s_ = metal::simd_shuffle(exc_s_, sel_); above_c_ = metal::simd_shuffle(exc_c_, sel_); \
        \\      if (lane == 0u) { su[0] = nb_ - 1u - sel_; sf[0] = above_s_ + above_c_; } \
        \\    } \
        \\    SD_BARRIER; \
        \\    tau_ |= su[0] << shift_; \
        \\  } \
        \\  const float s_gt_ = sf[0]; \
        \\  const float e_tau_ = metal::precise::exp(sushi_draw_unkey(tau_) - (m_)); \
        \\  const uint STRIPE_ = (uint(V) + uint(TG) - 1u) / uint(TG); \
        \\  const uint i0_ = tid * STRIPE_; \
        \\  const uint n_ = i0_ < uint(V) ? metal::min(STRIPE_, uint(V) - i0_) : 0u; \
        \\  const device T* x = (row_x_) + i0_; \
        \\  uint base_p_ = 0u; \
        \\  { uint c_ = 0u; for (uint j_ = 0u; j_ < n_; ++j_) { const uint k_ = sushi_draw_key(SD_VAL(j_)); c_ += (k_ == tau_) ? 1u : 0u; } \
        \\    const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
        \\    uint b_ = pre_; for (uint g_ = 0u; g_ < sg; ++g_) b_ += pu[g_][32]; base_p_ = b_; SD_BARRIER; } \
        \\  uint po_ = 0u; \
        \\  float lz_s_ = 0.0f, lz_c_ = 0.0f; \
        \\  uint lk_ = 0xFFFFFFFFu; uint li_ = 0u; \
        \\  for (uint j_ = 0u; j_ < n_; ++j_) { \
        \\    const float v = SD_VAL(j_); const uint k_ = sushi_draw_key(v); \
        \\    const bool keep_ = (k_ > tau_ || (k_ == tau_ && s_gt_ + float(base_p_ + po_++) * e_tau_ < (pz_))) && (!(do_m_) || v - (m_) >= (lmp_)); \
        \\    if (keep_ && v > -INFINITY) { \
        \\      sushi_neumaier_add(lz_s_, lz_c_, metal::precise::exp(v - (m_))); \
        \\      const uint id_ = i0_ + j_; \
        \\      if (k_ < lk_ || (k_ == lk_ && id_ > li_)) { lk_ = k_; li_ = id_; } \
        \\    } \
        \\  } \
        \\  sushi_neumaier_simd(lz_s_, lz_c_); \
        \\  const uint sk_ = metal::simd_min(lk_); \
        \\  const uint si_ = metal::simd_max(lk_ == sk_ ? li_ : 0u); \
        \\  if (lane == 0u) { (ps_z_)[sg] = lz_s_; (ps_zc_)[sg] = lz_c_; pu[sg][32] = sk_; pi[sg] = si_; } \
        \\  SD_BARRIER; \
        \\  float zs_ = 0.0f, zc_ = 0.0f; uint bk_ = 0xFFFFFFFFu; uint bi_l_ = 0u; \
        \\  for (uint g_ = 0u; g_ < NSG; ++g_) { \
        \\    sushi_neumaier_add(zs_, zc_, (ps_z_)[g_]); sushi_neumaier_add(zs_, zc_, (ps_zc_)[g_]); \
        \\    const uint gk_ = pu[g_][32]; const uint gi_ = pi[g_]; \
        \\    if (gk_ < bk_ || (gk_ == bk_ && gi_ > bi_l_)) { bk_ = gk_; bi_l_ = gi_; } \
        \\  } \
        \\  SD_BARRIER; \
        \\  const float z_tot_ = zs_ + zc_; \
        \\  (f_inv_z_) = (z_tot_ > 0.0f) ? (1.0f / z_tot_) : 0.0f; \
        \\  (f_lk_) = bk_; (f_li_) = bi_l_; \
        \\} while (false)
    ;

    pub const REJ_P1_SOURCE =
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sid = threadgroup_position_in_grid.y;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint total_rows = uparams[3];
        \\const float inv_t = fparams[0];
        \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
        \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
        \\float mx = -INFINITY;
        \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, { mx = metal::max(mx, v); });
        \\mx = metal::simd_max(mx);
        \\threadgroup float sm[8];
        \\if (lane == 0u) sm[sg] = mx;
        \\SD_BARRIER;
        \\if (tid == 0u) {
        \\  float fb = sm[0];
        \\  for (uint g = 1u; g < 8u; ++g) fb = metal::max(fb, sm[g]);
        \\  pm[sid * REJ_G + gid] = fb;
        \\}
    ;

    pub const REJ_P2_SOURCE =
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sid = threadgroup_position_in_grid.y;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const uint top_k = uparams[0];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint total_rows = uparams[3];
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\if (!do_k && !do_p && do_m) return;
        \\float m = -INFINITY;
        \\for (uint g = 0u; g < REJ_G; ++g) m = metal::max(m, pm[sid * REJ_G + g]);
        \\if (!(m > -INFINITY)) return;
        \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
        \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
        \\const bool want_h = do_k || do_p;
        \\const bool want_m = !do_k && do_p;
        \\const bool want_z = !do_k;
        \\threadgroup atomic_uint th[REJ_NB];
        \\threadgroup atomic_uint tm[REJ_NB];
        \\if (want_h && tid < REJ_NB) {
        \\  atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
        \\  if (want_m) atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
        \\}
        \\if (want_h) SD_BARRIER;
        \\float zs = 0.0f, zc = 0.0f;
        \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, {
        \\  if (v > -INFINITY) {
        \\    const uint b = sd1_bin(m, v);
        \\    if (want_h) atomic_fetch_add_explicit(&th[b], 1u, memory_order_relaxed);
        \\    if (want_z) {
        \\      const float e = metal::precise::exp(v - m);
        \\      sushi_neumaier_add(zs, zc, e);
        \\      if (want_m) {
        \\        const float bs = (b < 63u) ? metal::precise::exp(float(b) * 0.5f) : 1.0f;
        \\        atomic_fetch_add_explicit(&tm[b], uint(metal::min(e * bs * REJ_SCALE, REJ_SCALE)), memory_order_relaxed);
        \\      }
        \\    }
        \\  }
        \\});
        \\if (want_z) {
        \\  sushi_neumaier_simd(zs, zc);
        \\  if (lane == 0u) {
        \\    gz[(sid * REJ_G + gid) * 16u + sg * 2u + 0u] = zs;
        \\    gz[(sid * REJ_G + gid) * 16u + sg * 2u + 1u] = zc;
        \\  }
        \\}
        \\if (want_h) {
        \\  SD_BARRIER;
        \\  if (tid < REJ_NB) {
        \\    gh[(sid * REJ_G + gid) * REJ_NB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
        \\    if (want_m) gm[(sid * REJ_G + gid) * REJ_NB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
        \\  }
        \\}
    ;

    pub const REJ_P3_SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint sid = threadgroup_position_in_grid.y;
        \\const uint NSG = uint(TG) / 32u;
        \\const float inv_t = fparams[0];
        \\const float top_p = fparams[1];
        \\const float lmp = fparams[2];
        \\const uint top_k = uparams[0];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint total_rows = uparams[3];
        \\const bool do_k = top_k > 0u && top_k < uint(V);
        \\const bool do_p = top_p < 1.0f;
        \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
        \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[3];
        \\threadgroup float sf[2];
        \\threadgroup float psf[64];
        \\threadgroup uint* pi = (threadgroup uint*)psf;
        \\threadgroup float* ps_z = psf + 32u;
        \\threadgroup float ps_zc[32];
        \\threadgroup float ps_z2[32];
        \\threadgroup float ps_z2c[32];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[SD_CACHE];
        \\threadgroup float ce2[REJ_CE2];
        \\
        \\float m = -INFINITY;
        \\for (uint g = 0u; g < REJ_G; ++g) m = metal::max(m, pm[sid * REJ_G + g]);
        \\if (!(m > -INFINITY)) {
        \\  if (tid == 0u) {
        \\    uint fb_id = 0u;
        \\    SD_FALLBACK(fb_id, row_x);
        \\    stats[sid * 4u + 0u] = as_type<uint>(-INFINITY);
        \\    stats[sid * 4u + 1u] = 0u;
        \\    stats[sid * 4u + 2u] = 0u;
        \\    stats[sid * 4u + 3u] = fb_id;
        \\    sub_meta[sid * 4u + 0u] = 0u;
        \\  }
        \\  return;
        \\}
        \\if (!do_k && !do_p && !do_m) {
        \\  if (tid == 0u) {
        \\    float zs = 0.0f, zc = 0.0f;
        \\    for (uint i = 0u; i < REJ_G * 8u; ++i) {
        \\      sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 0u]);
        \\      sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 1u]);
        \\    }
        \\    const float z_tot = zs + zc;
        \\    stats[sid * 4u + 0u] = as_type<uint>(m);
        \\    stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
        \\    stats[sid * 4u + 2u] = 0u;
        \\    stats[sid * 4u + 3u] = 0xFFFFFFFFu;
        \\    sub_meta[sid * 4u + 0u] = 0u;
        \\  }
        \\  return;
        \\}
        \\uint cut = 63u, total = 0u;
        \\float pz = 0.0f;
        \\bool go_sub = false;
        \\if (do_k || do_p) {
        \\  threadgroup uint h_cnt[REJ_NB];
        \\  threadgroup float h_lo[REJ_NB], h_hi[REJ_NB];
        \\  if (tid < REJ_NB) {
        \\    uint c = 0u; ulong sm = 0ul;
        \\    for (uint g = 0u; g < REJ_G; ++g) {
        \\      c += gh[(sid * REJ_G + g) * REJ_NB + tid];
        \\      if (!do_k && do_p) sm += ulong(gm[(sid * REJ_G + g) * REJ_NB + tid]);
        \\    }
        \\    h_cnt[tid] = c;
        \\    if (!do_k && do_p) {
        \\      const float inv_bs = (tid < 63u) ? metal::precise::exp(-float(tid) * 0.5f) : 1.0f;
        \\      const float lm = float(sm) * REJ_INV_SCALE;
        \\      h_lo[tid] = lm * inv_bs;
        \\      h_hi[tid] = (lm + float(c) * REJ_INV_SCALE) * inv_bs;
        \\    }
        \\  }
        \\  SD_BARRIER;
        \\  if (tid == 0u) {
        \\    uint c_cut = 63u, c_tot = 0u, sub_flag = 0u;
        \\    float c_pz = 0.0f;
        \\    if (do_k) {
        \\      uint cc = 0u;
        \\      for (uint b = 0u; b < REJ_NB; ++b) {
        \\        cc += h_cnt[b];
        \\        if (cc >= top_k) { c_cut = b; c_tot = cc; break; }
        \\      }
        \\    } else {
        \\      float zs = 0.0f, zc = 0.0f;
        \\      for (uint i = 0u; i < REJ_G * 8u; ++i) {
        \\        sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 0u]);
        \\        sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 1u]);
        \\      }
        \\      const float z_full = zs + zc;
        \\      c_pz = metal::max(top_p, 1.17549435e-38f) * z_full;
        \\      const float pad = c_pz * 1e-4f;
        \\      float sl_s = 0.0f, sl_c = 0.0f, sh_s = 0.0f, sh_c = 0.0f;
        \\      uint cut_lo = 63u, cut_hi = 63u, cc = 0u;
        \\      for (uint b = 0u; b < REJ_NB; ++b) {
        \\        cc += h_cnt[b];
        \\        sushi_neumaier_add(sl_s, sl_c, h_lo[b]);
        \\        sushi_neumaier_add(sh_s, sh_c, h_hi[b]);
        \\        if (cut_lo == 63u && (sh_s + sh_c) + pad >= c_pz) { cut_lo = b; c_tot = cc; }
        \\        if (cut_hi == 63u && (sl_s + sl_c) - pad >= c_pz) { cut_hi = b; break; }
        \\      }
        \\      c_cut = (cut_lo == cut_hi) ? cut_lo : 63u;
        \\      if (!do_m && c_cut < 63u && c_tot > SD_CAP) sub_flag = 2u;
        \\    }
        \\    su[0] = c_cut; su[1] = c_tot; su[2] = sub_flag; sf[0] = c_pz;
        \\  }
        \\  SD_BARRIER;
        \\  cut = su[0]; total = su[1]; go_sub = su[2] == 2u; pz = sf[0];
        \\  if (go_sub) {
        \\    if (tid == 0u) {
        \\      sub_meta[sid * 4u + 0u] = 2u;
        \\      sub_meta[sid * 4u + 1u] = cut;
        \\      sub_meta[sid * 4u + 2u] = as_type<uint>(m);
        \\      sub_meta[sid * 4u + 3u] = as_type<uint>(pz);
        \\    }
        \\    return;
        \\  }
        \\  if (cut < 63u && total > 0u && total <= SD_CAP) {
        \\    uint mine = 0u;
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      if (v > -INFINITY && sd1_bin(m, v) <= cut) mine += 1u;
        \\    });
        \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\    const uint tot = metal::simd_sum(mine);
        \\    if (lane == 0u) pu[sg][32] = tot;
        \\    SD_BARRIER;
        \\    uint at = pre;
        \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\    SD_BARRIER;
        \\    float rest_s = 0.0f, rest_c = 0.0f;
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      if (v > -INFINITY) {
        \\        if (sd1_bin(m, v) <= cut) { SD_APPEND(id_); }
        \\        else if (!do_k && do_p) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
        \\      }
        \\    });
        \\    sushi_neumaier_simd(rest_s, rest_c);
        \\    if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
        \\    SD_BARRIER;
        \\    const uint t = tid;
        \\    const bool have = t < total;
        \\    const uint it = have ? ci2[t] : 0u;
        \\    const uint kt = have ? SD_KEY(t, it) : 0u;
        \\    uint rank = 0u, tie_before = 0u;
        \\    float gt_s = 0.0f, gt_c = 0.0f;
        \\    if (have) for (uint q = 0u; q < total; ++q) {
        \\      const uint kq = SD_KEY(q, ci2[q]);
        \\      if (kq > kt) { rank += 1u; if (do_p) sushi_neumaier_add(gt_s, gt_c, SD_MASS(q, ci2[q])); }
        \\      else if (kq == kt && ci2[q] < it) { rank += 1u; tie_before += 1u; }
        \\    }
        \\    const float above = (have && do_p) ? ((gt_s + gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
        \\    const bool ink = have && (!do_k || rank < top_k);
        \\    float zs = 0.0f;
        \\    if (do_p) {
        \\      float ss = ink ? SD_MASS(t, it) : 0.0f, sc = 0.0f;
        \\      sushi_neumaier_simd(ss, sc);
        \\      if (lane == 0u) { ps_z2[sg] = ss; ps_z2c[sg] = sc; }
        \\      SD_BARRIER;
        \\      float z_sum = 0.0f, z_comp = 0.0f;
        \\      for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z2c[g]);
        \\      }
        \\      if (!do_k) for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_sum, z_comp, ps_z[g]);
        \\        sushi_neumaier_add(z_sum, z_comp, ps_zc[g]);
        \\      }
        \\      zs = z_sum + z_comp;
        \\    }
        \\    SD_BARRIER;
        \\    const bool keep = ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp);
        \\    const float kz = metal::simd_sum(keep ? SD_MASS(t, it) : 0.0f);
        \\    const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
        \\    if (lane == 0u) { pf[sg][32] = kz; pi[sg] = mr1; }
        \\    SD_BARRIER;
        \\    float z_tot = 0.0f; uint max_r1 = 0u;
        \\    for (uint g = 0u; g < NSG; ++g) { z_tot += pf[g][32]; max_r1 = metal::max(max_r1, pi[g]); }
        \\    if (tid == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
        \\    SD_BARRIER;
        \\    if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
        \\    SD_BARRIER;
        \\    if (tid == 0u) {
        \\      stats[sid * 4u + 0u] = as_type<uint>(m);
        \\      stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
        \\      stats[sid * 4u + 2u] = su[0];
        \\      stats[sid * 4u + 3u] = su[1];
        \\      sub_meta[sid * 4u + 0u] = 0u;
        \\    }
        \\    return;
        \\  }
        \\}
        \\// Fallback: exact coalesced radix descent (all S sides still run in parallel).
        \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
        \\const uint i0 = tid * STRIPE;
        \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
        \\const device T* x = row_x + i0;
        \\uint kth = 0u, tk = 0u, base_k = 0u;
        \\if (do_k) {
        \\  uint above = 0u;
        \\  for (uint r = 0u; r < 7u; ++r) {
        \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\    sushi_draw_counts bins = {};
        \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\      const uint k = sushi_draw_key(v);
        \\      if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
        \\    });
        \\    for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
        \\    SD_BARRIER;
        \\    if (sg == 0u) {
        \\      uint t = 0u;
        \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
        \\      const uint exc = above + metal::simd_prefix_exclusive_sum(t);
        \\      const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
        \\      above = metal::simd_sum(lane == sel ? exc : 0u);
        \\      const uint eq = metal::simd_sum(lane == sel ? t : 0u);
        \\      if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
        \\    }
        \\    SD_BARRIER;
        \\    kth |= su[0] << shift;
        \\  }
        \\  tk = top_k - su[1];
        \\  if (tk < su[2]) SD_BASE(base_k, k == kth, false);
        \\}
        \\if (!do_k && do_p) {
        \\  float f_inv_z = 0.0f; uint f_lk = 0u, f_li = 0u;
        \\  REJ_NEUMAIER_DESCENT(row_x, ps_z, ps_zc, m, pz, do_m, lmp, f_inv_z, f_lk, f_li);
        \\  if (tid == 0u) {
        \\    stats[sid * 4u + 0u] = as_type<uint>(m);
        \\    stats[sid * 4u + 1u] = as_type<uint>(f_inv_z);
        \\    stats[sid * 4u + 2u] = f_lk;
        \\    stats[sid * 4u + 3u] = f_li;
        \\    sub_meta[sid * 4u + 0u] = 0u;
        \\  }
        \\  return;
        \\}
        \\uint tau = 0u, base_p = 0u;
        \\float s_gt = 0.0f, e_tau = 0.0f, pz_k = 0.0f;
        \\if (do_p) {
        \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2;
        \\  float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
        \\  for (uint r = 0u; r < 7u; ++r) {
        \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
        \\    sushi_draw_masses bins = {}; sushi_draw_masses bins_c = {};
        \\    float zr_s = 0.0f, zr_c = 0.0f;
        \\    uint ko = 0u;
        \\    for (uint j = 0u; j < n; ++j) {
        \\      const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
        \\      if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
        \\        const float e = metal::precise::exp(v - m);
        \\        const uint b_ = (k >> shift) & (nb - 1u);
        \\        float bs_ = bins[b_]; float bc_ = bins_c[b_];
        \\        sushi_neumaier_add(bs_, bc_, e);
        \\        bins[b_] = bs_; bins_c[b_] = bc_;
        \\        if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
        \\      }
        \\    }
        \\    if (r == 0u) {
        \\      sushi_neumaier_simd(zr_s, zr_c);
        \\      if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
        \\    }
        \\    for (uint d = 0u; d < nb; ++d) {
        \\      float bs_ = bins[d], bc_ = bins_c[d];
        \\      sushi_neumaier_simd(bs_, bc_);
        \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; }
        \\    }
        \\    SD_BARRIER;
        \\    if (sg == 0u) {
        \\      float t_s = 0.0f, t_c = 0.0f;
        \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
        \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]);
        \\      }
        \\      if (r == 0u) {
        \\        if (lane == 0u) {
        \\          float zs = 0.0f, zc = 0.0f;
        \\          for (uint g = 0u; g < NSG; ++g) { sushi_neumaier_add(zs, zc, ps_z[g]); sushi_neumaier_add(zs, zc, ps_zc[g]); }
        \\          lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
        \\        }
        \\        lim = metal::simd_shuffle(lim, 0u);
        \\      }
        \\      float exc_s = above_s, exc_c = above_c;
        \\      for (uint q = 0u; q < nb; ++q) {
        \\        const float qs = metal::simd_shuffle(t_s, q);
        \\        const float qc = metal::simd_shuffle(t_c, q);
        \\        if (q < lane) { sushi_neumaier_add(exc_s, exc_c, qs); sushi_neumaier_add(exc_s, exc_c, qc); }
        \\      }
        \\      float inc_s = exc_s, inc_c = exc_c;
        \\      sushi_neumaier_add(inc_s, inc_c, t_s); sushi_neumaier_add(inc_s, inc_c, t_c);
        \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
        \\      above_s = metal::simd_shuffle(exc_s, sel); above_c = metal::simd_shuffle(exc_c, sel);
        \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
        \\    }
        \\    SD_BARRIER;
        \\    tau |= su[0] << shift;
        \\  }
        \\  s_gt = sf[0]; pz_k = sf[1]; e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
        \\  SD_BASE(base_p, ink && k == tau, true);
        \\}
        \\uint ko = 0u, po = 0u;
        \\float lz_s = 0.0f, lz_c = 0.0f;
        \\uint lk = 0xFFFFFFFFu, li = 0u;
        \\for (uint j = 0u; j < n; ++j) {
        \\  const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
        \\  const bool keep = ink && (!do_p || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz_k)) && (!do_m || v - m >= lmp);
        \\  if (keep && v > -INFINITY) {
        \\    sushi_neumaier_add(lz_s, lz_c, metal::precise::exp(v - m));
        \\    const uint id = i0 + j;
        \\    if (k < lk || (k == lk && id > li)) { lk = k; li = id; }
        \\  }
        \\}
        \\sushi_neumaier_simd(lz_s, lz_c);
        \\const uint sk = metal::simd_min(lk);
        \\const uint si = metal::simd_max(lk == sk ? li : 0u);
        \\if (lane == 0u) { ps_z[sg] = lz_s; ps_zc[sg] = lz_c; pu[sg][32] = sk; pi[sg] = si; }
        \\SD_BARRIER;
        \\if (tid == 0u) {
        \\  float zs = 0.0f, zc = 0.0f; uint bk = 0xFFFFFFFFu; uint bi_l = 0u;
        \\  for (uint g = 0u; g < NSG; ++g) {
        \\    sushi_neumaier_add(zs, zc, ps_z[g]); sushi_neumaier_add(zs, zc, ps_zc[g]);
        \\    const uint gk = pu[g][32]; const uint gi = pi[g];
        \\    if (gk < bk || (gk == bk && gi > bi_l)) { bk = gk; bi_l = gi; }
        \\  }
        \\  const float z_tot = zs + zc;
        \\  stats[sid * 4u + 0u] = as_type<uint>(m);
        \\  stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
        \\  stats[sid * 4u + 2u] = bk;
        \\  stats[sid * 4u + 3u] = bi_l;
        \\  sub_meta[sid * 4u + 0u] = 0u;
        \\}
    ;

    pub const REJ_P4_SOURCE =
        \\const uint sid = threadgroup_position_in_grid.y;
        \\if (sub_meta[sid * 4u + 0u] != 2u) return;
        \\const uint gid = threadgroup_position_in_grid.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint cut = sub_meta[sid * 4u + 1u];
        \\const float m = as_type<float>(sub_meta[sid * 4u + 2u]);
        \\const float inv_t = fparams[0];
        \\const uint total_rows = uparams[3];
        \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
        \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
        \\threadgroup atomic_uint th[REJ_SUB];
        \\threadgroup atomic_uint tm[REJ_SUB];
        \\atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
        \\atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
        \\SD_BARRIER;
        \\float s_ab = 0.0f, s_ab_c = 0.0f;
        \\const float b_scale = metal::precise::exp(float(cut) * 0.5f);
        \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, {
        \\  if (v > -INFINITY) {
        \\    const uint b = sd1_bin(m, v);
        \\    if (b < cut) sushi_neumaier_add(s_ab, s_ab_c, metal::precise::exp(v - m));
        \\    else if (b == cut) {
        \\      const uint sb = sd1_sub(m, v, cut);
        \\      const float e = metal::precise::exp(v - m);
        \\      atomic_fetch_add_explicit(&th[sb], 1u, memory_order_relaxed);
        \\      atomic_fetch_add_explicit(&tm[sb], uint(metal::min(e * b_scale * REJ_SCALE, REJ_SCALE)), memory_order_relaxed);
        \\    }
        \\  }
        \\});
        \\sushi_neumaier_simd(s_ab, s_ab_c);
        \\threadgroup float sf_s[8]; threadgroup float sf_sc[8];
        \\if (lane == 0u) { sf_s[sg] = s_ab; sf_sc[sg] = s_ab_c; }
        \\SD_BARRIER;
        \\sub_c[(sid * REJ_G + gid) * REJ_SUB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
        \\sub_f[(sid * REJ_G + gid) * REJ_SUB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
        \\if (tid == 0u) {
        \\  float tot_s = 0.0f, tot_c = 0.0f;
        \\  for (uint g = 0u; g < 8u; ++g) { sushi_neumaier_add(tot_s, tot_c, sf_s[g]); sushi_neumaier_add(tot_s, tot_c, sf_sc[g]); }
        \\  s_above[(sid * REJ_G + gid) * 2u + 0u] = tot_s;
        \\  s_above[(sid * REJ_G + gid) * 2u + 1u] = tot_c;
        \\}
    ;

    pub const REJ_P5_SOURCE =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = sg * 32u + lane;
        \\const uint row = threadgroup_position_in_grid.x;
        \\const uint NSG = uint(TG) / 32u;
        \\const float inv_t = fparams[0];
        \\const float lmp = fparams[2];
        \\const bool do_m = uparams[1] != 0u;
        \\const uint draft_q_rows = uparams[2];
        \\const uint total_rows = uparams[3];
        \\const bool is_stoch = row < draft_q_rows;
        \\const device T* v_row = v_logits + size_t(row) * V;
        \\const device T* d_row = is_stoch ? (d_logits + size_t(row) * V) : v_row;
        \\const bool v4v = rej_is_v4(row, uint(V), ulong(v_row), ulong(sizeof(vec<T, 4>)));
        \\const bool v4d = is_stoch && rej_is_v4(row, uint(V), ulong(d_row), ulong(sizeof(vec<T, 4>)));
        \\const uint d_id = draft_ids[row];
        \\const uint ak0 = keys[row * 6u + 0u], ak1 = keys[row * 6u + 1u];
        \\const uint rk0 = keys[row * 6u + 2u], rk1 = keys[row * 6u + 3u];
        \\const uint bk0 = keys[row * 6u + 4u], bk1 = keys[row * 6u + 5u];
        \\threadgroup uint sd_p[1056];
        \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
        \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
        \\threadgroup uint su[2];
        \\threadgroup float sf[2];
        \\threadgroup float psf[64];
        \\threadgroup uint* pi = (threadgroup uint*)psf;
        \\threadgroup float* ps_z = psf + 32u;
        \\threadgroup float psr[32];
        \\threadgroup float ps_zc[32];
        \\threadgroup uint* ci2 = sd_p;
        \\threadgroup uint ck[SD_CACHE];
        \\threadgroup float ce2[REJ_CE2];
        \\
        \\float m_p = -INFINITY, inv_z_p = 0.0f; uint last_k_p = 0u, last_i_p = 0u;
        \\float m_q = -INFINITY, inv_z_q = 0.0f; uint last_k_q = 0u, last_i_q = 0u;
        \\const uint n_sides = is_stoch ? 2u : 1u;
        \\for (uint side = 0u; side < n_sides; ++side) {
        \\  const uint sid = (side == 0u) ? row : (total_rows + row);
        \\  float fm = 0.0f, fiz = 0.0f; uint flk = 0u, fli = 0u;
        \\  if (sub_meta[sid * 4u + 0u] != 2u) {
        \\    fm = as_type<float>(stats[sid * 4u + 0u]);
        \\    fiz = as_type<float>(stats[sid * 4u + 1u]);
        \\    flk = stats[sid * 4u + 2u];
        \\    fli = stats[sid * 4u + 3u];
        \\  } else {
        \\    const uint cut = sub_meta[sid * 4u + 1u];
        \\    fm = as_type<float>(sub_meta[sid * 4u + 2u]);
        \\    const float pz = as_type<float>(sub_meta[sid * 4u + 3u]);
        \\    const device T* row_x = (side == 0u) ? v_row : d_row;
        \\    const bool v4 = (side == 0u) ? v4v : v4d;
        \\    if (tid < REJ_SUB) {
        \\      uint c_s = 0u; ulong sm_s = 0ul;
        \\      for (uint g = 0u; g < REJ_G; ++g) {
        \\        c_s += sub_c[(sid * REJ_G + g) * REJ_SUB + tid];
        \\        sm_s += ulong(sub_f[(sid * REJ_G + g) * REJ_SUB + tid]);
        \\      }
        \\      const float lo_s = float(sm_s) * REJ_INV_SCALE;
        \\      const float inv_bs = metal::precise::exp(-float(cut) * 0.5f);
        \\      ci2[tid] = c_s;
        \\      ce2[tid] = lo_s * inv_bs;
        \\      ce2[REJ_SUB + tid] = (lo_s + float(c_s) * REJ_INV_SCALE) * inv_bs;
        \\    }
        \\    SD_BARRIER;
        \\    if (tid == 0u) {
        \\      float ab_s = 0.0f, ab_c = 0.0f;
        \\      for (uint g = 0u; g < REJ_G; ++g) {
        \\        sushi_neumaier_add(ab_s, ab_c, s_above[(sid * REJ_G + g) * 2u + 0u]);
        \\        sushi_neumaier_add(ab_s, ab_c, s_above[(sid * REJ_G + g) * 2u + 1u]);
        \\      }
        \\      const float rem = pz - (ab_s + ab_c);
        \\      const float pad = pz * 1e-4f;
        \\      uint sub_lo = 255u, sub_hi = 255u;
        \\      float sl_s = 0.0f, sl_c = 0.0f, sh_s = 0.0f, sh_c = 0.0f;
        \\      for (uint s = 0u; s < REJ_SUB; ++s) {
        \\        sushi_neumaier_add(sl_s, sl_c, ce2[s]);
        \\        sushi_neumaier_add(sh_s, sh_c, ce2[REJ_SUB + s]);
        \\        if (sub_lo == 255u && (sh_s + sh_c) + pad >= rem) sub_lo = s;
        \\        if (sub_hi == 255u && (sl_s + sl_c) - pad >= rem) { sub_hi = s; break; }
        \\      }
        \\      const uint cnt = (rem > 0.0f && sub_lo == sub_hi && sub_lo < 255u && (sh_s + sh_c) + pad >= rem) ? ci2[sub_lo] : (SD_CAP + 1u);
        \\      su[0] = sub_lo; su[1] = cnt; sf[0] = ab_s; sf[1] = ab_c;
        \\    }
        \\    SD_BARRIER;
        \\    const uint sub_lo = su[0];
        \\    const uint total = su[1];
        \\    const float ab_s0 = sf[0], ab_c0 = sf[1];
        \\    bool done = false;
        \\    if (total > 0u && total <= SD_CAP) {
        \\      const float m = fm;
        \\      uint mine = 0u;
        \\      float sa_s = 0.0f, sa_c = 0.0f;
        \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\        if (v > -INFINITY && sd1_bin(fm, v) == cut) {
        \\          const uint sb = sd1_sub(fm, v, cut);
        \\          if (sb < sub_lo) sushi_neumaier_add(sa_s, sa_c, metal::precise::exp(v - fm));
        \\          else if (sb == sub_lo) mine += 1u;
        \\        }
        \\      });
        \\      sushi_neumaier_simd(sa_s, sa_c);
        \\      const uint pre = metal::simd_prefix_exclusive_sum(mine);
        \\      const uint tot = metal::simd_sum(mine);
        \\      if (lane == 0u) { pu[sg][32] = tot; ps_z[sg] = sa_s; ps_zc[sg] = sa_c; }
        \\      SD_BARRIER;
        \\      uint at = pre;
        \\      for (uint g = 0u; g < sg; ++g) at += pu[g][32];
        \\      float p_s = ab_s0, p_c = ab_c0;
        \\      for (uint g = 0u; g < NSG; ++g) { sushi_neumaier_add(p_s, p_c, ps_z[g]); sushi_neumaier_add(p_s, p_c, ps_zc[g]); }
        \\      SD_BARRIER;
        \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
        \\        if (v > -INFINITY && sd1_bin(fm, v) == cut && sd1_sub(fm, v, cut) == sub_lo) { SD_APPEND(id_); }
        \\      });
        \\      SD_BARRIER;
        \\      const uint t = tid;
        \\      const bool have = t < total;
        \\      const uint it = have ? ci2[t] : 0u;
        \\      const uint kt = have ? SD_KEY(t, it) : 0u;
        \\      uint rank = 0u, tie_before = 0u;
        \\      float gt_s = p_s, gt_c = p_c;
        \\      if (have) for (uint q = 0u; q < total; ++q) {
        \\        const uint kq = SD_KEY(q, ci2[q]);
        \\        if (kq > kt) { rank += 1u; sushi_neumaier_add(gt_s, gt_c, SD_MASS(q, ci2[q])); }
        \\        else if (kq == kt && ci2[q] < it) { rank += 1u; tie_before += 1u; }
        \\      }
        \\      const float above = have ? ((gt_s + gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
        \\      const bool keep = have && (above < pz);
        \\      float ks = keep ? SD_MASS(t, it) : 0.0f, kc = 0.0f;
        \\      sushi_neumaier_simd(ks, kc);
        \\      const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
        \\      if (lane == 0u) { ps_z[sg] = ks; ps_zc[sg] = kc; pi[sg] = mr1; }
        \\      SD_BARRIER;
        \\      float z_s = p_s, z_c = p_c; uint max_r1 = 0u;
        \\      for (uint g = 0u; g < NSG; ++g) {
        \\        sushi_neumaier_add(z_s, z_c, ps_z[g]); sushi_neumaier_add(z_s, z_c, ps_zc[g]);
        \\        max_r1 = metal::max(max_r1, pi[g]);
        \\      }
        \\      if (tid == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
        \\      SD_BARRIER;
        \\      if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
        \\      SD_BARRIER;
        \\      if (max_r1 > 0u) {
        \\        const float z_tot = z_s + z_c;
        \\        fiz = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
        \\        flk = su[0]; fli = su[1];
        \\        done = true;
        \\      }
        \\    }
        \\    if (!done) {
        \\      REJ_NEUMAIER_DESCENT(row_x, ps_z, ps_zc, fm, pz, do_m, lmp, fiz, flk, fli);
        \\    }
        \\  }
        \\  if (side == 0u) { m_p = fm; inv_z_p = fiz; last_k_p = flk; last_i_p = fli; }
        \\  else { m_q = fm; inv_z_q = fiz; last_k_q = flk; last_i_q = fli; }
        \\  SD_BARRIER;
        \\}
        \\if (!is_stoch) {
        \\  float best_p = -INFINITY; uint bi_p = 0xFFFFFFFFu;
        \\  if (m_p > -INFINITY) {
        \\    SD_FOREACH_V4(v_row, V, tid, uint(TG), v4v, v, id, {
        \\      if (v > -INFINITY) {
        \\        const uint k = sushi_draw_key(v);
        \\        if (k > last_k_p || (k == last_k_p && id <= last_i_p)) {
        \\          const float sp = v + sushi_draw_gumbel(id, bk0, bk1);
        \\          if (sp > best_p || (sp == best_p && id < bi_p)) { best_p = sp; bi_p = id; }
        \\        }
        \\      }
        \\    });
        \\  }
        \\  const float sb = metal::simd_max(best_p);
        \\  const uint cand = metal::simd_min(best_p == sb ? bi_p : 0xFFFFFFFFu);
        \\  if (lane == 0u) { pf[sg][32] = sb; pi[sg] = cand; }
        \\  SD_BARRIER;
        \\  if (tid == 0u) {
        \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
        \\    for (uint g = 0u; g < NSG; ++g) {
        \\      const float s = pf[g][32]; const uint c = pi[g];
        \\      if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
        \\    }
        \\    const uint tok = (fi == 0xFFFFFFFFu) ? last_i_p : fi;
        \\    const bool is_pm = (row + 1u < total_rows);
        \\    out[row * 2u + 0u] = (is_pm && tok == d_id) ? 1u : 0u;
        \\    out[row * 2u + 1u] = tok;
        \\  }
        \\  return;
        \\}
        \\if (tid == 0u) {
        \\  const float p_d = (d_id < uint(V)) ? sushi_filter_prob(float(v_row[d_id]), d_id, inv_t, m_p, inv_z_p, last_k_p, last_i_p) : 0.0f;
        \\  const float q_d = (d_id < uint(V)) ? sushi_filter_prob(float(d_row[d_id]), d_id, inv_t, m_q, inv_z_q, last_k_q, last_i_q) : 0.0f;
        \\  const float u_acc = sushi_draw_unif(ak0, ak1);
        \\  su[0] = ((p_d > 0.0f) && (q_d <= 0.0f || u_acc * q_d <= p_d)) ? 1u : 0u;
        \\}
        \\SD_BARRIER;
        \\if (su[0] != 0u) {
        \\  if (tid == 0u) { out[row * 2u + 0u] = 1u; out[row * 2u + 1u] = d_id; }
        \\  return;
        \\}
        \\SD_REJECT_RESIDUAL_AND_FALLBACK(v_row, d_row, v4v, v4d, m_p, inv_z_p, last_k_p, last_i_p, m_q, inv_z_q, last_k_q, last_i_q);
    ;
};

// ── src/sparse_select.zig ──
pub const sparse = struct {
    pub const TOPK_BODY =
        \\constexpr uint _TK_CAND_BIG = 1920u;
        \\threadgroup uint _tk_raw[2048u + _TK_CAND_BIG];
        \\threadgroup atomic_uint _tk_gt[32], _tk_eq[32], _tk_cand_n;
        \\threadgroup uint _tk_sel[4], _tk_sg_tot[32];
        \\const uint K = uint(kk[0]);
        \\if (K == 0u || n <= 0) {
        \\} else if (n <= int(K)) {
        \\  for (int _tk_i = int(tid); _tk_i < n; _tk_i += TG) EMIT(uint(_tk_i), _tk_i);
        \\} else {
        \\  const int _tk_nsg = TG / 32;
        \\  const int _tk_sc = (((n + _tk_nsg - 1) / _tk_nsg) + 31) & ~31;
        \\  const int _tk_s0 = int(sg) * _tk_sc, _tk_s1 = metal::min(n, _tk_s0 + _tk_sc);
        \\  auto _tk_add_bin = [&](threadgroup atomic_uint* _tk_h, bool m, uint b) {
        \\    const uint m_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(m)));
        \\    if (m_mask != 0u) {
        \\      const uint lead0 = metal::ctz(m_mask);
        \\      const uint b0 = metal::simd_broadcast(b, ushort(lead0));
        \\      const uint h0 = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(m && b == b0)));
        \\      if (lane == lead0) atomic_fetch_add_explicit(&_tk_h[b0], metal::popcount(h0), metal::memory_order_relaxed);
        \\      const uint rem = m_mask & ~h0;
        \\      if (rem != 0u) {
        \\        const uint lead1 = metal::ctz(rem);
        \\        const uint b1 = metal::simd_broadcast(b, ushort(lead1));
        \\        const uint h1 = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(((rem & (1u << lane)) != 0u) && b == b1)));
        \\        if (lane == lead1) atomic_fetch_add_explicit(&_tk_h[b1], metal::popcount(h1), metal::memory_order_relaxed);
        \\        if (((rem & ~h1) & (1u << lane)) != 0u) atomic_fetch_add_explicit(&_tk_h[b], 1u, metal::memory_order_relaxed);
        \\      }
        \\    }
        \\  };
        \\  auto _tk_pick_bin = [&](threadgroup atomic_uint* _tk_h, uint nbins, uint shift, uint prefix_in, uint krem_in) {
        \\    const uint b_per_lane = (nbins + uint(TG) - 1u) / uint(TG);
        \\    const uint b_per_sg = b_per_lane * 32u;
        \\    const uint sg_base = uint(sg) * b_per_sg;
        \\    uint l_tot = 0u;
        \\    for (uint j = 0u; j < b_per_lane; ++j) {
        \\      const uint off = sg_base + lane * b_per_lane + j;
        \\      if (off < nbins) l_tot += atomic_load_explicit(&_tk_h[(nbins - 1u) - off], metal::memory_order_relaxed);
        \\    }
        \\    const uint sg_sum = metal::simd_sum(l_tot);
        \\    if (lane == 0u) _tk_sg_tot[sg] = sg_sum;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    const uint g_val = lane < uint(_tk_nsg) ? _tk_sg_tot[lane] : 0u;
        \\    const uint g_before = metal::simd_prefix_exclusive_sum(g_val);
        \\    const uint sg_before = metal::simd_broadcast(g_before, ushort(sg));
        \\    if (sg_before < krem_in && sg_before + sg_sum >= krem_in) {
        \\      const uint l_before = sg_before + metal::simd_prefix_exclusive_sum(l_tot);
        \\      if (l_before < krem_in && l_before + l_tot >= krem_in) {
        \\        uint acc = l_before;
        \\        uint j = 0u, cj = 0u;
        \\        for (; j < b_per_lane; ++j) {
        \\          const uint off = sg_base + lane * b_per_lane + j;
        \\          if (off >= nbins) break;
        \\          cj = atomic_load_explicit(&_tk_h[(nbins - 1u) - off], metal::memory_order_relaxed);
        \\          if (acc + cj >= krem_in) break;
        \\          acc += cj;
        \\        }
        \\        _tk_sel[0] = prefix_in | (((nbins - 1u) - (sg_base + lane * b_per_lane + j)) << shift);
        \\        _tk_sel[1] = krem_in - acc;
        \\        _tk_sel[2] = (acc + cj == krem_in) ? 1u : 0u;
        \\        _tk_sel[3] = cj;
        \\      }
        \\    }
        \\    if (tid == 0u) atomic_store_explicit(&_tk_cand_n, 0u, metal::memory_order_relaxed);
        \\  };
        \\#define _TK_COUNT_EMIT(KEY_AT, COUNTS_READY) do { \
        \\  uint _tk_sg_gt = 0u, _tk_sg_eq = 0u; \
        \\  if (!(COUNTS_READY)) { \
        \\    for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) { \
        \\      const int _tk_i = _tk_base + int(lane); \
        \\      const bool _tk_v = _tk_i < _tk_s1; \
        \\      const uint _tk_k = _tk_v ? (KEY_AT) : 0u; \
        \\      const bool _tk_is_gt = _tk_v && (_tk_exact ? (_tk_k >= _tk_prefix) : (_tk_k > _tk_prefix)); \
        \\      const bool _tk_is_eq = _tk_v && !_tk_exact && (_tk_k == _tk_prefix); \
        \\      _tk_sg_gt += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt)))); \
        \\      _tk_sg_eq += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq)))); \
        \\    } \
        \\    if (lane == 0u) { \
        \\      atomic_store_explicit(&_tk_gt[sg], _tk_sg_gt, metal::memory_order_relaxed); \
        \\      atomic_store_explicit(&_tk_eq[sg], _tk_sg_eq, metal::memory_order_relaxed); \
        \\    } \
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
        \\  } else { \
        \\    _tk_sg_gt = atomic_load_explicit(&_tk_gt[sg], metal::memory_order_relaxed); \
        \\    _tk_sg_eq = atomic_load_explicit(&_tk_eq[sg], metal::memory_order_relaxed); \
        \\  } \
        \\  uint _tk_eq_before = 0u, _tk_pos = 0u; \
        \\  for (uint _tk_g = 0u; _tk_g < sg; ++_tk_g) { \
        \\    const uint _tk_geq = atomic_load_explicit(&_tk_eq[_tk_g], metal::memory_order_relaxed); \
        \\    const uint _tk_gtake = _tk_eq_before >= _tk_krem ? 0u : metal::min(_tk_geq, _tk_krem - _tk_eq_before); \
        \\    _tk_eq_before += _tk_geq; \
        \\    _tk_pos += atomic_load_explicit(&_tk_gt[_tk_g], metal::memory_order_relaxed) + _tk_gtake; \
        \\  } \
        \\  const uint _tk_take_sg = _tk_eq_before >= _tk_krem ? 0u : metal::min(_tk_sg_eq, _tk_krem - _tk_eq_before); \
        \\  if (_tk_sg_gt + _tk_take_sg > 0u) { \
        \\    uint _tk_taken = 0u; \
        \\    for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) { \
        \\      const int _tk_i = _tk_base + int(lane); \
        \\      const bool _tk_v = _tk_i < _tk_s1; \
        \\      const uint _tk_k = _tk_v ? (KEY_AT) : 0u; \
        \\      const bool _tk_is_gt = _tk_v && (_tk_exact ? (_tk_k >= _tk_prefix) : (_tk_k > _tk_prefix)); \
        \\      const bool _tk_is_eq = _tk_v && !_tk_exact && (_tk_k == _tk_prefix); \
        \\      const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq))); \
        \\      const uint _tk_eq_bl = metal::popcount(_tk_eq_m & ((1u << lane) - 1u)); \
        \\      const bool _tk_take_me = _tk_is_eq && (_tk_taken + _tk_eq_bl < _tk_take_sg); \
        \\      const bool _tk_pick = _tk_is_gt || _tk_take_me; \
        \\      const uint _tk_pk_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_pick))); \
        \\      if (_tk_pick) { \
        \\        const uint _tk_off = metal::popcount(_tk_pk_m & ((1u << lane) - 1u)); \
        \\        EMIT(_tk_pos + _tk_off, _tk_i); \
        \\      } \
        \\      _tk_pos += metal::popcount(_tk_pk_m); \
        \\      _tk_taken += metal::popcount(_tk_eq_m); \
        \\    } \
        \\  } \
        \\} while (false)
        \\  uint _tk_prefix = 0u, _tk_krem = K, _tk_cnt = 0u;
        \\  bool _tk_exact = false;
        \\  if (n <= 2048) {
        \\    // Single global read: cache all n keys in TG `_tk_cand` (8 KiB) and run 10+10+10+2-bit radix passes
        \\    // in `_tk_hist` (1024 bins = 4 KiB) from TG SRAM.
        \\    threadgroup uint* _tk_cand = _tk_raw;
        \\    threadgroup atomic_uint* _tk_hist = reinterpret_cast<threadgroup atomic_uint*>(_tk_raw + 2048u);
        \\    for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\      const int _tk_i = _tk_base + int(lane);
        \\      const bool _tk_v = _tk_i < n;
        \\      const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\      if (_tk_v) _tk_cand[_tk_i] = _tk_k;
        \\      _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 22);
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    _tk_pick_bin(_tk_hist, 1024u, 22u, _tk_prefix, _tk_krem);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\    if (!_tk_exact) {
        \\      for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFC00000u) == _tk_prefix), (_tk_k >> 12) & 1023u);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_pick_bin(_tk_hist, 1024u, 12u, _tk_prefix, _tk_krem);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\    }
        \\    if (!_tk_exact) {
        \\      for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFF000u) == _tk_prefix), (_tk_k >> 2) & 1023u);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_pick_bin(_tk_hist, 1024u, 2u, _tk_prefix, _tk_krem);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\    }
        \\    if (!_tk_exact) {
        \\      for (uint _tk_b = tid; _tk_b < 4u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? _tk_cand[_tk_i] : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFFFFCu) == _tk_prefix), _tk_k & 3u);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_pick_bin(_tk_hist, 4u, 0u, _tk_prefix, _tk_krem);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\    }
        \\    _TK_COUNT_EMIT(_tk_cand[_tk_i], false);
        \\  } else {
        \\    threadgroup atomic_uint* _tk_hist = reinterpret_cast<threadgroup atomic_uint*>(_tk_raw);
        \\    threadgroup uint* _tk_cand = _tk_raw + 2048u;
        \\    for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#if TOPK_HAS_F4
        \\    if (((reinterpret_cast<size_t>(xr) & 15u) == 0u) && n >= 4) {
        \\      const int _tk_n4 = n >> 2;
        \\      const device float4* _tk_xr4 = reinterpret_cast<const device float4*>(xr);
        \\      for (int _tk_base4 = int(sg) * 32; _tk_base4 < _tk_n4; _tk_base4 += TG) {
        \\        const int _tk_i4 = _tk_base4 + int(lane);
        \\        const bool _tk_v4 = _tk_i4 < _tk_n4;
        \\        const float4 _tk_f4 = _tk_v4 ? _tk_xr4[_tk_i4] : float4(0.0f);
        \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.x) >> 21);
        \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.y) >> 21);
        \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.z) >> 21);
        \\        _tk_add_bin(_tk_hist, _tk_v4, sushi_key(_tk_f4.w) >> 21);
        \\      }
        \\      const int _tk_tail0 = _tk_n4 << 2;
        \\      if (_tk_tail0 < n) {
        \\        const int _tk_i = _tk_tail0 + int(tid);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 21);
        \\      }
        \\    } else
        \\#endif
        \\    {
        \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v, _tk_k >> 21);
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    _tk_pick_bin(_tk_hist, 2048u, 21u, _tk_prefix, _tk_krem);
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u; _tk_cnt = _tk_sel[3];
        \\    bool _tk_counts_ready = false;
        \\    if (!_tk_exact && _tk_cnt <= _TK_CAND_BIG) {
        \\      uint _tk_gt_hi = 0u;
        \\      for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < _tk_s1;
        \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\        const uint _tk_hi = _tk_k & 0xFFE00000u;
        \\        const bool _tk_is_gt_hi = _tk_v && (_tk_hi > _tk_prefix);
        \\        const bool _tk_is_eq_hi = _tk_v && (_tk_hi == _tk_prefix);
        \\        _tk_gt_hi += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt_hi))));
        \\        const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq_hi)));
        \\        if (_tk_eq_m != 0u) {
        \\          uint _tk_slot = 0u;
        \\          if (lane == 0u) _tk_slot = atomic_fetch_add_explicit(&_tk_cand_n, metal::popcount(_tk_eq_m), metal::memory_order_relaxed);
        \\          _tk_slot = metal::simd_broadcast(_tk_slot, ushort(0));
        \\          if (_tk_is_eq_hi) {
        \\            const uint _tk_off = metal::popcount(_tk_eq_m & ((1u << lane) - 1u));
        \\            _tk_cand[_tk_slot + _tk_off] = (sg << 21) | (_tk_k & 0x1FFFFFu);
        \\          }
        \\        }
        \\      }
        \\      if (lane == 0u) {
        \\        atomic_store_explicit(&_tk_gt[sg], _tk_gt_hi, metal::memory_order_relaxed);
        \\        atomic_store_explicit(&_tk_eq[sg], 0u, metal::memory_order_relaxed);
        \\      }
        \\      for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
        \\        atomic_fetch_add_explicit(&_tk_hist[(_tk_cand[_tk_idx] >> 10) & 2047u], 1u, metal::memory_order_relaxed);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_pick_bin(_tk_hist, 2048u, 10u, _tk_prefix, _tk_krem);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\      if (!_tk_exact) {
        \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        const uint _tk_pmid = (_tk_prefix >> 10) & 2047u;
        \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
        \\          const uint _tk_e = _tk_cand[_tk_idx];
        \\          if (((_tk_e >> 10) & 2047u) == _tk_pmid) atomic_fetch_add_explicit(&_tk_hist[_tk_e & 1023u], 1u, metal::memory_order_relaxed);
        \\        }
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\      }
        \\      const uint _tk_plo21 = _tk_prefix & 0x1FFFFFu;
        \\      for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
        \\        const uint _tk_e = _tk_cand[_tk_idx];
        \\        const uint _tk_csg = _tk_e >> 21;
        \\        const uint _tk_clo = _tk_e & 0x1FFFFFu;
        \\        if (_tk_exact ? (_tk_clo >= _tk_plo21) : (_tk_clo > _tk_plo21)) atomic_fetch_add_explicit(&_tk_gt[_tk_csg], 1u, metal::memory_order_relaxed);
        \\        else if (!_tk_exact && _tk_clo == _tk_plo21) atomic_fetch_add_explicit(&_tk_eq[_tk_csg], 1u, metal::memory_order_relaxed);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_counts_ready = true;
        \\    } else if (!_tk_exact) {
        \\      for (uint _tk_b = tid; _tk_b < 2048u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\        const int _tk_i = _tk_base + int(lane);
        \\        const bool _tk_v = _tk_i < n;
        \\        const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\        _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFE00000u) == _tk_prefix), (_tk_k >> 10) & 2047u);
        \\      }
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_pick_bin(_tk_hist, 2048u, 10u, _tk_prefix, _tk_krem);
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u; _tk_cnt = _tk_sel[3];
        \\      if (!_tk_exact && _tk_cnt <= _TK_CAND_BIG) {
        \\        uint _tk_gt_hi = 0u;
        \\        for (int _tk_base = _tk_s0; _tk_base < _tk_s1; _tk_base += 32) {
        \\          const int _tk_i = _tk_base + int(lane);
        \\          const bool _tk_v = _tk_i < _tk_s1;
        \\          const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\          const uint _tk_hi = _tk_k & 0xFFFFFC00u;
        \\          const bool _tk_is_gt_hi = _tk_v && (_tk_hi > _tk_prefix);
        \\          const bool _tk_is_eq_hi = _tk_v && (_tk_hi == _tk_prefix);
        \\          _tk_gt_hi += metal::popcount(uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_gt_hi))));
        \\          const uint _tk_eq_m = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(_tk_is_eq_hi)));
        \\          if (_tk_eq_m != 0u) {
        \\            uint _tk_slot = 0u;
        \\            if (lane == 0u) _tk_slot = atomic_fetch_add_explicit(&_tk_cand_n, metal::popcount(_tk_eq_m), metal::memory_order_relaxed);
        \\            _tk_slot = metal::simd_broadcast(_tk_slot, ushort(0));
        \\            if (_tk_is_eq_hi) {
        \\              const uint _tk_off = metal::popcount(_tk_eq_m & ((1u << lane) - 1u));
        \\              _tk_cand[_tk_slot + _tk_off] = (sg << 10) | (_tk_k & 1023u);
        \\            }
        \\          }
        \\        }
        \\        if (lane == 0u) {
        \\          atomic_store_explicit(&_tk_gt[sg], _tk_gt_hi, metal::memory_order_relaxed);
        \\          atomic_store_explicit(&_tk_eq[sg], 0u, metal::memory_order_relaxed);
        \\        }
        \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
        \\          atomic_fetch_add_explicit(&_tk_hist[_tk_cand[_tk_idx] & 1023u], 1u, metal::memory_order_relaxed);
        \\        }
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\        const uint _tk_plo10 = _tk_prefix & 1023u;
        \\        for (uint _tk_idx = tid; _tk_idx < _tk_cnt; _tk_idx += uint(TG)) {
        \\          const uint _tk_e = _tk_cand[_tk_idx];
        \\          const uint _tk_csg = _tk_e >> 10;
        \\          const uint _tk_clo = _tk_e & 1023u;
        \\          if (_tk_exact ? (_tk_clo >= _tk_plo10) : (_tk_clo > _tk_plo10)) atomic_fetch_add_explicit(&_tk_gt[_tk_csg], 1u, metal::memory_order_relaxed);
        \\          else if (!_tk_exact && _tk_clo == _tk_plo10) atomic_fetch_add_explicit(&_tk_eq[_tk_csg], 1u, metal::memory_order_relaxed);
        \\        }
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_counts_ready = true;
        \\      } else if (!_tk_exact) {
        \\        for (uint _tk_b = tid; _tk_b < 1024u; _tk_b += uint(TG)) atomic_store_explicit(&_tk_hist[_tk_b], 0u, metal::memory_order_relaxed);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        for (int _tk_base = int(sg) * 32; _tk_base < n; _tk_base += TG) {
        \\          const int _tk_i = _tk_base + int(lane);
        \\          const bool _tk_v = _tk_i < n;
        \\          const uint _tk_k = _tk_v ? ELEM(_tk_i) : 0u;
        \\          _tk_add_bin(_tk_hist, _tk_v && ((_tk_k & 0xFFFFFC00u) == _tk_prefix), _tk_k & 1023u);
        \\        }
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_pick_bin(_tk_hist, 1024u, 0u, _tk_prefix, _tk_krem);
        \\        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\        _tk_prefix = _tk_sel[0]; _tk_krem = _tk_sel[1]; _tk_exact = _tk_sel[2] != 0u;
        \\      }
        \\    }
        \\    _TK_COUNT_EMIT(ELEM(_tk_i), _tk_counts_ready);
        \\  }
        \\#undef _TK_COUNT_EMIT
        \\}
    ;
    pub const TOPK_PRE =
        \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    ;
    pub const TOPK_SOURCE = TOPK_PRE ++
        \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
        \\const auto xr = x + size_t(l) * n;
        \\#define TOPK_HAS_F4 1
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (i)
        \\
    ++ TOPK_BODY;

    pub const TOPK_CHUNK_SOURCE = TOPK_PRE ++
        \\const int l = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.x, G = kk[1], N = x_shape[1];
        \\const size_t c0 = size_t(N) * g / G;
        \\const int n = int(size_t(N) * (g + 1) / G - c0);
        \\const auto xr = x + size_t(l) * N + c0;
        \\#define TOPK_HAS_F4 1
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) out[(size_t(l) * G + g) * kk[0] + (p)] = int(c0) + (i)
        \\
    ++ TOPK_BODY;

    pub const TOPK_BELOW_SOURCE = TOPK_PRE ++
        \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
        \\const auto xr = x + size_t(l) * n;
        \\#define TOPK_HAS_F4 1
        \\#define ELEM(i) sushi_key(xr[i])
        \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (int(i) < lens[l] ? int(i) : -1)
        \\
    ++ TOPK_BODY;

    pub const TOPK_MERGE_SOURCE = TOPK_PRE ++
        \\const int l = threadgroup_position_in_grid.y, n = ids_shape[1];
        \\const auto xr = x + size_t(l) * x_shape[1];
        \\const auto ir = ids + size_t(l) * n;
        \\#define TOPK_HAS_F4 0
        \\#define ELEM(i) sushi_key(xr[ir[i]])
        \\#define EMIT(p, i) out[size_t(l) * kk[0] + (p)] = ir[i]
        \\
    ++ TOPK_BODY;
    pub const TOPK_HEADER = metal_keys.HEADER ++
        \\inline uint sushi_key(float f) { return sushi_float_key_nan_high(f); }
    ;
    pub const IDX_SCORE_FIRST =
        \\const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
        \\const uint tid = thread_index_in_threadgroup, tgn = threads_per_threadgroup.x;
    ;
    pub const IDX_SCORE_SECOND =
        \\#ifdef SUSHI_METALLIB
        \\constexpr int IH_CAP = 64;
        \\threadgroup float qs[QS_CAP];
        \\#else
        \\constexpr int IH_CAP = IH;
        \\threadgroup float qs[IH * IHD];
        \\#endif
        \\for (uint k = tid; k < uint(IH * IHD); k += tgn) qs[k] = float(q[l * IH * IHD + k]);
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (n >= nb) return;
        \\float dots[IH_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
    ;
    pub const IDX_SCORE_DOT =
        \\for (int j = 0; j < IHD; ++j) {
        \\  const float kv = KEY(j);
        \\  #pragma clang loop unroll(full)
        \\  for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] += qs[h * IHD + j] * kv; }
        \\}
        \\float s = 0.0f;
        \\#pragma clang loop unroll(full)
        \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s += (float(w[l * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f); }
    ;
    pub const IDX_SCORE_TAIL =
        \\const int seen = (meta[0] + l + 1) / meta[1];
        \\scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
    ;
    pub const IDX_SCORE_LAST = IDX_SCORE_DOT ++ IDX_SCORE_TAIL;
    pub const IDX_SCORE_SOURCE: [:0]const u8 = IDX_SCORE_FIRST ++
        \\const int nb = keys_shape[0];
        \\
    ++ IDX_SCORE_SECOND ++
        \\const device KT* kr = keys + size_t(n) * IHD;
        \\#define KEY(j) float(kr[j])
        \\
    ++ IDX_SCORE_LAST;
};

// ── src/tensor/loop_ops.zig ──
pub const loop_ops = struct {
    pub const LOOP_HEADER =
        \\inline float sushi_loop_ld(const device uint8_t* p, size_t idx, int dt) {
        \\  if (dt == SUSHI_DT_BF16) return float(reinterpret_cast<const device bfloat16_t*>(p)[idx]);
        \\  if (dt == SUSHI_DT_F16) return float(reinterpret_cast<const device float16_t*>(p)[idx]);
        \\  return reinterpret_cast<const device float*>(p)[idx];
        \\}
        \\inline void sushi_loop_st(device uint8_t* p, size_t idx, float v, int dt) {
        \\  if (dt == SUSHI_DT_BF16) reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v);
        \\  else if (dt == SUSHI_DT_F16) reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v);
        \\  else reinterpret_cast<device float*>(p)[idx] = v;
        \\}
        \\inline void sushi_loop_cp(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
        \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
        \\    reinterpret_cast<device uint16_t*>(dst)[idx] = reinterpret_cast<const device uint16_t*>(src)[idx];
        \\  } else {
        \\    reinterpret_cast<device uint32_t*>(dst)[idx] = reinterpret_cast<const device uint32_t*>(src)[idx];
        \\  }
        \\}
        \\inline void sushi_loop_cp2(device uint8_t* dst, size_t dst_idx, const device uint8_t* src, size_t src_idx, int dt) {
        \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
        \\    reinterpret_cast<device uint16_t*>(dst)[dst_idx] = reinterpret_cast<const device uint16_t*>(src)[src_idx];
        \\  } else {
        \\    reinterpret_cast<device uint32_t*>(dst)[dst_idx] = reinterpret_cast<const device uint32_t*>(src)[src_idx];
        \\  }
        \\}
        \\inline float sushi_loop_round(float v, int dt) {
        \\  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(v));
        \\  if (dt == SUSHI_DT_F16) return float(float16_t(v));
        \\  return v;
        \\}
        \\inline float sushi_loop_add_round(float base_v, float dv, int base_dt, int round_dt, bool is_sushi) {
        \\  if (dv == 0.0f && base_dt == round_dt) return base_v;
        \\  if (is_sushi) {
        \\    return sushi_loop_round(sushi_loop_round(base_v, round_dt) + sushi_loop_round(dv, round_dt), round_dt);
        \\  }
        \\  return sushi_loop_round(base_v + dv, round_dt);
        \\}
        \\inline float sushi_loop_sigmoid_f32(float x) {
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        \\  return (x < 0.0f) ? y : (1.0f - y);
        \\}
        \\inline float4 sushi_loop_ld4(const device uint8_t* p, size_t idx, int dt) {
        \\  if (dt == SUSHI_DT_BF16) {
        \\    const metal::vec<bfloat16_t, 4> v = *(const device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<const device bfloat16_t*>(p) + idx);
        \\    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
        \\  }
        \\  if (dt == SUSHI_DT_F16) return float4(*(const device half4*)(reinterpret_cast<const device half*>(p) + idx));
        \\  return *(const device float4*)(reinterpret_cast<const device float*>(p) + idx);
        \\}
        \\inline void sushi_loop_st4(device uint8_t* p, size_t idx, float4 v, int dt) {
        \\  if (dt == SUSHI_DT_BF16) {
        \\    *(device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<device bfloat16_t*>(p) + idx) = metal::vec<bfloat16_t, 4>(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
        \\  } else if (dt == SUSHI_DT_F16) {
        \\    *(device half4*)(reinterpret_cast<device half*>(p) + idx) = half4(v);
        \\  } else {
        \\    *(device float4*)(reinterpret_cast<device float*>(p) + idx) = v;
        \\  }
        \\}
        \\inline void sushi_loop_cp4(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
        \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
        \\    *(device ushort4*)(reinterpret_cast<device uint16_t*>(dst) + idx) = *(const device ushort4*)(reinterpret_cast<const device uint16_t*>(src) + idx);
        \\  } else {
        \\    *(device uint4*)(reinterpret_cast<device uint32_t*>(dst) + idx) = *(const device uint4*)(reinterpret_cast<const device uint32_t*>(src) + idx);
        \\  }
        \\}
        \\inline float2 sushi_loop_tg_sum2(float2 partial, uint lane, uint sg, threadgroup float2* scratch) {
        \\  const float2 s = float2(metal::simd_sum(partial.x), metal::simd_sum(partial.y));
        \\  if (lane == 0u) scratch[sg] = s;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float2 tot = float2(0.0f);
        \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
        \\  return tot;
        \\}
        \\inline float sushi_loop_tg_sum1(float partial, uint lane, uint sg, threadgroup float* scratch) {
        \\  const float s = metal::simd_sum(partial);
        \\  if (lane == 0u) scratch[sg] = s;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float tot = 0.0f;
        \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
        \\  return tot;
        \\}
        \\inline float sushi_loop_ld_coh(const device uint8_t* p, size_t idx, int dt) {
        \\#if __METAL_VERSION__ >= 320
        \\  if (dt == SUSHI_DT_BF16) return float(((const device coherent(device) bfloat16_t*)p)[idx]);
        \\  if (dt == SUSHI_DT_F16) return float(((const device coherent(device) float16_t*)p)[idx]);
        \\  return ((const device coherent(device) float*)p)[idx];
        \\#else
        \\#error "sushi_loop_ld_coh requires Metal 3.2+ coherent(device)"
        \\#endif
        \\}
        \\inline void sushi_loop_st_coh(device uint8_t* p, size_t idx, float v, int dt) {
        \\#if __METAL_VERSION__ >= 320
        \\  if (dt == SUSHI_DT_BF16) ((device coherent(device) bfloat16_t*)p)[idx] = bfloat16_t(v);
        \\  else if (dt == SUSHI_DT_F16) ((device coherent(device) float16_t*)p)[idx] = float16_t(v);
        \\  else ((device coherent(device) float*)p)[idx] = v;
        \\#else
        \\#error "sushi_loop_st_coh requires Metal 3.2+ coherent(device)"
        \\#endif
        \\}
    ;
    pub const LOOP_PROJ_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\if (OP == 4 || OP == 5) {
        \\  const uint lane = thread_index_in_simdgroup;
        \\  const uint sg = simdgroup_index_in_threadgroup;
        \\  const uint h = threadgroup_position_in_grid.y;
        \\  const uint r = threadgroup_position_in_grid.z;
        \\  const int S = base_shape[1], W = base_shape[2];
        \\  const size_t idx0 = (size_t(r) * size_t(S) + size_t(h)) * size_t(W);
        \\  const bool fast = (W <= 8192) && ((W & 3) == 0);
        \\  threadgroup float tg1[8];
        \\  threadgroup float2 tg2[8];
        \\  float4 reg[8];
        \\  if (OP == 4) {
        \\    const uint norm_mode = uint(flags) & 3u;
        \\    float ss = 0.0f;
        \\    if (fast) {
        \\      int chunk = 0;
        \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
        \\        const float4 v = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
        \\        reg[chunk] = v;
        \\        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        \\      }
        \\    } else {
        \\      for (int d = int(tid); d < W; d += 256) {
        \\        const float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
        \\        ss += v * v;
        \\      }
        \\    }
        \\    const float rms = metal::precise::sqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(W) + eps_s);
        \\    if (fast) {
        \\      int c2 = 0;
        \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) {
        \\        float4 v = reg[c2] / rms;
        \\        if (norm_mode != 0u) {
        \\          const size_t wi = (norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d);
        \\          v *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(p0) + wi));
        \\        }
        \\        sushi_loop_st4(out, idx0 + size_t(d), v, OT_DT);
        \\      }
        \\    } else {
        \\      for (int d = int(tid); d < W; d += 256) {
        \\        float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT) / rms;
        \\        if (norm_mode != 0u) v *= (1.0f + reinterpret_cast<const device float*>(p0)[(norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d)]);
        \\        sushi_loop_st(out, idx0 + size_t(d), v, OT_DT);
        \\      }
        \\    }
        \\  } else {
        \\    const uint mask = as_type<uint>(flags);
        \\    const float omega = scale;
        \\    const bool apply = (omega != 0.0f) && (mask == 0xFFFFFFFFu || (r < 32u && (((mask >> r) & 1u) != 0u)));
        \\    if (!apply) {
        \\      if ((W & 3) == 0) {
        \\        for (int d = int(tid) * 4; d < W; d += 1024) sushi_loop_cp4(out, base, idx0 + size_t(d), T_DT);
        \\      } else {
        \\        for (int d = int(tid); d < W; d += 256) sushi_loop_cp(out, base, idx0 + size_t(d), T_DT);
        \\      }
        \\      return;
        \\    }
        \\    float2 ss = float2(0.0f);
        \\    if (fast) {
        \\      int chunk = 0;
        \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
        \\        const float4 ff = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
        \\        const float4 rf = sushi_loop_ld4(aux, idx0 + size_t(d), T_DT);
        \\        const float4 hv = ff + omega * (ff - rf);
        \\        reg[chunk] = hv;
        \\        ss.x += ff.x * ff.x + ff.y * ff.y + ff.z * ff.z + ff.w * ff.w;
        \\        ss.y += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        \\      }
        \\    } else {
        \\      for (int d = int(tid); d < W; d += 256) {
        \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
        \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
        \\        const float hv = ff + omega * (ff - rf);
        \\        ss.x += ff * ff;
        \\        ss.y += hv * hv;
        \\      }
        \\    }
        \\    const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
        \\    const float ratio = metal::precise::sqrt(tot.x / float(W) + eps_s) / metal::precise::sqrt(tot.y / float(W) + eps_s);
        \\    if (fast) {
        \\      int c2 = 0;
        \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) sushi_loop_st4(out, idx0 + size_t(d), reg[c2] * ratio, OT_DT);
        \\    } else {
        \\      for (int d = int(tid); d < W; d += 256) {
        \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
        \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
        \\        sushi_loop_st(out, idx0 + size_t(d), (ff + omega * (ff - rf)) * ratio, OT_DT);
        \\      }
        \\    }
        \\  }
        \\  return;
        \\}
        \\if (OP == 3) {
        \\  const uint lane = thread_index_in_simdgroup;
        \\  const uint sg = simdgroup_index_in_threadgroup;
        \\  const int rk = int(threadgroup_position_in_grid.x) * 4 + int(sg);
        \\  const int g = int(threadgroup_position_in_grid.y);
        \\  const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
        \\  const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
        \\  const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
        \\  const int K = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
        \\  const int R = GROUPED_W ? b_shape[1] : b_shape[0];
        \\  if (rk >= R || r0 >= L) return;
        \\  const int m_act = metal::min(TILE_M, L - r0);
        \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
        \\  size_t x_off[4], o_off[4];
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const size_t ri = (LAYOUT == 0) ? size_t(r0 + m)
        \\                    : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
        \\                                     : (size_t(g) * size_t(L) + size_t(r0 + m)));
        \\    x_off[m] = ri * size_t(K);
        \\    o_off[m] = ri * size_t(R) + size_t(rk);
        \\  }
        \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\  if ((K & 3) == 0) {
        \\    for (int k = int(lane) * 4; k < K; k += 128) {
        \\      const float4 av = sushi_loop_ld4(b, a_off + size_t(k), WT_DT);
        \\      for (int m = 0; m < m_act; ++m) {
        \\        const float4 xv = sushi_loop_ld4(base, x_off[m] + size_t(k), T_DT);
        \\        acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
        \\      }
        \\    }
        \\  } else {
        \\    for (int k = int(lane); k < K; k += 32) {
        \\      const float av = sushi_loop_ld(b, a_off + size_t(k), WT_DT);
        \\      for (int m = 0; m < m_act; ++m) acc[m] += sushi_loop_ld(base, x_off[m] + size_t(k), T_DT) * av;
        \\    }
        \\  }
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const float tot = metal::simd_sum(acc[m]);
        \\    if (lane == 0u) reinterpret_cast<device float*>(out)[o_off[m]] = tot;
        \\  }
        \\  return;
        \\}
        \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
        \\const int g = int(threadgroup_position_in_grid.y);
        \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
        \\const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
        \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
        \\const int N = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
        \\const int R = (LAYOUT == 0) ? mid_shape[1] : mid_shape[2];
        \\const bool mid_bcast = (LAYOUT == 1) && (mid_shape[1] == 1);
        \\if (r0 >= L) return;
        \\const int m_act = metal::min(4, L - r0);
        \\size_t r_idx[4];
        \\for (int m = 0; m < m_act; ++m) {
        \\  r_idx[m] = (LAYOUT == 0) ? size_t(r0 + m)
        \\           : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
        \\                            : (size_t(g) * size_t(L) + size_t(r0 + m)));
        \\}
        \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(N)) : 0u;
        \\const device float* mid_f = reinterpret_cast<const device float*>(mid);
        \\const device float* p0_f = reinterpret_cast<const device float*>(p0);
        \\const device float* p1_f = reinterpret_cast<const device float*>(p1);
        \\const device float* p2_f = reinterpret_cast<const device float*>(p2);
        \\const device float* stats_f = reinterpret_cast<const device float*>(stats);
        \\threadgroup float s_mid[4][128];
        \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\for (int k0 = 0; k0 < R; k0 += 128) {
        \\  const int ck = metal::min(128, R - k0);
        \\  if (int(tid) < ck) {
        \\    for (int m = 0; m < m_act; ++m) {
        \\      const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
        \\      s_mid[m][tid] = mid_f[mr * size_t(R) + size_t(k0) + size_t(tid)];
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (n < N) {
        \\    for (int k = 0; k < ck; ++k) {
        \\      const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
        \\      for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
        \\    }
        \\  }
        \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (n >= N) return;
        \\if (OP == 0) {
        \\  const bool is_sushi = (flags & 1) != 0;
        \\  const bool row_major = (LAYOUT == 2) && ((flags & 2) != 0);
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const size_t in_idx = r_idx[m] * size_t(N) + size_t(n);
        \\    const size_t out_idx = row_major ? ((size_t(r0 + m) * size_t(G) + size_t(g)) * size_t(N) + size_t(n)) : in_idx;
        \\    const float dv = scale * acc[m];
        \\    if (dv == 0.0f && T_DT == OT_DT) {
        \\      sushi_loop_cp2(out, out_idx, base, in_idx, T_DT);
        \\    } else if (is_sushi) {
        \\      const float br = sushi_loop_round(sushi_loop_ld(base, in_idx, T_DT), OT_DT);
        \\      const float dr = sushi_loop_round(dv, OT_DT);
        \\      sushi_loop_st(out, out_idx, br + dr, OT_DT);
        \\    } else {
        \\      sushi_loop_st(out, out_idx, sushi_loop_ld(base, in_idx, T_DT) + dv, OT_DT);
        \\    }
        \\  }
        \\} else if (OP == 1) {
        \\  const bool gs_is_tanh = (flags & 2) != 0;
        \\  const bool gs_per_hc = (flags & 4) != 0;
        \\  const bool gm_per_hc = (flags & 8) != 0;
        \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
        \\  const float gsv = p0_f[(gs_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
        \\  const float gmv = p1_f[(gm_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
        \\  const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
        \\  const float nw = norm_mode == 1u ? (1.0f + p2_f[n]) : (norm_mode == 2u ? (1.0f + p2_f[size_t(g) * size_t(N) + size_t(n)]) : 1.0f);
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const size_t ri = r_idx[m];
        \\    const size_t idx = ri * size_t(N) + size_t(n);
        \\    if (g_s == 0.0f && gmv == 0.0f) {
        \\      sushi_loop_cp(out, base, idx, T_DT);
        \\    } else {
        \\      const float rms_s = stats_f[ri * 3u];
        \\      const float s_scale = stats_f[ri * 3u + 2u];
        \\      const float af = sushi_loop_ld(base, idx, T_DT);
        \\      const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
        \\      const float s_hat = ns * s_scale;
        \\      const float mixed = af + g_s * (s_hat - af);
        \\      sushi_loop_st(out, idx, mixed + gmv * acc[m], OT_DT);
        \\    }
        \\  }
        \\} else if (OP == 2) {
        \\  const uint dk_mode = uint(flags) & 3u;
        \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
        \\  const float dk = dk_mode == 0u ? p0_f[0] : (dk_mode == 1u ? p0_f[n] : (dk_mode == 2u ? p0_f[size_t(g) * size_t(N) + size_t(n)] : p0_f[g]));
        \\  const float gm = gm_mode == 0u ? p1_f[0] : (gm_mode == 1u ? p1_f[n] : (gm_mode == 2u ? p1_f[size_t(g) * size_t(N) + size_t(n)] : p1_f[g]));
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const size_t idx = r_idx[m] * size_t(N) + size_t(n);
        \\    if (dk == 1.0f && gm == 0.0f) {
        \\      sushi_loop_cp(out, base, idx, T_DT);
        \\    } else {
        \\      sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * acc[m], OT_DT);
        \\    }
        \\  }
        \\}
    ;
    pub const ENTRY_NORM_CONCAT_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint h = threadgroup_position_in_grid.y;
        \\const uint r = threadgroup_position_in_grid.z;
        \\const int hc = anchor_shape[1], D = anchor_shape[2];
        \\const size_t ri = size_t(r) * size_t(hc) + size_t(h);
        \\const size_t base = ri * size_t(D);
        \\const size_t out_base = base * 2u;
        \\const uint ns_mode = uint(modes) & 3u;
        \\const uint na_mode = (uint(modes) >> 2u) & 3u;
        \\const bool mul_ref_rms = (uint(modes) & 16u) != 0u;
        \\const bool fast = (D <= 8192) && ((D & 3) == 0);
        \\threadgroup float2 tg2[8];
        \\threadgroup float tg1[8];
        \\float4 sv_reg[8], av_reg[8];
        \\float2 ss = float2(0.0f);
        \\if (fast) {
        \\  int chunk = 0;
        \\  for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
        \\    const float4 sv = sushi_loop_ld4(prev, base + size_t(d), T_DT);
        \\    const float4 av = sushi_loop_ld4(anchor, base + size_t(d), T_DT);
        \\    sv_reg[chunk] = sv;
        \\    av_reg[chunk] = av;
        \\    ss.x += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        \\    ss.y += av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
        \\  }
        \\} else {
        \\  for (int d = int(tid); d < D; d += 256) {
        \\    const float sv = sushi_loop_ld(prev, base + size_t(d), T_DT);
        \\    const float av = sushi_loop_ld(anchor, base + size_t(d), T_DT);
        \\    ss.x += sv * sv;
        \\    ss.y += av * av;
        \\  }
        \\}
        \\const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
        \\const float rms_s = metal::precise::sqrt(tot.x / float(D) + eps);
        \\const float rms_a = metal::precise::sqrt(tot.y / float(D) + eps);
        \\float s_scale = rms_a;
        \\if (!mul_ref_rms) {
        \\  if (ns_mode == 0u) {
        \\    s_scale = rms_a / metal::precise::sqrt((tot.x / (rms_s * rms_s)) / float(D) + eps);
        \\  } else {
        \\    float ss_ns = 0.0f;
        \\    if (fast) {
        \\      int c2 = 0;
        \\      for (int d = int(tid) * 4; d < D; d += 1024, ++c2) {
        \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
        \\        const float4 ns = (sv_reg[c2] / rms_s) * (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
        \\        ss_ns += ns.x * ns.x + ns.y * ns.y + ns.z * ns.z + ns.w * ns.w;
        \\      }
        \\    } else {
        \\      for (int d = int(tid); d < D; d += 256) {
        \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
        \\        const float ns = (sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s) * (1.0f + reinterpret_cast<const device float*>(norm_s_w)[wi]);
        \\        ss_ns += ns * ns;
        \\      }
        \\    }
        \\    s_scale = rms_a / metal::precise::sqrt(sushi_loop_tg_sum1(ss_ns, lane, sg, tg1) / float(D) + eps);
        \\  }
        \\}
        \\if (tid == 0u) {
        \\  stats[ri * 3u + 0u] = rms_s;
        \\  stats[ri * 3u + 1u] = rms_a;
        \\  stats[ri * 3u + 2u] = s_scale;
        \\}
        \\if (fast) {
        \\  int c3 = 0;
        \\  for (int d = int(tid) * 4; d < D; d += 1024, ++c3) {
        \\    float4 ns = sv_reg[c3] / rms_s;
        \\    float4 na = av_reg[c3] / rms_a;
        \\    if (ns_mode != 0u) {
        \\      const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
        \\      ns *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
        \\    }
        \\    if (na_mode != 0u) {
        \\      const size_t wi = (na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
        \\      na *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_a_w) + wi));
        \\    }
        \\    sushi_loop_st4(cat, out_base + size_t(d), ns, OT_DT);
        \\    sushi_loop_st4(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
        \\  }
        \\} else {
        \\  for (int d = int(tid); d < D; d += 256) {
        \\    float ns = sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s;
        \\    float na = sushi_loop_ld(anchor, base + size_t(d), T_DT) / rms_a;
        \\    if (ns_mode != 0u) ns *= (1.0f + reinterpret_cast<const device float*>(norm_s_w)[(ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
        \\    if (na_mode != 0u) na *= (1.0f + reinterpret_cast<const device float*>(norm_a_w)[(na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
        \\    sushi_loop_st(cat, out_base + size_t(d), ns, OT_DT);
        \\    sushi_loop_st(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
        \\  }
        \\}
    ;
    pub const LORA_PAIR_SWIGLU_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
        \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
        \\const int L = base_g_shape[0];
        \\const int N = base_g_shape[1];
        \\const int Rg = b_g_shape[0];
        \\const int Ru = b_u_shape[0];
        \\if (r0 >= L) return;
        \\const int m_act = metal::min(4, L - r0);
        \\threadgroup float s_mid[4][128];
        \\float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\if (scale_g != 0.0f) {
        \\  for (int k0 = 0; k0 < Rg; k0 += 128) {
        \\    const int ck = metal::min(128, Rg - k0);
        \\    if (int(tid) < ck) {
        \\      for (int m = 0; m < m_act; ++m) {
        \\        s_mid[m][tid] = mid_g[size_t(r0 + m) * size_t(mg_stride) + size_t(mg_off + k0) + size_t(tid)];
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (n < N) {
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float bv = sushi_loop_ld(b_g, size_t(k0 + k) * size_t(N) + size_t(n), WG_DT);
        \\        for (int m = 0; m < m_act; ++m) acc_g[m] += s_mid[m][k] * bv;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\if (scale_u != 0.0f) {
        \\  for (int k0 = 0; k0 < Ru; k0 += 128) {
        \\    const int ck = metal::min(128, Ru - k0);
        \\    if (int(tid) < ck) {
        \\      for (int m = 0; m < m_act; ++m) {
        \\        s_mid[m][tid] = mid_u[size_t(r0 + m) * size_t(mu_stride) + size_t(mu_off + k0) + size_t(tid)];
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (n < N) {
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float bv = sushi_loop_ld(b_u, size_t(k0 + k) * size_t(N) + size_t(n), WU_DT);
        \\        for (int m = 0; m < m_act; ++m) acc_u[m] += s_mid[m][k] * bv;
        \\      }
        \\    }
        \\    if (k0 + 128 < Ru) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\if (n >= N) return;
        \\const bool sushi_g = (flags & 1) != 0;
        \\const bool sushi_u = (flags & 2) != 0;
        \\for (int m = 0; m < m_act; ++m) {
        \\  const size_t idx = size_t(r0 + m) * size_t(N) + size_t(n);
        \\  const float bg = sushi_loop_ld(base_g, idx, TG_DT);
        \\  const float bu = sushi_loop_ld(base_u, idx, TU_DT);
        \\  float g = (scale_g == 0.0f) ? sushi_loop_round(bg, OT_DT) : sushi_loop_add_round(bg, scale_g * acc_g[m], TG_DT, OT_DT, sushi_g);
        \\  float u = (scale_u == 0.0f) ? sushi_loop_round(bu, OT_DT) : sushi_loop_add_round(bu, scale_u * acc_u[m], TU_DT, OT_DT, sushi_u);
        \\  if (limit > 0.0f) {
        \\    g = metal::isnan(g) ? g : (g < limit ? g : limit);
        \\    u = metal::isnan(u) ? u : (u > -limit ? u : -limit);
        \\    u = metal::isnan(u) ? u : (u < limit ? u : limit);
        \\  }
        \\  const float act = (g * sushi_loop_sigmoid_f32(g)) * u;
        \\  sushi_loop_st(out, idx, act, OT_DT);
        \\}
    ;
    pub const LORA_UP_RMSNORM_HEADER = LOOP_HEADER ++ "\n" ++
        \\template <int CAP>
        \\inline void sushi_loop_lora_rmsnorm_body(
        \\    const device uint8_t* base,
        \\    const device float* mid,
        \\    const device uint8_t* b,
        \\    const device uint8_t* norm_w,
        \\    device uint8_t* out,
        \\    float scale,
        \\    float eps,
        \\    bool is_sushi,
        \\    int r,
        \\    int N,
        \\    int R,
        \\    uint tid,
        \\    uint lane,
        \\    uint sg,
        \\    threadgroup float* s_mid,
        \\    threadgroup float* tg1,
        \\    int T_DT,
        \\    int WT_DT,
        \\    int NW_DT,
        \\    int OT_DT) {
        \\  #pragma clang fp contract(off)
        \\  const size_t row_base = size_t(r) * size_t(N);
        \\  const size_t mid_row = size_t(r) * size_t(R);
        \\  float reg[CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < CAP; ++c) reg[c] = 0.0f;
        \\  if (scale != 0.0f) {
        \\    for (int k0 = 0; k0 < R; k0 += 128) {
        \\      const int ck = metal::min(128, R - k0);
        \\      if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
        \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float mv = s_mid[k];
        \\        const size_t b_row = size_t(k0 + k) * size_t(N);
        \\        #pragma clang loop unroll(full)
        \\        for (int c = 0; c < CAP; ++c) {
        \\          const int n = int(tid) + c * 256;
        \\          if (n < N) reg[c] += mv * sushi_loop_ld(b, b_row + size_t(n), WT_DT);
        \\        }
        \\      }
        \\      if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    }
        \\  }
        \\  float ss = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < CAP; ++c) {
        \\    const int n = int(tid) + c * 256;
        \\    if (n < N) {
        \\      const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
        \\      const float yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * reg[c], T_DT, OT_DT, is_sushi);
        \\      reg[c] = yv;
        \\      ss += yv * yv;
        \\    }
        \\  }
        \\  const float inv = metal::precise::rsqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(N) + eps);
        \\  const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < CAP; ++c) {
        \\    const int n = int(tid) + c * 256;
        \\    if (n < N) {
        \\      const float normed = sushi_loop_round(reg[c] * inv, norm_dt);
        \\      const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(n), NW_DT), norm_dt);
        \\      sushi_loop_st(out, row_base + size_t(n), wv * normed, OT_DT);
        \\    }
        \\  }
        \\}
    ;
    pub const LORA_UP_RMSNORM_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int r = int(threadgroup_position_in_grid.y);
        \\const int N = base_shape[1];
        \\const int R = b_shape[0];
        \\const bool is_sushi = (flags & 1) != 0;
        \\threadgroup float s_mid[128];
        \\threadgroup float tg1[8];
        \\if (CAP == 8) {
        \\  sushi_loop_lora_rmsnorm_body<8>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
        \\} else if (CAP == 16) {
        \\  sushi_loop_lora_rmsnorm_body<16>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
        \\} else {
        \\  sushi_loop_lora_rmsnorm_body<32>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
        \\}
    ;
    pub const LORA_UP_EXPAND_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
        \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
        \\const int L = base_shape[0];
        \\const int N = base_shape[1];
        \\const int R = b_shape[0];
        \\if (r0 >= L) return;
        \\const int m_act = metal::min(4, L - r0);
        \\threadgroup float s_mid[4][128];
        \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\if (scale != 0.0f) {
        \\  for (int k0 = 0; k0 < R; k0 += 128) {
        \\    const int ck = metal::min(128, R - k0);
        \\    if (int(tid) < ck) {
        \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (n < N) {
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
        \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
        \\      }
        \\    }
        \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\if (n >= N) return;
        \\const bool is_sushi = (flags & 1) != 0;
        \\for (int m = 0; m < m_act; ++m) {
        \\  const int r = r0 + m;
        \\  const size_t base_idx = size_t(r) * size_t(N) + size_t(n);
        \\  const float base_v = sushi_loop_ld(base, base_idx, T_DT);
        \\  const float yv = (scale == 0.0f) ? sushi_loop_round(base_v, XT_DT) : sushi_loop_add_round(base_v, scale * acc[m], T_DT, XT_DT, is_sushi);
        \\  const size_t row = size_t(r) * size_t(HC);
        \\  float sv[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 8; ++j) {
        \\    if (j >= HC) break;
        \\    sv[j] = sushi_loop_ld(x, (row + size_t(j)) * size_t(N) + size_t(n), XT_DT);
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 8; ++i) {
        \\    if (i >= HC) break;
        \\    float s_acc = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 8; ++j) {
        \\      if (j >= HC) break;
        \\      s_acc = metal::fma(comb[(row + size_t(j)) * size_t(HC) + size_t(i)], sv[j], s_acc);
        \\    }
        \\    sushi_loop_st(out, (row + size_t(i)) * size_t(N) + size_t(n), metal::fma(post[row + size_t(i)], yv, s_acc), XT_DT);
        \\  }
        \\}
    ;
    pub const UP_PROJ_SS_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int tile_x = int(threadgroup_position_in_grid.x);
        \\const int d = tile_x * 128 + int(tid);
        \\const int g = int(threadgroup_position_in_grid.y);
        \\const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
        \\const int L = mid_shape[0];
        \\const int hc = hc_s;
        \\const int R = mid_shape[2];
        \\const int D = GROUPED_W ? b_shape[2] : b_shape[1];
        \\const int n_tiles = (D + 127) >> 7;
        \\const bool mid_bcast = (mid_shape[1] == 1);
        \\if (r0 >= L) return;
        \\const int m_act = (TILE_M == 1) ? 1 : metal::min(TILE_M, L - r0);
        \\size_t r_idx[4];
        \\for (int m = 0; m < m_act; ++m) r_idx[m] = size_t(r0 + m) * size_t(hc) + size_t(g);
        \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(D)) : 0u;
        \\threadgroup float s_mid[4][128];
        \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\for (int k0 = 0; k0 < R; k0 += 128) {
        \\  const int ck = metal::min(128, R - k0);
        \\  if (int(tid) < ck) {
        \\    if (TILE_M == 1) {
        \\      const size_t mr = mid_bcast ? size_t(r0) : r_idx[0];
        \\      s_mid[0][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
        \\    } else {
        \\      for (int m = 0; m < m_act; ++m) {
        \\        const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
        \\        s_mid[m][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (d < D) {
        \\    if (TILE_M == 1) {
        \\      float a0 = acc[0];
        \\      for (int k = 0; k < ck; ++k) {
        \\        a0 += s_mid[0][k] * sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
        \\      }
        \\      acc[0] = a0;
        \\    } else {
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
        \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
        \\      }
        \\    }
        \\  }
        \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (d < D) {
        \\  for (int m = 0; m < m_act; ++m) acc_out[r_idx[m] * size_t(D) + size_t(d)] = acc[m];
        \\}
        \\threadgroup float tg_ss[4][4];
        \\for (int m = 0; m < m_act; ++m) {
        \\  const float sq = (d < D) ? (acc[m] * acc[m]) : 0.0f;
        \\  const float s = metal::simd_sum(sq);
        \\  if (lane == 0u) tg_ss[m][sg] = s;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (tid < uint(m_act)) {
        \\  const int m = int(tid);
        \\  part_ss[r_idx[m] * size_t(n_tiles) + size_t(tile_x)] = tg_ss[m][0] + tg_ss[m][1] + tg_ss[m][2] + tg_ss[m][3];
        \\}
    ;
    pub const UP_MIX_RMS_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int g = int(threadgroup_position_in_grid.y);
        \\const int r = int(threadgroup_position_in_grid.z);
        \\const int hc = base_shape[1];
        \\const int D = base_shape[2];
        \\const bool direct_acc_ss = (flags & 64) != 0;
        \\const int n_tiles = part_ss_shape[2];
        \\const size_t ri = size_t(r) * size_t(hc) + size_t(g);
        \\const size_t row_base = ri * size_t(D);
        \\const size_t pss_base = ri * size_t(n_tiles);
        \\threadgroup float tg1[8];
        \\threadgroup float2 tg2[8];
        \\float pss = 0.0f;
        \\if (!direct_acc_ss) {
        \\  for (int t = int(tid); t < n_tiles; t += 256) pss += part_ss[pss_base + size_t(t)];
        \\}
        \\if (MODE == 0) {
        \\  if (direct_acc_ss) {
        \\    if ((D & 3) == 0) {
        \\      for (int d = int(tid) * 4; d < D; d += 1024) {
        \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
        \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
        \\      }
        \\    } else {
        \\      for (int d = int(tid); d < D; d += 256) {
        \\        const float ac = acc[row_base + size_t(d)];
        \\        pss += ac * ac;
        \\      }
        \\    }
        \\  }
        \\  const float tot_acc = sushi_loop_tg_sum1(pss, lane, sg, tg1);
        \\  const float rms_s = stats[ri * 3u];
        \\  const float rms_a = stats[ri * 3u + 1u];
        \\  const float s_scale = stats[ri * 3u + 2u];
        \\  const float d_scale = (tot_acc > 0.0f) ? (rms_a / metal::precise::sqrt(tot_acc / float(D) + eps)) : 0.0f;
        \\  const bool gs_is_tanh = (flags & 2) != 0;
        \\  const bool gs_per_hc = (flags & 4) != 0;
        \\  const bool gm_per_hc = (flags & 8) != 0;
        \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
        \\  const size_t gs_off = gs_per_hc ? (size_t(g) * size_t(D)) : 0u;
        \\  const size_t gm_off = gm_per_hc ? (size_t(g) * size_t(D)) : 0u;
        \\  const size_t nw_off = (norm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
        \\  if ((D & 3) == 0) {
        \\    for (int d = int(tid) * 4; d < D; d += 1024) {
        \\      const size_t idx = row_base + size_t(d);
        \\      const float4 gsv = *(const device float4*)(p0 + gs_off + size_t(d));
        \\      const float4 gmv = *(const device float4*)(p1 + gm_off + size_t(d));
        \\      const float4 gs4 = gs_is_tanh ? gsv : float4(metal::precise::tanh(gsv.x), metal::precise::tanh(gsv.y), metal::precise::tanh(gsv.z), metal::precise::tanh(gsv.w));
        \\      const float4 af = sushi_loop_ld4(base, idx, T_DT);
        \\      const float4 pf = sushi_loop_ld4(aux, idx, T_DT);
        \\      const float4 ac = *(const device float4*)(acc + idx);
        \\      const float4 nw = (norm_mode == 0u) ? float4(1.0f) : (float4(1.0f) + *(const device float4*)(p2 + nw_off + size_t(d)));
        \\      float4 ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        if (gs4[j] == 0.0f && gmv[j] == 0.0f) {
        \\          ov[j] = af[j];
        \\        } else {
        \\          const float ns = (pf[j] / rms_s) * nw[j];
        \\          const float s_hat = ns * s_scale;
        \\          const float mixed = af[j] + gs4[j] * (s_hat - af[j]);
        \\          ov[j] = mixed + gmv[j] * (ac[j] * d_scale);
        \\        }
        \\      }
        \\      sushi_loop_st4(out, idx, ov, OT_DT);
        \\    }
        \\  } else {
        \\    for (int d = int(tid); d < D; d += 256) {
        \\      const size_t idx = row_base + size_t(d);
        \\      const float gsv = p0[gs_off + size_t(d)];
        \\      const float gmv = p1[gm_off + size_t(d)];
        \\      const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
        \\      if (g_s == 0.0f && gmv == 0.0f) {
        \\        sushi_loop_cp(out, base, idx, T_DT);
        \\      } else {
        \\        const float nw = (norm_mode == 0u) ? 1.0f : (1.0f + p2[nw_off + size_t(d)]);
        \\        const float af = sushi_loop_ld(base, idx, T_DT);
        \\        const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
        \\        const float s_hat = ns * s_scale;
        \\        const float mixed = af + g_s * (s_hat - af);
        \\        sushi_loop_st(out, idx, mixed + gmv * (acc[idx] * d_scale), OT_DT);
        \\      }
        \\    }
        \\  }
        \\} else {
        \\  const bool fast = (D <= 8192) && ((D & 3) == 0);
        \\  float4 x_reg[8];
        \\  float ss_x = 0.0f;
        \\  if (fast) {
        \\    int chunk = 0;
        \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
        \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
        \\      x_reg[chunk] = xv;
        \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        \\      if (direct_acc_ss) {
        \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
        \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
        \\      }
        \\    }
        \\  } else if ((D & 3) == 0) {
        \\    for (int d = int(tid) * 4; d < D; d += 1024) {
        \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
        \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        \\      if (direct_acc_ss) {
        \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
        \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
        \\      }
        \\    }
        \\  } else {
        \\    for (int d = int(tid); d < D; d += 256) {
        \\      const float xv = sushi_loop_ld(base, row_base + size_t(d), T_DT);
        \\      ss_x += xv * xv;
        \\      if (direct_acc_ss) {
        \\        const float ac = acc[row_base + size_t(d)];
        \\        pss += ac * ac;
        \\      }
        \\    }
        \\  }
        \\  const float2 tot = sushi_loop_tg_sum2(float2(ss_x, pss), lane, sg, tg2);
        \\  const float rms_x = metal::precise::sqrt(tot.x / float(D) + eps);
        \\  const float d_scale = (tot.y > 0.0f) ? (rms_x / metal::precise::sqrt(tot.y / float(D) + eps)) : 0.0f;
        \\  const uint dk_mode = uint(flags) & 3u;
        \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
        \\  if ((D & 3) == 0) {
        \\    const float4 dk_sc = (dk_mode == 0u) ? float4(p0[0]) : ((dk_mode == 3u) ? float4(p0[g]) : float4(0.0f));
        \\    const float4 gm_sc = (gm_mode == 0u) ? float4(p1[0]) : ((gm_mode == 3u) ? float4(p1[g]) : float4(0.0f));
        \\    const size_t dk_off = (dk_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
        \\    const size_t gm_off = (gm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
        \\    int chunk = 0;
        \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
        \\      const size_t idx = row_base + size_t(d);
        \\      const float4 xv = fast ? x_reg[chunk] : sushi_loop_ld4(base, idx, T_DT);
        \\      const float4 ac = *(const device float4*)(acc + idx);
        \\      const float4 dk4 = (dk_mode == 0u || dk_mode == 3u) ? dk_sc : *(const device float4*)(p0 + dk_off + size_t(d));
        \\      const float4 gm4 = (gm_mode == 0u || gm_mode == 3u) ? gm_sc : *(const device float4*)(p1 + gm_off + size_t(d));
        \\      float4 ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        ov[j] = (dk4[j] == 1.0f && gm4[j] == 0.0f) ? xv[j] : (dk4[j] * xv[j] + gm4[j] * (ac[j] * d_scale));
        \\      }
        \\      sushi_loop_st4(out, idx, ov, OT_DT);
        \\    }
        \\  } else {
        \\    for (int d = int(tid); d < D; d += 256) {
        \\      const size_t idx = row_base + size_t(d);
        \\      const float dk = dk_mode == 0u ? p0[0] : (dk_mode == 1u ? p0[d] : (dk_mode == 2u ? p0[size_t(g) * size_t(D) + size_t(d)] : p0[g]));
        \\      const float gm = gm_mode == 0u ? p1[0] : (gm_mode == 1u ? p1[d] : (gm_mode == 2u ? p1[size_t(g) * size_t(D) + size_t(d)] : p1[g]));
        \\      if (dk == 1.0f && gm == 0.0f) {
        \\        sushi_loop_cp(out, base, idx, T_DT);
        \\      } else {
        \\        sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * (acc[idx] * d_scale), OT_DT);
        \\      }
        \\    }
        \\  }
        \\}
    ;
    pub const LORA_UP_ROPE_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
        \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
        \\const int L = base_shape[0];
        \\const int N = base_shape[1];
        \\const int R = b_shape[0];
        \\if (r0 >= L) return;
        \\const int m_act = metal::min(4, L - r0);
        \\threadgroup float s_mid[4][128];
        \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\if (scale != 0.0f) {
        \\  for (int k0 = 0; k0 < R; k0 += 128) {
        \\    const int ck = metal::min(128, R - k0);
        \\    if (int(tid) < ck) {
        \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (n < N) {
        \\      for (int k = 0; k < ck; ++k) {
        \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
        \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
        \\      }
        \\    }
        \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\const bool is_sushi = (flags & 1) != 0;
        \\const int head = head_dim - rope_dim;
        \\const int c = (n < N) ? (n % head_dim) : 0;
        \\const bool in_rope = (n < N) && (c >= head);
        \\const bool is_odd = (c & 1) != 0;
        \\const float freq = in_rope ? freqs[(c - head) >> 1] : 0.0f;
        \\for (int m = 0; m < m_act; ++m) {
        \\  const int r = r0 + m;
        \\  const size_t idx = size_t(r) * size_t(N) + size_t(n);
        \\  float yv = 0.0f;
        \\  if (n < N) {
        \\    const float dv = (scale == 0.0f) ? 0.0f : (scale * acc[m]);
        \\    if (in_rope) {
        \\      const float bv = sushi_loop_ld(base, idx, T_DT);
        \\      yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, dv, T_DT, OT_DT, is_sushi);
        \\    } else if (dv == 0.0f && T_DT == OT_DT) {
        \\      sushi_loop_cp(out, base, idx, T_DT);
        \\    } else if (scale == 0.0f) {
        \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT), OT_DT);
        \\    } else if (is_sushi) {
        \\      const float br = sushi_loop_round(sushi_loop_ld(base, idx, T_DT), OT_DT);
        \\      const float dr = sushi_loop_round(dv, OT_DT);
        \\      sushi_loop_st(out, idx, br + dr, OT_DT);
        \\    } else {
        \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT) + dv, OT_DT);
        \\    }
        \\  }
        \\  const float partner = metal::simd_shuffle_xor(yv, 1u);
        \\  if (in_rope) {
        \\    const float x1 = is_odd ? partner : yv;
        \\    const float x2 = is_odd ? yv : partner;
        \\    const float theta = float(pos[r]) * freq;
        \\    const float cs = metal::precise::cos(theta);
        \\    const float sn = metal::precise::sin(theta);
        \\    const float rot = is_odd ? (x1 * sn + x2 * cs) : (x1 * cs - x2 * sn);
        \\    sushi_loop_st(out, idx, rot, OT_DT);
        \\  }
        \\}
    ;
    pub const LORA_DOWN_SPLITK_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int rk_blk = int(threadgroup_position_in_grid.x);
        \\const int rk = rk_blk * 4 + int(sg);
        \\const int gm = int(threadgroup_position_in_grid.y);
        \\const int ks = int(threadgroup_position_in_grid.z);
        \\const int L = (LAYOUT == 2) ? x_shape[1] : x_shape[0];
        \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? x_shape[1] : x_shape[0]);
        \\const int K = (LAYOUT == 0) ? x_shape[1] : x_shape[2];
        \\const int R = GROUPED_W ? a_t_shape[1] : a_t_shape[0];
        \\const int m_blk = gm / G;
        \\const int g = gm - m_blk * G;
        \\const int r0 = m_blk * 4;
        \\const int m_act = metal::min(4, L - r0);
        \\const int s_k = s_k_arg;
        \\const int chunk_k = chunk_k_arg;
        \\const int r_blks = (R + 3) / 4;
        \\size_t ri[4];
        \\for (int m = 0; m < m_act; ++m) {
        \\  ri[m] = (LAYOUT == 0) ? size_t(r0 + m)
        \\        : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
        \\                         : (size_t(g) * size_t(L) + size_t(r0 + m)));
        \\}
        \\if (rk < R) {
        \\  const int k_start = ks * chunk_k;
        \\  const int k_end = metal::min(K, k_start + chunk_k);
        \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
        \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        \\  for (int k = k_start + int(lane) * 4; k < k_end; k += 128) {
        \\    const float4 av = sushi_loop_ld4(a_t, a_off + size_t(k), WT_DT);
        \\    for (int m = 0; m < m_act; ++m) {
        \\      const float4 xv = sushi_loop_ld4(x, ri[m] * size_t(K) + size_t(k), T_DT);
        \\      acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
        \\    }
        \\  }
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const float tot = metal::simd_sum(acc[m]);
        \\    if (lane == 0u) {
        \\      const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
        \\      const size_t p_idx = (gl_m * size_t(s_k) + size_t(ks)) * size_t(R) + size_t(rk);
        \\      metal::atomic_store_explicit((device metal::atomic_float*)part + p_idx, tot, metal::memory_order_relaxed);
        \\    }
        \\  }
        \\}
        \\threadgroup bool t_last[1];
        \\const uint blk = uint(gm);
        \\const uint arrivals = uint(r_blks) * uint(s_k);
        \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\threadgroup_barrier(metal::mem_flags::mem_device);
        \\if (tid == 0u) {
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + blk, 1u, metal::memory_order_relaxed) == (arrivals - 1u);
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (!t_last[0]) return;
        \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\for (int rk_i = int(tid); rk_i < R; rk_i += 128) {
        \\  for (int m = 0; m < m_act; ++m) {
        \\    const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
        \\    const size_t p_base = gl_m * size_t(s_k) * size_t(R) + size_t(rk_i);
        \\    float sum = 0.0f;
        \\    for (int s = 0; s < s_k; ++s) {
        \\      sum += metal::atomic_load_explicit((device metal::atomic_float*)part + p_base + size_t(s) * size_t(R), metal::memory_order_relaxed);
        \\    }
        \\    out[ri[m] * size_t(R) + size_t(rk_i)] = sum;
        \\  }
        \\}
        \\if (tid == 0u) {
        \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + blk, 0u, metal::memory_order_relaxed);
        \\}
    ;
    pub const LORA_UP_RMSNORM_MT_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const int tb = int(threadgroup_position_in_grid.x);
        \\const int r = int(threadgroup_position_in_grid.y);
        \\const int N = base_shape[1];
        \\const int R = b_shape[0];
        \\const int ntg = (N + 127) / 128;
        \\const int n = tb * 128 + int(tid);
        \\const bool is_sushi = (flags & 1) != 0;
        \\const size_t row_base = size_t(r) * size_t(N);
        \\const size_t mid_row = size_t(r) * size_t(R);
        \\threadgroup float s_mid[128];
        \\float acc = 0.0f;
        \\if (scale != 0.0f) {
        \\  for (int k0 = 0; k0 < R; k0 += 128) {
        \\    const int ck = metal::min(128, R - k0);
        \\    if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    if (n < N) {
        \\      for (int k = 0; k < ck; ++k) {
        \\        acc += s_mid[k] * sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
        \\      }
        \\    }
        \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\float yv = 0.0f;
        \\if (n < N) {
        \\  const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
        \\  yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * acc, T_DT, OT_DT, is_sushi);
        \\  sushi_loop_st_coh(out, row_base + size_t(n), yv, OT_DT);
        \\}
        \\threadgroup float tg4[4];
        \\const float sg_ss = metal::simd_sum(yv * yv);
        \\if (lane == 0u) tg4[sg] = sg_ss;
        \\threadgroup bool t_last[1];
        \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
        \\if (tid == 0u) {
        \\  const float ss_tb = (tg4[0] + tg4[1]) + (tg4[2] + tg4[3]);
        \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
        \\  metal::atomic_store_explicit(ss_part + size_t(r) * size_t(ntg) + size_t(tb), ss_tb, metal::memory_order_relaxed);
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + uint(r), 1u, metal::memory_order_relaxed) == uint(ntg - 1);
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (!t_last[0]) return;
        \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\threadgroup float s_inv[1];
        \\if (tid == 0u) {
        \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
        \\  const size_t ss_base = size_t(r) * size_t(ntg);
        \\  float ss_tot = 0.0f;
        \\  for (int i = 0; i < ntg; ++i) {
        \\    ss_tot += metal::atomic_load_explicit(ss_part + ss_base + size_t(i), metal::memory_order_relaxed);
        \\  }
        \\  s_inv[0] = metal::precise::rsqrt(ss_tot / float(N) + eps);
        \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + uint(r), 0u, metal::memory_order_relaxed);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float inv = s_inv[0];
        \\const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
        \\for (int idx = int(tid); idx < N; idx += 128) {
        \\  const float y_cur = sushi_loop_ld_coh(out, row_base + size_t(idx), OT_DT);
        \\  const float normed = sushi_loop_round(y_cur * inv, norm_dt);
        \\  const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(idx), NW_DT), norm_dt);
        \\  sushi_loop_st_coh(out, row_base + size_t(idx), wv * normed, OT_DT);
        \\}
    ;
};

// ── src/tensor/matmul.zig ──
pub const matmul = struct {
    pub const group_accum_source =
        \\const int mn = MN;
        \\const int at = int(thread_position_in_grid.x);
        \\const int g = at / mn;
        \\const int e = at - g * mn;
        \\const device float* part = parts + (size_t)(g * PARTS) * (size_t)mn + (size_t)e;
        \\float v = 0.0f;
        \\for (int i = 0; i < PARTS; ++i) v += part[(size_t)i * (size_t)mn];
        \\out[at] = OUT_T(v);
    ;
};

// ── src/trunk_kernels.zig ──
pub const trunk = struct {
    pub fn gdnKernelSource(comptime vectorized: bool, comptime capture_seq: bool) [:0]const u8 {
        const g_setup = if (vectorized)
            "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;"
        else
            "auto g_ = g + b_idx * T * Hv;";
        const g_off = if (vectorized)
            "((size_t(b_idx) * T * Hv + hv_idx) * Dk)"
        else
            "(size_t(b_idx) * T * Hv)";
        const g_access = if (vectorized) "g_[s_idx]" else "g_[hv_idx]";
        const g_fc_access = if (vectorized) "sushi_fc_ld(g, g_off + s_idx, GT_DT)" else "sushi_fc_ld(g, g_off + hv_idx, GT_DT)";
        const g_advance = if (vectorized) "  g_ += Hv * Dk;" else "  g_ += Hv;";
        const g_fc_advance = if (vectorized) "  g_off += Hv * Dk;" else "  g_off += Hv;";
        const seq_base = if (capture_seq)
            \\#ifdef SUSHI_METALLIB
            \\  const size_t seq_base_off = (size_t(n) * Dv + dv_idx) * Dk;
            \\#else
            \\  auto seq_base = (n * Dv + dv_idx) * Dk;
            \\#endif
            \\
        else
            "";
        const seq_write = if (capture_seq)
            \\  if (t + 1 < T) {
            \\#ifdef SUSHI_METALLIB
            \\    const size_t seq_off = size_t(t) * size_t(seq_stride) + seq_base_off;
            \\    #pragma clang loop unroll(full)
            \\    for (int i = 0; i < N_PER_T_CAP; ++i) {
            \\      if (i >= n_per_t) break;
            \\      auto s_idx = n_per_t * dk_idx + i;
            \\      sushi_fc_st(state_seq, seq_off + s_idx, state[i], StT_DT);
            \\      state[i] = sushi_fc_round(state[i], StT_DT);
            \\    }
            \\#else
            \\    auto t_state = state_seq + t * seq_stride + seq_base;
            \\    #pragma clang loop unroll(full)
            \\    for (int i = 0; i < N_PER_T_CAP; ++i) {
            \\      if (i >= n_per_t) break;
            \\      auto s_idx = n_per_t * dk_idx + i;
            \\      t_state[s_idx] = static_cast<StT>(state[i]);
            \\      state[i] = static_cast<float>(t_state[s_idx]);
            \\    }
            \\#endif
            \\  }
            \\
        else
            "";
        // comptimePrint re-terminates the concatenation: the `if` expressions above
        // are slices, so `++` alone would drop the NUL the mlx-c entry point needs.
        const body = "auto n = thread_position_in_grid.z;\n" ++
            "auto b_idx = n / Hv;\n" ++
            "auto hv_idx = n % Hv;\n" ++
            "auto hk_idx = hv_idx / (Hv / Hk);\n" ++
            "const int n_per_t = Dk / 32;\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "constexpr int N_PER_T_CAP = 8;\n" ++
            "#else\n" ++
            "constexpr int N_PER_T_CAP = Dk / 32;\n" ++
            "#endif\n" ++
            "\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "size_t q_off = (size_t(b_idx) * T * Hk * Dk) + size_t(hk_idx) * Dk;\n" ++
            "size_t k_off = q_off;\n" ++
            "size_t v_off = (size_t(b_idx) * T * Hv * Dv) + size_t(hv_idx) * Dv;\n" ++
            "size_t y_off = v_off;\n" ++
            "size_t g_off = " ++ g_off ++ ";\n" ++
            "size_t beta_off = size_t(b_idx) * T * Hv;\n" ++
            "#else\n" ++
            "auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;\n" ++
            "auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;\n" ++
            "auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;\n" ++
            "y += b_idx * T * Hv * Dv + hv_idx * Dv;\n" ++
            "#endif\n" ++
            "auto dk_idx = thread_position_in_threadgroup.x;\n" ++
            "auto dv_idx = thread_position_in_grid.y;\n" ++
            "\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "const size_t i_state_off = (size_t(n) * Dv + dv_idx) * Dk;\n" ++
            "const size_t o_state_off = (size_t(n) * Dv + dv_idx) * Dk;\n" ++
            "#else\n" ++
            "auto i_state = state_in + (n * Dv + dv_idx) * Dk;\n" ++
            "auto o_state = state_out + (n * Dv + dv_idx) * Dk;\n" ++
            "#endif\n" ++
            seq_base ++
            "\n" ++
            "float state[N_PER_T_CAP];\n" ++
            "#pragma clang loop unroll(full)\n" ++
            "for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
            "  if (i >= n_per_t) break;\n" ++
            "  auto s_idx = n_per_t * dk_idx + i;\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "  state[i] = sushi_fc_ld(state_in, i_state_off + s_idx, StT_DT);\n" ++
            "#else\n" ++
            "  state[i] = static_cast<float>(i_state[s_idx]);\n" ++
            "#endif\n" ++
            "}\n" ++
            "\n" ++
            "#ifndef SUSHI_METALLIB\n" ++
            g_setup ++ "\n" ++
            "auto beta_ = beta + b_idx * T * Hv;\n" ++
            "#endif\n" ++
            "\n" ++
            "for (int t = 0; t < T; ++t) {\n" ++
            "  float kv_mem = 0.0f;\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
            "    if (i >= n_per_t) break;\n" ++
            "    auto s_idx = n_per_t * dk_idx + i;\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "    state[i] = state[i] * " ++ g_fc_access ++ ";\n" ++
            "    kv_mem += state[i] * sushi_fc_ld(k, k_off + s_idx, InT_DT);\n" ++
            "#else\n" ++
            "    state[i] = state[i] * " ++ g_access ++ ";\n" ++
            "    kv_mem += state[i] * k_[s_idx];\n" ++
            "#endif\n" ++
            "  }\n" ++
            "  kv_mem = simd_sum(kv_mem);\n" ++
            "\n" ++
            "  auto delta =\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "      (sushi_fc_ld(v, v_off + dv_idx, InT_DT) - kv_mem) * sushi_fc_ld(beta, beta_off + hv_idx, BT_DT);\n" ++
            "#else\n" ++
            "      (v_[dv_idx] - kv_mem) * beta_[hv_idx];\n" ++
            "#endif\n" ++
            "\n" ++
            "  float out = 0.0f;\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
            "    if (i >= n_per_t) break;\n" ++
            "    auto s_idx = n_per_t * dk_idx + i;\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "    state[i] = state[i] + sushi_fc_ld(k, k_off + s_idx, InT_DT) * delta;\n" ++
            "    out += state[i] * sushi_fc_ld(q, q_off + s_idx, InT_DT);\n" ++
            "#else\n" ++
            "    state[i] = state[i] + k_[s_idx] * delta;\n" ++
            "    out += state[i] * q_[s_idx];\n" ++
            "#endif\n" ++
            "  }\n" ++
            "  out = simd_sum(out);\n" ++
            "  if (thread_index_in_simdgroup == 0) {\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "    sushi_fc_st(y, y_off + dv_idx, out, OutT_DT);\n" ++
            "#else\n" ++
            "    y[dv_idx] = static_cast<OutT>(out);\n" ++
            "#endif\n" ++
            "  }\n" ++
            seq_write ++
            "#ifdef SUSHI_METALLIB\n" ++
            "  q_off += Hk * Dk;\n" ++
            "  k_off += Hk * Dk;\n" ++
            "  v_off += Hv * Dv;\n" ++
            "  y_off += Hv * Dv;\n" ++
            g_fc_advance ++ "\n" ++
            "  beta_off += Hv;\n" ++
            "#else\n" ++
            "  q_ += Hk * Dk;\n" ++
            "  k_ += Hk * Dk;\n" ++
            "  v_ += Hv * Dv;\n" ++
            "  y += Hv * Dv;\n" ++
            g_advance ++ "\n" ++
            "  beta_ += Hv;\n" ++
            "#endif\n" ++
            "}\n" ++
            "#pragma clang loop unroll(full)\n" ++
            "for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
            "  if (i >= n_per_t) break;\n" ++
            "  auto s_idx = n_per_t * dk_idx + i;\n" ++
            "#ifdef SUSHI_METALLIB\n" ++
            "  sushi_fc_st(state_out, o_state_off + s_idx, state[i], StT_DT);\n" ++
            "#else\n" ++
            "  o_state[s_idx] = static_cast<StT>(state[i]);\n" ++
            "#endif\n" ++
            "}\n";
        return std.fmt.comptimePrint("{s}", .{body});
    }
    pub const GDN_KERNEL_HEADER =
        \\inline float sushi_log1p(float x) {
        \\    float xp1 = 1.0f + x;
        \\    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
        \\    if (xp1 == 1.0f) { return x; }
        \\    return x * (metal::log(xp1) / (xp1 - 1.0f));
        \\}
    ;
    pub const SWIGLU_SOURCE =
        \\uint i = thread_position_in_grid.x;
        \\if (i >= uint(N_size)) return;
        \\T g = gate[i];
        \\T sig = sigtab[as_type<ushort>(g)];
        \\// mlx Multiply (binary_ops.h), twice: silu(g) = g * sigmoid(g), then * up.
        \\T act = g * sig;
        \\y[i] = act * up[i];
    ;
};

// ── src/verify_moe.zig ──
pub const verify_moe = struct {
    pub const VERIFY_EXPERT_REUSE_SOURCE =
        \\auto lane = thread_index_in_simdgroup;
        \\auto sg = simdgroup_index_in_threadgroup;
        \\auto tg = threadgroup_position_in_grid;
        \\uint row = tg.z;
        \\uint eid = ids[row];
        \\uint first = row;
        \\while (first > 0 && ids[first - 1] == eid) --first;
        \\if ((row - first) % 2 != 0) return;
        \\bool pair = row + 1 < uint(ids_shape[0]) && ids[row + 1] == eid;
        \\uint out_row = tg.y * 8 + sg * 4;
        \\float2 result[4] = {float2(0), float2(0), float2(0), float2(0)};
        \\constexpr uint VPT = 8;
        \\for (uint k = 0; k < K; k += VPT * 32) {
        \\  uint offset = k + lane * VPT;
        \\  if (offset >= K) continue;
        \\  float2 xt[VPT];
        \\  float2 sum = float2(0);
        \\  for (uint i = 0; i < VPT; i += 4) {
        \\    size_t p = size_t(row) * K + offset + i;
        \\    T a0 = x[p], a1 = x[p+1], a2 = x[p+2], a3 = x[p+3];
        \\    T b0 = T(0), b1 = T(0), b2 = T(0), b3 = T(0);
        \\    if (pair) { b0 = x[p+K]; b1 = x[p+K+1]; b2 = x[p+K+2]; b3 = x[p+K+3]; }
        \\    sum.x += a0 + a1 + a2 + a3;
        \\    sum.y += b0 + b1 + b2 + b3;
        \\    xt[i] = float2(float(a0), float(b0));
        \\    xt[i+1] = float2(float(a1), float(b1)) / 16.0f;
        \\    xt[i+2] = float2(float(a2), float(b2)) / 256.0f;
        \\    xt[i+3] = float2(float(a3), float(b3)) / 4096.0f;
        \\  }
        \\  for (uint r = 0; r < 4; ++r) {
        \\    size_t wr = size_t(eid) * N + out_row + r;
        \\    uint packed[VPT/8];
        \\    for (uint i = 0; i < VPT/8; ++i) packed[i] = w[wr * (K/8) + offset/8 + i];
        \\    float scale = float(sc[wr * (K/64) + offset/64]);
        \\    float bias = float(bi[wr * (K/64) + offset/64]);
        \\    float2 accum = float2(0);
        \\    for (uint i = 0; i < VPT/4; ++i) {
        \\      uint ws = (packed[i/2] >> (16*(i%2))) & 65535;
        \\      accum += (xt[4*i] * float(ws & 0x000f) + xt[4*i+1] * float(ws & 0x00f0) + xt[4*i+2] * float(ws & 0x0f00) + xt[4*i+3] * float(ws & 0xf000));
        \\    }
        \\    result[r] += scale * accum + sum * bias;
        \\  }
        \\}
        \\for (uint r = 0; r < 4; ++r) {
        \\  float a = simd_sum(result[r].x);
        \\  float b = simd_sum(result[r].y);
        \\  if (lane == 0) {
        \\    y[size_t(row) * N + out_row + r] = T(a);
        \\    if (pair) y[size_t(row+1) * N + out_row + r] = T(b);
        \\  }
        \\}
    ;
    pub const VERIFY_EXPERT_REDUCE_SOURCE =
        \\uint p = thread_position_in_grid.x;
        \\uint row = p / 2560;
        \\uint col = p % 2560;
        \\T partial[8];
        \\#pragma unroll
        \\for (uint i = 0; i < 8; ++i) partial[i] = T(0);
        \\#pragma unroll
        \\for (uint e = 0; e < 10; ++e) {
        \\  uint at = row * 10 + e;
        \\  T product = down[size_t(inverse[at]) * 2560 + col] * scores[at];
        \\  partial[e % 8] = product + partial[e % 8];
        \\}
        \\T total = partial[0];
        \\#pragma unroll
        \\for (uint i = 1; i < 8; ++i) total = partial[i] + total;
        \\y[p] = total;
    ;
    pub const MTP_COARSE_PAIRS_SOURCE =
        \\uint lane = thread_index_in_simdgroup;
        \\uint sg = simdgroup_index_in_threadgroup;
        \\auto tg = threadgroup_position_in_grid;
        \\int K = int(K_size), N = int(N_size);
        \\uint nrows = uint(x_shape[0]);
        \\uint out_row = tg.y * 8 + sg * 4;
        \\const device uint8_t* w8 = (const device uint8_t*)w;
        \\const bool x_aligned = (ulong(x) & 7u) == 0u;
        \\if (RPT == 2) {
        \\  uint row = tg.z * 2;
        \\  bool v1 = row + 1 < nrows;
        \\  float2 result[4] = {float2(0), float2(0), float2(0), float2(0)};
        \\  for (int k = 0; k < K; k += 512) {
        \\    float2 xt[16];
        \\    float2 sum = float2(0);
        \\    #pragma clang loop unroll(full)
        \\    for (uint i = 0; i < 16; i += 8) {
        \\      size_t at = size_t(row) * size_t(K) + k + lane * 16 + i;
        \\      const device T* p0 = x + at;
        \\      const device T* p1 = p0 + (v1 ? size_t(K) : 0);
        \\      const vec<T, 4> a0 = x_aligned ? *(const device vec<T, 4>*)(p0) : vec<T, 4>(p0[0], p0[1], p0[2], p0[3]);
        \\      const vec<T, 4> a1 = x_aligned ? *(const device vec<T, 4>*)(p0 + 4) : vec<T, 4>(p0[4], p0[5], p0[6], p0[7]);
        \\      const vec<T, 4> b0 = x_aligned ? *(const device vec<T, 4>*)(p1) : vec<T, 4>(p1[0], p1[1], p1[2], p1[3]);
        \\      const vec<T, 4> b1 = x_aligned ? *(const device vec<T, 4>*)(p1 + 4) : vec<T, 4>(p1[4], p1[5], p1[6], p1[7]);
        \\      sum.x += a0[0] + a0[1] + a0[2] + a0[3] + a1[0] + a1[1] + a1[2] + a1[3];
        \\      sum.y += b0[0] + b0[1] + b0[2] + b0[3] + b1[0] + b1[1] + b1[2] + b1[3];
        \\      xt[i]     = float2(float(a0[0]), float(b0[0]));
        \\      xt[i + 1] = float2(float(a0[1]), float(b0[1])) / 8.0f;
        \\      xt[i + 2] = float2(float(a0[2]), float(b0[2])) / 64.0f;
        \\      xt[i + 3] = float2(float(a0[3]), float(b0[3])) / 2.0f;
        \\      xt[i + 4] = float2(float(a1[0]), float(b1[0])) / 16.0f;
        \\      xt[i + 5] = float2(float(a1[1]), float(b1[1])) / 128.0f;
        \\      xt[i + 6] = float2(float(a1[2]), float(b1[2])) / 4.0f;
        \\      xt[i + 7] = float2(float(a1[3]), float(b1[3])) / 32.0f;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (uint r = 0; r < 4; ++r) {
        \\      const device uint16_t* w16p = (const device uint16_t*)(w8 + size_t(out_row + r) * size_t((K / 8) * 3) + (k / 8) * 3 + lane * 6);
        \\      const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
        \\      const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
        \\      float scale = float(sc[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
        \\      float bias = float(bi[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
        \\      float2 accum = float2(0);
        \\      #pragma clang loop unroll(full)
        \\      for (uint i = 0; i < 2; ++i) {
        \\        uint a = wb[3 * i], b = wb[3 * i + 1], c = wb[3 * i + 2];
        \\        accum += float(a & 0x07u) * xt[8 * i];
        \\        accum += float(a & 0x38u) * xt[8 * i + 1];
        \\        accum += float(a & 0xc0u) * xt[8 * i + 2];
        \\        accum += float(b & 0x01u) * (xt[8 * i + 2] * 256.0f);
        \\        accum += float(b & 0x0eu) * xt[8 * i + 3];
        \\        accum += float(b & 0x70u) * xt[8 * i + 4];
        \\        accum += float(b & 0x80u) * xt[8 * i + 5];
        \\        accum += float(c & 0x03u) * (xt[8 * i + 5] * 256.0f);
        \\        accum += float(c & 0x1cu) * xt[8 * i + 6];
        \\        accum += float(c & 0xe0u) * xt[8 * i + 7];
        \\      }
        \\      result[r] += scale * accum + sum * bias;
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint r = 0; r < 4; ++r) {
        \\    float a = simd_sum(result[r].x);
        \\    float b = simd_sum(result[r].y);
        \\    if (lane == 0) {
        \\      y[size_t(row) * size_t(N) + out_row + r] = T(a);
        \\      if (v1) y[size_t(row + 1) * size_t(N) + out_row + r] = T(b);
        \\    }
        \\  }
        \\} else {
        \\  uint row = tg.z * 4;
        \\  bool v1 = row + 1 < nrows;
        \\  bool v2 = row + 2 < nrows;
        \\  bool v3 = row + 3 < nrows;
        \\  float4 result[4] = {float4(0), float4(0), float4(0), float4(0)};
        \\  for (int k = 0; k < K; k += 512) {
        \\    vec<T, 4> x_raw[4][4];
        \\    float4 sum = float4(0);
        \\    #pragma clang loop unroll(full)
        \\    for (uint i = 0; i < 2; ++i) {
        \\      size_t at = size_t(row) * size_t(K) + k + lane * 16 + i * 8;
        \\      const device T* p0 = x + at;
        \\      const device T* p1 = p0 + (v1 ? size_t(K) : 0);
        \\      const device T* p2 = p0 + (v2 ? size_t(2) * size_t(K) : 0);
        \\      const device T* p3 = p0 + (v3 ? size_t(3) * size_t(K) : 0);
        \\      const vec<T, 4> a0 = x_aligned ? *(const device vec<T, 4>*)(p0) : vec<T, 4>(p0[0], p0[1], p0[2], p0[3]);
        \\      const vec<T, 4> a1 = x_aligned ? *(const device vec<T, 4>*)(p0 + 4) : vec<T, 4>(p0[4], p0[5], p0[6], p0[7]);
        \\      const vec<T, 4> b0 = x_aligned ? *(const device vec<T, 4>*)(p1) : vec<T, 4>(p1[0], p1[1], p1[2], p1[3]);
        \\      const vec<T, 4> b1 = x_aligned ? *(const device vec<T, 4>*)(p1 + 4) : vec<T, 4>(p1[4], p1[5], p1[6], p1[7]);
        \\      const vec<T, 4> c0 = x_aligned ? *(const device vec<T, 4>*)(p2) : vec<T, 4>(p2[0], p2[1], p2[2], p2[3]);
        \\      const vec<T, 4> c1 = x_aligned ? *(const device vec<T, 4>*)(p2 + 4) : vec<T, 4>(p2[4], p2[5], p2[6], p2[7]);
        \\      const vec<T, 4> d0 = x_aligned ? *(const device vec<T, 4>*)(p3) : vec<T, 4>(p3[0], p3[1], p3[2], p3[3]);
        \\      const vec<T, 4> d1 = x_aligned ? *(const device vec<T, 4>*)(p3 + 4) : vec<T, 4>(p3[4], p3[5], p3[6], p3[7]);
        \\      sum.x += a0[0] + a0[1] + a0[2] + a0[3] + a1[0] + a1[1] + a1[2] + a1[3];
        \\      sum.y += b0[0] + b0[1] + b0[2] + b0[3] + b1[0] + b1[1] + b1[2] + b1[3];
        \\      sum.z += c0[0] + c0[1] + c0[2] + c0[3] + c1[0] + c1[1] + c1[2] + c1[3];
        \\      sum.w += d0[0] + d0[1] + d0[2] + d0[3] + d1[0] + d1[1] + d1[2] + d1[3];
        \\      x_raw[0][2 * i] = a0; x_raw[0][2 * i + 1] = a1;
        \\      x_raw[1][2 * i] = b0; x_raw[1][2 * i + 1] = b1;
        \\      x_raw[2][2 * i] = c0; x_raw[2][2 * i + 1] = c1;
        \\      x_raw[3][2 * i] = d0; x_raw[3][2 * i + 1] = d1;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (uint r = 0; r < 4; ++r) {
        \\      const device uint16_t* w16p = (const device uint16_t*)(w8 + size_t(out_row + r) * size_t((K / 8) * 3) + (k / 8) * 3 + lane * 6);
        \\      const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
        \\      const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
        \\      float scale = float(sc[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
        \\      float bias = float(bi[size_t(out_row + r) * size_t(K / 64) + k / 64 + lane / 4]);
        \\      float4 accum = float4(0);
        \\      #pragma clang loop unroll(full)
        \\      for (uint i = 0; i < 2; ++i) {
        \\        const uint a = wb[3 * i], b = wb[3 * i + 1], c = wb[3 * i + 2];
        \\        const vec<T, 4> a0 = x_raw[0][2 * i], a1 = x_raw[0][2 * i + 1];
        \\        const vec<T, 4> b0 = x_raw[1][2 * i], b1 = x_raw[1][2 * i + 1];
        \\        const vec<T, 4> c0 = x_raw[2][2 * i], c1 = x_raw[2][2 * i + 1];
        \\        const vec<T, 4> d0 = x_raw[3][2 * i], d1 = x_raw[3][2 * i + 1];
        \\        const float4 t2 = float4(float(a0[2]), float(b0[2]), float(c0[2]), float(d0[2])) / 64.0f;
        \\        const float4 t5 = float4(float(a1[1]), float(b1[1]), float(c1[1]), float(d1[1])) / 128.0f;
        \\        accum += float(a & 0x07u) * float4(float(a0[0]), float(b0[0]), float(c0[0]), float(d0[0]));
        \\        accum += float(a & 0x38u) * (float4(float(a0[1]), float(b0[1]), float(c0[1]), float(d0[1])) / 8.0f);
        \\        accum += float(a & 0xc0u) * t2;
        \\        accum += float(b & 0x01u) * (t2 * 256.0f);
        \\        accum += float(b & 0x0eu) * (float4(float(a0[3]), float(b0[3]), float(c0[3]), float(d0[3])) / 2.0f);
        \\        accum += float(b & 0x70u) * (float4(float(a1[0]), float(b1[0]), float(c1[0]), float(d1[0])) / 16.0f);
        \\        accum += float(b & 0x80u) * t5;
        \\        accum += float(c & 0x03u) * (t5 * 256.0f);
        \\        accum += float(c & 0x1cu) * (float4(float(a1[2]), float(b1[2]), float(c1[2]), float(d1[2])) / 4.0f);
        \\        accum += float(c & 0xe0u) * (float4(float(a1[3]), float(b1[3]), float(c1[3]), float(d1[3])) / 32.0f);
        \\      }
        \\      result[r] += scale * accum + sum * bias;
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint r = 0; r < 4; ++r) {
        \\    float a = simd_sum(result[r].x);
        \\    float b = simd_sum(result[r].y);
        \\    float c = simd_sum(result[r].z);
        \\    float d = simd_sum(result[r].w);
        \\    if (lane == 0) {
        \\      y[size_t(row) * size_t(N) + out_row + r] = T(a);
        \\      if (v1) y[size_t(row + 1) * size_t(N) + out_row + r] = T(b);
        \\      if (v2) y[size_t(row + 2) * size_t(N) + out_row + r] = T(c);
        \\      if (v3) y[size_t(row + 3) * size_t(N) + out_row + r] = T(d);
        \\    }
        \\  }
        \\}
    ;
    pub const VERIFY_ROUTE_PACK_SOURCE =
        \\threadgroup uint values[320];
        \\const uint n = uint(ids_shape[0]);
        \\const uint lane = thread_index_in_threadgroup;
        \\for (uint i = lane; i < n; i += 128) values[i] = ids[i];
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for (uint i = lane; i < n; i += 128) {
        \\  const uint key = values[i];
        \\  uint rank = 0;
        \\  for (uint j = 0; j < n; ++j) {
        \\    const uint other = values[j];
        \\    rank += uint(other < key || (other == key && j < i));
        \\  }
        \\  inverse[i] = rank;
        \\  sorted[rank] = key;
        \\  lhs[rank] = i / 10;
        \\}
    ;
};

// ── src/verify_qmm.zig ──
pub const verify_qmm = struct {
    pub fn vqmmAccLines(a: std.mem.Allocator, m: usize, j: usize, idx: []const u8) std.mem.Allocator.Error![]const u8 {
        var out: []const u8 = "";
        for (0..m) |r| {
            out = try vqmmCat(a, out, try std.fmt.allocPrint(a, "        acc[{d}] += float(v{d}[{s}]) * wv;\n", .{ j * m + r, r, idx }));
        }
        return out;
    }
    pub fn vqmmColumnLoad(a: std.mem.Allocator, j: usize) std.mem.Allocator.Error![]const u8 {
        return std.fmt.allocPrint(a,
            \\  uint32_t p{d}; ulong r{d}; uint32_t a{d}0; uint32_t a{d}1;
            \\  if constexpr (BITS == 4) {{ p{d} = w_q[(n0 + {d}) * K_by_p + pack]; }}
            \\  else {{
            \\    const device uchar* wp = ((const device uchar*)w_q) + (n0 + {d}) * K_bytes + pack * BITS;
            \\    if constexpr (BITS == 8) {{
            \\      const device uint* wu = (const device uint*)wp;
            \\      r{d} = ulong(wu[0]) | (ulong(wu[1]) << 32);
            \\    }} else if constexpr (BITS == 5) {{
            \\      r{d} = ulong(wp[0]) | (ulong(wp[1]) << 8) | (ulong(wp[2]) << 16) |
            \\             (ulong(wp[3]) << 24) | (ulong(wp[4]) << 32);
            \\    }} else {{
            \\      const device ushort* wh = (const device ushort*)wp;
            \\      uint32_t h0 = uint32_t(wh[0]); uint32_t h1 = uint32_t(wh[1]); uint32_t h2 = uint32_t(wh[2]);
            \\      a{d}0 = h0 | ((h1 & 0xFFu) << 16);
            \\      a{d}1 = (h1 >> 8) | (h2 << 8);
            \\    }}
            \\  }}
            \\
        , .{ j, j, j, j, j, j, j, j, j, j, j });
    }
    pub fn vqmmColumnChain(a: std.mem.Allocator, m: usize, j: usize) std.mem.Allocator.Error![]const u8 {
        const acc_ki = try vqmmAccLines(a, m, j, "ki");
        const acc_hi = try vqmmAccLines(a, m, j, "4 + ki");
        return std.fmt.allocPrint(a,
            \\  {{
            \\    float sj = s{d}; float bj = b{d};
            \\    if constexpr (BITS == 4) {{
            \\      for (int ki = 0; ki < 8; ++ki) {{
            \\        float wv = float((p{d} >> (ki * 4)) & 0xFu) * sj + bj;
            \\{s}      }}
            \\    }} else if constexpr (BITS == 8) {{
            \\      for (int ki = 0; ki < 8; ++ki) {{
            \\        float wv = float(uint32_t((r{d} >> (ki * 8)) & 0xFFul)) * sj + bj;
            \\{s}      }}
            \\    }} else if constexpr (BITS == 5) {{
            \\      for (int ki = 0; ki < 8; ++ki) {{
            \\        float wv = float(uint32_t((r{d} >> (ki * 5)) & 0x1Ful)) * sj + bj;
            \\{s}      }}
            \\    }} else {{
            \\      for (int ki = 0; ki < 4; ++ki) {{
            \\        float wv = float((a{d}0 >> (ki * 6)) & 0x3Fu) * sj + bj;
            \\{s}      }}
            \\      for (int ki = 0; ki < 4; ++ki) {{
            \\        float wv = float((a{d}1 >> (ki * 6)) & 0x3Fu) * sj + bj;
            \\{s}      }}
            \\    }}
            \\  }}
            \\
        , .{ j, j, j, acc_ki, j, acc_ki, j, acc_ki, j, acc_ki, j, acc_hi });
    }
    pub fn verifyQmmSource(a: std.mem.Allocator, m: usize, bn: usize) std.mem.Allocator.Error![:0]const u8 {
        const nacc = bn * m;
        var body: []const u8 = "";
        // Row activation loads, all up front.
        for (0..m) |r| {
            body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  Vec8 v{d} = xv[({d} * K + k_base) / 8];\n", .{ r, r }));
        }
        // Weight handles for the owned columns, then scales/biases.
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try vqmmColumnLoad(a, j));
        }
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  float s{d} = float(scales[(n0 + {d}) * K_by_gs + gi]); float b{d} = float(biases[(n0 + {d}) * K_by_gs + gi]);\n", .{ j, j, j, j }));
        }
        // One sequential dequant+FMA chain per output column (column-major
        // construction; the interleaved form measurably loses).
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try vqmmColumnChain(a, m, j));
        }
        var acc_init: []const u8 = "";
        for (0..nacc) |i| {
            acc_init = try vqmmCat(a, acc_init, try std.fmt.allocPrint(a, "acc[{d}] = 0.0f; ", .{i}));
        }
        var acc_sum: []const u8 = "";
        for (0..nacc) |i| {
            acc_sum = try vqmmCat(a, acc_sum, try std.fmt.allocPrint(a, "acc[{d}] = simd_sum(acc[{d}]); ", .{ i, i }));
        }
        return std.fmt.allocPrintSentinel(a,
            \\auto part = simdgroup_index_in_threadgroup;
            \\auto lane = thread_index_in_simdgroup;
            \\auto tg_n = threadgroup_position_in_grid.y;
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\int K_by_p = K / 8;
            \\int K_bytes = (K * BITS) / 8;
            \\int K_by_gs = K / GS;
            \\int per_part = K_by_p / K_PARTS;
            \\int n0 = int(tg_n) * {d};
            \\int p_start = int(part) * per_part;
            \\int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;
            \\
            \\float acc[{d}];
            \\{s}
            \\
            \\using Vec8 = vec<T, 8>;
            \\const device Vec8 *xv = (const device Vec8*)x;
            \\
            \\for (int pack = p_start + int(lane); pack < p_end; pack += 32) {{
            \\  int k_base = pack * 8;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\
            \\{s}
            \\
            \\threadgroup float partials[K_PARTS * {d}];
            \\if (lane == 0) {{
            \\  _Pragma("unroll")
            \\  for (int i = 0; i < {d}; ++i) {{
            \\    partials[int(part) * {d} + i] = acc[i];
            \\  }}
            \\}}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
            \\if (part == 0) {{
            \\  for (int i = int(lane); i < {d}; i += 32) {{
            \\    float total = 0.0f;
            \\    _Pragma("unroll")
            \\    for (int p = 0; p < K_PARTS; ++p) {{
            \\      total += partials[p * {d} + i];
            \\    }}
            \\    int j = i / {d};
            \\    int row = i - j * {d};
            \\    y[row * N + n0 + j] = T(total);
            \\  }}
            \\}}
        , .{ bn, nacc, acc_init, body, acc_sum, nacc, nacc, nacc, nacc, nacc, m, m }, 0);
    }
    pub fn verifyQmmMsgSource(a: std.mem.Allocator, m: usize, bn: usize) std.mem.Allocator.Error![:0]const u8 {
        const nacc = bn * m;
        var body: []const u8 = "";
        for (0..m) |r| {
            body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  Vec8 v{d} = xv[({d} * K + k_base) / 8];\n", .{ r, r }));
        }
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try vqmmColumnLoad(a, j));
        }
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  float s{d} = float(scales[(n0 + {d}) * K_by_gs + gi]); float b{d} = float(biases[(n0 + {d}) * K_by_gs + gi]);\n", .{ j, j, j, j }));
        }
        for (0..bn) |j| {
            body = try vqmmCat(a, body, try vqmmColumnChain(a, m, j));
        }
        var acc_init: []const u8 = "";
        for (0..nacc) |i| {
            acc_init = try vqmmCat(a, acc_init, try std.fmt.allocPrint(a, "acc[{d}] = 0.0f; ", .{i}));
        }
        var acc_sum: []const u8 = "";
        for (0..nacc) |i| {
            acc_sum = try vqmmCat(a, acc_sum, try std.fmt.allocPrint(a, "acc[{d}] = simd_sum(acc[{d}]); ", .{ i, i }));
        }
        return std.fmt.allocPrintSentinel(a,
            \\auto sg = simdgroup_index_in_threadgroup;
            \\auto lane = thread_index_in_simdgroup;
            \\auto tg_n = threadgroup_position_in_grid.y;
            \\
            \\int K = int(K_size);
            \\int N = int(N_size);
            \\int K_by_p = K / 8;
            \\int K_bytes = (K * BITS) / 8;
            \\int K_by_gs = K / GS;
            \\int n0 = (int(tg_n) * NSG + int(sg)) * {d};
            \\if (n0 + {d} >= N) {{ return; }}
            \\
            \\float acc[{d}];
            \\{s}
            \\
            \\using Vec8 = vec<T, 8>;
            \\const device Vec8 *xv = (const device Vec8*)x;
            \\
            \\for (int pack = int(lane); pack < K_by_p; pack += 32) {{
            \\  int k_base = pack * 8;
            \\  int gi = k_base / GS;
            \\{s}
            \\}}
            \\
            \\{s}
            \\
            \\if (lane < {d}) {{
            \\  int j = int(lane) / {d};
            \\  int row = int(lane) - j * {d};
            \\  y[row * N + n0 + j] = T(acc[int(lane)]);
            \\}}
        , .{ bn, bn - 1, nacc, acc_init, body, acc_sum, nacc, m, m }, 0);
    }
    pub fn vqmmMsgBn(m: c_int) c_int {
        return if (m <= 6) 4 else 2;
    }
    pub fn vqmmCat(a: std.mem.Allocator, x: []const u8, y: []const u8) std.mem.Allocator.Error![]const u8 {
        return std.mem.concat(a, u8, &.{ x, y });
    }
    pub const VQMM_NAX_HEADER: [:0]const u8 =
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\
    ;
    pub const VQMM_NAX_NSG: c_int = 4;
    pub const VQMM_NAX_SOURCE: [:0]const u8 =
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\
        \\constexpr int BM = 16;
        \\constexpr int BN = 32;
        \\constexpr int BK = 16;
    ++ "\nconstexpr int NSG = " ++ std.fmt.comptimePrint("{d}", .{VQMM_NAX_NSG}) ++ ";\n" ++
        \\constexpr int K = KCONST;
        \\constexpr int K_bytes = K * BITS / 8;
        \\constexpr int K_by_gs = K / GS;
        \\constexpr int K_chunk = K / NSG;
        \\
        \\uint tid = thread_position_in_threadgroup.x;
        \\uint sg_id = simdgroup_index_in_threadgroup;
        \\uint lane = thread_index_in_simdgroup;
        \\uint tg_n = threadgroup_position_in_grid.y;
        \\uint m_tile = threadgroup_position_in_grid.z;
        \\int m0 = int(m_tile) * BM;
        \\int N = int(N_size);
        \\int n0 = int(tg_n) * BN;
        \\int k_begin = int(sg_id) * K_chunk;
        \\int k_end = k_begin + K_chunk;
        \\
        \\union TgScratch {
        \\    T B_tile[NSG][BK * BN];
        \\    float partial[NSG][BM * BN];
        \\};
        \\static_assert(sizeof(TgScratch) == 8192, "unexpected NAX scratch size");
        \\threadgroup TgScratch tg;
        \\
        \\constexpr auto desc = matmul2d_descriptor(
        \\    16,
        \\    32,
        \\    16,
        \\    false,
        \\    false,
        \\    false,
        \\    matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc, metal::execution_simdgroup> op;
        \\
        \\tensor<device T, dextents<int, 2>, tensor_inline> A(
        \\    (device T*)x + size_t(m0) * size_t(K),
        \\    dextents<int, 2>{K, BM},
        \\    array<int, 2>{1, K});
        \\tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
        \\    tg.B_tile[sg_id],
        \\    dextents<int, 2>{BN, BK},
        \\    array<int, 2>{1, BN});
        \\
        \\auto ct_c = op.template get_destination_cooperative_tensor<
        \\    tensor<device T, extents<int, 16, 16>, tensor_inline>,
        \\    tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>,
        \\    float>();
        \\_Pragma("unroll")
        \\for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        \\    ct_c[i] = 0.0f;
        \\}
        \\
        \\int n_global = n0 + int(lane);
        \\for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        \\    const device uchar* wp =
        \\        ((const device uchar*)w_q) + (size_t)n_global * (size_t)K_bytes + (size_t)((k0 * BITS) / 8);
        \\    float scale = float(scales[(size_t)n_global * (size_t)K_by_gs + (size_t)(k0 / GS)]);
        \\    float bias = float(biases[(size_t)n_global * (size_t)K_by_gs + (size_t)(k0 / GS)]);
        \\
        \\    if constexpr (BITS == 3) {
        \\        _Pragma("unroll")
        \\        for (int pack = 0; pack < 2; ++pack) {
        \\            uint32_t p =
        \\                uint32_t(wp[pack * 3 + 0]) |
        \\                (uint32_t(wp[pack * 3 + 1]) << 8) |
        \\                (uint32_t(wp[pack * 3 + 2]) << 16);
        \\            _Pragma("unroll")
        \\            for (int ki = 0; ki < 8; ++ki) {
        \\                uint32_t q = (p >> (ki * 3)) & 0x7u;
        \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
        \\                    T(float(q) * scale + bias);
        \\            }
        \\        }
        \\    } else if constexpr (BITS == 4) {
        \\        _Pragma("unroll")
        \\        for (int pack = 0; pack < 2; ++pack) {
        \\            // uint32 weights, K and k0 multiples of 16: whole words
        \\            // even for views whose base has only four-byte alignment.
        \\            uint32_t p = ((const device uint32_t*)wp)[pack];
        \\            _Pragma("unroll")
        \\            for (int ki = 0; ki < 8; ++ki) {
        \\                uint32_t q = (p >> (ki * 4)) & 0xFu;
        \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
        \\                    T(float(q) * scale + bias);
        \\            }
        \\        }
        \\    } else if constexpr (BITS == 5) {
        \\        _Pragma("unroll")
        \\        for (int pack = 0; pack < 2; ++pack) {
        \\            ulong p =
        \\                ulong(wp[pack * 5 + 0]) |
        \\                (ulong(wp[pack * 5 + 1]) << 8) |
        \\                (ulong(wp[pack * 5 + 2]) << 16) |
        \\                (ulong(wp[pack * 5 + 3]) << 24) |
        \\                (ulong(wp[pack * 5 + 4]) << 32);
        \\            _Pragma("unroll")
        \\            for (int ki = 0; ki < 8; ++ki) {
        \\                uint32_t q = uint32_t((p >> (ki * 5)) & 0x1Ful);
        \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
        \\                    T(float(q) * scale + bias);
        \\            }
        \\        }
        \\    } else if constexpr (BITS == 6) {
        \\        _Pragma("unroll")
        \\        for (int pack = 0; pack < 4; ++pack) {
        \\            uint32_t p =
        \\                uint32_t(wp[pack * 3 + 0]) |
        \\                (uint32_t(wp[pack * 3 + 1]) << 8) |
        \\                (uint32_t(wp[pack * 3 + 2]) << 16);
        \\            _Pragma("unroll")
        \\            for (int ki = 0; ki < 4; ++ki) {
        \\                uint32_t q = (p >> (ki * 6)) & 0x3Fu;
        \\                tg.B_tile[sg_id][(pack * 4 + ki) * BN + int(lane)] =
        \\                    T(float(q) * scale + bias);
        \\            }
        \\        }
        \\    } else {
        \\        static_assert(BITS == 8, "unsupported NAX affine width");
        \\        _Pragma("unroll")
        \\        for (int pack = 0; pack < 4; ++pack) {
        \\            uint32_t p = ((const device uint32_t*)wp)[pack];
        \\            _Pragma("unroll")
        \\            for (int ki = 0; ki < 4; ++ki) {
        \\                uint32_t q = (p >> (ki * 8)) & 0xFFu;
        \\                tg.B_tile[sg_id][(pack * 4 + ki) * BN + int(lane)] =
        \\                    T(float(q) * scale + bias);
        \\            }
        \\        }
        \\    }
        \\    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    auto tA = A.template slice<16, 16>(k0, 0);
        \\    auto tB = B.template slice<32, 16>(0, 0);
        \\    op.run(tA, tB, ct_c);
        \\    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\
        \\// A partial overlaps other simdgroups' B tiles. Finish all reads first.
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
        \\    tg.partial[sg_id],
        \\    dextents<int, 2>{BN, BM},
        \\    array<int, 2>{1, BN});
        \\auto tC = C.template slice<32, 16>(0, 0);
        \\ct_c.store(tC);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\for (int off = int(tid); off < BM * BN; off += NSG * 32) {
        \\    float acc01 = tg.partial[0][off] + tg.partial[1][off];
        \\    float acc23 = tg.partial[2][off] + tg.partial[3][off];
        \\    float acc = acc01 + acc23;
        \\    int row = off / BN;
        \\    int col = off - row * BN;
        \\    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = T(acc);
        \\}
    ;
};

