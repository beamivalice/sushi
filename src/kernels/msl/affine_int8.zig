//! Affine INT8 NAX MSL kernel sources (src/affine_int8_nax.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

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
