//! FAST6-G1 uses packed int32 rows and one float32 scale per output channel.
//! FAST6 dense linear engine (`FAST6-PWL64-SWAR`, `BLK64-SPL42`, `G=64`, `6.25 bpw`).
//!
//! Legacy wire contract:
//! - Weights `w`: `int32`, shape `[N, K * 3 / 16]`, row-major, `K % 128 == 0`
//!   (`K = (w.shape[1] / 3) * 16`, `K_words % 24 == 0`), pre-rotated along `K` by
//!   `sm64_fwht128_v1`. Every `G = 64` weights packs into 12 contiguous `uint32` words
//!   (`48 bytes = 3 x uint4`, 16B aligned):
//!   - Words `0..7` (`H[0..7]`): high 4 bits `(u6 >> 2) & 0xF` (4 chunks of 16 weights).
//!   - Words `8..11` (`L[0..3]`): low 2 bits `u6 & 3` (4 chunks of 16 weights).
//! - Scales `sc`: `float16`, shape `[K / 64, N]` (group-major, contiguous in `N`, `G = 64` fixed).
//! - Routing:
//!   - `M <= 4` (or non-NAX fallback): FP16/BF16 `H128` rotation (`rotateA16Rows`, reusing
//!     `fast8_dense`'s precompiled metallib kernel) + coalesced W6A16 GEMV (zero activation
//!     quantization error on decode / small verify).
//!   - `5 <= M <= 64` (NAX, `N % 32 == 0`): `H128 + A128` activation quantization (`quantizeRows`,
//!     reusing `fast8_dense`'s precompiled metallib kernel) + double-buffered Metal 4 NAX
//!     `matmul2d(16, 32, 32)` verify kernel (`BM=16, BN=128, BK=64`, 4 SGs).
//!   - `M >= 65` (NAX, or unaligned `N % 32 != 0`): `H128 + A128` activation quantization +
//!     double-buffered Metal 4 NAX `matmul2d(16, 64, 32)` prefill kernel (`BM=64/128, BN=64, BK=128`).

const custom = @import("tensor/metallib_custom.zig");
const std = @import("std");
const mlx = @import("mlx.zig");
const nax_gate = @import("nax_gate.zig");
const fast8_dense = @import("fast8_dense.zig");
const fast6_g1_tables = @import("fast6_g1_tables.zig");
const test_support = @import("test_support.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

pub const QuantizedActivation = fast8_dense.QuantizedActivation;
pub const rotateA16Rows = fast8_dense.rotateA16Rows;
pub const quantizeRows = fast8_dense.quantizeRows;

pub fn isFast6(w: mlx.mlx_array) bool {
    return w.ctx != null and mlx.mlx_array_dtype(w) == .int32;
}

/// Returns true if `(w, sc)` uses the `FAST6-G1` (`FAST6-V2-G1-EBCH12-C2K`) wire contract:
/// `w: int32 [N, K_words]` + `sc: float32 [1, N]`. Legacy `FAST6-v1` has `sc: float16 [K/64, N]`.
pub fn isFast6G1(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    return isFast6(w) and sc.ctx != null and mlx.mlx_array_dtype(sc) == .float32;
}

pub fn outDim(w: mlx.mlx_array) usize {
    return @intCast(mlx.getShape(w)[0]);
}

pub fn inDim(w: mlx.mlx_array) usize {
    const k_words = mlx.getShape(w)[1];
    return @intCast(@divExact(@as(i64, k_words), 3) * 16);
}

/// Returns `K` for either `FAST6-G1` (`sc: float32`) or legacy `FAST6-v1` (`sc: float16`), or `null` if invalid.
pub fn inDimFor(w: mlx.mlx_array, sc: mlx.mlx_array) ?usize {
    if (!isFast6(w) or sc.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[1] <= 0) return null;
    const k_words: usize = @intCast(wsh[1]);
    if (mlx.mlx_array_dtype(sc) == .float32) {
        return fast6_g1_tables.kFromWords(k_words);
    }
    if (mlx.mlx_array_dtype(sc) == .float16) {
        if (k_words % 24 != 0) return null;
        return (k_words / 3) * 16;
    }
    return null;
}

// ── Shared Metal Headers & Kernel Sources ──

pub const FAST6_SWAR_HEADER: [:0]const u8 =
    \\static inline uint fast6_map4_pwl64(uint u6x4) {
    \\  uint b0  = (u6x4 >> 3u) & 0x01010101u;
    \\  uint b1  = (u6x4 >> 4u) & 0x01010101u;
    \\  uint s   = (u6x4 >> 5u) & 0x01010101u;
    \\  uint off =  u6x4        & 0x07070707u;
    \\  uint mag = 0x01010101u + b0 * 17u + b1 * 42u + (b0 & b1) * 25u
    \\           + (off << 1u) + ((b0 * 7u) & off) + (((b1 * 7u) & off) * 3u);
    \\  return (mag ^ (s * 0xFFu)) + s;
    \\}
    \\
    \\static inline uint4 fast6_decode16_spl42(uint H0, uint H1, uint L) {
    \\  uint u0 = ((H0 << 2u) & 0x3C3C3C3Cu) | ( L        & 0x03030303u);
    \\  uint u1 = ((H0 >> 2u) & 0x3C3C3C3Cu) | ((L >> 2u) & 0x03030303u);
    \\  uint u2 = ((H1 << 2u) & 0x3C3C3C3Cu) | ((L >> 4u) & 0x03030303u);
    \\  uint u3 = ((H1 >> 2u) & 0x3C3C3C3Cu) | ((L >> 6u) & 0x03030303u);
    \\  return uint4(fast6_map4_pwl64(u0), fast6_map4_pwl64(u1), fast6_map4_pwl64(u2), fast6_map4_pwl64(u3));
    \\}
    \\
    \\template <typename T>
    \\static inline float fast6_dot16(uint4 w_dec, vec<T, 8> x0, vec<T, 8> x1) {
    \\  const char4 c0 = as_type<char4>(w_dec.x);
    \\  const char4 c1 = as_type<char4>(w_dec.y);
    \\  const char4 c2 = as_type<char4>(w_dec.z);
    \\  const char4 c3 = as_type<char4>(w_dec.w);
    \\  const float d0 = fma(float(x0[0]), float(c0.x),
    \\                   fma(float(x0[1]), float(c0.y),
    \\                   fma(float(x0[2]), float(c0.z), float(x0[3]) * float(c0.w))));
    \\  const float d1 = fma(float(x0[4]), float(c1.x),
    \\                   fma(float(x0[5]), float(c1.y),
    \\                   fma(float(x0[6]), float(c1.z), float(x0[7]) * float(c1.w))));
    \\  const float d2 = fma(float(x1[0]), float(c2.x),
    \\                   fma(float(x1[1]), float(c2.y),
    \\                   fma(float(x1[2]), float(c2.z), float(x1[3]) * float(c2.w))));
    \\  const float d3 = fma(float(x1[4]), float(c3.x),
    \\                   fma(float(x1[5]), float(c3.y),
    \\                   fma(float(x1[6]), float(c3.z), float(x1[7]) * float(c3.w))));
    \\  return (d0 + d1) + (d2 + d3);
    \\}
;

pub const FAST6_DEQUANT_HEADER: [:0]const u8 =
    \\static inline float sm64_sign_f32(uint k) {
    \\  ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    \\  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    \\  z ^= (z >> 31u);
    \\  return (z & 1ul) ? -1.0f : 1.0f;
    \\}
    \\
    \\static inline float4 fwht128_f32(float4 x, ushort l) {
    \\  const float a = x.x + x.y;
    \\  const float b = x.x - x.y;
    \\  const float c = x.z + x.w;
    \\  const float d = x.z - x.w;
    \\  x = float4(a + c, b + d, a - c, b - d);
    \\  #pragma clang loop unroll(full)
    \\  for (ushort stride = 1u; stride <= 16u; stride *= 2u) {
    \\    const float4 p = simd_shuffle_xor(x, stride);
    \\    x = (l & stride) ? (p - x) : (x + p);
    \\  }
    \\  return x * 0.08838834764831845f;
    \\}
    \\
    \\static inline uint fast6_map4_pwl64(uint u6x4) {
    \\  uint b0  = (u6x4 >> 3u) & 0x01010101u;
    \\  uint b1  = (u6x4 >> 4u) & 0x01010101u;
    \\  uint s   = (u6x4 >> 5u) & 0x01010101u;
    \\  uint off =  u6x4        & 0x07070707u;
    \\  uint mag = 0x01010101u + b0 * 17u + b1 * 42u + (b0 & b1) * 25u
    \\           + (off << 1u) + ((b0 * 7u) & off) + (((b1 * 7u) & off) * 3u);
    \\  return (mag ^ (s * 0xFFu)) + s;
    \\}
;

pub const GEMV_W6A16_SOURCE: [:0]const u8 =
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\if (n >= N) return;
    \\const int row_base = int(threadgroup_position_in_grid.y) * BM_V;
    \\if (row_base >= M) return;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const uint c = l & 3u;
    \\float acc[BM_V];
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  acc[r] = 0.0f;
    \\}
    \\if (row_base + BM_V <= M) {
    \\  #pragma clang loop unroll_count(4)
    \\  for (int j = int(l) * 16; j < K; j += 512) {
    \\    const int blk = j >> 6;
    \\    const device uint* wp = w_row + int64_t(blk) * 12;
    \\    const uint2 wH = ((const device uint2*)wp)[c];
    \\    const uint wL = wp[8u + c];
    \\    const uint4 wd = fast6_decode16_spl42(wH.x, wH.y, wL);
    \\    const float s = float(sc[int64_t(blk) * N + n]);
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const device T* xp = x + int64_t(row_base + int(r)) * K + j;
    \\      const vec<T, 8> x0 = *(const device vec<T, 8>*)(xp);
    \\      const vec<T, 8> x1 = *(const device vec<T, 8>*)(xp + 8);
    \\      acc[r] = fma(s, fast6_dot16(wd, x0, x1), acc[r]);
    \\    }
    \\  }
    \\} else {
    \\  for (int j = int(l) * 16; j < K; j += 512) {
    \\    const int blk = j >> 6;
    \\    const device uint* wp = w_row + int64_t(blk) * 12;
    \\    const uint2 wH = ((const device uint2*)wp)[c];
    \\    const uint wL = wp[8u + c];
    \\    const uint4 wd = fast6_decode16_spl42(wH.x, wH.y, wL);
    \\    const float s = float(sc[int64_t(blk) * N + n]);
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const int row = row_base + int(r);
    \\      if (row < M) {
    \\        const device T* xp = x + int64_t(row) * K + j;
    \\        const vec<T, 8> x0 = *(const device vec<T, 8>*)(xp);
    \\        const vec<T, 8> x1 = *(const device vec<T, 8>*)(xp + 8);
    \\        acc[r] = fma(s, fast6_dot16(wd, x0, x1), acc[r]);
    \\      }
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  const float ans = simd_sum(acc[r]);
    \\  const int row = row_base + int(r);
    \\  if (l == 0u && row < M) {
    \\    y[int64_t(row) * N + n] = static_cast<T>(ans);
    \\  }
    \\}
;

pub const DEQUANT_ROWS_SOURCE: [:0]const u8 =
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int KG = K_words / 12;
    \\const int K = KG << 6;
    \\const int n_rows = int(threads_per_grid.y);
    \\const int col4 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\const int col = col4 * 4;
    \\if (col >= K || row >= n_rows) return;
    \\const int n = r0 + row;
    \\if (n >= N) return;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const int blk = col >> 6;
    \\const uint pos_in_blk = uint(col & 63);
    \\const uint c = (pos_in_blk >> 4u) & 3u;
    \\const uint q = (pos_in_blk >> 2u) & 3u;
    \\const device uint* wp = (const device uint*)(w + int64_t(n) * K_words) + int64_t(blk) * 12;
    \\const uint H = wp[2u * c + (q >> 1u)];
    \\const uint L = wp[8u + c];
    \\const uint h_part = ((q & 1u) == 0u) ? ((H << 2u) & 0x3C3C3C3Cu) : ((H >> 2u) & 0x3C3C3C3Cu);
    \\const uint l_part = (L >> (q * 2u)) & 0x03030303u;
    \\const char4 q4 = as_type<char4>(fast6_map4_pwl64(h_part | l_part));
    \\const float s = float(sc[int64_t(blk) * N + n]);
    \\float4 v = float4(q4) * s;
    \\v = fwht128_f32(v, l);
    \\v *= float4(
    \\    sm64_sign_f32(uint(col + 0)),
    \\    sm64_sign_f32(uint(col + 1)),
    \\    sm64_sign_f32(uint(col + 2)),
    \\    sm64_sign_f32(uint(col + 3)));
    \\*(device vec<bfloat, 4>*)(y + int64_t(row) * K + col) = vec<bfloat, 4>(
    \\    static_cast<bfloat>(v.x),
    \\    static_cast<bfloat>(v.y),
    \\    static_cast<bfloat>(v.z),
    \\    static_cast<bfloat>(v.w));
;

pub const SCORE_SHORTLIST_SOURCE: [:0]const u8 =
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int S = ids_shape[0];
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int idx = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\if (idx >= S) return;
    \\const int64_t n = int64_t(ids[idx]);
    \\if (n < 0 || n >= int64_t(N)) {
    \\  if (l == 0u) {
    \\    y[idx] = static_cast<T>(0.0f);
    \\  }
    \\  return;
    \\}
    \\const device uint* w_row = (const device uint*)(w + n * K_words);
    \\const uint c = l & 3u;
    \\float acc = 0.0f;
    \\#pragma clang loop unroll_count(4)
    \\for (int j = int(l) * 16; j < K; j += 512) {
    \\  const int blk = j >> 6;
    \\  const device uint* wp = w_row + int64_t(blk) * 12;
    \\  const uint2 wH = ((const device uint2*)wp)[c];
    \\  const uint wL = wp[8u + c];
    \\  const uint4 wd = fast6_decode16_spl42(wH.x, wH.y, wL);
    \\  const float s = float(sc[int64_t(blk) * N + n]);
    \\  const vec<T, 8> x0 = *(const device vec<T, 8>*)(x + j);
    \\  const vec<T, 8> x1 = *(const device vec<T, 8>*)(x + j + 8);
    \\  acc = fma(s, fast6_dot16(wd, x0, x1), acc);
    \\}
    \\const float ans = simd_sum(acc);
    \\if (l == 0u) {
    \\  y[idx] = static_cast<T>(ans);
    \\}
;

pub const W6A8_FALLBACK_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int KG128 = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint l = thread_index_in_simdgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\if (n >= N || row >= M) return;
    \\const int64_t x_row = int64_t(b) * RPAD + row;
    \\const device int8_t* x_ptr = xq + x_row * K;
    \\const device float* xs_ptr = xs + x_row * KG128;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const uint c = l & 3u;
    \\float acc = 0.0f;
    \\for (int j = int(l) * 16; j < K; j += 512) {
    \\  const int blk = j >> 6;
    \\  const device uint* wp = w_row + int64_t(blk) * 12;
    \\  const uint2 wH = ((const device uint2*)wp)[c];
    \\  const uint wL = wp[8u + c];
    \\  const uint4 wd = fast6_decode16_spl42(wH.x, wH.y, wL);
    \\  const uint4 xz = *(const device uint4*)(x_ptr + j);
    \\  const char4 w0 = as_type<char4>(wd.x);
    \\  const char4 w1 = as_type<char4>(wd.y);
    \\  const char4 w2 = as_type<char4>(wd.z);
    \\  const char4 w3 = as_type<char4>(wd.w);
    \\  const char4 x0 = as_type<char4>(xz.x);
    \\  const char4 x1 = as_type<char4>(xz.y);
    \\  const char4 x2 = as_type<char4>(xz.z);
    \\  const char4 x3 = as_type<char4>(xz.w);
    \\  const int dot16 =
    \\      int(w0.x) * int(x0.x) + int(w0.y) * int(x0.y) + int(w0.z) * int(x0.z) + int(w0.w) * int(x0.w) +
    \\      int(w1.x) * int(x1.x) + int(w1.y) * int(x1.y) + int(w1.z) * int(x1.z) + int(w1.w) * int(x1.w) +
    \\      int(w2.x) * int(x2.x) + int(w2.y) * int(x2.y) + int(w2.z) * int(x2.z) + int(w2.w) * int(x2.w) +
    \\      int(w3.x) * int(x3.x) + int(w3.y) * int(x3.y) + int(w3.z) * int(x3.z) + int(w3.w) * int(x3.w);
    \\  const float ws_val = float(sc[int64_t(blk) * N + n]);
    \\  const float xs_val = xs_ptr[j >> 7];
    \\  acc = fma(float(dot16), ws_val * xs_val, acc);
    \\}
    \\const float ans = simd_sum(acc);
    \\if (l == 0u) {
    \\  y[(int64_t(b) * M + row) * N + n] = static_cast<T>(ans);
    \\}
;

pub const NAX_HEADER: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\
    \\static inline uint fast6_map4_pwl64(uint u6x4) {
    \\  uint b0  = (u6x4 >> 3u) & 0x01010101u;
    \\  uint b1  = (u6x4 >> 4u) & 0x01010101u;
    \\  uint s   = (u6x4 >> 5u) & 0x01010101u;
    \\  uint off =  u6x4        & 0x07070707u;
    \\  uint mag = 0x01010101u + b0 * 17u + b1 * 42u + (b0 & b1) * 25u
    \\           + (off << 1u) + ((b0 * 7u) & off) + (((b1 * 7u) & off) * 3u);
    \\  return (mag ^ (s * 0xFFu)) + s;
    \\}
    \\
    \\static inline uint4 fast6_decode16_spl42(uint H0, uint H1, uint L) {
    \\  uint u0 = ((H0 << 2u) & 0x3C3C3C3Cu) | ( L        & 0x03030303u);
    \\  uint u1 = ((H0 >> 2u) & 0x3C3C3C3Cu) | ((L >> 2u) & 0x03030303u);
    \\  uint u2 = ((H1 << 2u) & 0x3C3C3C3Cu) | ((L >> 4u) & 0x03030303u);
    \\  uint u3 = ((H1 >> 2u) & 0x3C3C3C3Cu) | ((L >> 6u) & 0x03030303u);
    \\  return uint4(fast6_map4_pwl64(u0), fast6_map4_pwl64(u1), fast6_map4_pwl64(u2), fast6_map4_pwl64(u3));
    \\}
    \\
    \\// Double-buffered weight loader for verify (`BM=16, BN=128, BK=64, BKP=80`, 128 threads = 1 row/thread).
    \\struct Fast6VerifyWeightLoader {
    \\  enum : int {
    \\    BKP = 80,
    \\  };
    \\  short bi;
    \\  bool row_ok;
    \\  const device uint4* src;
    \\  uint4 raw0;
    \\  uint4 raw1;
    \\  uint4 raw2;
    \\  uint4 raw3;
    \\
    \\  Fast6VerifyWeightLoader(
    \\      const device uint4* w_u4,
    \\      int K,
    \\      int N,
    \\      int y_col,
    \\      uint simd_gid,
    \\      uint simd_lid) thread {
    \\    bi = short(simd_gid) * 32 + short(simd_lid);
    \\    const int nrow = y_col + bi;
    \\    row_ok = nrow < N;
    \\    const int safe_row = row_ok ? nrow : 0;
    \\    const int K_u4 = (K >> 6) * 3;
    \\    src = w_u4 + int64_t(safe_row) * K_u4;
    \\  }
    \\
    \\  void fetch(int g64) thread {
    \\    if (row_ok) {
    \\      const device uint4* p = src + int64_t(g64 * 3);
    \\      const uint4 ha = p[0];
    \\      const uint4 hb = p[1];
    \\      const uint4 lab = p[2];
    \\      raw0 = fast6_decode16_spl42(ha.x, ha.y, lab.x);
    \\      raw1 = fast6_decode16_spl42(ha.z, ha.w, lab.y);
    \\      raw2 = fast6_decode16_spl42(hb.x, hb.y, lab.z);
    \\      raw3 = fast6_decode16_spl42(hb.z, hb.w, lab.w);
    \\    } else {
    \\      raw0 = uint4(0u);
    \\      raw1 = uint4(0u);
    \\      raw2 = uint4(0u);
    \\      raw3 = uint4(0u);
    \\    }
    \\  }
    \\
    \\  void store(threadgroup int8_t* dst) const thread {
    \\    threadgroup uint4* d = (threadgroup uint4*)(dst + bi * BKP);
    \\    d[0] = raw0;
    \\    d[1] = raw1;
    \\    d[2] = raw2;
    \\    d[3] = raw3;
    \\  }
    \\};
    \\
    \\// Double-buffered weight loader for prefill (`BM=64/128, BN=64, BK=128, BKP=144`).
    \\template <int NTHREADS>
    \\struct Fast6PrefillWeightLoader {
    \\  enum : int {
    \\    BN = 64,
    \\    BKP = 144,
    \\  };
    \\  short bi;
    \\  short bj;
    \\  short slot;
    \\  bool row_ok;
    \\  int N;
    \\  int nrow;
    \\  const device uint4* src;
    \\  const device half* sc_g;
    \\  uint4 raw0;
    \\  uint4 raw1;
    \\  uint4 raw2;
    \\  uint4 raw3;
    \\  float sc0;
    \\
    \\  Fast6PrefillWeightLoader(
    \\      const device uint4* w_u4,
    \\      const device half* sc_g_,
    \\      int K,
    \\      int N_,
    \\      int y_col,
    \\      uint simd_gid,
    \\      uint simd_lid,
    \\      bool aligned_n) thread
    \\      : N(N_), sc_g(sc_g_) {
    \\    const short tidx = short(simd_gid) * 32 + short(simd_lid);
    \\    if constexpr (NTHREADS == 256) {
    \\      bi = tidx >> 2;
    \\      bj = tidx & 3;
    \\    } else {
    \\      bi = tidx >> 1;
    \\      bj = tidx & 1;
    \\    }
    \\    slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
    \\    nrow = y_col + bi;
    \\    row_ok = aligned_n || (nrow < N);
    \\    const int safe_row = row_ok ? nrow : 0;
    \\    const int K_u4 = (K >> 6) * 3;
    \\    const short blk = (NTHREADS == 256) ? (bj >> 1) : bj;
    \\    src = w_u4 + int64_t(safe_row) * K_u4 + blk * 3;
    \\  }
    \\
    \\  void fetch(int k_off) thread {
    \\    if (row_ok) {
    \\      const device uint4* p = src + int64_t((k_off >> 6) * 3);
    \\      if constexpr (NTHREADS == 256) {
    \\        const short blk = bj >> 1;
    \\        const short sub = bj & 1;
    \\        const uint4 h = p[sub];
    \\        const uint2 l2 = ((const device uint2*)(p + 2))[sub];
    \\        raw0 = fast6_decode16_spl42(h.x, h.y, l2.x);
    \\        raw1 = fast6_decode16_spl42(h.z, h.w, l2.y);
    \\        if (sub == 0) {
    \\          sc0 = float(sc_g[int64_t((k_off >> 6) + blk) * N + nrow]);
    \\        }
    \\      } else {
    \\        const uint4 ha = p[0];
    \\        const uint4 hb = p[1];
    \\        const uint4 lab = p[2];
    \\        raw0 = fast6_decode16_spl42(ha.x, ha.y, lab.x);
    \\        raw1 = fast6_decode16_spl42(ha.z, ha.w, lab.y);
    \\        raw2 = fast6_decode16_spl42(hb.x, hb.y, lab.z);
    \\        raw3 = fast6_decode16_spl42(hb.z, hb.w, lab.w);
    \\        sc0 = float(sc_g[int64_t((k_off >> 6) + bj) * N + nrow]);
    \\      }
    \\    } else {
    \\      raw0 = uint4(0u);
    \\      raw1 = uint4(0u);
    \\      if constexpr (NTHREADS == 128) {
    \\        raw2 = uint4(0u);
    \\        raw3 = uint4(0u);
    \\      }
    \\      sc0 = 0.0f;
    \\    }
    \\  }
    \\
    \\  void store(threadgroup int8_t* dst, threadgroup float* sb) const thread {
    \\    if constexpr (NTHREADS == 256) {
    \\      threadgroup uint4* d = (threadgroup uint4*)(dst + bi * BKP + bj * 32);
    \\      d[0] = raw0;
    \\      d[1] = raw1;
    \\      if ((bj & 1) == 0) {
    \\        sb[(bj >> 1) * BN + slot] = sc0;
    \\      }
    \\    } else {
    \\      threadgroup uint4* d = (threadgroup uint4*)(dst + bi * BKP + bj * 64);
    \\      d[0] = raw0;
    \\      d[1] = raw1;
    \\      d[2] = raw2;
    \\      d[3] = raw3;
    \\      sb[bj * BN + slot] = sc0;
    \\    }
    \\  }
    \\};
    \\
    \\template <typename CT>
    \\static inline void fast6_accum_step_64_sroa(
    \\    thread float4& d0_0, thread float4& d0_1, thread float4& d0_2, thread float4& d0_3,
    \\    thread float4& d1_0, thread float4& d1_1, thread float4& d1_2, thread float4& d1_3,
    \\    const thread CT& ct_c,
    \\    const threadgroup float4* sv,
    \\    float xg0,
    \\    float xg1) {
    \\  const float4 sw0 = sv[0];
    \\  const float4 sw1 = sv[1];
    \\  const float4 sw2 = sv[2];
    \\  const float4 sw3 = sv[3];
    \\  d0_0 = fma(float4(ct_c[0],  ct_c[1],  ct_c[2],  ct_c[3]),  sw0 * xg0, d0_0);
    \\  d1_0 = fma(float4(ct_c[4],  ct_c[5],  ct_c[6],  ct_c[7]),  sw0 * xg1, d1_0);
    \\  d0_1 = fma(float4(ct_c[8],  ct_c[9],  ct_c[10], ct_c[11]), sw1 * xg0, d0_1);
    \\  d1_1 = fma(float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]), sw1 * xg1, d1_1);
    \\  d0_2 = fma(float4(ct_c[16], ct_c[17], ct_c[18], ct_c[19]), sw2 * xg0, d0_2);
    \\  d1_2 = fma(float4(ct_c[20], ct_c[21], ct_c[22], ct_c[23]), sw2 * xg1, d1_2);
    \\  d0_3 = fma(float4(ct_c[24], ct_c[25], ct_c[26], ct_c[27]), sw3 * xg0, d0_3);
    \\  d1_3 = fma(float4(ct_c[28], ct_c[29], ct_c[30], ct_c[31]), sw3 * xg1, d1_3);
    \\}
;

/// Double-buffered Metal 4 NAX verify kernel (`BM=16, BN=128, BK=64`, 4 SGs x `16x32`, 20 KB TG).
/// Requires `N % 32 == 0` and `rpad >= ((M + 15) / 16) * 16`.
pub const NAX_VERIFY_SOURCE: [:0]const u8 =
    \\constexpr int BN = 128;
    \\constexpr int BKP = 80;
    \\constexpr int tile_size = BN * BKP;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int KG128 = K >> 7;
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const int y_row = int(threadgroup_position_in_grid.y) * 16;
    \\const int y_col = int(threadgroup_position_in_grid.x) * BN;
    \\if (y_row >= M || y_col >= N) return;
    \\const int n_col = y_col + int(simd_gid) * 32;
    \\const bool sg_active = n_col < N;
    \\const int rows = min(16, M - y_row);
    \\const int64_t b_x_off = int64_t(b) * RPAD;
    \\const device int8_t* xq_base = xq + (b_x_off + y_row) * K;
    \\const short dx = 4 * (((short(simd_lid) >> 2) & 2) | (short(simd_lid) & 1));
    \\const short dy = ((short(simd_lid) >> 2) & 4) | ((short(simd_lid) >> 1) & 3);
    \\const device float* xs0_ptr = xs + (b_x_off + y_row + dy) * KG128;
    \\const device float* xs1_ptr = xs + (b_x_off + y_row + dy + 8) * KG128;
    \\
    \\Fast6VerifyWeightLoader loader_w((const device uint4*)w, K, N, y_col, simd_gid, simd_lid);
    \\
    \\constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
    \\mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
    \\using a_extents = metal::extents<int, 32, 16>;
    \\using a_tensor = metal::tensor<device int8_t, a_extents, metal::tensor_inline>;
    \\using b_extents = metal::extents<int, 32, 32>;
    \\using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
    \\auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();
    \\
    \\float4 acc0 = float4(0.0f);
    \\float4 acc1 = float4(0.0f);
    \\float4 acc2 = float4(0.0f);
    \\float4 acc3 = float4(0.0f);
    \\const int n_groups = K >> 6;
    \\
    \\loader_w.fetch(0);
    \\loader_w.store(Ws);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\#pragma clang loop unroll(disable)
    \\for (int g = 0; g < n_groups; g++) {
    \\  const bool more = (g + 1) < n_groups;
    \\  if (more) {
    \\    loader_w.fetch(g + 1);
    \\  }
    \\  if (sg_active) {
    \\    const int k_base = g << 6;
    \\    threadgroup int8_t* ws_sg = Ws + (g & 1) * tile_size + int(simd_gid) * 32 * BKP;
    \\    {
    \\      a_tensor tA((device int8_t*)(xq_base + k_base), a_extents(), metal::array<int, 2>{1, K});
    \\      b_tensor tB(ws_sg, b_extents(), metal::array<int, 2>{1, BKP});
    \\      gemm_op_mul.run(tA, tB, ct_c);
    \\    }
    \\    {
    \\      a_tensor tA((device int8_t*)(xq_base + k_base + 32), a_extents(), metal::array<int, 2>{1, K});
    \\      b_tensor tB(ws_sg + 32, b_extents(), metal::array<int, 2>{1, BKP});
    \\      gemm_op_acc.run(tA, tB, ct_c);
    \\    }
    \\    const int g128 = g >> 1;
    \\    const float x0 = xs0_ptr[g128];
    \\    const float x1 = xs1_ptr[g128];
    \\    const device half* sc_g = sc + int64_t(g) * N + n_col + dx;
    \\    const float4 sw0 = float4(*(const device half4*)(sc_g));
    \\    const float4 sw1 = float4(*(const device half4*)(sc_g + 16));
    \\    acc0 = fma(float4(ct_c[0],  ct_c[1],  ct_c[2],  ct_c[3]),  sw0 * x0, acc0);
    \\    acc1 = fma(float4(ct_c[4],  ct_c[5],  ct_c[6],  ct_c[7]),  sw0 * x1, acc1);
    \\    acc2 = fma(float4(ct_c[8],  ct_c[9],  ct_c[10], ct_c[11]), sw1 * x0, acc2);
    \\    acc3 = fma(float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]), sw1 * x1, acc3);
    \\  }
    \\  if (more) {
    \\    loader_w.store(Ws + ((g + 1) & 1) * tile_size);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (!sg_active) return;
    \\device T* y_base = y + (int64_t(b) * M + y_row) * N + n_col + dx;
    \\if (dy < rows) {
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy) * N) = vec<T, 4>(
    \\      static_cast<T>(acc0.x), static_cast<T>(acc0.y), static_cast<T>(acc0.z), static_cast<T>(acc0.w));
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy) * N + 16) = vec<T, 4>(
    \\      static_cast<T>(acc2.x), static_cast<T>(acc2.y), static_cast<T>(acc2.z), static_cast<T>(acc2.w));
    \\}
    \\if (dy + 8 < rows) {
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy + 8) * N) = vec<T, 4>(
    \\      static_cast<T>(acc1.x), static_cast<T>(acc1.y), static_cast<T>(acc1.z), static_cast<T>(acc1.w));
    \\  *(device vec<T, 4>*)(y_base + int64_t(dy + 8) * N + 16) = vec<T, 4>(
    \\      static_cast<T>(acc3.x), static_cast<T>(acc3.y), static_cast<T>(acc3.z), static_cast<T>(acc3.w));
    \\}
;

/// High-throughput double-buffered NAX prefill kernel (`BM=64/128, BN=64, BK=128`, arbitrary `N` and `M`).
pub const NAX_PREFILL_SOURCE: [:0]const u8 =
    \\constexpr int BK = 128;
    \\constexpr int BN = 64;
    \\constexpr int BK_padded = 144;
    \\constexpr int tile_size = BN * BK_padded;
    \\constexpr int NTHREADS = (BM == 128) ? 256 : 128;
    \\constexpr int SB_STRIDE = 2 * BN;
    \\threadgroup int8_t Ws[2 * tile_size] __attribute__((aligned(16)));
    \\threadgroup float Sb[2 * SB_STRIDE] __attribute__((aligned(16)));
    \\
    \\const uint simd_gid = simdgroup_index_in_threadgroup;
    \\const uint simd_lid = thread_index_in_simdgroup;
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int KG128 = K >> 7;
    \\const int raw_x = int(threadgroup_position_in_grid.x);
    \\const int raw_y = int(threadgroup_position_in_grid.y);
    \\const int n_tiles = int(threadgroups_per_grid.x);
    \\const int m_tiles = int(threadgroups_per_grid.y);
    \\constexpr int SWZ = 8;
    \\const int strip = raw_y / SWZ;
    \\const int strip_h = min(SWZ, m_tiles - strip * SWZ);
    \\const int local_id = (raw_y - strip * SWZ) * n_tiles + raw_x;
    \\const int tile_n = local_id / strip_h;
    \\const int tile_m = strip * SWZ + (local_id - tile_n * strip_h);
    \\const int y_row = tile_m * BM;
    \\const int y_col = tile_n * BN;
    \\const int sm = 16 * int(simd_gid);
    \\const int rows = min(16, M - y_row - sm);
    \\
    \\Fast6PrefillWeightLoader<NTHREADS> loader_w((const device uint4*)w, sc, K, N, y_col, simd_gid, simd_lid, ALIGNED_N);
    \\
    \\const short qid = short(simd_lid) >> 2;
    \\const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
    \\const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    \\const int64_t b_x_off = int64_t(b) * RPAD;
    \\const device int8_t* xq_row = xq + (b_x_off + y_row + sm) * K;
    \\const device float* xs_row = xs + (b_x_off + y_row + sm + fm) * KG128;
    \\
    \\constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 64, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 64, 32, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
    \\mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
    \\using a_extents = metal::extents<int, 32, 16>;
    \\using a_tensor = metal::tensor<device int8_t, a_extents, metal::tensor_inline>;
    \\using b_extents = metal::extents<int, 32, 64>;
    \\using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
    \\auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();
    \\
    \\float4 d0_0 = float4(0.0f), d0_1 = float4(0.0f), d0_2 = float4(0.0f), d0_3 = float4(0.0f);
    \\float4 d1_0 = float4(0.0f), d1_1 = float4(0.0f), d1_2 = float4(0.0f), d1_3 = float4(0.0f);
    \\
    \\loader_w.fetch(0);
    \\loader_w.store(Ws, Sb);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\for (int k = 0, it = 0; k < K; k += BK, it++) {
    \\  const bool more = (k + BK) < K;
    \\  if (more) {
    \\    loader_w.fetch(k + BK);
    \\  }
    \\  if (rows > 0) {
    \\    threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
    \\    const threadgroup float* sb = Sb + (it & 1) * SB_STRIDE;
    \\    const int g128 = k >> 7;
    \\    const float xg0 = xs_row[g128];
    \\    const float xg1 = xs_row[8 * KG128 + g128];
    \\    {
    \\      b_tensor tB0(ws, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\      a_tensor tA0((device int8_t*)(xq_row + k), a_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_mul.run(tA0, tB0, ct_c);
    \\      b_tensor tB1(ws + 32, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\      a_tensor tA1((device int8_t*)(xq_row + k + 32), a_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_acc.run(tA1, tB1, ct_c);
    \\      const threadgroup float4* sv0 = (const threadgroup float4*)(sb + 4 * fn);
    \\      fast6_accum_step_64_sroa(d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3, ct_c, sv0, xg0, xg1);
    \\    }
    \\    {
    \\      b_tensor tB2(ws + 64, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\      a_tensor tA2((device int8_t*)(xq_row + k + 64), a_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_mul.run(tA2, tB2, ct_c);
    \\      b_tensor tB3(ws + 96, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\      a_tensor tA3((device int8_t*)(xq_row + k + 96), a_extents(), metal::array<int, 2>{1, K});
    \\      gemm_op_acc.run(tA3, tB3, ct_c);
    \\      const threadgroup float4* sv1 = (const threadgroup float4*)(sb + BN + 4 * fn);
    \\      fast6_accum_step_64_sroa(d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3, ct_c, sv1, xg0, xg1);
    \\    }
    \\  }
    \\  if (more) {
    \\    loader_w.store(Ws + ((it + 1) & 1) * tile_size, Sb + ((it + 1) & 1) * SB_STRIDE);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (rows <= 0 || (!ALIGNED_N && y_col >= N)) return;
    \\const int cols = ALIGNED_N ? BN : min(BN, N - y_col);
    \\device T* y_out = y + (int64_t(b) * M + y_row + sm) * N + y_col;
    \\const float4 d0[4] = {d0_0, d0_1, d0_2, d0_3};
    \\const float4 d1[4] = {d1_0, d1_1, d1_2, d1_3};
    \\if (rows == 16 && (ALIGNED_N || (cols == BN && (N & 3) == 0))) {
    \\  #pragma clang loop unroll(full)
    \\  for (short n = 0; n < 4; n++) {
    \\    const int c0 = 16 * n + fn;
    \\    *(device vec<T, 4>*)(y_out + int64_t(fm) * N + c0) = vec<T, 4>(
    \\        static_cast<T>(d0[n].x), static_cast<T>(d0[n].y), static_cast<T>(d0[n].z), static_cast<T>(d0[n].w));
    \\    *(device vec<T, 4>*)(y_out + int64_t(fm + 8) * N + c0) = vec<T, 4>(
    \\        static_cast<T>(d1[n].x), static_cast<T>(d1[n].y), static_cast<T>(d1[n].z), static_cast<T>(d1[n].w));
    \\  }
    \\} else {
    \\  #pragma clang loop unroll(full)
    \\  for (short n = 0; n < 4; n++) {
    \\    const float4 dv[2] = {d0[n], d1[n]};
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 2; i++) {
    \\      const int r = fm + i * 8;
    \\      if (r < rows) {
    \\        const int c0 = 16 * n + fn;
    \\        #pragma clang loop unroll(full)
    \\        for (short j = 0; j < 4; j++) {
    \\          if (c0 + j < cols) {
    \\            y_out[int64_t(r) * N + c0 + j] = static_cast<T>(dv[i][j]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
;

// ── FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`) Metal 4 Headers & Kernels ──
// Zero `simd_shuffle` LUTs, zero per-weight integer multiplies, zero inner-K weight-scale folds.
// GEMV shares activation loads across two outputs. Six or more rows amortize the wider half LUT.

pub const G1_HEADER: [:0]const u8 = fast6_g1_tables.MSL_HEADER;

pub const G1_QUANT_HEADER: [:0]const u8 =
    \\static inline float sm64_sign_f32(uint k) {
    \\  ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    \\  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    \\  z ^= (z >> 31u);
    \\  return (z & 1ul) ? -1.0f : 1.0f;
    \\}
    \\
    \\static inline float4 fwht128_f32(float4 x, ushort l) {
    \\  const float a = x.x + x.y;
    \\  const float b = x.x - x.y;
    \\  const float c = x.z + x.w;
    \\  const float d = x.z - x.w;
    \\  x = float4(a + c, b + d, a - c, b - d);
    \\  #pragma clang loop unroll(full)
    \\  for (ushort stride = 1u; stride <= 16u; stride *= 2u) {
    \\    const float4 p = simd_shuffle_xor(x, stride);
    \\    x = (l & stride) ? (p - x) : (x + p);
    \\  }
    \\  return x * 0.08838834764831845f;
    \\}
    \\static inline float4 fast6_g1_rotate(float4 x, uint col, ushort l) {
    \\  return fwht128_f32(x * float4(sm64_sign_f32(col), sm64_sign_f32(col + 1),
    \\                              sm64_sign_f32(col + 2), sm64_sign_f32(col + 3)), l);
    \\}
;

pub const G1_DEQUANT_HEADER: [:0]const u8 = G1_QUANT_HEADER ++ "\n" ++ G1_HEADER;

const g1_nax_includes =
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace mpp::tensor_ops;
    \\
;
pub const G1_NAX_HEADER: [:0]const u8 = g1_nax_includes ++ G1_HEADER;
const g1_regnax_header: [:0]const u8 = g1_nax_includes ++ fast6_g1_tables.MSL_GEMV_HEADER;

// Fused H128 + per-row A_G1 INT8 quantization (1 FP32 scale per row, 1-pass for K <= 4096, 32B TG).
pub const G1_QUANT_A8_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = RPAD_size;
    \\const int K = x_shape[2];
    \\const int G = K >> 7;
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const uint tid = thread_index_in_threadgroup;
    \\const int64_t out_row = int64_t(b) * RPAD + row;
    \\
    \\if (row >= M) {
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    *(device char4*)(xq + out_row * K + g * 128 + int(l) * 4) = char4(0);
    \\  }
    \\  if (tid == 0u) xs[out_row] = 0.0f;
    \\  return;
    \\}
    \\
    \\threadgroup float sg_max_tg[8];
    \\const device T* x_ptr = x + (int64_t(b) * M + row) * K;
    \\device int8_t* xq_ptr = xq + out_row * K;
    \\
    \\if (G <= 32) {
    \\  float4 rot_buf[4];
    \\  float local_max = 0.0f;
    \\  int count = 0;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), col, l);
    \\    rot_buf[count++] = rot;
    \\    const float4 ab = abs(rot);
    \\    local_max = max(local_max, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\  }
    \\  const float sm = simd_max(local_max);
    \\  if (l == 0u) sg_max_tg[sg] = sm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float row_amax = max(
    \\      max(max(sg_max_tg[0], sg_max_tg[1]), max(sg_max_tg[2], sg_max_tg[3])),
    \\      max(max(sg_max_tg[4], sg_max_tg[5]), max(sg_max_tg[6], sg_max_tg[7])));
    \\  const float scale = (row_amax > 0.0f) ? max(row_amax / 127.0f, 1e-20f) : 0.0f;
    \\  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    \\  int idx = 0;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const char4 q = (scale > 0.0f) ? char4(clamp(rint(rot_buf[idx] * inv_s), -127.0f, 127.0f)) : char4(0);
    \\    *(device char4*)(xq_ptr + col) = q;
    \\    idx++;
    \\  }
    \\  if (tid == 0u) xs[out_row] = scale;
    \\} else {
    \\  float local_max = 0.0f;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), col, l);
    \\    const float4 ab = abs(rot);
    \\    local_max = max(local_max, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\  }
    \\  const float sm = simd_max(local_max);
    \\  if (l == 0u) sg_max_tg[sg] = sm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float row_amax = max(
    \\      max(max(sg_max_tg[0], sg_max_tg[1]), max(sg_max_tg[2], sg_max_tg[3])),
    \\      max(max(sg_max_tg[4], sg_max_tg[5]), max(sg_max_tg[6], sg_max_tg[7])));
    \\  const float scale = (row_amax > 0.0f) ? max(row_amax / 127.0f, 1e-20f) : 0.0f;
    \\  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    \\  for (int g = int(sg); g < G; g += 8) {
    \\    const int col = g * 128 + int(l) * 4;
    \\    const vec<T, 4> xv = *(const device vec<T, 4>*)(x_ptr + col);
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), col, l);
    \\    const char4 q = (scale > 0.0f) ? char4(clamp(rint(rot * inv_s), -127.0f, 127.0f)) : char4(0);
    \\    *(device char4*)(xq_ptr + col) = q;
    \\  }
    \\  if (tid == 0u) xs[out_row] = scale;
    \\}
;

pub const G1_SG8X8_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0], K = x_shape[1], N = w_shape[0], stride = w_shape[1];
    \\const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\constexpr int splits = 8;
    \\alignas(16) threadgroup bfloat tg_book[2048];
    \\((threadgroup uint4*)tg_book)[tid] = ((const constant uint4*)FAST6_G1_BOOK_BF16)[tid];
    \\const uint row = (lane & 16u) / 4u + (lane & 6u) / 2u;
    \\const uint col = (lane & 8u) / 2u + (lane & 1u) * 2u;
    \\const uint n = threadgroup_position_in_grid.x * 8u + row;
    \\const device uint* wp = (const device uint*)w + int64_t(n) * stride;
    \\const device ushort* meta = (const device ushort*)(wp + (K >> 7) * 24);
    \\const uint sub = (sg & 1u) * 4u + (col >> 1u);
    \\auto next = fast6_g1_load16(wp + (sg >> 1u) * 24u, meta[sg >> 1u], sub);
    \\simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint k = sg * 64u; k < uint(K); k += uint(splits) * 64u) {
    \\  const int g = k / 128;
    \\  const auto cur = next;
    \\  const int ahead = g + splits / 2;
    \\  if (k + uint(splits) * 64u < uint(K)) next = fast6_g1_load16(wp + ahead * 24, meta[ahead], sub);
    \\  // Issue X loads before decode so L1/L2 latency overlaps TG LUT gathers.
    \\  // W * X^T: pair q[i] with q[i+8] so each X lane reads eight contiguous values.
    \\  const device bfloat* xp = x + k + row * 8u;
    \\  const uint4 a = *(const device uint4*)(xp + int64_t(min(int(col), M - 1)) * K);
    \\  const uint4 b = *(const device uint4*)(xp + int64_t(min(int(col + 1u), M - 1)) * K);
    \\  bfloat4 q[4];
    \\  fast6_g1_decode16_tg(cur, tg_book, sub, q[0], q[1], q[2], q[3]);
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 8; i++) {
    \\    simdgroup_bfloat8x8 weights, acts;
    \\    weights.thread_elements()[0] = q[i >> 2][i & 3];
    \\    weights.thread_elements()[1] = q[(i >> 2) + 2][i & 3];
    \\    acts.thread_elements()[0] = as_type<bfloat2>(a[i >> 1])[i & 1];
    \\    acts.thread_elements()[1] = as_type<bfloat2>(b[i >> 1])[i & 1];
    \\    simdgroup_multiply_accumulate(acc, weights, acts, acc);
    \\  }
    \\}
    \\threadgroup float2 partial[32 * splits];
    \\partial[sg * 32u + lane] = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  float2 sum = partial[lane];
    \\  #pragma clang loop unroll(full)
    \\  for (short j = 1; j < splits; j++) sum += partial[uint(j) * 32u + lane];
    \\  const float ws = sc[n];
    \\  if (int(col) < M) y[int64_t(col) * N + n] = Y(sum.x * ws);
    \\  if (int(col + 1u) < M) y[int64_t(col + 1u) * N + n] = Y(sum.y * ws);
    \\}
;

// Non-NAX (M1/M2) simdgroup_half8x8 -> float8x8 variant for M = 2..8 decode/MTP verify.
// One hardware instruction computes all M <= 8 rows x 8 output cols x 8 K-elements,
// keeping runtime nearly flat across M = 2..8. Stages FAST6_G1_BOOK_F16 (4 KiB) in
// threadgroup memory to avoid constant-cache serialization under divergent 6-bit gathers.
// BN_TILES (1 or 2) tiles 8 or 16 output rows per TG, sharing X loads and tg_book.
pub const G1_SG8X8_F16_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0], K = x_shape[1], N = w_shape[0], stride = w_shape[1];
    \\const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\alignas(16) threadgroup half tg_book[2048];
    \\{
    \\  const constant uint4* book_src = (const constant uint4*)FAST6_G1_BOOK_F16;
    \\  threadgroup uint4* book_dst = (threadgroup uint4*)tg_book;
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = tid; i < 256u; i += uint(SPLITS) * 32u) {
    \\    book_dst[i] = book_src[i];
    \\  }
    \\}
    \\const uint row = (lane & 16u) / 4u + (lane & 6u) / 2u;
    \\const uint col = (lane & 8u) / 2u + (lane & 1u) * 2u;
    \\const uint n_base = threadgroup_position_in_grid.x * uint(BN_TILES * 8) + row;
    \\const uint sub = (sg & 1u) * 4u + col / 2u;
    \\const uint k_start = sg * 64u;
    \\const device uint* wp[BN_TILES];
    \\const device ushort* meta[BN_TILES];
    \\bool valid_n[BN_TILES];
    \\Fast6G1Block16 next[BN_TILES];
    \\simdgroup_float8x8 acc[BN_TILES];
    \\#pragma clang loop unroll(full)
    \\for (short t = 0; t < BN_TILES; t++) {
    \\  const uint nt = n_base + uint(t) * 8u;
    \\  valid_n[t] = int(nt) < N;
    \\  const uint safe_n = valid_n[t] ? nt : uint(N - 1);
    \\  wp[t] = (const device uint*)w + int64_t(safe_n) * stride;
    \\  meta[t] = (const device ushort*)(wp[t] + (K >> 7) * 24);
    \\  next[t] = {};
    \\  acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\}
    \\if (k_start < uint(K)) {
    \\  const uint g0 = sg >> 1u;
    \\  #pragma clang loop unroll(full)
    \\  for (short t = 0; t < BN_TILES; t++) {
    \\    next[t] = fast6_g1_load16(wp[t] + g0 * 24u, meta[t][g0], sub);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint k = k_start; k < uint(K); k += uint(SPLITS) * 64u) {
    \\  const uint g = k >> 7u;
    \\  Fast6G1Block16 cur[BN_TILES];
    \\  #pragma clang loop unroll(full)
    \\  for (short t = 0; t < BN_TILES; t++) cur[t] = next[t];
    \\  const uint ahead = g + uint(SPLITS >> 1);
    \\  if (k + uint(SPLITS) * 64u < uint(K)) {
    \\    #pragma clang loop unroll(full)
    \\    for (short t = 0; t < BN_TILES; t++) {
    \\      next[t] = fast6_g1_load16(wp[t] + ahead * 24u, meta[t][ahead], sub);
    \\    }
    \\  }
    \\  // Issue X loads before LUT gathers so L1/L2 latency overlaps decode.
    \\  // Both N-tiles share the exact same activation tile.
    \\  const device T* xp = x + k + row * 8u;
    \\  const device T* xpa = xp + int64_t(min(int(col), M - 1)) * K;
    \\  const device T* xpb = xp + int64_t(min(int(col + 1u), M - 1)) * K;
    \\  half4 a0, a1, b0, b1;
    \\  if constexpr (sizeof(T) == 2) {
    \\    const uint4 pa = *(const device uint4*)xpa;
    \\    const uint4 pb = *(const device uint4*)xpb;
    \\    if constexpr (metal::is_same_v<T, half>) {
    \\      a0 = as_type<half4>(pa.xy);
    \\      a1 = as_type<half4>(pa.zw);
    \\      b0 = as_type<half4>(pb.xy);
    \\      b1 = as_type<half4>(pb.zw);
    \\    } else {
    \\      a0 = half4(clamp(float4(as_type<vec<T, 4>>(pa.xy)), float4(-65504.0f), float4(65504.0f)));
    \\      a1 = half4(clamp(float4(as_type<vec<T, 4>>(pa.zw)), float4(-65504.0f), float4(65504.0f)));
    \\      b0 = half4(clamp(float4(as_type<vec<T, 4>>(pb.xy)), float4(-65504.0f), float4(65504.0f)));
    \\      b1 = half4(clamp(float4(as_type<vec<T, 4>>(pb.zw)), float4(-65504.0f), float4(65504.0f)));
    \\    }
    \\  } else {
    \\    a0 = half4(clamp(((const device float4*)xpa)[0], float4(-65504.0f), float4(65504.0f)));
    \\    a1 = half4(clamp(((const device float4*)xpa)[1], float4(-65504.0f), float4(65504.0f)));
    \\    b0 = half4(clamp(((const device float4*)xpb)[0], float4(-65504.0f), float4(65504.0f)));
    \\    b1 = half4(clamp(((const device float4*)xpb)[1], float4(-65504.0f), float4(65504.0f)));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (short t = 0; t < BN_TILES; t++) {
    \\    half4 q[4];
    \\    fast6_g1_decode16_tg(cur[t], tg_book, sub, q[0], q[1], q[2], q[3]);
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < 8; i++) {
    \\      simdgroup_half8x8 weights, acts;
    \\      weights.thread_elements()[0] = q[i / 4][i % 4];
    \\      weights.thread_elements()[1] = q[i / 4 + 2][i % 4];
    \\      acts.thread_elements()[0] = (i < 4) ? a0[i] : a1[i - 4];
    \\      acts.thread_elements()[1] = (i < 4) ? b0[i] : b1[i - 4];
    \\      simdgroup_multiply_accumulate(acc[t], weights, acts, acc[t]);
    \\    }
    \\  }
    \\}
    \\threadgroup float2 partial[BN_TILES * 32 * SPLITS];
    \\#pragma clang loop unroll(full)
    \\for (short t = 0; t < BN_TILES; t++) {
    \\  partial[(uint(t) * uint(SPLITS) + sg) * 32u + lane] =
    \\      float2(acc[t].thread_elements()[0], acc[t].thread_elements()[1]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (short t = 0; t < BN_TILES; t++) {
    \\    if (valid_n[t]) {
    \\      const uint nt = n_base + uint(t) * 8u;
    \\      const uint base = uint(t) * uint(SPLITS) * 32u + lane;
    \\      float2 sum = partial[base];
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 1; j < SPLITS; j++) sum += partial[base + uint(j) * 32u];
    \\      const float ws = sc[nt];
    \\      if (int(col) < M) y[int64_t(col) * N + nt] = Y(sum.x * ws);
    \\      if (int(col + 1u) < M) y[int64_t(col + 1u) * N + nt] = Y(sum.y * ws);
    \\    }
    \\  }
    \\}
;

// Each SIMD group reads four consecutive 96-byte blocks per iteration.
const g1_dot =
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint lk = lane & 7u;
    \\constexpr int NR = 2;
    \\constexpr bool wide = BM_V >= 6;
    \\auto book = fast6_g1_gemv_book<wide>();
    \\const int n = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * NR;
    \\const int row_base = int(threadgroup_position_in_grid.y) * BM_V;
    \\if (n >= N) return;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\const int stride = n + 1 < N ? K_words : 0;
    \\float acc[NR][BM_V] = {};
    \\int g = int(lane >> 3u);
    \\if (g < G) {
    \\  Fast6G1Block16 next[NR];
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < NR; i++) {
    \\    const int64_t off = int64_t(i) * stride;
    \\    next[i] = fast6_g1_load16(w_row + off + g * 24, meta_ptr[off * 2 + g], lk);
    \\  }
    \\  for (; g < G; g += 4) {
    \\    float4 xv0, xv1, xv2, xv3;
    \\    if constexpr (BM_V == 1) {
    \\      const device T* xp = x + int64_t(row_base) * K + g * 128 + lk * 16;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 p0 = ((const device uint4*)xp)[0];
    \\        const uint4 p1 = ((const device uint4*)xp)[1];
    \\        xv0 = float4(as_type<vec<T, 4>>(p0.xy));
    \\        xv1 = float4(as_type<vec<T, 4>>(p0.zw));
    \\        xv2 = float4(as_type<vec<T, 4>>(p1.xy));
    \\        xv3 = float4(as_type<vec<T, 4>>(p1.zw));
    \\      } else {
    \\        xv0 = ((const device float4*)xp)[0];
    \\        xv1 = ((const device float4*)xp)[1];
    \\        xv2 = ((const device float4*)xp)[2];
    \\        xv3 = ((const device float4*)xp)[3];
    \\      }
    \\    }
    \\    conditional_t<wide, half4, char4> q[NR][4];
    \\    #pragma clang loop unroll(full)
    \\    for (short i = 0; i < NR; i++) {
    \\      const auto cur = next[i];
    \\      if (g + 4 < G) {
    \\        const int64_t off = int64_t(i) * stride;
    \\        next[i] = fast6_g1_load16(w_row + off + (g + 4) * 24, meta_ptr[off * 2 + g + 4], lk);
    \\      }
    \\      fast6_g1_decode16(cur, book, lk, q[i][0], q[i][1], q[i][2], q[i][3]);
    \\    }
    \\    if constexpr (BM_V == 1) {
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < NR; i++) {
    \\        acc[i][0] += (dot(xv0, float4(q[i][0])) + dot(xv1, float4(q[i][1]))) +
    \\                     (dot(xv2, float4(q[i][2])) + dot(xv3, float4(q[i][3])));
    \\      }
    \\    } else {
    \\      float lo[NR][BM_V];
    \\      #pragma clang loop unroll(full)
    \\      for (short t = 0; t < 2 * BM_V; t++) {
    \\        const short r = t % BM_V;
    \\        const short j = t / BM_V;
    \\        const int row = BM_V == 8 ? min(row_base + r, M - 1) : row_base + r;
    \\        const device T* xp = x + int64_t(row) * K + g * 128 + lk * 16 + j * 8;
    \\        float4 v0, v1;
    \\        if constexpr (sizeof(T) == 2) {
    \\          const uint4 pair = *(const device uint4*)xp;
    \\          v0 = float4(as_type<vec<T, 4>>(pair.xy));
    \\          v1 = float4(as_type<vec<T, 4>>(pair.zw));
    \\        } else {
    \\          v0 = ((const device float4*)xp)[0];
    \\          v1 = ((const device float4*)xp)[1];
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (short i = 0; i < NR; i++) {
    \\          const float part = dot(v0, float4(q[i][2*j])) + dot(v1, float4(q[i][2*j+1]));
    \\          if (j == 0) lo[i][r] = part;
    \\          else acc[i][r] += lo[i][r] + part;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
;

const greedy_source =
    \\using T = bfloat;
    \\constexpr int BM_V = 1;
++ "\n" ++ g1_dot ++ "\n" ++
    \\const float2 scores = float2(simd_sum(acc[0][0]) * sc[n], simd_sum(acc[1][0]) * sc[n + 1]);
    \\const uint first = n;
++ "\n" ++ fast8_dense.greedy_tile;

// Single-weight-pass multi-row greedy argmax for BM_V in 2..8.
// Reads each lm_head weight block ONCE across all BM_V rows and emits exact per-row
// IEEE-ordered (key, id) pairs identical to sushi_fast6_g1_greedy (BM_V = 1).
const greedy_multi_source =
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint lk = lane & 7u;
    \\alignas(16) threadgroup char tg_book[2048];
    \\((threadgroup uint4*)tg_book)[tid] = ((const constant uint4*)FAST6_G1_BOOK_I8)[tid];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\constexpr int NR = 2;
    \\const int n = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * NR;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\const int64_t stride = n + 1 < N ? int64_t(K_words) : 0;
    \\float acc0[BM_V] = {};
    \\float acc1[BM_V] = {};
    \\int g = int(lane >> 3u);
    \\if (g < G) {
    \\  #pragma clang loop unroll(disable)
    \\  for (; g < G; g += 4) {
    \\    const int k_off = g * 128 + int(lk) * 16;
    \\    const Fast6G1Block16 cur0 = fast6_g1_load16(w_row + int64_t(g) * 24, meta_ptr[g], lk);
    \\    const Fast6G1Block16 cur1 = fast6_g1_load16(w_row + stride + int64_t(g) * 24, meta_ptr[stride * 2 + g], lk);
    \\    char4 q0_0, q0_1, q0_2, q0_3;
    \\    fast6_g1_decode16_tg(cur0, tg_book, lk, q0_0, q0_1, q0_2, q0_3);
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const device bfloat* xp = x + int64_t(r) * K + k_off;
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      const float4 xv0 = float4(as_type<bfloat4>(p0.xy));
    \\      const float4 xv1 = float4(as_type<bfloat4>(p0.zw));
    \\      const float4 xv2 = float4(as_type<bfloat4>(p1.xy));
    \\      const float4 xv3 = float4(as_type<bfloat4>(p1.zw));
    \\      acc0[r] += (dot(xv0, float4(q0_0)) + dot(xv1, float4(q0_1))) +
    \\                 (dot(xv2, float4(q0_2)) + dot(xv3, float4(q0_3)));
    \\    }
    \\    char4 q1_0, q1_1, q1_2, q1_3;
    \\    fast6_g1_decode16_tg(cur1, tg_book, lk, q1_0, q1_1, q1_2, q1_3);
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      const device bfloat* xp = x + int64_t(r) * K + k_off;
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      const float4 xv0 = float4(as_type<bfloat4>(p0.xy));
    \\      const float4 xv1 = float4(as_type<bfloat4>(p0.zw));
    \\      const float4 xv2 = float4(as_type<bfloat4>(p1.xy));
    \\      const float4 xv3 = float4(as_type<bfloat4>(p1.zw));
    \\      acc1[r] += (dot(xv0, float4(q1_0)) + dot(xv1, float4(q1_1))) +
    \\                 (dot(xv2, float4(q1_2)) + dot(xv3, float4(q1_3)));
    \\    }
    \\  }
    \\}
    \\const float ws0 = sc[n];
    \\const float ws1 = sc[n + 1];
    \\threadgroup uint2 local[4][BM_V];
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  const float2 scores = float2(simd_sum(acc0[r]) * ws0, simd_sum(acc1[r]) * ws1);
    \\  if (lane == 0u) {
    \\    uint2 best = uint2(0u, UINT_MAX);
    \\    for (uint i = 0u; i < 2u; ++i) {
    \\      uint b = as_type<uint>(scores[i]);
    \\      uint mag = b & 0x7fffffffu;
    \\      if (mag > 0x7f800000u || (suppress_shape[0] > 1 && suppress[uint(n) + i])) b = 0xff800000u;
    \\      else if (!mag) b = 0;
    \\      uint key = b ^ ((b >> 31) ? UINT_MAX : 0x80000000u);
    \\      if (key > best.x) best = uint2(key, uint(n) + i);
    \\    }
    \\    local[sg][r] = best;
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < uint(BM_V)) {
    \\  uint2 winner = local[0][lane];
    \\  for (uint i = 1u; i < 4u; ++i)
    \\    if (local[i][lane].x > winner.x) winner = local[i][lane];
    \\  ((device uint2*)pairs)[lane * uint(N / 8) + threadgroup_position_in_grid.x] = winner;
    \\}
;

const greedy_pick_source =
    \\const uint count = pairs_shape[1];
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const device uint2* src = (const device uint2*)pairs + row * count;
    \\uint2 best = uint2(0u, UINT_MAX);
    \\for (uint i = thread_index_in_threadgroup; i < count; i += 256) {
    \\  uint2 p = src[i];
    \\  if (p.x > best.x) best = p;
    \\}
    \\threadgroup uint2 partial[8];
    \\uint high = simd_max(best.x);
    \\uint id = simd_min(best.x == high ? best.y : UINT_MAX);
    \\if (!lane) partial[sg] = uint2(high, id);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (!sg) {
    \\  best = lane < 8 ? partial[lane] : uint2(0u, UINT_MAX);
    \\  high = simd_max(best.x);
    \\  id = simd_min(best.x == high ? best.y : UINT_MAX);
    \\  if (!lane) ids[row] = id;
    \\}
;

pub const G1_SMAT_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\constexpr int BM = 128;
    \\constexpr int BN = 64;
    \\constexpr int BK = 32;
    \\constexpr int X_STRIDE = BK + 8;
    \\constexpr int W_STRIDE = BK + 8;
    \\constexpr int OUT_STRIDE = 36;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg_m = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const int tg_m = int(threadgroup_position_in_grid.y) * BM;
    \\const int tg_n = int(threadgroup_position_in_grid.x) * BN;
    \\if (tg_m >= M || tg_n >= N) return;
    \\
    \\threadgroup union {
    \\  struct {
    \\    half X[BM][X_STRIDE];
    \\    half W[BN][W_STRIDE];
    \\  } s;
    \\  float out[8][8][OUT_STRIDE];
    \\} tg __attribute__((aligned(16)));
    \\
    \\simdgroup_float8x8 acc[4][4];
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 4; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  }
    \\}
    \\
    \\// Symmetric cooperative load across all 256 threads (zero idle SGs):
    \\// - Each thread loads 16 activations into X_tg[128][32].
    \\// - Each thread decodes 8 weights into W_tg[64][32] (half the W-decode work
    \\//   per thread and 2x higher FLOPs/dequant from BM=128 reuse).
    \\const uint x_r = tid >> 1u;
    \\const uint x_sub = tid & 1u;
    \\const int gm = tg_m + int(x_r);
    \\const bool valid_m = (gm < M);
    \\const device T* x_row = valid_m ? (x + int64_t(gm) * K + int(x_sub * 16u)) : x;
    \\
    \\const uint w_r = tid >> 2u;
    \\const uint w_q = tid & 3u;
    \\const uint w_hi = w_q & 1u;
    \\const uint w_sub16_off = w_q >> 1u;
    \\const uint w_pm_shift = w_hi * 8u;
    \\const int wn = tg_n + int(w_r);
    \\const bool valid_n = (wn < N);
    \\const int safe_n = valid_n ? wn : (N - 1);
    \\const device uint* w_row = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\threadgroup half4* w_dst = (threadgroup half4*)(&tg.s.W[w_r][w_q * 8u]);
    \\threadgroup half4* x_dst = (threadgroup half4*)(&tg.s.X[x_r][x_sub * 16u]);
    \\
    \\for (int g = 0; g < G; g++) {
    \\  const uint meta_u16 = valid_n ? uint(meta_ptr[g]) : 0u;
    \\  const uint code_hi = (meta_u16 >> 12u) * 8u;
    \\  const uint code_mid = meta_u16 >> 8u;
    \\  const uint code_lo = uint(g1_low[(meta_u16 >> 4u) & 15u]);
    \\  const constant half* w_book = FAST6_G1_BOOK_F16 + ((meta_u16 & 15u) << 7u);
    \\  const device uint* blk_ptr = w_row + int64_t(g) * 24;
    \\  const device ushort* l_ptr = (const device ushort*)(blk_ptr + 16);
    \\  #pragma clang loop unroll(disable)
    \\  for (int sub = 0; sub < 4; sub++) {
    \\    const int k_base = g * 128 + sub * BK;
    \\    // Issue X global loads and W packed loads together before LUT gathers.
    \\    half4 q0 = half4(0.0h), q1 = half4(0.0h);
    \\    uint w_h = 0u, w_l = 0u;
    \\    if (valid_n) {
    \\      const uint q_idx = uint(sub * 4) + w_q;
    \\      w_h = blk_ptr[q_idx];
    \\      w_l = uint(l_ptr[q_idx]);
    \\    }
    \\    half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
    \\    if (valid_m) {
    \\      const device T* xp = x_row + k_base;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const uint4 p0 = ((const device uint4*)xp)[0];
    \\        const uint4 p1 = ((const device uint4*)xp)[1];
    \\        x0 = half4(clamp(float4(as_type<vec<T, 4>>(p0.xy)), float4(-65504.0f), float4(65504.0f)));
    \\        x1 = half4(clamp(float4(as_type<vec<T, 4>>(p0.zw)), float4(-65504.0f), float4(65504.0f)));
    \\        x2 = half4(clamp(float4(as_type<vec<T, 4>>(p1.xy)), float4(-65504.0f), float4(65504.0f)));
    \\        x3 = half4(clamp(float4(as_type<vec<T, 4>>(p1.zw)), float4(-65504.0f), float4(65504.0f)));
    \\      } else {
    \\        const float4 v0 = ((const device float4*)xp)[0];
    \\        const float4 v1 = ((const device float4*)xp)[1];
    \\        const float4 v2 = ((const device float4*)xp)[2];
    \\        const float4 v3 = ((const device float4*)xp)[3];
    \\        x0 = half4(clamp(v0, float4(-65504.0f), float4(65504.0f)));
    \\        x1 = half4(clamp(v1, float4(-65504.0f), float4(65504.0f)));
    \\        x2 = half4(clamp(v2, float4(-65504.0f), float4(65504.0f)));
    \\        x3 = half4(clamp(v3, float4(-65504.0f), float4(65504.0f)));
    \\      }
    \\    }
    \\    x_dst[0] = x0;
    \\    x_dst[1] = x1;
    \\    x_dst[2] = x2;
    \\    x_dst[3] = x3;
    \\    if (valid_n) {
    \\      const uint sub16 = uint(sub * 2) + w_sub16_off;
    \\      const uint inv = popcount(code_mid & (8u | sub16)) & 1u;
    \\      const uint mask16 = uint(g1_high[code_hi + sub16]) ^ code_lo ^ (0u - inv);
    \\      const uint pm8 = (mask16 >> w_pm_shift) & 0xFFu;
    \\      q0 = fast6_g1_decode4(w_book, ushort(w_h & 0xFFFFu), uchar(w_l & 0xFFu), pm8 & 15u);
    \\      q1 = fast6_g1_decode4(w_book, ushort(w_h >> 16u), uchar(w_l >> 8u), pm8 >> 4u);
    \\    }
    \\    w_dst[0] = q0;
    \\    w_dst[1] = q1;
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (int kk = 0; kk < BK; kk += 8) {
    \\      simdgroup_half8x8 a[4];
    \\      #pragma clang loop unroll(full)
    \\      for (short im = 0; im < 4; im++) {
    \\        simdgroup_load(a[im], &tg.s.X[sg_m * 32u + uint(im) * 8u][kk], X_STRIDE);
    \\      }
    \\      simdgroup_half8x8 b[4];
    \\      #pragma clang loop unroll(full)
    \\      for (short in = 0; in < 4; in++) {
    \\        simdgroup_load(b[in], &tg.s.W[sg_n * 32u + uint(in) * 8u][kk], W_STRIDE, ulong2(0, 0), true);
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (short im = 0; im < 4; im++) {
    \\        #pragma clang loop unroll(full)
    \\        for (short in = 0; in < 4; in++) {
    \\          simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
    \\        }
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Epilogue: reuse TG union for disjoint per-SG float staging and coalesced stores.
    \\threadgroup float* sg_buf = &tg.out[sg][0][0];
    \\const int col = tg_n + int(sg_n) * 32 + int(lane);
    \\const bool valid_col = (col < N);
    \\const float ws = valid_col ? sc[col] : 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 4; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    simdgroup_store(acc[im][in], sg_buf + in * 8, OUT_STRIDE);
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (valid_col) {
    \\    const int row0 = tg_m + int(sg_m) * 32 + im * 8;
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; r++) {
    \\      const int row = row0 + r;
    \\      if (row < M) {
    \\        y[int64_t(row) * N + col] = Y(sg_buf[r * OUT_STRIDE + int(lane)] * ws);
    \\      }
    \\    }
    \\  }
    \\  if (im < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const G1_DEQUANT_F16_SOURCE: [:0]const u8 =
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int d = K_words - 26;
    \\const int q = d / 98;
    \\const int rem = d - q * 98;
    \\const int G = (q << 2) + (rem / 24) + 1;
    \\const int K = G << 7;
    \\const int col8 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\if (row >= N || col8 >= (G << 4)) return;
    \\
    \\const int g = col8 >> 4;
    \\const uint q_idx = uint(col8 & 15);
    \\const uint sub16 = q_idx >> 1u;
    \\const uint pm_shift = (q_idx & 1u) * 8u;
    \\
    \\const device uint* w_row = (const device uint*)(w + int64_t(row) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\const uint meta_u16 = uint(meta_ptr[g]);
    \\const uint code_hi = (meta_u16 >> 12u) * 8u;
    \\const uint code_mid = meta_u16 >> 8u;
    \\const uint code_lo = uint(g1_low[(meta_u16 >> 4u) & 15u]);
    \\const constant half* w_book = FAST6_G1_BOOK_F16 + ((meta_u16 & 15u) << 7u);
    \\
    \\const device uint* blk_ptr = w_row + int64_t(g) * 24;
    \\const device ushort* l_ptr = (const device ushort*)(blk_ptr + 16);
    \\const uint w_h = blk_ptr[q_idx];
    \\const uint w_l = uint(l_ptr[q_idx]);
    \\
    \\const uint inv = popcount(code_mid & (8u | sub16)) & 1u;
    \\const uint mask16 = uint(g1_high[code_hi + sub16]) ^ code_lo ^ (0u - inv);
    \\const uint pm8 = (mask16 >> pm_shift) & 0xFFu;
    \\const half4 q0 = fast6_g1_decode4(w_book, ushort(w_h & 0xFFFFu), uchar(w_l & 0xFFu), pm8 & 15u);
    \\const half4 q1 = fast6_g1_decode4(w_book, ushort(w_h >> 16u), uchar(w_l >> 8u), pm8 >> 4u);
    \\*(device uint4*)(w16 + int64_t(row) * K + (col8 << 3)) =
    \\    uint4(as_type<uint2>(q0), as_type<uint2>(q1));
;

pub const G1_CAST_X_F16_SOURCE: [:0]const u8 =
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int col8 = int(thread_position_in_grid.x);
    \\const int row = int(thread_position_in_grid.y);
    \\if (row >= M || (col8 << 3) >= K) return;
    \\const device T* xp = x + int64_t(row) * K + (col8 << 3);
    \\half4 h0, h1;
    \\if constexpr (sizeof(T) == 2) {
    \\  const uint4 p = *(const device uint4*)xp;
    \\  h0 = half4(clamp(float4(as_type<vec<T, 4>>(p.xy)), float4(-65504.0f), float4(65504.0f)));
    \\  h1 = half4(clamp(float4(as_type<vec<T, 4>>(p.zw)), float4(-65504.0f), float4(65504.0f)));
    \\} else {
    \\  const float4 v0 = *(const device float4*)xp;
    \\  const float4 v1 = *(const device float4*)(xp + 4);
    \\  h0 = half4(clamp(v0, float4(-65504.0f), float4(65504.0f)));
    \\  h1 = half4(clamp(v1, float4(-65504.0f), float4(65504.0f)));
    \\}
    \\*(device uint4*)(x16 + int64_t(row) * K + (col8 << 3)) =
    \\    uint4(as_type<uint2>(h0), as_type<uint2>(h1));
;

const G1_GEMM_F16_BODY: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w16_shape[0];
    \\constexpr int BM = 128;
    \\constexpr int BN = 64;
    \\constexpr int BK = 32;
    \\constexpr int X_STRIDE = BK + 8;
    \\constexpr int W_STRIDE = BK + 8;
    \\constexpr int OUT_STRIDE = 36;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg_m = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const int tg_m = int(threadgroup_position_in_grid.y) * BM;
    \\const int tg_n = int(threadgroup_position_in_grid.x) * BN;
    \\if (tg_m >= M || tg_n >= N) return;
    \\
    \\threadgroup union {
    \\  struct {
    \\    half X[BM][X_STRIDE];
    \\    half W[BN][W_STRIDE];
    \\  } s;
    \\  float out[8][8][OUT_STRIDE];
    \\} tg __attribute__((aligned(16)));
    \\
    \\simdgroup_float8x8 acc[4][4];
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 4; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  }
    \\}
    \\
    \\const uint x_r = tid >> 1u;
    \\const uint x_sub = tid & 1u;
    \\const int gm = tg_m + int(x_r);
    \\const bool valid_m = (gm < M);
    \\const device T* x_row = valid_m ? (x + int64_t(gm) * K + int(x_sub * 16u)) : x;
    \\
    \\const uint w_r = tid >> 2u;
    \\const uint w_q = tid & 3u;
    \\const int wn = tg_n + int(w_r);
    \\const bool valid_n = (wn < N);
    \\const int safe_n = valid_n ? wn : (N - 1);
    \\const device half* w_row = w16 + int64_t(safe_n) * K + int(w_q * 8u);
    \\
    \\threadgroup uint4* x_dst = (threadgroup uint4*)(&tg.s.X[x_r][x_sub * 16u]);
    \\threadgroup uint4* w_dst = (threadgroup uint4*)(&tg.s.W[w_r][w_q * 8u]);
    \\
    \\uint4 next_x0 = uint4(0u), next_x1 = uint4(0u), next_w0 = uint4(0u);
    \\if (valid_m) {
    \\  if constexpr (metal::is_same_v<T, half>) {
    \\    next_x0 = ((const device uint4*)x_row)[0];
    \\    next_x1 = ((const device uint4*)x_row)[1];
    \\  } else if constexpr (sizeof(T) == 2) {
    \\    const uint4 p0 = ((const device uint4*)x_row)[0];
    \\    const uint4 p1 = ((const device uint4*)x_row)[1];
    \\    next_x0 = uint4(
    \\        as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p0.xy)), float4(-65504.0f), float4(65504.0f)))),
    \\        as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p0.zw)), float4(-65504.0f), float4(65504.0f)))));
    \\    next_x1 = uint4(
    \\        as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p1.xy)), float4(-65504.0f), float4(65504.0f)))),
    \\        as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p1.zw)), float4(-65504.0f), float4(65504.0f)))));
    \\  } else {
    \\    const float4 v0 = ((const device float4*)x_row)[0];
    \\    const float4 v1 = ((const device float4*)x_row)[1];
    \\    const float4 v2 = ((const device float4*)x_row)[2];
    \\    const float4 v3 = ((const device float4*)x_row)[3];
    \\    next_x0 = uint4(
    \\        as_type<uint2>(half4(clamp(v0, float4(-65504.0f), float4(65504.0f)))),
    \\        as_type<uint2>(half4(clamp(v1, float4(-65504.0f), float4(65504.0f)))));
    \\    next_x1 = uint4(
    \\        as_type<uint2>(half4(clamp(v2, float4(-65504.0f), float4(65504.0f)))),
    \\        as_type<uint2>(half4(clamp(v3, float4(-65504.0f), float4(65504.0f)))));
    \\  }
    \\}
    \\if (valid_n) {
    \\  next_w0 = *(const device uint4*)w_row;
    \\}
    \\x_dst[0] = next_x0;
    \\x_dst[1] = next_x1;
    \\w_dst[0] = next_w0;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\#pragma clang loop unroll(disable)
    \\for (int k = 0; k < K; k += BK) {
    \\  const bool has_next = (k + BK) < K;
    \\  if (has_next) {
    \\    const int nk = k + BK;
    \\    if (valid_m) {
    \\      const device T* xp = x_row + nk;
    \\      if constexpr (metal::is_same_v<T, half>) {
    \\        next_x0 = ((const device uint4*)xp)[0];
    \\        next_x1 = ((const device uint4*)xp)[1];
    \\      } else if constexpr (sizeof(T) == 2) {
    \\        const uint4 p0 = ((const device uint4*)xp)[0];
    \\        const uint4 p1 = ((const device uint4*)xp)[1];
    \\        next_x0 = uint4(
    \\            as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p0.xy)), float4(-65504.0f), float4(65504.0f)))),
    \\            as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p0.zw)), float4(-65504.0f), float4(65504.0f)))));
    \\        next_x1 = uint4(
    \\            as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p1.xy)), float4(-65504.0f), float4(65504.0f)))),
    \\            as_type<uint2>(half4(clamp(float4(as_type<vec<T, 4>>(p1.zw)), float4(-65504.0f), float4(65504.0f)))));
    \\      } else {
    \\        const float4 v0 = ((const device float4*)xp)[0];
    \\        const float4 v1 = ((const device float4*)xp)[1];
    \\        const float4 v2 = ((const device float4*)xp)[2];
    \\        const float4 v3 = ((const device float4*)xp)[3];
    \\        next_x0 = uint4(
    \\            as_type<uint2>(half4(clamp(v0, float4(-65504.0f), float4(65504.0f)))),
    \\            as_type<uint2>(half4(clamp(v1, float4(-65504.0f), float4(65504.0f)))));
    \\        next_x1 = uint4(
    \\            as_type<uint2>(half4(clamp(v2, float4(-65504.0f), float4(65504.0f)))),
    \\            as_type<uint2>(half4(clamp(v3, float4(-65504.0f), float4(65504.0f)))));
    \\      }
    \\    }
    \\    if (valid_n) {
    \\      next_w0 = *(const device uint4*)(w_row + nk);
    \\    }
    \\  }
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (int kk = 0; kk < BK; kk += 8) {
    \\    simdgroup_half8x8 a[4];
    \\    #pragma clang loop unroll(full)
    \\    for (short im = 0; im < 4; im++) {
    \\      simdgroup_load(a[im], &tg.s.X[sg_m * 32u + uint(im) * 8u][kk], X_STRIDE);
    \\    }
    \\    simdgroup_half8x8 b[4];
    \\    #pragma clang loop unroll(full)
    \\    for (short in = 0; in < 4; in++) {
    \\      simdgroup_load(b[in], &tg.s.W[sg_n * 32u + uint(in) * 8u][kk], W_STRIDE, ulong2(0, 0), true);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (short im = 0; im < 4; im++) {
    \\      #pragma clang loop unroll(full)
    \\      for (short in = 0; in < 4; in++) {
    \\        simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
    \\      }
    \\    }
    \\  }
    \\
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (has_next) {
    \\    x_dst[0] = next_x0;
    \\    x_dst[1] = next_x1;
    \\    w_dst[0] = next_w0;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\threadgroup float* sg_buf = &tg.out[sg][0][0];
    \\const int col = tg_n + int(sg_n) * 32 + int(lane);
    \\const bool valid_col = (col < N);
;

pub const G1_GEMM_F16_SOURCE: [:0]const u8 = G1_GEMM_F16_BODY ++
    \\const float ws = valid_col ? sc[col] : 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 4; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    simdgroup_store(acc[im][in], sg_buf + in * 8, OUT_STRIDE);
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (valid_col) {
    \\    const int row0 = tg_m + int(sg_m) * 32 + im * 8;
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; r++) {
    \\      const int row = row0 + r;
    \\      if (row < M) {
    \\        y[int64_t(row) * N + col] = Y(sg_buf[r * OUT_STRIDE + int(lane)] * ws);
    \\      }
    \\    }
    \\  }
    \\  if (im < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const G1_GEMM_F16_TILE_SOURCE: [:0]const u8 = G1_GEMM_F16_BODY ++
    \\const int n0 = off[0];
    \\const int ld = off[1];
    \\const float ws = valid_col ? sc[n0 + col] : 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (short im = 0; im < 4; im++) {
    \\  #pragma clang loop unroll(full)
    \\  for (short in = 0; in < 4; in++) {
    \\    simdgroup_store(acc[im][in], sg_buf + in * 8, OUT_STRIDE);
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (valid_col) {
    \\    const int row0 = tg_m + int(sg_m) * 32 + im * 8;
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; r++) {
    \\      const int row = row0 + r;
    \\      if (row < M) {
    \\        y[int64_t(row) * ld + n0 + col] = Y(sg_buf[r * OUT_STRIDE + int(lane)] * ws);
    \\      }
    \\    }
    \\  }
    \\  if (im < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const G1_GEMV_BM1_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\threadgroup uint4 tg_book_u4[256];
    \\tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int n = int(threadgroup_position_in_grid.x) * 8 + int(sg);
    \\if (n >= N) return;
    \\const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\const uint lk = lane & 7u;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\float acc = 0.0f;
    \\int g = int(lane >> 3u);
    \\if (g < G) {
    \\  Fast6G1Block16 next = fast6_g1_load16(w_row + g * 24, meta_ptr[g], lk);
    \\  for (; g < G; g += 4) {
    \\    const device T* xp = x + g * 128 + lk * 16;
    \\    constexpr bool use_h4 = metal::is_same_v<T, half> && !metal::is_same_v<Y, float>;
    \\    half4 xh0, xh1, xh2, xh3;
    \\    float4 xf0, xf1, xf2, xf3;
    \\    if constexpr (use_h4) {
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      xh0 = as_type<half4>(p0.xy);
    \\      xh1 = as_type<half4>(p0.zw);
    \\      xh2 = as_type<half4>(p1.xy);
    \\      xh3 = as_type<half4>(p1.zw);
    \\    } else if constexpr (sizeof(T) == 2) {
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      xf0 = float4(as_type<vec<T, 4>>(p0.xy));
    \\      xf1 = float4(as_type<vec<T, 4>>(p0.zw));
    \\      xf2 = float4(as_type<vec<T, 4>>(p1.xy));
    \\      xf3 = float4(as_type<vec<T, 4>>(p1.zw));
    \\    } else {
    \\      xf0 = ((const device float4*)xp)[0];
    \\      xf1 = ((const device float4*)xp)[1];
    \\      xf2 = ((const device float4*)xp)[2];
    \\      xf3 = ((const device float4*)xp)[3];
    \\    }
    \\    const Fast6G1Block16 cur = next;
    \\    if (g + 4 < G) {
    \\      next = fast6_g1_load16(w_row + (g + 4) * 24, meta_ptr[g + 4], lk);
    \\    }
    \\    half4 q0, q1, q2, q3;
    \\    fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\    if constexpr (use_h4) {
    \\      acc += (float(dot(xh0, q0)) + float(dot(xh1, q1))) +
    \\             (float(dot(xh2, q2)) + float(dot(xh3, q3)));
    \\    } else {
    \\      acc += (dot(xf0, float4(q0)) + dot(xf1, float4(q1))) +
    \\             (dot(xf2, float4(q2)) + dot(xf3, float4(q3)));
    \\    }
    \\  }
    \\}
    \\const float sum = simd_sum(acc);
    \\if (lane == 0u) {
    \\  y[n] = Y(sum * sc[n]);
    \\}
;


pub const G1_GEMV_BM1_NR2_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\threadgroup uint4 tg_book_u4[256];
    \\tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int n0 = int(threadgroup_position_in_grid.x) * 16 + int(sg) * 2;
    \\if (n0 >= N) return;
    \\const int n1 = min(n0 + 1, N - 1);
    \\const bool has_n1 = (n0 + 1) < N;
    \\const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\const uint lk = lane & 7u;
    \\const device uint* w_row0 = (const device uint*)(w + int64_t(n0) * K_words);
    \\const device ushort* meta_ptr0 = (const device ushort*)(w_row0 + int64_t(G) * 24);
    \\const device uint* w_row1 = (const device uint*)(w + int64_t(n1) * K_words);
    \\const device ushort* meta_ptr1 = (const device ushort*)(w_row1 + int64_t(G) * 24);
    \\float acc0 = 0.0f, acc1 = 0.0f;
    \\int g = int(lane >> 3u);
    \\if (g < G) {
    \\  Fast6G1Block16 next0 = fast6_g1_load16(w_row0 + g * 24, meta_ptr0[g], lk);
    \\  Fast6G1Block16 next1 = fast6_g1_load16(w_row1 + g * 24, meta_ptr1[g], lk);
    \\  for (; g < G; g += 4) {
    \\    const device T* xp = x + g * 128 + lk * 16;
    \\    constexpr bool use_h4 = metal::is_same_v<T, half> && !metal::is_same_v<Y, float>;
    \\    half4 xh0, xh1, xh2, xh3;
    \\    float4 xf0, xf1, xf2, xf3;
    \\    if constexpr (use_h4) {
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      xh0 = as_type<half4>(p0.xy);
    \\      xh1 = as_type<half4>(p0.zw);
    \\      xh2 = as_type<half4>(p1.xy);
    \\      xh3 = as_type<half4>(p1.zw);
    \\    } else if constexpr (sizeof(T) == 2) {
    \\      const uint4 p0 = ((const device uint4*)xp)[0];
    \\      const uint4 p1 = ((const device uint4*)xp)[1];
    \\      xf0 = float4(as_type<vec<T, 4>>(p0.xy));
    \\      xf1 = float4(as_type<vec<T, 4>>(p0.zw));
    \\      xf2 = float4(as_type<vec<T, 4>>(p1.xy));
    \\      xf3 = float4(as_type<vec<T, 4>>(p1.zw));
    \\    } else {
    \\      xf0 = ((const device float4*)xp)[0];
    \\      xf1 = ((const device float4*)xp)[1];
    \\      xf2 = ((const device float4*)xp)[2];
    \\      xf3 = ((const device float4*)xp)[3];
    \\    }
    \\    const Fast6G1Block16 cur0 = next0;
    \\    const Fast6G1Block16 cur1 = next1;
    \\    if (g + 4 < G) {
    \\      next0 = fast6_g1_load16(w_row0 + (g + 4) * 24, meta_ptr0[g + 4], lk);
    \\      next1 = fast6_g1_load16(w_row1 + (g + 4) * 24, meta_ptr1[g + 4], lk);
    \\    }
    \\    half4 q0, q1, q2, q3;
    \\    fast6_g1_decode16_tg(cur0, tg_book, lk, q0, q1, q2, q3);
    \\    if constexpr (use_h4) {
    \\      acc0 += (float(dot(xh0, q0)) + float(dot(xh1, q1))) +
    \\              (float(dot(xh2, q2)) + float(dot(xh3, q3)));
    \\    } else {
    \\      acc0 += (dot(xf0, float4(q0)) + dot(xf1, float4(q1))) +
    \\              (dot(xf2, float4(q2)) + dot(xf3, float4(q3)));
    \\    }
    \\    fast6_g1_decode16_tg(cur1, tg_book, lk, q0, q1, q2, q3);
    \\    if constexpr (use_h4) {
    \\      acc1 += (float(dot(xh0, q0)) + float(dot(xh1, q1))) +
    \\              (float(dot(xh2, q2)) + float(dot(xh3, q3)));
    \\    } else {
    \\      acc1 += (dot(xf0, float4(q0)) + dot(xf1, float4(q1))) +
    \\              (dot(xf2, float4(q2)) + dot(xf3, float4(q3)));
    \\    }
    \\  }
    \\}
    \\const float sum0 = simd_sum(acc0);
    \\const float sum1 = simd_sum(acc1);
    \\if (lane == 0u) {
    \\  y[n0] = Y(sum0 * sc[n0]);
    \\  if (has_n1) y[n1] = Y(sum1 * sc[n1]);
    \\}
;

pub const G1_GEMV_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
++ "\n" ++ g1_dot ++ "\n" ++
    \\#pragma clang loop unroll(full)
    \\for (short i = 0; i < NR; i++) {
    \\  if (n + i >= N) continue;
    \\  const float ws = sc[n + i];
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < BM_V; r++) {
    \\    const float sum = simd_sum(acc[i][r]);
    \\    const int row = row_base + r;
    \\    if (lane == 0u && (BM_V <= 7 || row < M)) {
    \\      y[int64_t(row) * N + n + i] = Y(sum * ws);
    \\    }
    \\  }
    \\}
;

// Split K across four SIMD groups for N <= 1024.
pub const G1_GEMV_W6A16_SPLITK_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint lk = lane & 7u;
    \\const uint rn = lane >> 3u;
    \\const int n = int(threadgroup_position_in_grid.x) * 4 + int(rn);
    \\const int row_base = int(threadgroup_position_in_grid.y) * BM_V;
    \\const int safe_n = min(n, N - 1);
    \\const device uint* w_row = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\float acc[BM_V] = {};
    \\if constexpr (BM_V <= 3) {
    \\  const uint tid = sg * 32u + lane;
    \\  threadgroup uint4 tg_book_u4[256];
    \\  tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid];
    \\  tg_book_u4[tid + 128u] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid + 128u];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (row_base >= M) return;
    \\  const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\  const device T* xr = x + int64_t(row_base) * K;
    \\  const bool x_aligned16 = (reinterpret_cast<size_t>(x) & 15u) == 0u;
    \\  int g = int(sg);
    \\  if (g < G) {
    \\    Fast6G1Block16 next = fast6_g1_load16(w_row + int64_t(g) * 24, meta_ptr[g], lk);
    \\    for (; g < G; g += 4) {
    \\      const int k_off = g * 128 + int(lk) * 16;
    \\      float4 xf0[BM_V], xf1[BM_V], xf2[BM_V], xf3[BM_V];
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        const device T* xp = xr + int64_t(r) * K + k_off;
    \\        if constexpr (sizeof(T) == 2) {
    \\          if (x_aligned16) {
    \\            const uint4 p0 = ((const device uint4*)xp)[0];
    \\            const uint4 p1 = ((const device uint4*)xp)[1];
    \\            xf0[r] = float4(as_type<vec<T, 4>>(p0.xy));
    \\            xf1[r] = float4(as_type<vec<T, 4>>(p0.zw));
    \\            xf2[r] = float4(as_type<vec<T, 4>>(p1.xy));
    \\            xf3[r] = float4(as_type<vec<T, 4>>(p1.zw));
    \\          } else {
    \\            const device vec<T, 4>* xv = (const device vec<T, 4>*)xp;
    \\            xf0[r] = float4(xv[0]);
    \\            xf1[r] = float4(xv[1]);
    \\            xf2[r] = float4(xv[2]);
    \\            xf3[r] = float4(xv[3]);
    \\          }
    \\        } else {
    \\          xf0[r] = ((const device float4*)xp)[0];
    \\          xf1[r] = ((const device float4*)xp)[1];
    \\          xf2[r] = ((const device float4*)xp)[2];
    \\          xf3[r] = ((const device float4*)xp)[3];
    \\        }
    \\      }
    \\      const Fast6G1Block16 cur = next;
    \\      if (g + 4 < G) {
    \\        next = fast6_g1_load16(w_row + int64_t(g + 4) * 24, meta_ptr[g + 4], lk);
    \\      }
    \\      half4 q0, q1, q2, q3;
    \\      fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\      #pragma clang loop unroll(full)
    \\      for (short r = 0; r < BM_V; r++) {
    \\        acc[r] += (dot(xf0[r], float4(q0)) + dot(xf1[r], float4(q1))) +
    \\                  (dot(xf2[r], float4(q2)) + dot(xf3[r], float4(q3)));
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  if (row_base >= M) return;
    \\  for (int g = int(sg); g < G; g += 4) {
    \\    char4 q0, q1, q2, q3;
    \\    fast6_g1_decode16(w_row + int64_t(g) * 24, meta_ptr[g], lk, q0, q1, q2, q3);
    \\    #pragma clang loop unroll(full)
    \\    for (short r = 0; r < BM_V; r++) {
    \\      if (BM_V == 8 && row_base + r >= M) continue;
    \\      const device T* xr = x + int64_t(row_base + r) * K;
    \\      acc[r] += fast6_g1_dot16_a16(q0, q1, q2, q3, xr + g * 128 + lk * 16);
    \\    }
    \\  }
    \\}
    \\constexpr int pitch = 4 * BM_V;
    \\threadgroup float red[4 * pitch];
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  float s = acc[r];
    \\  s += simd_shuffle_xor(s, 4);
    \\  s += simd_shuffle_xor(s, 2);
    \\  s += simd_shuffle_xor(s, 1);
    \\  if (lk == 0u) red[sg * pitch + rn * uint(BM_V) + uint(r)] = s;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lk == 0u && n < N) {
    \\  const float ws = sc[safe_n];
    \\  #pragma clang loop unroll(full)
    \\  for (short r = 0; r < BM_V; r++) {
    \\    const int row = row_base + int(r);
    \\    if (row < M) {
    \\      const float total = red[0u * pitch + rn * uint(BM_V) + uint(r)] +
    \\                          red[1u * pitch + rn * uint(BM_V) + uint(r)] +
    \\                          red[2u * pitch + rn * uint(BM_V) + uint(r)] +
    \\                          red[3u * pitch + rn * uint(BM_V) + uint(r)];
    \\      y[int64_t(row) * N + n] = Y(total * ws);
    \\    }
    \\  }
    \\}
;

// Non-NAX W6A8 fallback for FAST6-G1 (pure int32 accumulation, 0 inner K folds, 0B TG).
pub const G1_W6A8_FALLBACK_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint lk = lane & 7u;
    \\const int n = int(threadgroup_position_in_grid.x) * 16 + int(sg) * 4 + int(lane >> 3u);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int b = int(threadgroup_position_in_grid.z);
    \\if (row >= M) return;
    \\const int safe_n = min(n, N - 1);
    \\const int64_t x_row = int64_t(b) * RPAD + row;
    \\const device int8_t* x_ptr = xq + x_row * K;
    \\const device uint* w_row = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\int acc = 0;
    \\for (int g = 0; g < G; g++) {
    \\  const uint meta_u16 = uint(meta_ptr[g]);
    \\  char4 q0, q1, q2, q3;
    \\  fast6_g1_decode16(w_row + int64_t(g) * 24, meta_u16, lk, q0, q1, q2, q3);
    \\  const uint4 xz = *(const device uint4*)(x_ptr + (g << 7) + int(lk) * 16);
    \\  acc += fast6_g1_dot16_i8(q0, q1, q2, q3, xz);
    \\}
    \\acc += simd_shuffle_xor(acc, 4);
    \\acc += simd_shuffle_xor(acc, 2);
    \\acc += simd_shuffle_xor(acc, 1);
    \\if (lk == 0u && n < N) {
    \\  y[(int64_t(b) * M + row) * N + n] = static_cast<T>(float(acc) * (xs[x_row] * sc[safe_n]));
    \\}
;

const G1_REGNAX16_SOURCE = "constexpr int BM = 16;\n" ++ g1_regnax_body;
pub const G1_REGNAX32_SOURCE = "constexpr int BM = 32;\n" ++ g1_regnax_body;
const g1_regnax_body =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const uint G = uint(K >> 7);
    \\const uint n0 = uint(threadgroup_position_in_grid.x) * 16u;
    \\const uint m0 = uint(threadgroup_position_in_grid.y) * BM;
    \\const uint b_idx = uint(threadgroup_position_in_grid.z);
    \\if (int(m0) >= M || int(n0) >= N) return;
    \\
    \\const uint splits = SPLITS;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\// Reuse partial reduction buffer for the 2 KiB LUT (<= 7,168 B TG, under 8 KiB cliff).
    \\threadgroup union {
    \\  uint4 book_u4[128];
    \\  char book[2048];
    \\  int partial[7 * 256];
    \\} tg __attribute__((aligned(16)));
    \\for (uint idx = tid; idx < 128u; idx += splits * 32u) {
    \\  tg.book_u4[idx] = ((const constant uint4*)FAST6_G1_BOOK_I8)[idx];
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\constexpr auto desc = matmul2d_descriptor(
    \\    BM, 16, 32, false, true, false,
    \\    matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\auto b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\auto c0 = op.template get_destination_cooperative_tensor<
    \\    remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, int32_t>();
    \\using ext_a = extents<int, 32, BM>;
    \\using at_t = tensor<device int8_t, ext_a, tensor_inline>;
    \\
    \\auto o0 = b.get_multidimensional_index(short(0));
    \\auto o1 = b.get_multidimensional_index(short(1));
    \\const bool k_is_dim0 = (o1[0] != o0[0]);
    \\
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < BM / 2; ++i) c0[i] = 0;
    \\
    \\device int8_t* xq_base = const_cast<device int8_t*>(xq) + (int64_t(b_idx) * RPAD + int64_t(m0)) * K;
    \\
    \\const device uint* w_row_ptr[4];
    \\const device ushort* meta_ptr_arr[4];
    \\uint sub16_off[4];
    \\uint q_in_16[4];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 4; ++i) {
    \\  auto z = b.get_multidimensional_index(short(4 * i));
    \\  const uint n = min(n0 + uint(k_is_dim0 ? z[1] : z[0]), uint(N - 1));
    \\  const uint lk = uint(k_is_dim0 ? z[0] : z[1]);
    \\  w_row_ptr[i] = (const device uint*)(w + int64_t(n) * K_words);
    \\  meta_ptr_arr[i] = (const device ushort*)(w_row_ptr[i] + int64_t(G) * 24);
    \\  sub16_off[i] = lk >> 4u;
    \\  q_in_16[i] = (lk >> 2u) & 3u;
    \\}
    \\for (uint g = sg; g < G; g += splits) {
    \\  uint meta_arr[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    meta_arr[i] = uint(meta_ptr_arr[i][g]);
    \\  }
    \\  #pragma clang loop unroll(disable)
    \\  for (uint t = 0u; t < 4u; ++t) {
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) {
    \\      const uint meta = meta_arr[i];
    \\      const uint sub16 = (t << 1u) + sub16_off[i];
    \\      const device uint* blk = w_row_ptr[i] + int64_t(g) * 24;
    \\      // 8B-aligned uint2 loads (safe for all K including K=2560 where K_words=490).
    \\      const uint2 h2 = ((const device uint2*)blk)[sub16];
    \\      const uint2 l2 = ((const device uint2*)(blk + 16u))[t];
    \\      const uint sel = q_in_16[i];
    \\      const uint hw = (sel & 2u) ? h2.y : h2.x;
    \\      const ushort q16 = ushort((hw >> ((sel & 1u) * 16u)) & 0xFFFFu);
    \\      const uint lw = sub16_off[i] ? l2.y : l2.x;
    \\      const uchar l8 = uchar((lw >> (sel * 8u)) & 0xFFu);
    \\      const uint inv = popcount((meta >> 8u) & (8u | sub16)) & 1u;
    \\      const uint mask16 = uint(g1_high[(meta >> 12u) * 8u + sub16]) ^ uint(g1_low[(meta >> 4u) & 15u]) ^ (0u - inv);
    \\      const uint pm4 = (mask16 >> (sel * 4u)) & 15u;
    \\      const char4 v = fast6_g1_decode4_tg(tg.book + ((meta & 15u) << 7u), q16, l8, pm4);
    \\      b[4 * i + 0] = v.x;
    \\      b[4 * i + 1] = v.y;
    \\      b[4 * i + 2] = v.z;
    \\      b[4 * i + 3] = v.w;
    \\    }
    \\    at_t a_blk(xq_base + g * 128u + t * 32u, ext_a(), array<int, 2>{1, K});
    \\    a.load(a_blk);
    \\    op.run(a, b, c0);
    \\  }
    \\}
    \\
    \\if (splits > 1) {
    \\  // Ensure all SGs finish reading tg.book before overwriting with tg.partial.
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int base = 0; base < BM / 2; base += 8) {
    \\    if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 8; ++i) {
    \\      if (sg) tg.partial[(sg - 1) * 256 + i * 32 + lane] = c0[base + i];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (!sg) {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 8; ++i)
    \\        for (uint j = 0; j < splits - 1; ++j) c0[base + i] += tg.partial[j * 256 + i * 32 + lane];
    \\    }
    \\  }
    \\  if (sg) return;
    \\}
    \\const device float* xs_b = xs + int64_t(b_idx) * RPAD;
    \\device T* y_b = y + int64_t(b_idx) * M * N;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < BM / 2; ++i) {
    \\  auto z = c0.get_multidimensional_index(short(i));
    \\  const uint n = n0 + uint(z[0]);
    \\  const uint m = m0 + uint(z[1]);
    \\  if (int(m) < M && int(n) < N) {
    \\    y_b[int64_t(m) * N + int64_t(n)] = static_cast<T>(float(c0[i]) * (xs_b[m] * sc[n]));
    \\  }
    \\}
;

// Compact-TG Staged Metal 4 NAX prefill kernel (`tgnax64` / `tgnax128`, BM_TILE in {64, 128}, BN=64, BK=32).
// Double-buffered Ws[2][64 * 48] = 6,144 B (<= 8,192 B cliff, MaxWay=1w), 0 inner K folds, ~35-37 GPRs (LOW).
pub const G1_TGNAX_SOURCE: [:0]const u8 =
    \\const int M = M_size;
    \\const int RPAD = xq_shape[1];
    \\const int K = xq_shape[2];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const uint G = uint(K >> 7);
    \\const uint n0 = uint(threadgroup_position_in_grid.x) * 64u;
    \\const uint sg_id = simdgroup_index_in_threadgroup;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint m0 = uint(threadgroup_position_in_grid.y) * uint(BM_TILE) + sg_id * 16u;
    \\const uint b_idx = uint(threadgroup_position_in_grid.z);
    \\constexpr uint BKP = 48u;
    \\constexpr int NSG = BM_TILE / 16;
    \\threadgroup uint4 ws_tg_raw[2u * 64u * (BKP / 16u)];
    \\threadgroup int8_t* ws_tg = (threadgroup int8_t*)ws_tg_raw;
    \\
    \\constexpr auto desc = matmul2d_descriptor(
    \\    16, 64, 32, false, true, false,
    \\    matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\using ext_a = extents<int, 32, 16>;
    \\using ext_b = extents<int, 32, 64>;
    \\using at_t = tensor<device int8_t, ext_a, tensor_inline>;
    \\using bt_t = tensor<threadgroup int8_t, ext_b, tensor_inline>;
    \\auto c = op.template get_destination_cooperative_tensor<at_t, bt_t, int32_t>();
    \\
    \\const uint w_row = (NSG == 4) ? (tid >> 1u) : (tid >> 2u);
    \\const uint w_col = (NSG == 4) ? ((tid & 1u) << 4u) : ((tid & 3u) << 3u);
    \\const uint safe_n = min(n0 + w_row, uint(N - 1));
    \\const device uint* w_row_ptr = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row_ptr + int64_t(G) * 24);
    \\device int8_t* xq_base = const_cast<device int8_t*>(xq) + (int64_t(b_idx) * RPAD + int64_t(m0)) * K;
    \\
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 32; ++i) c[i] = 0;
    \\
    \\for (uint g = 0u; g < G; ++g) {
    \\  const uint meta_u16 = uint(meta_ptr[g]);
    \\  const constant char* row_lut = FAST6_G1_BOOK_I8 + ((meta_u16 & 15u) << 7u);
    \\  const device uint* blk = w_row_ptr + int64_t(g) * 24;
    \\  #pragma clang loop unroll(disable)
    \\  for (uint t = 0u; t < 4u; ++t) {
    \\    threadgroup int8_t* dst_buf = ws_tg + (t & 1u) * (64u * BKP);
    \\    const uint sub16 = (t << 1u) + (w_col >> 4u);
    \\    if constexpr (NSG == 4) {
    \\      const uint mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4u, sub16);
    \\      const uint2 h2 = ((const device uint2*)blk)[sub16];
    \\      const uint l4 = blk[16u + sub16];
    \\      const char4 q0 = fast6_g1_decode4(row_lut, ushort(h2.x & 0xFFFFu), uchar( l4         & 0xFFu),  mask16         & 15u);
    \\      const char4 q1 = fast6_g1_decode4(row_lut, ushort(h2.x >> 16u),    uchar((l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\      const char4 q2 = fast6_g1_decode4(row_lut, ushort(h2.y & 0xFFFFu), uchar((l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\      const char4 q3 = fast6_g1_decode4(row_lut, ushort(h2.y >> 16u),    uchar((l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\      *(threadgroup uint4*)(dst_buf + w_row * BKP + w_col) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    \\    } else {
    \\      const uint half8 = (w_col >> 3u) & 1u;
    \\      const uint idx8 = t * 4u + (w_col >> 3u);
    \\      const uint h1 = blk[idx8];
    \\      const ushort l2 = ((const device ushort*)(blk + 16u))[idx8];
    \\      const uint m8 = (fast6_g1_ebch12_sub16_mask(meta_u16 >> 4u, sub16) >> (half8 * 8u)) & 0xFFu;
    \\      const char4 q0 = fast6_g1_decode4(row_lut, ushort(h1 & 0xFFFFu), uchar(l2 & 0xFFu), m8 & 15u);
    \\      const char4 q1 = fast6_g1_decode4(row_lut, ushort(h1 >> 16u),    uchar(l2 >> 8u),   m8 >> 4u);
    \\      *(threadgroup uint2*)(dst_buf + w_row * BKP + w_col) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    at_t a_blk(xq_base + g * 128u + t * 32u, ext_a(), array<int, 2>{1, K});
    \\    bt_t b_blk(dst_buf, ext_b(), array<int, 2>{1, int(BKP)});
    \\    op.run(a_blk, b_blk, c);
    \\  }
    \\}
    \\
    \\const device float* xs_b = xs + int64_t(b_idx) * RPAD;
    \\device T* y_b = y + int64_t(b_idx) * M * N;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 32; ++i) {
    \\  auto z = c.get_multidimensional_index(short(i));
    \\  const uint n = n0 + uint(z[0]);
    \\  const uint m = m0 + uint(z[1]);
    \\  if (int(m) < M && int(n) < N) {
    \\    y_b[int64_t(m) * N + int64_t(n)] = static_cast<T>(float(c[i]) * (xs_b[m] * sc[n]));
    \\  }
    \\}
;

// Dequantizes rows [r0, r1) of FAST6-G1 weight via H128^-1(decode_g1(w) * ws_row) into bfloat16 [r1-r0, K].
const g1_dequant_grid: [:0]const u8 =
    \\const int K_words = w_shape[1];
    \\const int d_kw = K_words - 26;
    \\const int G = (d_kw / 98) * 4 + ((d_kw % 98) / 24) + 1;
    \\const int K = G << 7;
    \\const int row = int(thread_position_in_grid.y);
    \\const int col = int(thread_position_in_grid.x) * 4;
    \\if (col >= K) return;
;
pub const G1_DEQUANT_ROWS_SOURCE: [:0]const u8 = g1_dequant_grid ++ "\n    const int n = r0 + row;\n" ++ g1_dequant_body;
const g1_gather_source: [:0]const u8 = g1_dequant_grid ++ "\n" ++
    \\const uint n = uint(ids[row]);
    \\if (n >= uint(w_shape[0])) {
    \\    *(device vec<bfloat, 4>*)(y + int64_t(row) * K + col) = vec<bfloat, 4>(0);
    \\    return;
    \\}
    \\
++ g1_dequant_body;
const g1_dequant_body: [:0]const u8 =
    \\const ushort l = ushort(thread_index_in_simdgroup);
    \\const int g = col >> 7;
    \\const uint pos = uint(col & 127);
    \\const uint sub16 = pos >> 4u;
    \\const uint q_in_16 = (pos >> 2u) & 3u;
    \\const uint q_in_g = pos >> 2u;
    \\const device uint* w_row = (const device uint*)(w + int64_t(n) * K_words);
    \\const uint meta_u16 = uint(((const device ushort*)(w_row + int64_t(G) * 24))[g]);
    \\const device uint* blk = w_row + int64_t(g) * 24;
    \\const ushort q16 = ((const device ushort*)blk)[q_in_g];
    \\const uchar l8 = ((const device uchar*)(blk + 16u))[q_in_g];
    \\const uint mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4u, sub16);
    \\const char4 q4 = fast6_g1_decode4(FAST6_G1_BOOK_I8 + ((meta_u16 & 15u) << 7u), q16, l8, (mask16 >> (q_in_16 * 4u)) & 15u);
    \\float4 v = float4(q4) * sc[n];
    \\v = fwht128_f32(v, l);
    \\v *= float4(
    \\    sm64_sign_f32(uint(col + 0)),
    \\    sm64_sign_f32(uint(col + 1)),
    \\    sm64_sign_f32(uint(col + 2)),
    \\    sm64_sign_f32(uint(col + 3)));
    \\*(device vec<bfloat, 4>*)(y + int64_t(row) * K + col) = vec<bfloat, 4>(
    \\    static_cast<bfloat>(v.x),
    \\    static_cast<bfloat>(v.y),
    \\    static_cast<bfloat>(v.z),
    \\    static_cast<bfloat>(v.w));
;

// Exact W6A16 FAST6-G1 shortlist rescoring for S candidate vocab rows (ids).
pub const G1_SCORE_SHORTLIST_SOURCE: [:0]const u8 =
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\// One flat candidate list per activation row. Scalar callers use grid.y = 1.
    \\const int S = ids_shape[0] / x_shape[0];
    \\const int row = int(threadgroup_position_in_grid.y);
    \\x += row * K;
    \\ids += row * S;
    \\y += row * S;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint lk = lane & 7u;
    \\const int idx = int(threadgroup_position_in_grid.x) * 16 + int(sg) * 4 + int(lane >> 3u);
    \\if (idx >= S) return;
    \\const int64_t n = int64_t(ids[idx]);
    \\if (n < 0 || n >= int64_t(N)) {
    \\  if (lk == 0u) y[idx] = static_cast<T>(0.0f);
    \\  return;
    \\}
    \\const device uint* w_row = (const device uint*)(w + n * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\float acc = 0.0f;
    \\for (int g = 0; g < G; g++) {
    \\  const uint meta_u16 = uint(meta_ptr[g]);
    \\  char4 q0, q1, q2, q3;
    \\  fast6_g1_decode16(w_row + int64_t(g) * 24, meta_u16, lk, q0, q1, q2, q3);
    \\  const int k_off = (g << 7) + int(lk) * 16;
    \\  const device T* xp = x + k_off;
    \\  acc += fast6_g1_dot16_a16(q0, q1, q2, q3, xp);
    \\}
    \\acc += simd_shuffle_xor(acc, 4);
    \\acc += simd_shuffle_xor(acc, 2);
    \\acc += simd_shuffle_xor(acc, 1);
    \\if (lk == 0u) {
    \\  y[idx] = static_cast<T>(acc * sc[n]);
    \\}
;

const floats = [_]custom.Dtype{ .bfloat16, .float16, .float32 };
const act = custom.ParamSpec{ .name = "T", .kind = .ct_dtype, .dtypes = &floats };
const y_out = [_]custom.OutputSlot{.{ .name = "y", .ty = .{ .param = "T" } }};
const weight = custom.InputSlot{ .name = "w", .ty = .{ .fixed = .int32 } };
const row_scale = custom.InputSlot{ .name = "sc", .ty = .{ .fixed = .float32 } };
const group_scale = custom.InputSlot{ .name = "sc", .ty = .{ .fixed = .float16 } };
const m_size = custom.InputSlot{ .name = "M_size", .ty = .{ .fixed = .int32 }, .scalar = true };
const gemv_y = [_]custom.OutputSlot{.{ .name = "y", .ty = .{ .param = "Y" } }};
fn gemvTypes(v: []const custom.CtVal) bool {
    return v[0].dtype == v[1].dtype or (v[0].dtype == .bfloat16 and v[1].dtype == .float32);
}
fn gemmF16Types(v: []const custom.CtVal) bool {
    return v[0].dtype == .float16 or gemvTypes(v);
}
const g1_gemv_params = [_]custom.ParamSpec{
    act,
    .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats },
    .{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
};
const activation = custom.InputSlot{ .name = "x", .ty = .{ .param = "T" } };
const quant_inputs = [_]custom.InputSlot{
    .{ .name = "xq", .ty = .{ .fixed = .int8 } },
    .{ .name = "xs", .ty = .{ .fixed = .float32 } },
    weight,
};

pub const g1_score_spec: custom.KernelSpec = .{
    .name = "sushi_fast6_g1_score_shortlist",
    .header = if (custom.is_codegen) G1_HEADER else "",
    // Direct Cooler launches discover x, w and ids shape bindings from the source.
    .source = G1_SCORE_SHORTLIST_SOURCE,
    .inputs = &.{ activation, weight, row_scale, .{ .name = "ids", .ty = .{ .param = "IT" } } },
    .outputs = &y_out,
    .params = &.{ act, .{ .name = "IT", .kind = .ct_dtype, .dtypes = &.{ .int32, .uint32 } } },
};

pub const metallib_specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_fast6_g1_greedy",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) greedy_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            weight,
            row_scale,
            .{ .name = "suppress", .ty = .{ .fixed = .bool_ } },
        },
        .outputs = &.{.{ .name = "pairs", .ty = .{ .fixed = .uint32 } }},
    },
    .{
        .name = "sushi_fast6_g1_greedy_multi",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) greedy_multi_source else "",
        .inputs = &.{
            .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
            weight,
            row_scale,
            .{ .name = "suppress", .ty = .{ .fixed = .bool_ } },
        },
        .outputs = &.{.{ .name = "pairs", .ty = .{ .fixed = .uint32 } }},
        .params = &.{.{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 2, 3, 4, 5, 6, 7, 8 } }},
    },
    .{
        .name = "sushi_fast6_g1_quant_a8",
        .header = if (custom.is_codegen) G1_QUANT_HEADER else "",
        .source = if (custom.is_codegen) G1_QUANT_A8_SOURCE else "",
        .inputs = &.{ activation, m_size, .{ .name = "RPAD_size", .ty = .{ .fixed = .int32 }, .scalar = true } },
        .outputs = &.{ .{ .name = "xq", .ty = .{ .fixed = .int8 } }, .{ .name = "xs", .ty = .{ .fixed = .float32 } } },
        .params = &.{ act, .{ .name = "ROTATED", .kind = .fc_int, .ints = &.{ 0, 1 }, .default_int = 0 } },
    },
    .{
        .name = "sushi_fast6_g1_sg8x8_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_SG8X8_HEADER else "",
        .source = if (custom.is_codegen) G1_SG8X8_W6A16_SOURCE else "",
        .inputs = &.{ .{ .name = "x", .ty = .{ .fixed = .bfloat16 } }, weight, row_scale },
        .outputs = &gemv_y,
        .params = &.{.{ .name = "Y", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
    },
    .{
        .name = "sushi_fast6_g1_sg8x8_f16_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_SG8X8_F16_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &.{
            act,
            .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats },
            .{ .name = "SPLITS", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "BN_TILES", .kind = .ct_int, .ints = &.{ 1, 2 } },
        },
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_smat_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_SMAT_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &.{ act, .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats } },
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_dequant_f16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_DEQUANT_F16_SOURCE else "",
        .inputs = &.{weight},
        .outputs = &.{.{ .name = "w16", .ty = .{ .fixed = .float16 } }},
    },
    .{
        .name = "sushi_fast6_g1_cast_x_f16",
        .header = "",
        .source = if (custom.is_codegen) G1_CAST_X_F16_SOURCE else "",
        .inputs = &.{activation},
        .outputs = &.{.{ .name = "x16", .ty = .{ .fixed = .float16 } }},
        .params = &.{.{ .name = "T", .kind = .ct_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
    },
    .{
        .name = "sushi_fast6_g1_gemm_f16",
        .header = "",
        .source = if (custom.is_codegen) G1_GEMM_F16_SOURCE else "",
        .inputs = &.{
            activation,
            .{ .name = "w16", .ty = .{ .fixed = .float16 } },
            row_scale,
        },
        .outputs = &gemv_y,
        .params = &.{ act, .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats } },
        .filter = gemmF16Types,
    },
    .{
        .name = "sushi_fast6_g1_gemm_f16_tile",
        .header = "",
        .source = if (custom.is_codegen) G1_GEMM_F16_TILE_SOURCE else "",
        .inputs = &.{
            activation,
            .{ .name = "w16", .ty = .{ .fixed = .float16 } },
            row_scale,
            .{ .name = "off", .ty = .{ .fixed = .int32 } },
        },
        .outputs = &gemv_y,
        .params = &.{ act, .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats } },
        .filter = gemmF16Types,
    },
    .{
        .name = "sushi_fast6_g1_gemv_bm1_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_GEMV_BM1_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &.{ act, .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats } },
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_gemv_bm1_nr2_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_GEMV_BM1_NR2_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &.{ act, .{ .name = "Y", .kind = .io_dtype, .dtypes = &floats } },
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_gemv_w6a16_splitk",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_GEMV_W6A16_SPLITK_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &g1_gemv_params,
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_gemv_w6a16",
        .header = if (custom.is_codegen) fast6_g1_tables.MSL_GEMV_HEADER else "",
        .source = if (custom.is_codegen) G1_GEMV_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, row_scale },
        .outputs = &gemv_y,
        .params = &g1_gemv_params,
        .filter = gemvTypes,
    },
    .{
        .name = "sushi_fast6_g1_w6a8_fallback",
        .header = if (custom.is_codegen) G1_HEADER else "",
        .source = if (custom.is_codegen) G1_W6A8_FALLBACK_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ row_scale, m_size }),
        .outputs = &y_out,
        .params = &.{act},
    },
    .{
        .name = "sushi_fast6_g1_regnax16",
        .nax = true,
        .header = if (custom.is_codegen) g1_regnax_header else "",
        .source = if (custom.is_codegen) G1_REGNAX16_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ row_scale, m_size }),
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "SPLITS", .kind = .fc_int, .ints = &.{ 1, 4, 8 }, .default_int = 1 } },
    },
    .{
        .name = "sushi_fast6_g1_regnax32",
        .nax = true,
        .header = if (custom.is_codegen) g1_regnax_header else "",
        .source = if (custom.is_codegen) G1_REGNAX32_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ row_scale, m_size }),
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "SPLITS", .kind = .fc_int, .ints = &.{ 1, 4, 8 }, .default_int = 1 } },
    },
    .{
        .name = "sushi_fast6_g1_tgnax",
        .nax = true,
        .header = if (custom.is_codegen) G1_NAX_HEADER else "",
        .source = if (custom.is_codegen) G1_TGNAX_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ row_scale, m_size }),
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "BM_TILE", .kind = .ct_int, .ints = &.{ 64, 128 } } },
    },
    .{
        .name = "sushi_fast6_g1_dequant_rows",
        .header = if (custom.is_codegen) G1_DEQUANT_HEADER else "",
        .source = if (custom.is_codegen) G1_DEQUANT_ROWS_SOURCE else "",
        .inputs = &.{ weight, row_scale, .{ .name = "r0", .ty = .{ .fixed = .int32 }, .scalar = true } },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_fast6_g1_gather",
        .header = if (custom.is_codegen) G1_DEQUANT_HEADER else "",
        .source = if (custom.is_codegen) g1_gather_source else "",
        .inputs = &.{ weight, row_scale, .{ .name = "ids", .ty = .{ .param = "IT" } } },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{.{ .name = "IT", .kind = .ct_dtype, .dtypes = &.{ .int32, .uint32 } }},
    },
    g1_score_spec,
    .{
        .name = "sushi_fast6_gemv_w6a16",
        .header = if (custom.is_codegen) FAST6_SWAR_HEADER else "",
        .source = if (custom.is_codegen) GEMV_W6A16_SOURCE else "",
        .inputs = &.{ activation, weight, group_scale },
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "BM_V", .kind = .ct_int, .ints = &.{ 1, 2, 3, 4 } } },
    },
    .{
        .name = "sushi_fast6_w6a8_fallback",
        .header = if (custom.is_codegen) FAST6_SWAR_HEADER else "",
        .source = if (custom.is_codegen) W6A8_FALLBACK_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ group_scale, m_size }),
        .outputs = &y_out,
        .params = &.{act},
    },
    .{
        .name = "sushi_fast6_nax_verify",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_VERIFY_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ group_scale, m_size }),
        .outputs = &y_out,
        .params = &.{act},
    },
    .{
        .name = "sushi_fast6_nax_prefill",
        .nax = true,
        .header = if (custom.is_codegen) NAX_HEADER else "",
        .source = if (custom.is_codegen) NAX_PREFILL_SOURCE else "",
        .inputs = &(quant_inputs ++ [_]custom.InputSlot{ group_scale, m_size }),
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "BM", .kind = .ct_int, .ints = &.{ 64, 128 } }, .{ .name = "ALIGNED_N", .kind = .fc_bool } },
    },
    .{
        .name = "sushi_fast6_dequant_rows",
        .header = if (custom.is_codegen) FAST6_DEQUANT_HEADER else "",
        .source = if (custom.is_codegen) DEQUANT_ROWS_SOURCE else "",
        .inputs = &.{ weight, group_scale, .{ .name = "r0", .ty = .{ .fixed = .int32 }, .scalar = true } },
        .outputs = &.{.{ .name = "y", .ty = .{ .fixed = .bfloat16 } }},
    },
    .{
        .name = "sushi_fast6_score_shortlist",
        .header = if (custom.is_codegen) FAST6_SWAR_HEADER else "",
        .source = if (custom.is_codegen) SCORE_SHORTLIST_SOURCE else "",
        .inputs = &.{ activation, weight, group_scale, .{ .name = "ids", .ty = .{ .param = "IT" } } },
        .outputs = &y_out,
        .params = &.{ act, .{ .name = "IT", .kind = .ct_dtype, .dtypes = &.{ .int32, .uint32 } } },
    },
};

// ── Cached MLX Metal Kernels ──

var gemv_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var w6a8_fallback_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_verify_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dequant_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var score_shortlist_kernel: ?mlx.mlx_fast_metal_kernel = null;

var g1_quant_a8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_sg8x8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_sg8x8_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_smat_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_dequant_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_cast_x_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemm_f16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemm_f16_tile_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_bm1_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_bm1_nr2_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_w6a16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gemv_w6a16_splitk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_w6a8_fallback_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_regnax16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_regnax32_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_tgnax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_gather_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_dequant_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g1_score_shortlist_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn applyKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    ins: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
    s: mlx.mlx_stream,
) !void {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    for (outs, 0..) |*o, i| {
        mlx.check(mlx.mlx_vector_array_get(o, ov, i)) catch |e| {
            for (outs[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
    }
}

fn isSupportedActDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn readShape(arr: mlx.mlx_array, buf: *[8]c_int) ![]const c_int {
    const sh = mlx.getShape(arr);
    if (sh.len > 8) return error.InvalidShape;
    @memcpy(buf[0..sh.len], sh);
    return buf[0..sh.len];
}

const WeightInfo = struct {
    n: c_int,
    k: c_int,
    k_words: c_int,
    is_g1: bool,
};

fn validateWeight(w: mlx.mlx_array, sc: mlx.mlx_array, expected_k: c_int) !WeightInfo {
    if (!isFast6(w) or sc.ctx == null) return error.InvalidFast6Weight;
    const sc_dt = mlx.mlx_array_dtype(sc);
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = try readShape(w, &wb);
    const ssh = try readShape(sc, &sb);
    if (wsh.len != 2) return error.InvalidFast6Shape;
    const n = wsh[0];
    const k_words = wsh[1];
    if (n <= 0 or k_words <= 0) return error.InvalidFast6Shape;

    if (sc_dt == .float32) {
        // FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`): `w: int32 [N, K_words]`, `sc: float32 [1, N]` (or `[N]`).
        const k_usize = fast6_g1_tables.kFromWords(@intCast(k_words)) orelse return error.InvalidFast6Shape;
        const k: c_int = std.math.cast(c_int, k_usize) orelse return error.Fast6ShapeOverflow;
        if (expected_k > 0 and k != expected_k) return error.Fast6KDimMismatch;
        const valid_sc = (ssh.len == 2 and ssh[0] == 1 and ssh[1] == n) or (ssh.len == 1 and ssh[0] == n);
        if (!valid_sc) return error.InvalidFast6ScaleShape;
        return .{ .n = n, .k = k, .k_words = k_words, .is_g1 = true };
    }
    if (sc_dt != .float16) return error.InvalidFast6ScaleDtype;
    if (ssh.len != 2) return error.InvalidFast6Shape;
    if (@mod(k_words, 24) != 0) return error.InvalidFast6Shape;
    const k: c_int = std.math.cast(c_int, @divExact(@as(i64, k_words), 3) * 16) orelse return error.Fast6ShapeOverflow;
    if (expected_k > 0 and k != expected_k) return error.Fast6KDimMismatch;
    const kg = @divExact(k, 64);
    if (ssh[0] != kg or ssh[1] != n) return error.InvalidFast6ScaleShape;
    return .{ .n = n, .k = k, .k_words = k_words, .is_g1 = false };
}

fn ensureContiguous(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

// ── Public API ──

const g1_regnax_max_rows = 64;

fn regSplits(batch: c_int, rows: c_int, k: c_int) c_int {
    if (batch != 1 or rows <= 8 or rows > g1_regnax_max_rows) return 1;
    if (rows > 32) return if (k >= 768) 4 else 1;
    return if (k >= 1536) 8 else if (k >= 768) 4 else 1;
}

/// Fused `H128` rotation + per-row `A_G1` INT8 quantization (`1` FP32 scale per row, 0 inner-K folds).
/// Accepts `[M, K]` or `[B, M, K]` in `bfloat16`/`float16`/`float32`, `K % 128 == 0`.
pub fn quantizeRowsG1(s: mlx.mlx_stream, x: mlx.mlx_array) !QuantizedActivation {
    return quantizeG1(s, x, false);
}

pub fn paddedRowsG1(rows: c_int) !c_int {
    const pad_unit: i64 = if (rows >= 128) 128 else if (rows > g1_regnax_max_rows) 64 else 32;
    return std.math.cast(c_int, @divTrunc(@as(i64, rows) + pad_unit - 1, pad_unit) * pad_unit) orelse return error.ShapeOverflow;
}

fn quantizeG1(s: mlx.mlx_stream, x: mlx.mlx_array, rotated: bool) !QuantizedActivation {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len != 2 and xsh.len != 3) return error.InvalidShape;
    const batch: c_int = if (xsh.len == 2) 1 else xsh[0];
    const rows: c_int = if (xsh.len == 2) xsh[0] else xsh[1];
    const k: c_int = xsh[xsh.len - 1];
    if (batch <= 0 or rows <= 0 or k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    const rpad = try paddedRowsG1(rows);

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xc, &[_]c_int{ batch, rows, k }, 3, s));

    const m_arr = try mlx.newInt(rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const rpad_arr = try mlx.newInt(rpad);
    defer _ = mlx.mlx_array_free(rpad_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROTATED", @intFromBool(rotated)));
    const mk = try makeKernel(&g1_quant_a8_kernel, "sushi_fast6_g1_quant_a8", &.{ "x", "M_size", "RPAD_size" }, &.{ "xq", "xs" }, G1_QUANT_A8_SOURCE, G1_QUANT_HEADER);
    var outs = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ x3, m_arr, rpad_arr }, &outs, s);
    return .{ .xq = outs[0], .xs = outs[1], .batch = batch, .rows = rows, .rpad = rpad, .k = k };
}

var greedy_kernel: ?mlx.mlx_fast_metal_kernel = null;
var greedy_multi_kernel: ?mlx.mlx_fast_metal_kernel = null;
var greedy_pick_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn greedyMultiRows(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array, tiles: c_int) !mlx.mlx_array {
    if (@mod(mlx.getShape(w)[0], 8) != 0) return error.InvalidShape;
    const rotated = try rotateA16Rows(s, x);
    defer _ = mlx.mlx_array_free(rotated);
    const rows = mlx.getShape(rotated)[0];
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const mask = if (suppress) |m| blk: {
        const shape = mlx.getShape(m);
        if (mlx.mlx_array_dtype(m) != .bool_ or shape.len != 1 or shape[0] != mlx.getShape(w)[0]) return error.InvalidShape;
        break :blk try ensureContiguous(s, m);
    } else try mlx.newData(&[_]bool{false}, &.{1}, .bool_);
    defer _ = mlx.mlx_array_free(mask);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, tiles, 2 }, 3, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", rows));
    const mk = try makeKernel(&greedy_multi_kernel, "sushi_fast6_g1_greedy_multi", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_multi_source, fast6_g1_tables.MSL_GEMV_HEADER);
    var pairs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ rotated, wc, scc, mask }, &pairs, s);
    defer _ = mlx.mlx_array_free(pairs[0]);

    const pick = try makeKernel(&greedy_pick_kernel, "sushi_dense_pick", &.{"pairs"}, &.{"ids"}, greedy_pick_source, "");
    const reduce = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(reduce);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(reduce, &[_]c_int{rows}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(reduce, 256, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(reduce, 256, 1, 1));
    var ids = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(pick, reduce, &pairs, &ids, s);
    return ids[0];
}

pub fn greedyArgmax(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, suppress: ?mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, try fast8_dense.greedyWidth(x));
    if (!wi.is_g1 or (wi.n != 262144 and wi.n != 131072)) return error.InvalidShape;
    const rows = mlx.getShape(x)[0];
    if (rows >= 2) {
        return greedyMultiRows(s, x, w, sc, suppress, @divExact(wi.n, 8));
    }
    const mk = try makeKernel(&greedy_kernel, "sushi_fast6_g1_greedy", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_source, fast6_g1_tables.MSL_GEMV_HEADER);
    return fast8_dense.greedyRows(s, mk, x, w, sc, suppress, @divExact(wi.n, 8));
}

/// Pre-warms `sushi_fast6_g1_greedy`, `sushi_fast6_g1_greedy_multi` (`BM_V = 2..8`), and `sushi_dense_pick`
/// on a tiny dummy weight so greedy decode and verifyPlain rounds incur zero late PSO compilations after sealing.
pub fn warmGreedyHead(s: mlx.mlx_stream) !void {
    const k_words = comptime fast6_g1_tables.wordsForK(128);
    const z_w: [8 * k_words]i32 = @splat(0);
    const z_sc: [8]f32 = @splat(0);
    const z_x: [8 * 128]u16 = @splat(0);
    const dw = try mlx.newData(&z_w, &.{ 8, @intCast(k_words) }, .int32);
    defer _ = mlx.mlx_array_free(dw);
    const dsc = try mlx.newData(&z_sc, &.{ 1, 8 }, .float32);
    defer _ = mlx.mlx_array_free(dsc);
    const mk = try makeKernel(&greedy_kernel, "sushi_fast6_g1_greedy", &.{ "x", "w", "sc", "suppress" }, &.{"pairs"}, greedy_source, fast6_g1_tables.MSL_GEMV_HEADER);
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |rows| {
        const x = try mlx.newData(&z_x, &.{ rows, 128 }, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids = if (rows == 1)
            try fast8_dense.greedyRows(s, mk, x, dw, dsc, null, 1)
        else
            try greedyMultiRows(s, x, dw, dsc, null, 1);
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_array_eval(ids));
    }
}

const g1_dequant_min_m: c_int = 512;
const g1_dequant_max_w16_bytes: u64 = 128 * 1024 * 1024;
const g1_cast_max_x16_bytes: u64 = 64 * 1024 * 1024;

fn nTileChunkForW16(n: c_int, k: c_int) c_int {
    const row_bytes = @as(u64, @intCast(k)) * 2;
    if (@as(u64, @intCast(n)) * row_bytes <= g1_dequant_max_w16_bytes) return n;
    return @intCast(@divFloor(g1_dequant_max_w16_bytes, row_bytes) & ~@as(u64, 63));
}

fn dequantG1W16(
    s: mlx.mlx_stream,
    wc: mlx.mlx_array,
    wi: WeightInfo,
) !mlx.mlx_array {
    const groups: i64 = @divExact(@as(i64, wi.k), 128);
    const grid_x: c_int = std.math.cast(c_int, groups * 16) orelse return error.ShapeOverflow;
    const grid_y: c_int = wi.n;
    const tg_x: c_int = if (@rem(grid_x, 128) == 0) 128 else 64;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ wi.n, wi.k }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    const mk = try makeKernel(&g1_dequant_f16_kernel, "sushi_fast6_g1_dequant_f16", &.{"w"}, &.{"w16"}, G1_DEQUANT_F16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{wc}, &outs, s);
    return outs[0];
}

fn castXF16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    rows: c_int,
    k: c_int,
) !mlx.mlx_array {
    const grid_x: c_int = std.math.cast(c_int, @divExact(@as(i64, k), 8)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, k }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const mk = try makeKernel(&g1_cast_x_f16_kernel, "sushi_fast6_g1_cast_x_f16", &.{"x"}, &.{"x16"}, G1_CAST_X_F16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{x_2d}, &outs, s);
    return outs[0];
}

fn gemmG1W16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w16: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const mk = try makeKernel(&g1_gemm_f16_kernel, "sushi_fast6_g1_gemm_f16", &.{ "x", "w16", "sc" }, &.{"y"}, G1_GEMM_F16_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, w16, scc }, &outs, s);
    return outs[0];
}

fn gemmG1W16Tile(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w16: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
    n0: c_int,
    ld: c_int,
    into: mlx.mlx_array,
) !mlx.mlx_array {
    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, ld }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));
    const off_data = [_]i32{ n0, ld };
    const off_arr = try mlx.newData(&off_data, &[_]c_int{2}, .int32);
    defer _ = mlx.mlx_array_free(off_arr);
    const mk = try makeKernel(&g1_gemm_f16_tile_kernel, "sushi_fast6_g1_gemm_f16_tile", &.{ "x", "w16", "sc", "off" }, &.{"y"}, G1_GEMM_F16_TILE_SOURCE, "");
    const iv = mlx.mlx_vector_array_new_data(&.{ x_2d, w16, scc, off_arr }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.kernelApplyInto(&ov, mk, iv, cfg, s, into) orelse return error.TensorUnsupported);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Pre-warm both `f16` and `bf16` input variants of `sushi_fast6_g1_gemm_f16_tile` on non-NAX
/// so large N-tiled prefill projections never trigger a late pipeline compile inside a request.
pub fn warmNonNaxGemmTile(s: mlx.mlx_stream) !void {
    if (!mlx.engine.isStream(s)) return;
    const api = @import("tensor/api.zig");
    const wi: WeightInfo = .{ .n = 64, .k = 128, .k_words = 26, .is_g1 = true };
    const w16 = try api.zeros(&.{ 64, 128 }, .float16);
    defer api.free(w16);
    const sc = try api.zeros(&.{64}, .float32);
    defer api.free(sc);
    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |in_dt| {
        const x = try api.zeros(&.{ 1, 128 }, in_dt);
        defer api.free(x);
        const y = try gemmG1W16Tile(s, x, w16, sc, wi, 1, .bfloat16, 0, 64, .{});
        defer api.free(y);
        try api.evalAll(&.{y});
    }
}

fn sliceG1Scales(s: mlx.mlx_stream, sc: mlx.mlx_array, n0: c_int, end: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_array_ndim(sc) == 2) {
        try mlx.check(mlx.mlx_slice(&out, sc, &.{ 0, n0 }, 2, &.{ 1, end }, 2, &.{ 1, 1 }, 2, s));
    } else {
        try mlx.check(mlx.mlx_slice(&out, sc, &.{n0}, 1, &.{end}, 1, &.{1}, 1, s));
    }
    return out;
}

fn tiledG1W16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    wc: mlx.mlx_array,
    scc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
    chunk: c_int,
) !mlx.mlx_array {
    const cooler = mlx.engine.isStream(s);
    defer if (cooler) mlx.engine.trimFreeAbove(256 << 20);
    const in_dtype = mlx.mlx_array_dtype(x_2d);
    const x16_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.k)) * 2;
    const cast = in_dtype != .float16 and x16_bytes <= g1_cast_max_x16_bytes;
    const act_in = if (cast) try castXF16(s, x_2d, rows, wi.k) else x_2d;
    defer if (cast) {
        _ = mlx.mlx_array_free(act_in);
    };

    const parts = if (cooler) mlx.mlx_vector_array{} else mlx.mlx_vector_array_new();
    defer if (!cooler) {
        _ = mlx.mlx_vector_array_free(parts);
    };
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    var n0: c_int = 0;
    while (n0 < wi.n) {
        var tile = wi;
        tile.n = @min(chunk, wi.n - n0);
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_slice(&w, wc, &.{ n0, 0 }, 2, &.{ n0 + tile.n, wi.k_words }, 2, &.{ 1, 1 }, 2, s));
        const w16 = try dequantG1W16(s, w, tile);
        defer _ = mlx.mlx_array_free(w16);
        if (cooler) {
            const out = try gemmG1W16Tile(s, act_in, w16, scc, tile, rows, out_dtype, n0, wi.n, y);
            _ = mlx.mlx_array_free(y);
            y = out;
        } else {
            const sc_slice = try sliceG1Scales(s, scc, n0, n0 + tile.n);
            defer _ = mlx.mlx_array_free(sc_slice);
            const out = try gemmG1W16(s, act_in, w16, sc_slice, tile, rows, out_dtype);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            try mlx.check(mlx.mlx_vector_array_append_value(parts, out));
        }
        n0 += tile.n;
    }
    if (!cooler) {
        try mlx.check(mlx.mlx_concatenate_axis(&y, parts, 1, s));
        try mlx.check(mlx.mlx_array_eval(y));
    }
    return y;
}

fn smatG1W6A16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const w16_bytes: u64 = @as(u64, @intCast(wi.n)) * @as(u64, @intCast(wi.k)) * 2;
    if (!nax_gate.verifyQmmNaxAvailable() and rows >= g1_dequant_min_m) {
        if (w16_bytes <= g1_dequant_max_w16_bytes) {
            defer if (w16_bytes >= 32 * 1024 * 1024 and mlx.engine.isStream(s)) mlx.engine.trimFreeAbove(256 << 20);
            const w16 = try dequantG1W16(s, wc, wi);
            defer _ = mlx.mlx_array_free(w16);
            const in_dtype = mlx.mlx_array_dtype(x_2d);
            const x16_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.k)) * 2;
            if (in_dtype != .float16 and x16_bytes <= g1_cast_max_x16_bytes) {
                const x16 = try castXF16(s, x_2d, rows, wi.k);
                defer _ = mlx.mlx_array_free(x16);
                return gemmG1W16(s, x16, w16, scc, wi, rows, out_dtype);
            }
            return gemmG1W16(s, x_2d, w16, scc, wi, rows, out_dtype);
        }
        const chunk = nTileChunkForW16(wi.n, wi.k);
        if (chunk >= 64) {
            const elem_bytes: u64 = if (out_dtype == .float32) 4 else 2;
            const out_bytes: u64 = @as(u64, @intCast(rows)) * @as(u64, @intCast(wi.n)) * elem_bytes;
            if (mlx.engine.isStream(s) or out_bytes <= g1_dequant_max_w16_bytes) {
                return tiledG1W16(s, x_2d, wc, scc, wi, rows, out_dtype, chunk);
            }
        }
    }

    const threads: c_int = 256;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + 127, 128)) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x_2d)));

    const mk = try makeKernel(&g1_smat_w6a16_kernel, "sushi_fast6_g1_smat_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SMAT_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, wc, scc }, &outs, s);
    return outs[0];
}

fn gemvG1W6A16(
    s: mlx.mlx_stream,
    x_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    // Eight SIMD groups each need a first K=64 slice. The tile has no N tail.
    // On NAX, small/medium N (<= 4096) for M=1..3 stays on split-K so 4 SGs share K
    // with 2x more TGs and TG-staged LUT gathers; large N (>= 5632) keeps the BW-SAT paths.
    const nax = nax_gate.verifyQmmNaxAvailable();
    const sg8x8_min_m = 2;
    const input_dtype = mlx.mlx_array_dtype(x_2d);
    const splitk_n_limit: c_int = if (nax and rows <= 3) 4096 else 1024;
    const use_splitk = wi.n <= splitk_n_limit;
    const use_sg8x8 = input_dtype == .bfloat16 and rows >= sg8x8_min_m and rows <= 8 and
        wi.k >= 8 * 64 and !use_splitk and @mod(wi.n, 8) == 0 and nax;
    const use_sg8x8_f16 = !nax and rows >= 2 and rows <= 8 and wi.k >= 4 * 64;
    const sg8x8_f16_bn_tiles: c_int = if (wi.n >= 4096) 2 else 1;
    const sg8x8_f16_splits: c_int = if (wi.n <= 2048 and wi.k >= 8 * 64) 8 else 4;
    const bm_v: c_int = @min(rows, 8);
    const use_bm1_w6a16 = !nax and rows == 1 and !use_splitk;
    const use_bm1_nr2 = use_bm1_w6a16 and wi.n >= 12288;
    const threads: c_int = if (use_sg8x8) 8 * 32 else if (use_sg8x8_f16) sg8x8_f16_splits * 32 else if (use_bm1_w6a16) 256 else 128;

    // Both G1 GEMV kernels omit the tail path for BM_V <= 7, so these tiles must be exact.
    const rows_per_tg: i64 = if (use_sg8x8) 8 else if (use_sg8x8_f16) @as(i64, sg8x8_f16_bn_tiles) * 8 else if (use_bm1_nr2) 16 else if (use_splitk) 4 else 8;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + rows_per_tg - 1, rows_per_tg) * threads) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, bm_v) - 1, @as(i64, bm_v))) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    if (use_sg8x8_f16) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLITS", sg8x8_f16_splits));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN_TILES", sg8x8_f16_bn_tiles));
    } else if (use_bm1_w6a16) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
    } else if (!use_sg8x8) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", input_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", bm_v));
    }

    const mk = if (use_sg8x8)
        try makeKernel(&g1_sg8x8_kernel, "sushi_fast6_g1_sg8x8_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SG8X8_W6A16_SOURCE, fast6_g1_tables.MSL_SG8X8_HEADER)
    else if (use_sg8x8_f16)
        try makeKernel(&g1_sg8x8_f16_kernel, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SG8X8_F16_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER)
    else if (use_bm1_nr2)
        try makeKernel(&g1_gemv_bm1_nr2_w6a16_kernel, "sushi_fast6_g1_gemv_bm1_nr2_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_BM1_NR2_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER)
    else if (use_bm1_w6a16)
        try makeKernel(&g1_gemv_bm1_w6a16_kernel, "sushi_fast6_g1_gemv_bm1_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_BM1_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER)
    else if (use_splitk)
        try makeKernel(&g1_gemv_w6a16_splitk_kernel, "sushi_fast6_g1_gemv_w6a16_splitk", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_W6A16_SPLITK_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER)
    else
        try makeKernel(&g1_gemv_w6a16_kernel, "sushi_fast6_g1_gemv_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_GEMV_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_2d, wc, scc }, &outs, s);
    return outs[0];
}

fn gemvW6A16(
    s: mlx.mlx_stream,
    x_rot_2d: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    wi: WeightInfo,
    rows: c_int,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const bm_v: c_int = if (rows <= 4) rows else 4;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 3, 4) * 128) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, bm_v) - 1, @as(i64, bm_v))) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, wi.n }, 2, out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_V", bm_v));

    const mk = try makeKernel(&gemv_w6a16_kernel, "sushi_fast6_gemv_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, GEMV_W6A16_SOURCE, FAST6_SWAR_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot_2d, wc, scc }, &outs, s);
    return outs[0];
}

/// W6A8 projection on an already-quantized `QuantizedActivation` (`xq`, `xs`).
/// Returns `[rows, N]` when `qa.batch == 1` or `[batch, rows, N]` when `qa.batch > 1`, in `out_dtype`.
pub fn linearPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (!isSupportedActDtype(out_dtype)) return error.UnsupportedDtype;
    if (qa.batch <= 0 or qa.rows <= 0 or qa.rpad < qa.rows or qa.k <= 0 or @mod(qa.k, 128) != 0) {
        return error.InvalidQuantizedActivation;
    }
    const wi = try validateWeight(w, sc, qa.k);
    const scale_shape = [_]c_int{ qa.batch, qa.rpad, @divExact(qa.k, 128) };
    if (!std.mem.eql(c_int, mlx.getShape(qa.xq), &.{ qa.batch, qa.rpad, qa.k }) or
        !std.mem.eql(c_int, mlx.getShape(qa.xs), if (wi.is_g1) scale_shape[0..2] else &scale_shape) or
        mlx.mlx_array_dtype(qa.xq) != .int8 or mlx.mlx_array_dtype(qa.xs) != .float32)
        return error.InvalidQuantizedActivation;

    const nax = nax_gate.verifyQmmNaxAvailable();
    if (nax) {
        // NAX reads full row tiles even when the output stores are masked.
        const tile: i64 = if (wi.is_g1) 32 else 16;
        if (qa.rpad < @divTrunc(@as(i64, qa.rows) + tile - 1, tile) * tile) return error.InvalidQuantizedActivation;
    }

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);

    var out_shape_buf: [3]c_int = .{ qa.batch, qa.rows, wi.n };
    const out_shape: []const c_int = if (qa.batch == 1) out_shape_buf[1..3] else out_shape_buf[0..3];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dtype));

    if (wi.is_g1) {
        if (!nax) {
            const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 15, 16) * 128) orelse return error.ShapeOverflow;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, qa.rows, qa.batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

            const mk = try makeKernel(&g1_w6a8_fallback_kernel, "sushi_fast6_g1_w6a8_fallback", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_W6A8_FALLBACK_SOURCE, G1_HEADER);
            var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
            try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
            return outs[0];
        }

        if (qa.rows <= g1_regnax_max_rows) {
            const bm: c_int = if (qa.rows <= 16) 16 else 32;
            const splits = regSplits(qa.batch, qa.rows, wi.k);
            const threads = splits * 32;
            const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 15, 16) * threads) orelse return error.ShapeOverflow;
            const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + bm - 1, bm)) orelse return error.ShapeOverflow;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLITS", splits));

            const mk = if (bm == 16)
                try makeKernel(&g1_regnax16_kernel, "sushi_fast6_g1_regnax16", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_REGNAX16_SOURCE, g1_regnax_header)
            else
                try makeKernel(&g1_regnax32_kernel, "sushi_fast6_g1_regnax32", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_REGNAX32_SOURCE, g1_regnax_header);
            var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
            try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
            return outs[0];
        }

        // Compact-TG Staged Metal 4 NAX prefill (`tgnax64` / `tgnax128`, 6,144 B TG <= 8 KiB, 0 spills, 0 inner K folds).
        const use_128 = qa.rows >= 128 and @mod(qa.rpad, 128) == 0;
        if (@mod(qa.rpad, 64) != 0) return error.InvalidQuantizedActivation;
        const bm_tile: c_int = if (use_128) 128 else 64;
        const tg_threads: c_int = if (use_128) 256 else 128;
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + @as(i64, bm_tile) - 1, @as(i64, bm_tile))) orelse return error.ShapeOverflow;

        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_TILE", bm_tile));

        const mk = try makeKernel(&g1_tgnax_kernel, "sushi_fast6_g1_tgnax", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, G1_TGNAX_SOURCE, G1_NAX_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    if (!nax) {
        // Clean SIMD W6A8 fallback when NAX is unavailable.
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 3, 4) * 128) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, qa.rows, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

        const mk = try makeKernel(&w6a8_fallback_kernel, "sushi_fast6_w6a8_fallback", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, W6A8_FALLBACK_SOURCE, FAST6_SWAR_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    if (qa.rows <= 64 and @mod(wi.n, 32) == 0) {
        // Double-buffered Metal 4 NAX verify kernel (`BM=16, BN=128, BK=64`, 4 SGs).
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 127, 128) * 128) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + 15, 16)) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));

        const mk = try makeKernel(&nax_verify_kernel, "sushi_fast6_nax_verify", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_VERIFY_SOURCE, NAX_HEADER);
        var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
        return outs[0];
    }

    // High-throughput double-buffered Metal 4 NAX prefill kernel (`BM=64/128, BN=64, BK=128`).
    const use_128 = qa.rows >= 128;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * @as(i64, tg_threads)) orelse return error.ShapeOverflow;
    const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + @as(i64, bm) - 1, @as(i64, bm))) orelse return error.ShapeOverflow;
    const aligned_n = @mod(wi.n, 64) == 0;

    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&nax_prefill_kernel, "sushi_fast6_nax_prefill", &.{ "xq", "xs", "w", "sc", "M_size" }, &.{"y"}, NAX_PREFILL_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, wc, scc, m_arr }, &outs, s);
    return outs[0];
}

fn reshapeToLeading(s: mlx.mlx_stream, y2d: mlx.mlx_array, xsh: []const c_int, n: c_int) !mlx.mlx_array {
    if (xsh.len == 2) return y2d;
    defer _ = mlx.mlx_array_free(y2d);
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

/// Dense FAST6 linear projection: accepts arbitrary leading dims `[..., M, K]`,
/// returns `[..., M, N]` in `x`'s dtype.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearImpl(s, x, w, sc, false, null);
}

/// BF16 inputs keep their native rotated storage. Accumulate and store logits in FP32.
pub fn linearF32Out(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearImpl(s, x, w, sc, false, .float32);
}

/// FAST6-G1 projection of H128-rotated rows. For A8, quantization uses the
/// supplied precision (the fused path keeps the rotation in f32).
pub fn linearRotated(s: mlx.mlx_stream, x_rot: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    return linearImpl(s, x_rot, w, sc, true, null);
}

fn linearImpl(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, rotated: bool, output: ?mlx.mlx_dtype) !mlx.mlx_array {
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0) return error.InvalidShape;
    const wi = try validateWeight(w, sc, k);
    if ((rotated or output != null) and !wi.is_g1) return error.InvalidFast6Weight;

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    const small_m_limit: c_int = if (wi.is_g1) 8 else 4;
    if (rows <= small_m_limit or !nax_gate.verifyQmmNaxAvailable()) {
        var promoted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(promoted);
        const promote = output != null and dt == .float16;
        if (promote) try mlx.check(mlx.mlx_astype(&promoted, x2, .float32, s));
        const x_rot = if (rotated) x2 else try rotateA16Rows(s, if (promote) promoted else x2);
        defer if (!rotated) {
            _ = mlx.mlx_array_free(x_rot);
        };
        const y2 = if (wi.is_g1)
            (if (rows > 8)
                try smatG1W6A16(s, x_rot, w, sc, wi, rows, output orelse dt)
            else
                try gemvG1W6A16(s, x_rot, w, sc, wi, rows, output orelse dt))
        else
            try gemvW6A16(s, x_rot, w, sc, wi, rows, output orelse dt);
        return try reshapeToLeading(s, y2, xsh, wi.n);
    }

    const qa = if (wi.is_g1) try quantizeG1(s, x2, rotated) else try quantizeRows(s, x2, false);
    defer qa.deinit();
    const y2 = try linearPreQuant(s, qa, w, sc, output orelse dt);
    return try reshapeToLeading(s, y2, xsh, wi.n);
}

/// Shared-input FAST6 projections: rotates (`M <= 4` or non-NAX) or quantizes (`M >= 5` and NAX)
/// `x` ONCE and projects all siblings `(ws[i], scs[i])` into `outs[i]`.
pub fn linearShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    ws: []const mlx.mlx_array,
    scs: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !void {
    if (ws.len != scs.len or outs.len < ws.len) return error.InvalidSharedArgs;
    if (ws.len == 0) return;
    if (x.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 128) != 0) return error.InvalidShape;

    // Validate all weights before allocating any outputs.
    var any_g1 = false;
    var any_v1 = false;
    for (ws, scs) |w, sc| {
        const wi = try validateWeight(w, sc, k);
        if (wi.is_g1) any_g1 = true else any_v1 = true;
    }

    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return error.InvalidShape;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ rows, k }, 2, s));

    @memset(outs[0..ws.len], .{});
    errdefer for (outs[0..ws.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };

    const small_m_limit: c_int = if (any_g1 and !any_v1) 8 else 4;
    if (rows <= small_m_limit or !nax_gate.verifyQmmNaxAvailable()) {
        const x_rot = try rotateA16Rows(s, x2);
        defer _ = mlx.mlx_array_free(x_rot);
        for (ws, scs, 0..) |w, sc, i| {
            const wi = try validateWeight(w, sc, k);
            const y2 = if (wi.is_g1)
                (if (rows > 8)
                    try smatG1W6A16(s, x_rot, w, sc, wi, rows, dt)
                else
                    try gemvG1W6A16(s, x_rot, w, sc, wi, rows, dt))
            else
                try gemvW6A16(s, x_rot, w, sc, wi, rows, dt);
            outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
        }
        return;
    }

    const qa_g1: ?QuantizedActivation = if (any_g1) try quantizeRowsG1(s, x2) else null;
    defer if (qa_g1) |qa| qa.deinit();
    const qa_v1: ?QuantizedActivation = if (any_v1) try quantizeRows(s, x2, false) else null;
    defer if (qa_v1) |qa| qa.deinit();
    for (ws, scs, 0..) |w, sc, i| {
        const wi = try validateWeight(w, sc, k);
        const qa = if (wi.is_g1) qa_g1.? else qa_v1.?;
        const y2 = try linearPreQuant(s, qa, w, sc, dt);
        outs[i] = try reshapeToLeading(s, y2, xsh, wi.n);
    }
}

/// Dequantizes rows `[r0, r1)` of a 2D `FAST6` weight (`w: int32 [N, K*3/16]`, `sc: float16 [K/64, N]`)
/// via `H128^-1(decode_pwl64(w) * scales)` into contiguous `bfloat16 [r1 - r0, K]`.
/// Used once at load time by MTP draft rerank to build the 3-bit coarse `lm_head` shortlist table.
pub fn dequantizeChunk(
    s: mlx.mlx_stream,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    r0: c_int,
    r1: c_int,
) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (r0 < 0 or r1 <= r0 or r1 > wi.n) return error.InvalidRowRange;
    const n_rows = r1 - r0;

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);

    const r0_arr = try mlx.newInt(r0);
    defer _ = mlx.mlx_array_free(r0_arr);

    const gx: c_int = @divExact(wi.k, 4);
    const tg_x: c_int = @min(gx, 256);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ n_rows, wi.k }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, n_rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));

    const mk = if (wi.is_g1)
        try makeKernel(&g1_dequant_rows_kernel, "sushi_fast6_g1_dequant_rows", &.{ "w", "sc", "r0" }, &.{"y"}, G1_DEQUANT_ROWS_SOURCE, G1_DEQUANT_HEADER)
    else
        try makeKernel(&dequant_rows_kernel, "sushi_fast6_dequant_rows", &.{ "w", "sc", "r0" }, &.{"y"}, DEQUANT_ROWS_SOURCE, FAST6_DEQUANT_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ wc, scc, r0_arr }, &outs, s);
    return outs[0];
}

/// Gather signed inverse-H128 embeddings into ids.shape ++ [K]. Invalid IDs yield zeros.
pub fn gatherDequantRows(s: mlx.mlx_stream, ids: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    const wi = try validateWeight(w, sc, 0);
    if (!wi.is_g1) return error.InvalidFast6Weight;
    if (ids.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(ids);
    if (dt != .int32 and dt != .uint32) return error.InvalidIdsDtype;
    var buf: [8]c_int = undefined;
    const shape = try readShape(ids, &buf);
    if (shape.len != 1 and shape.len != 2) return error.InvalidShape;
    const rows = std.math.cast(c_int, mlx.mlx_array_size(ids)) orelse return error.ShapeOverflow;
    if (rows <= 0) return error.InvalidShape;
    buf[shape.len] = wi.k;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &buf, shape.len + 1, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(wi.k, 4), rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "IT", dt));
    const mk = try makeKernel(&g1_gather_kernel, "sushi_fast6_g1_gather", &.{ "w", "sc", "ids" }, &.{"y"}, g1_gather_source, G1_DEQUANT_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ w, sc, ids }, &outs, s);
    return outs[0];
}

/// Exact W6A16 `FAST6` shortlist rescoring for `S` candidate vocab rows (`ids`).
/// Accepts `x` (`[1, K]` or `[1, 1, K]`, BF16/FP16/FP32) and `ids` (`[S]` or `[1, S]`, uint32/int32).
/// Rotates `x` once via `rotateA16Rows` and returns scores in `x`'s dtype with shape `x.shape[..-1] ++ [S]`.
pub fn scoreShortlist(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    ids: mlx.mlx_array,
) !mlx.mlx_array {
    if (x.ctx == null or ids.ctx == null) return error.InvalidInput;
    const dt = mlx.mlx_array_dtype(x);
    if (!isSupportedActDtype(dt)) return error.UnsupportedDtype;
    const id_dt = mlx.mlx_array_dtype(ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;

    var xb: [8]c_int = undefined;
    const xsh = try readShape(x, &xb);
    if (xsh.len < 2) return error.InvalidShape;
    const k = xsh[xsh.len - 1];
    const wi = try validateWeight(w, sc, k);
    const total_rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (total_rows != 1) return error.InvalidShape;

    const s_usize = mlx.mlx_array_size(ids);
    if (s_usize == 0) return error.InvalidShape;
    const s_len: c_int = std.math.cast(c_int, s_usize) orelse return error.ShapeOverflow;

    const xc = try ensureContiguous(s, x);
    defer _ = mlx.mlx_array_free(xc);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, xc, &[_]c_int{ 1, k }, 2, s));

    const x_rot = try rotateA16Rows(s, x2);
    defer _ = mlx.mlx_array_free(x_rot);

    const wc = try ensureContiguous(s, w);
    defer _ = mlx.mlx_array_free(wc);
    const scc = try ensureContiguous(s, sc);
    defer _ = mlx.mlx_array_free(scc);
    const idsc = try ensureContiguous(s, ids);
    defer _ = mlx.mlx_array_free(idsc);
    var ids1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids1);
    try mlx.check(mlx.mlx_reshape(&ids1, idsc, &[_]c_int{s_len}, 1, s));

    const rows_per_tg: i64 = if (wi.is_g1) 16 else 4;
    const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, s_len) + rows_per_tg - 1, rows_per_tg) * 128) orelse return error.ShapeOverflow;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{s_len}, 1, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "IT", id_dt));

    const mk = if (wi.is_g1)
        try makeKernel(&g1_score_shortlist_kernel, "sushi_fast6_g1_score_shortlist", &.{ "x", "w", "sc", "ids" }, &.{"y"}, G1_SCORE_SHORTLIST_SOURCE, G1_HEADER)
    else
        try makeKernel(&score_shortlist_kernel, "sushi_fast6_score_shortlist", &.{ "x", "w", "sc", "ids" }, &.{"y"}, SCORE_SHORTLIST_SOURCE, FAST6_SWAR_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ x_rot, wc, scc, ids1 }, &outs, s);
    const y1d = outs[0];
    defer _ = mlx.mlx_array_free(y1d);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]);
    out_shape[xsh.len - 1] = s_len;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y1d, out_shape[0..xsh.len].ptr, xsh.len, s));
    return out;
}

// ── Unit Tests & CPU Reference Oracle ──

fn cpuSm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn cpuFwht128Inplace(buf: []f32) void {
    std.debug.assert(buf.len == 128);
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var j: usize = 0;
        while (j < 128) : (j += stride << 1) {
            for (0..stride) |i| {
                const a = buf[j + i];
                const b = buf[j + i + stride];
                buf[j + i] = a + b;
                buf[j + i + stride] = a - b;
            }
        }
    }
    const norm: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= norm;
}

fn cpuRotateRow(src: []const f32, dst: []f32) void {
    std.debug.assert(src.len == dst.len and src.len % 128 == 0);
    for (0..src.len) |k| {
        dst[k] = src[k] * cpuSm64Sign(k);
    }
    var blk: usize = 0;
    while (blk < src.len) : (blk += 128) {
        cpuFwht128Inplace(dst[blk .. blk + 128]);
    }
}

fn cpuRint(x: f32) f32 {
    return @round(x - @rem(x, 2.0)) + blk: {
        const rem2 = @rem(x, 2.0);
        if (rem2 == 0.5 or rem2 == -0.5) break :blk 0.0;
        if (rem2 == 1.5) break :blk 2.0;
        if (rem2 == -1.5) break :blk -2.0;
        break :blk @round(rem2);
    };
}

fn cpuQuantizeRow(rot: []const f32, xq: []i8, xs: []f32) void {
    const k = rot.len;
    const kg = k / 128;
    for (0..kg) |g| {
        const slice = rot[g * 128 .. (g + 1) * 128];
        var amax: f32 = 0.0;
        for (slice) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        xs[g] = scale;
        for (0..128) |i| {
            if (amax > 0.0) {
                const qf = std.math.clamp(cpuRint(slice[i] / scale), -127.0, 127.0);
                xq[g * 128 + i] = @intFromFloat(qf);
            } else {
                xq[g * 128 + i] = 0;
            }
        }
    }
}

fn cpuDecodeFast6U6(u6_code: u8) i8 {
    const b0: u8 = (u6_code >> 3) & 1;
    const b1: u8 = (u6_code >> 4) & 1;
    const s: u8 = (u6_code >> 5) & 1;
    const off: u8 = u6_code & 7;
    const mag: u8 = 1 + b0 * 17 + b1 * 42 + (b0 & b1) * 25 +
        (off << 1) + ((b0 * 7) & off) + (((b1 * 7) & off) * 3);
    const val_u8: u8 = (mag ^ (s *% 0xFF)) +% s;
    return @bitCast(val_u8);
}

fn cpuPackFast6Block(codes: *const [64]u8, dst: *[12]i32) void {
    var words: [12]u32 = @splat(0);
    for (0..4) |c| {
        const base = 16 * c;
        var h0: u32 = 0;
        var h1: u32 = 0;
        var l: u32 = 0;
        for (0..4) |b| {
            const w0 = codes[base + b];
            const w1 = codes[base + 4 + b];
            const w2 = codes[base + 8 + b];
            const w3 = codes[base + 12 + b];
            const hi0: u32 = (w0 >> 2) & 0xF;
            const hi1: u32 = (w1 >> 2) & 0xF;
            const hi2: u32 = (w2 >> 2) & 0xF;
            const hi3: u32 = (w3 >> 2) & 0xF;
            const lo0: u32 = w0 & 3;
            const lo1: u32 = w1 & 3;
            const lo2: u32 = w2 & 3;
            const lo3: u32 = w3 & 3;
            const shift: u5 = @intCast(b * 8);
            h0 |= (hi0 | (hi1 << 4)) << shift;
            h1 |= (hi2 | (hi3 << 4)) << shift;
            l |= (lo0 | (lo1 << 2) | (lo2 << 4) | (lo3 << 6)) << shift;
        }
        words[2 * c + 0] = h0;
        words[2 * c + 1] = h1;
        words[8 + c] = l;
    }
    for (0..12) |i| {
        dst[i] = @bitCast(words[i]);
    }
}

fn cpuRelL2(got: []const f32, ref: []const f32) f64 {
    std.debug.assert(got.len == ref.len);
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, ref) |g, r| {
        const d: f64 = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0.0) @sqrt(num / den) else @sqrt(num);
}

fn roundToDtypeF32(v: f32, dt: mlx.mlx_dtype) f32 {
    return switch (dt) {
        .float16 => @floatCast(@as(f16, @floatCast(v))),
        .bfloat16 => blk: {
            const bits: u32 = @bitCast(v);
            const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            break :blk @bitCast(@as(u32, bf) << 16);
        },
        else => v,
    };
}

const SyntheticCase = struct {
    w_arr: mlx.mlx_array,
    sc_arr: mlx.mlx_array,
    w_decoded: []i8,
    sc_host: []f16,

    fn deinit(self: SyntheticCase, al: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w_arr);
        _ = mlx.mlx_array_free(self.sc_arr);
        al.free(self.w_decoded);
        al.free(self.sc_host);
    }
};

fn makeSyntheticFast6Weight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !SyntheticCase {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();

    const kg = k / 64;
    const k_words = kg * 12;
    const w_packed = try al.alloc(i32, n * k_words);
    defer al.free(w_packed);
    const w_decoded = try al.alloc(i8, n * k);
    errdefer al.free(w_decoded);

    var codes: [64]u8 = undefined;
    for (0..n) |row| {
        for (0..kg) |blk| {
            for (0..64) |j| {
                const u6_code: u8 = @intCast(rnd.uintLessThan(u32, 64));
                codes[j] = u6_code;
                w_decoded[row * k + blk * 64 + j] = cpuDecodeFast6U6(u6_code);
            }
            const dst: *[12]i32 = @ptrCast(w_packed[row * k_words + blk * 12 ..][0..12]);
            cpuPackFast6Block(&codes, dst);
        }
    }

    const sc_host = try al.alloc(f16, kg * n);
    errdefer al.free(sc_host);
    for (sc_host) |*v| {
        const sf: f32 = 0.002 + rnd.float(f32) * 0.02;
        v.* = @floatCast(sf);
    }

    const w_arr = try mlx.newData(w_packed.ptr, &[_]c_int{ @intCast(n), @intCast(k_words) }, .int32);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(sc_host.ptr, &[_]c_int{ @intCast(kg), @intCast(n) }, .float16);
    errdefer _ = mlx.mlx_array_free(sc_arr);
    try mlx.check(mlx.mlx_array_eval(w_arr));
    try mlx.check(mlx.mlx_array_eval(sc_arr));

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_decoded = w_decoded, .sc_host = sc_host };
}

fn makeSyntheticInput(al: std.mem.Allocator, s: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64) !struct { arr: mlx.mlx_array, f32_host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const f32_host = try al.alloc(f32, count);
    errdefer al.free(f32_host);
    for (f32_host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * 1.5;
        v.* = roundToDtypeF32(raw, dt);
    }
    const f32_arr = try mlx.newData(f32_host.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f32_arr, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return .{ .arr = out, .f32_host = f32_host };
}

fn cpuRefW6A16(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    dt: mlx.mlx_dtype,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        for (rot) |*v| v.* = roundToDtypeF32(v.*, dt);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const scale: f64 = @floatCast(sc_host[grp * n + col]);
                var partial: f64 = 0.0;
                for (0..64) |i| {
                    partial += @as(f64, rot[j + i]) * @as(f64, @floatFromInt(w_decoded[col * k + j + i]));
                }
                acc += partial * scale;
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

fn buildSampledCols(n: usize, buf: *[72]usize) []const usize {
    var k: usize = 0;
    const addRange = struct {
        fn run(dst: *[72]usize, len: *usize, start: usize, end: usize) void {
            for (start..end) |c| {
                var dup = false;
                for (dst[0..len.*]) |prev| {
                    if (prev == c) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[len.*] = c;
                    len.* += 1;
                }
            }
        }
    }.run;
    if (n <= 64) {
        addRange(buf, &k, 0, n);
        return buf[0..k];
    }
    if (n < 128) {
        addRange(buf, &k, 0, 64);
        addRange(buf, &k, n - 8, n);
        return buf[0..k];
    }
    // 8x8 layout spanning head [0..7], all 8 16-col sub-tiles of BN=128 (and all 64 residues mod 64), and tail [n-8..n-1].
    const mid128 = (n / 2) & ~@as(usize, 127);
    addRange(buf, &k, 0, 8);
    addRange(buf, &k, mid128 + 16, mid128 + 24);
    addRange(buf, &k, mid128 + 32, mid128 + 40);
    addRange(buf, &k, mid128 + 48, mid128 + 56);
    addRange(buf, &k, mid128 + 72, mid128 + 80);
    addRange(buf, &k, mid128 + 88, mid128 + 96);
    addRange(buf, &k, mid128 + 104, mid128 + 112);
    if ((n - 8) % 128 < 112) {
        addRange(buf, &k, mid128 + 120, mid128 + 128);
    }
    addRange(buf, &k, n - 8, n);
    return buf[0..k];
}

fn gatherSampledCols(al: std.mem.Allocator, full: []const f32, m: usize, n: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    for (0..m) |r| {
        for (cols, 0..) |c, ci| {
            out[r * cols.len + ci] = full[r * n + c];
        }
    }
    return out;
}

fn cpuRefW6A8SampledCols(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
    cols: []const usize,
) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        cpuQuantizeRow(rot, xq, xs);
        for (cols, 0..) |col, ci| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const g128 = j / 128;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                const x_scale: f64 = xs[g128];
                var idot: i32 = 0;
                for (0..64) |i| {
                    idot += @as(i32, xq[j + i]) * @as(i32, w_decoded[col * k + j + i]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
            }
            out[row * cols.len + ci] = @floatCast(acc);
        }
    }
    return out;
}

fn cpuRefW6A8Exact(
    al: std.mem.Allocator,
    x_f32: []const f32,
    w_decoded: []const i8,
    sc_host: []const f16,
    m: usize,
    n: usize,
    k: usize,
) ![]f32 {
    const out = try al.alloc(f32, m * n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, k);
    defer al.free(rot);
    const xq = try al.alloc(i8, k);
    defer al.free(xq);
    const xs = try al.alloc(f32, k / 128);
    defer al.free(xs);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * k .. (row + 1) * k], rot);
        cpuQuantizeRow(rot, xq, xs);
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j < k) : (j += 64) {
                const grp = j / 64;
                const g128 = j / 128;
                const w_scale: f64 = @floatCast(sc_host[grp * n + col]);
                const x_scale: f64 = xs[g128];
                var idot: i32 = 0;
                for (0..64) |i| {
                    idot += @as(i32, xq[j + i]) * @as(i32, w_decoded[col * k + j + i]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (w_scale * x_scale);
            }
            out[row * n + col] = @floatCast(acc);
        }
    }
    return out;
}

test "fast6_dense: isFast6, outDim, inDim, and BLK64-SPL42 quarter decode host check" {
    const zeros_i32: [48]i32 = @splat(0);
    const w_i32 = try mlx.newData(&zeros_i32, &[_]c_int{ 2, 24 }, .int32);
    defer _ = mlx.mlx_array_free(w_i32);
    const zeros_i8: [16]i8 = @splat(0);
    const w_i8 = try mlx.newData(&zeros_i8, &[_]c_int{ 2, 8 }, .int8);
    defer _ = mlx.mlx_array_free(w_i8);
    try testing.expect(isFast6(w_i32));
    try testing.expect(!isFast6(w_i8));
    try testing.expect(!isFast6(.{ .ctx = null }));
    try testing.expectEqual(@as(usize, 2), outDim(w_i32));
    try testing.expectEqual(@as(usize, 128), inDim(w_i32));

    // Verify all 64 codes pack and unpack identically via the exact quarter formula used in DEQUANT_ROWS_SOURCE.
    var codes: [64]u8 = undefined;
    for (0..64) |i| codes[i] = @intCast(i);
    var packed_words: [12]i32 = undefined;
    cpuPackFast6Block(&codes, &packed_words);

    for (0..16) |col4| {
        const col = col4 * 4;
        const c = (col >> 4) & 3;
        const q = (col >> 2) & 3;
        const h: u32 = @bitCast(packed_words[2 * c + (q >> 1)]);
        const l: u32 = @bitCast(packed_words[8 + c]);
        const h_part: u32 = if ((q & 1) == 0) ((h << 2) & 0x3C3C3C3C) else ((h >> 2) & 0x3C3C3C3C);
        const l_part: u32 = (l >> @intCast(q * 2)) & 0x03030303;
        const u6x4: u32 = h_part | l_part;
        for (0..4) |b| {
            const got_u6: u8 = @truncate(u6x4 >> @intCast(b * 8));
            try testing.expectEqual(codes[col + b], got_u6);
            const expected_i8 = cpuDecodeFast6U6(codes[col + b]);
            // Verify PWL64 range: symmetric non-zero values in [-127, 127].
            try testing.expect(expected_i8 != 0);
        }
    }
}

test "fast6_dense: W6A16 GEMV parity M=1..4 across bf16/f16, aligned and unaligned N" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 1, .n = 384, .k = 512 },
        .{ .m = 2, .n = 512, .k = 128 },
        .{ .m = 3, .n = 387, .k = 512 },
        .{ .m = 4, .n = 2048, .k = 2048 },
        .{ .m = 4, .n = 512, .k = 384 },
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for (cases, 0..) |c, ci| {
            const wt = try makeSyntheticFast6Weight(al, c.n, c.k, 0x6801 + ci * 17);
            defer wt.deinit(al);
            try testing.expect(isFast6(wt.w_arr));
            try testing.expectEqual(c.n, outDim(wt.w_arr));
            try testing.expectEqual(c.k, inDim(wt.w_arr));

            const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(c.m), @intCast(c.k) }, dt, 0xA600 + ci * 31);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);

            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(c.m), @intCast(c.n) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const got = try test_support.evalToF32(al, y, c.m * c.n, s);
            defer al.free(got);
            const ref = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k, dt);
            defer al.free(ref);

            const rel = cpuRelL2(got, ref);
            for (ref) |*v| v.* = roundToDtypeF32(v.*, dt);
            const rel_dt = cpuRelL2(got, ref);
            try testing.expect(rel < 3.5e-3);
            try testing.expect(rel_dt < 2.0e-4);
        }
    }
}

test "fast6_dense: W6A8 Metal 4 NAX verify & prefill parity M=8,32,128,256 across bf16/f16, unaligned N" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const Case = struct { m: usize, n: usize, k: usize };
    const cases = [_]Case{
        .{ .m = 8, .n = 64, .k = 512 }, // verify partial-128 tile (2 of 4 SGs active)
        .{ .m = 8, .n = 384, .k = 512 },
        .{ .m = 32, .n = 512, .k = 512 },
        .{ .m = 32, .n = 387, .k = 512 }, // exercises non-multiple-of-32 N prefill route
        .{ .m = 128, .n = 512, .k = 512 },
        .{ .m = 128, .n = 384, .k = 512 },
        .{ .m = 256, .n = 2048, .k = 512 },
        .{ .m = 133, .n = 6144, .k = 512 }, // unaligned M + wide N
    };

    for (cases, 0..) |c, ci| {
        // Generate synthetic weight once per shape and reuse across both bf16 and f16.
        const wt = try makeSyntheticFast6Weight(al, c.n, c.k, 0xB600 + ci * 23);
        defer wt.deinit(al);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(c.m), @intCast(c.k) }, dt, 0xC600 + ci * 29);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const qa = try quantizeRows(s, inp.arr, false);
            defer qa.deinit();
            const y_f32 = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
            defer _ = mlx.mlx_array_free(y_f32);
            const got_f32 = try test_support.evalToF32(al, y_f32, c.m * c.n, s);
            defer al.free(got_f32);

            const y_dt = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y_dt);
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y_dt));
            const got_dt = try test_support.evalToF32(al, y_dt, c.m * c.n, s);
            defer al.free(got_dt);

            if (c.n > 512) {
                var col_buf: [72]usize = undefined;
                const cols = buildSampledCols(c.n, &col_buf);
                const ref_sub = try cpuRefW6A8SampledCols(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k, cols);
                defer al.free(ref_sub);
                const got_f32_sub = try gatherSampledCols(al, got_f32, c.m, c.n, cols);
                defer al.free(got_f32_sub);
                try testing.expect(cpuRelL2(got_f32_sub, ref_sub) < 1.0e-4);

                for (got_f32) |*v| {
                    try testing.expect(std.math.isFinite(v.*));
                    v.* = roundToDtypeF32(v.*, dt);
                }
                try testing.expect(cpuRelL2(got_dt, got_f32) < 1.0e-4);
            } else {
                const ref = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, c.m, c.n, c.k);
                defer al.free(ref);
                try testing.expect(cpuRelL2(got_f32, ref) < 1.0e-4);

                for (ref) |*v| v.* = roundToDtypeF32(v.*, dt);
                try testing.expect(cpuRelL2(got_dt, ref) < 1.0e-4);
            }
        }
    }
}

test "fast6_dense: linearShared matches individual linear across M=1, M=16, M=128" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const k: usize = 512;
    const ns = [_]usize{ 384, 512, 640 };
    var wts: [3]SyntheticCase = undefined;
    for (ns, 0..) |n, i| {
        wts[i] = try makeSyntheticFast6Weight(al, n, k, 0xD600 + i * 41);
    }
    defer for (wts) |wt| wt.deinit(al);

    const ws = [_]mlx.mlx_array{ wts[0].w_arr, wts[1].w_arr, wts[2].w_arr };
    const scs = [_]mlx.mlx_array{ wts[0].sc_arr, wts[1].sc_arr, wts[2].sc_arr };

    for ([_]usize{ 1, 16, 128 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(m), @intCast(k) }, .bfloat16, 0xE600 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        var shared_outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (shared_outs) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        try linearShared(s, inp.arr, &ws, &scs, &shared_outs);

        for (0..3) |i| {
            const single = try linear(s, inp.arr, ws[i], scs[i]);
            defer _ = mlx.mlx_array_free(single);
            try testing.expectEqualSlices(c_int, mlx.getShape(single), mlx.getShape(shared_outs[i]));
            const g_sh = try test_support.evalToF32(al, shared_outs[i], m * ns[i], s);
            defer al.free(g_sh);
            const g_si = try test_support.evalToF32(al, single, m * ns[i], s);
            defer al.free(g_si);
            try testing.expectEqual(@as(f64, 0.0), cpuRelL2(g_sh, g_si));
        }
    }
}

test "fast6_dense: 3D batched quantizeRows + linearPreQuant parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const b: usize = 2;
    const m: usize = 20;
    const k: usize = 512;
    const n: usize = 384;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF610);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(b), @intCast(m), @intCast(k) }, .float16, 0xF620);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const qa = try quantizeRows(s, inp.arr, false);
    defer qa.deinit();
    try testing.expectEqual(@as(c_int, @intCast(b)), qa.batch);
    try testing.expectEqual(@as(c_int, @intCast(m)), qa.rows);

    const y = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
    defer _ = mlx.mlx_array_free(y);
    try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(b), @intCast(m), @intCast(n) }, mlx.getShape(y));

    const got = try test_support.evalToF32(al, y, b * m * n, s);
    defer al.free(got);
    const ref = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, b * m, n, k);
    defer al.free(ref);
    try testing.expect(cpuRelL2(got, ref) < 1.0e-4);
}

test "fast6_dense: non-NAX fallback parity for linear and linearPreQuant" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const m: usize = 16;
    const n: usize = 387;
    const k: usize = 512;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF630);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .float16, 0xF640);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
    defer scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const y_w6a16 = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
    defer _ = mlx.mlx_array_free(y_w6a16);
    const got16 = try test_support.evalToF32(al, y_w6a16, m * n, s);
    defer al.free(got16);
    const ref16 = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k, .float16);
    defer al.free(ref16);
    for (ref16) |*v| v.* = roundToDtypeF32(v.*, .float16);
    try testing.expect(cpuRelL2(got16, ref16) < 2.0e-4);

    const qa = try quantizeRows(s, inp.arr, false);
    defer qa.deinit();
    const y_w6a8 = try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, .float32);
    defer _ = mlx.mlx_array_free(y_w6a8);
    const got8 = try test_support.evalToF32(al, y_w6a8, m * n, s);
    defer al.free(got8);
    const ref8 = try cpuRefW6A8Exact(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k);
    defer al.free(ref8);
    try testing.expect(cpuRelL2(got8, ref8) < 1.0e-4);
}

test "fast6_dense: lm_head-width N=248320 M=1 W6A16 GEMV parity" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const m: usize = 1;
    const n: usize = 248320;
    const k: usize = 128;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF650);
    defer wt.deinit(al);

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(m), @intCast(k) }, .bfloat16, 0xF660);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    const y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
    defer _ = mlx.mlx_array_free(y);
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, @intCast(n) }, mlx.getShape(y));

    const got = try test_support.evalToF32(al, y, n, s);
    defer al.free(got);
    const ref = try cpuRefW6A16(al, inp.f32_host, wt.w_decoded, wt.sc_host, m, n, k, .bfloat16);
    defer al.free(ref);
    for (ref) |*v| v.* = roundToDtypeF32(v.*, .bfloat16);
    try testing.expect(cpuRelL2(got, ref) < 2.0e-4);
}

test "fast6_dense: dequantizeChunk H128^-1 parity vs full linear" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 300;
    const k: usize = 512;
    const r0: c_int = 64;
    const r1: c_int = 211;
    const wt = try makeSyntheticFast6Weight(al, n, k, 0xF670);
    defer wt.deinit(al);

    const dq = try dequantizeChunk(s, wt.w_arr, wt.sc_arr, r0, r1);
    defer _ = mlx.mlx_array_free(dq);
    try testing.expectEqualSlices(c_int, &[_]c_int{ r1 - r0, @intCast(k) }, mlx.getShape(dq));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dq));

    const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(k) }, .bfloat16, 0xF680);
    defer {
        _ = mlx.mlx_array_free(inp.arr);
        al.free(inp.f32_host);
    }

    var dqt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dqt);
    try mlx.check(mlx.mlx_transpose_axes(&dqt, dq, &[_]c_int{ 1, 0 }, 2, s));
    var dense_y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense_y);
    try mlx.check(mlx.mlx_matmul(&dense_y, inp.arr, dqt, s));

    const full_y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
    defer _ = mlx.mlx_array_free(full_y);

    const got_dq = try test_support.evalToF32(al, dense_y, @intCast(r1 - r0), s);
    defer al.free(got_dq);
    const got_full = try test_support.evalToF32(al, full_y, n, s);
    defer al.free(got_full);

    const rel = cpuRelL2(got_dq, got_full[@intCast(r0)..@intCast(r1)]);
    try testing.expect(rel < 8.0e-3);
}

test "fast6_dense: scoreShortlist exact parity vs linear across bf16/f16, u32/i32 ids" {
    try @import("tensor/api.zig").requireGpu();
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const n: usize = 1024;
    const k: usize = 512;
    const ids_u32 = [_]u32{ 0, 7, 31, 64, 127, 255, 511, 777, 1023, 42, 99, 512, 888, 12, 900, 1 };
    const ids_i32 = [_]i32{ 0, 7, 31, 64, 127, 255, 511, 777, 1023, 42, 99, 512, 888, 12, 900, 1 };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const dt_u64: u64 = @intCast(@backingInt(dt));
        const wt = try makeSyntheticFast6Weight(al, n, k, 0xF690 + dt_u64);
        defer wt.deinit(al);

        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, 1, @intCast(k) }, dt, 0xF6A0 + dt_u64);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }

        const full_y = try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n, s);
        defer al.free(full_f32);

        const u_arr = try mlx.newData(&ids_u32, &[_]c_int{@intCast(ids_u32.len)}, .uint32);
        defer _ = mlx.mlx_array_free(u_arr);
        const i_arr = try mlx.newData(&ids_i32, &[_]c_int{@intCast(ids_i32.len)}, .int32);
        defer _ = mlx.mlx_array_free(i_arr);

        for ([_]mlx.mlx_array{ u_arr, i_arr }) |id_arr| {
            const sc_y = try scoreShortlist(s, inp.arr, wt.w_arr, wt.sc_arr, id_arr);
            defer _ = mlx.mlx_array_free(sc_y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, @intCast(ids_u32.len) }, mlx.getShape(sc_y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(sc_y));

            const got = try test_support.evalToF32(al, sc_y, ids_u32.len, s);
            defer al.free(got);
            for (ids_u32, 0..) |id, idx| {
                try testing.expectApproxEqAbs(full_f32[id], got[idx], 1e-6);
            }
        }
    }
}

// ── FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`) CPU Reference Oracle & GPU Parity Tests ──

const SyntheticFast6G1 = struct {
    w_arr: mlx.mlx_array,
    sc_arr: mlx.mlx_array,
    w_dec: []i8,
    ws_row: []f32,
    n: usize,
    k: usize,

    fn deinit(self: SyntheticFast6G1, al: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w_arr);
        _ = mlx.mlx_array_free(self.sc_arr);
        al.free(self.w_dec);
        al.free(self.ws_row);
    }
};

fn makeSyntheticFast6G1Weight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !SyntheticFast6G1 {
    std.debug.assert(k % 128 == 0);
    const g_cnt = k / 128;
    const k_words = fast6_g1_tables.wordsForK(k);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();

    const w_host = try al.alloc(i32, n * k_words);
    defer al.free(w_host);
    @memset(w_host, 0);

    const w_dec = try al.alloc(i8, n * k);
    errdefer al.free(w_dec);
    const ws_row = try al.alloc(f32, n);
    errdefer al.free(ws_row);

    for (0..n) |row| {
        const sc_val: f32 = 0.002 + 0.01 * r.float(f32);
        ws_row[row] = sc_val;
        const row_u32: []u32 = @ptrCast(w_host[row * k_words .. (row + 1) * k_words]);
        const meta_u16: []u16 = @ptrCast(row_u32[24 * g_cnt ..]);

        for (0..g_cnt) |g| {
            const blk = row_u32[g * 24 .. (g + 1) * 24];
            for (blk) |*word| word.* = r.int(u32);
            const meta: u16 = r.int(u16);
            meta_u16[g] = meta;
            var dec_blk: [128]i8 = undefined;
            fast6_g1_tables.decodeBlock128(blk, meta, &dec_blk);
            @memcpy(w_dec[row * k + g * 128 .. row * k + (g + 1) * 128], &dec_blk);
        }
    }

    const w_arr = try mlx.newData(w_host.ptr, &[_]c_int{ @intCast(n), @intCast(k_words) }, .int32);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const sc_arr = try mlx.newData(ws_row.ptr, &[_]c_int{ 1, @intCast(n) }, .float32);
    errdefer _ = mlx.mlx_array_free(sc_arr);

    return .{ .w_arr = w_arr, .sc_arr = sc_arr, .w_dec = w_dec, .ws_row = ws_row, .n = n, .k = k };
}

fn cpuFast6G1RefA16(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize) ![]f32 {
    return cpuFast6G1RefRotated(al, x_f32, wt, m, .float32);
}

fn cpuFast6G1RefRotated(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, rotation_dtype: mlx.mlx_dtype) ![]f32 {
    const out = try al.alloc(f32, m * wt.n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        for (rot) |*v| v.* = roundToDtypeF32(v.*, rotation_dtype);
        for (0..wt.n) |n_idx| {
            var acc: f32 = 0.0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += rot[k_idx] * @as(f32, @floatFromInt(w_row[k_idx]));
            }
            out[row * wt.n + n_idx] = acc * wt.ws_row[n_idx];
        }
    }
    return out;
}

fn cpuFast6G1RefA8(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize) ![]f32 {
    const out = try al.alloc(f32, m * wt.n);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);
    const xq = try al.alloc(i8, wt.k);
    defer al.free(xq);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        var amax: f32 = 0.0;
        for (rot) |v| amax = @max(amax, @abs(v));
        const xs: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        const inv_s: f32 = if (xs > 0.0) 1.0 / xs else 0.0;
        for (rot, 0..) |v, j| {
            xq[j] = if (xs > 0.0) @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0)) else 0;
        }
        for (0..wt.n) |n_idx| {
            var acc: i32 = 0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += @as(i32, xq[k_idx]) * @as(i32, w_row[k_idx]);
            }
            out[row * wt.n + n_idx] = @as(f32, @floatFromInt(acc)) * (xs * wt.ws_row[n_idx]);
        }
    }
    return out;
}

fn cpuFast6G1RefA8SampledCols(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);
    const xq = try al.alloc(i8, wt.k);
    defer al.free(xq);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        var amax: f32 = 0.0;
        for (rot) |v| amax = @max(amax, @abs(v));
        const xs: f32 = if (amax > 0.0) @max(amax / 127.0, 1e-20) else 0.0;
        const inv_s: f32 = if (xs > 0.0) 1.0 / xs else 0.0;
        for (rot, 0..) |v, j| {
            xq[j] = if (xs > 0.0) @intFromFloat(std.math.clamp(cpuRint(v * inv_s), -127.0, 127.0)) else 0;
        }
        for (cols, 0..) |n_idx, ci| {
            var acc: i32 = 0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += @as(i32, xq[k_idx]) * @as(i32, w_row[k_idx]);
            }
            out[row * cols.len + ci] = @as(f32, @floatFromInt(acc)) * (xs * wt.ws_row[n_idx]);
        }
    }
    return out;
}

fn cpuFast6G1RefA16SampledCols(al: std.mem.Allocator, x_f32: []const f32, wt: SyntheticFast6G1, m: usize, cols: []const usize) ![]f32 {
    const out = try al.alloc(f32, m * cols.len);
    errdefer al.free(out);
    const rot = try al.alloc(f32, wt.k);
    defer al.free(rot);

    for (0..m) |row| {
        cpuRotateRow(x_f32[row * wt.k .. (row + 1) * wt.k], rot);
        for (cols, 0..) |n_idx, ci| {
            var acc: f32 = 0.0;
            const w_row = wt.w_dec[n_idx * wt.k .. (n_idx + 1) * wt.k];
            for (0..wt.k) |k_idx| {
                acc += rot[k_idx] * @as(f32, @floatFromInt(w_row[k_idx]));
            }
            out[row * cols.len + ci] = acc * wt.ws_row[n_idx];
        }
    }
    return out;
}

test "fast6_dense: FAST6-G1 wordsForK/kFromWords bijective host check (512/2048 & 640/2560)" {
    const ks = [_]usize{ 128, 256, 384, 512, 640, 768, 1024, 2048, 2560, 4096 };
    for (ks) |k| {
        const kw = fast6_g1_tables.wordsForK(k);
        try testing.expect(kw % 2 == 0); // 8B row alignment
        try testing.expectEqual(@as(?usize, k), fast6_g1_tables.kFromWords(kw));
    }
    try testing.expectEqual(@as(usize, 98), fast6_g1_tables.wordsForK(512));
    try testing.expectEqual(@as(usize, 124), fast6_g1_tables.wordsForK(640));
    try testing.expectEqual(@as(usize, 392), fast6_g1_tables.wordsForK(2048));
    try testing.expectEqual(@as(usize, 490), fast6_g1_tables.wordsForK(2560));
    try testing.expectEqual(@as(?usize, null), fast6_g1_tables.kFromWords(24));
    try testing.expectEqual(@as(?usize, null), fast6_g1_tables.kFromWords(122));
}

test "fast6_dense: FAST6-G1 GPU parity on 2048x512, 512x2048, 2560x640, 640x2560 across M=1..8,17,64,65,256" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const engine_scope = mlx.engine.enter(s);
    defer engine_scope.end();
    const al = testing.allocator;

    const ShapeCase = struct { n: usize, k: usize };
    const shapes = [_]ShapeCase{
        .{ .n = 2048, .k = 512 }, // Qwen4 down
        .{ .n = 512, .k = 2048 }, // Qwen4 gate/up (N <= 1024 -> split-K!)
        .{ .n = 2560, .k = 640 }, // QFN down (odd G=5!)
        .{ .n = 640, .k = 2560 }, // QFN gate/up (N <= 1024 -> split-K!)
    };
    const ms = [_]usize{ 1, 8, 64, 256, 3, 17, 5, 6, 7, 2, 4, 65 };

    for (shapes, 0..) |sh, si| {
        const wt = try makeSyntheticFast6G1Weight(al, sh.n, sh.k, 0x6100 + si);
        defer wt.deinit(al);
        try testing.expect(isFast6G1(wt.w_arr, wt.sc_arr));
        try testing.expectEqual(@as(?usize, sh.k), inDimFor(wt.w_arr, wt.sc_arr));

        for (ms, 0..) |m, mi| {
            if (m == 65 and si != 0) continue;
            const dt: mlx.mlx_dtype = if (m == 3 and si < 2) .float32 else if ((si + mi) % 2 == 0) .bfloat16 else .float16;
            const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(sh.k) }, dt, 0x6200 + si * 16 + mi);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }

            const y = if (m == 17 and si == 0 and nax_gate.verifyQmmNaxAvailable()) blk: {
                const qa = try quantizeRowsG1(s, inp.arr);
                defer qa.deinit();
                try testing.expectEqual(32, qa.rpad);
                break :blk try linearPreQuant(s, qa, wt.w_arr, wt.sc_arr, dt);
            } else try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqualSlices(c_int, &[_]c_int{ @intCast(m), @intCast(sh.n) }, mlx.getShape(y));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(y));

            const got = try test_support.evalToF32(al, y, m * sh.n, s);
            defer al.free(got);

            if (m <= 8) {
                const rotated = try rotateA16Rows(s, inp.arr);
                defer _ = mlx.mlx_array_free(rotated);
                const wi = try validateWeight(wt.w_arr, wt.sc_arr, @intCast(sh.k));
                const separate = try gemvG1W6A16(s, rotated, wt.w_arr, wt.sc_arr, wi, @intCast(m), dt);
                defer _ = mlx.mlx_array_free(separate);
                const expected = try test_support.evalToF32(al, separate, m * sh.n, s);
                defer al.free(expected);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(got));
            }

            const tol: f64 = if (dt == .float32) 1.0e-4 else if (dt == .bfloat16) 8.0e-3 else 3.0e-3;
            if (m >= 64) {
                for (got) |v| try testing.expect(std.math.isFinite(v));
                var col_buf: [72]usize = undefined;
                const cols = buildSampledCols(sh.n, &col_buf);
                const ref_sub = if (!nax_gate.verifyQmmNaxAvailable())
                    try cpuFast6G1RefA16SampledCols(al, inp.f32_host, wt, m, cols)
                else
                    try cpuFast6G1RefA8SampledCols(al, inp.f32_host, wt, m, cols);
                defer al.free(ref_sub);
                const got_sub = try gatherSampledCols(al, got, m, sh.n, cols);
                defer al.free(got_sub);
                try testing.expect(cpuRelL2(ref_sub, got_sub) < tol);
            } else {
                const ref = if (m <= 8 or !nax_gate.verifyQmmNaxAvailable())
                    try cpuFast6G1RefA16(al, inp.f32_host, wt, m)
                else
                    try cpuFast6G1RefA8(al, inp.f32_host, wt, m);
                defer al.free(ref);
                try testing.expect(cpuRelL2(ref, got) < tol);
            }
        }
    }

    {
        // Exercise the last unpaired output and isolate GEMV from rotation and BF16 rounding.
        const n = 1025;
        const k = 128;
        const m = 7;
        const wt = try makeSyntheticFast6G1Weight(al, n, k, 0x6401);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ m, k }, .bfloat16, 0x6402);
        defer al.free(inp.f32_host);
        defer _ = mlx.mlx_array_free(inp.arr);
        const wi = try validateWeight(wt.w_arr, wt.sc_arr, k);
        const y = try gemvG1W6A16(s, inp.arr, wt.w_arr, wt.sc_arr, wi, m, .bfloat16);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, m * n, s);
        defer al.free(got);
        const ref = try al.alloc(f32, got.len);
        defer al.free(ref);
        for (ref, 0..) |*v, i| {
            var sum: f32 = 0;
            for (0..k) |j| sum += inp.f32_host[i / n * k + j] * @as(f32, @floatFromInt(wt.w_dec[i % n * k + j]));
            v.* = roundToDtypeF32(sum * wt.ws_row[i % n], .bfloat16);
        }
        try testing.expect(cpuRelL2(ref, got) < 1e-3);
    }
}

test "fast6_dense: FAST6-G1 linearShared, dequantizeChunk, scoreShortlist, and non-NAX fallback parity" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const engine_scope = mlx.engine.enter(s);
    defer engine_scope.end();
    const al = testing.allocator;

    const k: usize = 640; // QFN odd G=5
    const n0: usize = 333; // unaligned N <= 1024
    const n1: usize = 1111; // unaligned N > 1024

    const w0 = try makeSyntheticFast6G1Weight(al, n0, k, 0x6301);
    defer w0.deinit(al);
    const w1 = try makeSyntheticFast6G1Weight(al, n1, k, 0x6302);
    defer w1.deinit(al);

    // linearShared across M=1, M=16, M=128
    for ([_]usize{ 1, 16, 128 }) |m| {
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ @intCast(m), @intCast(k) }, .bfloat16, 0x6310 + m);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        var shared_outs = [_]mlx.mlx_array{ .{}, .{} };
        try linearShared(s, inp.arr, &.{ w0.w_arr, w1.w_arr }, &.{ w0.sc_arr, w1.sc_arr }, &shared_outs);
        defer {
            for (shared_outs) |a| _ = mlx.mlx_array_free(a);
        }

        const y0 = try linear(s, inp.arr, w0.w_arr, w0.sc_arr);
        defer _ = mlx.mlx_array_free(y0);
        const y1 = try linear(s, inp.arr, w1.w_arr, w1.sc_arr);
        defer _ = mlx.mlx_array_free(y1);

        const g0 = try test_support.evalToF32(al, shared_outs[0], m * n0, s);
        defer al.free(g0);
        const r0 = try test_support.evalToF32(al, y0, m * n0, s);
        defer al.free(r0);
        try testing.expect(cpuRelL2(r0, g0) < 1e-6);

        const g1 = try test_support.evalToF32(al, shared_outs[1], m * n1, s);
        defer al.free(g1);
        const r1 = try test_support.evalToF32(al, y1, m * n1, s);
        defer al.free(r1);
        try testing.expect(cpuRelL2(r1, g1) < 1e-6);
    }

    // dequantizeChunk H128^-1 parity vs linear
    {
        const dq = try dequantizeChunk(s, w0.w_arr, w0.sc_arr, 17, 145);
        defer _ = mlx.mlx_array_free(dq);
        try testing.expectEqualSlices(c_int, &[_]c_int{ 128, @intCast(k) }, mlx.getShape(dq));
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, @intCast(k) }, .bfloat16, 0x6320);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const full_y = try linear(s, inp.arr, w0.w_arr, w0.sc_arr);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n0, s);
        defer al.free(full_f32);

        const dq_f32 = try test_support.evalToF32(al, dq, 128 * k, s);
        defer al.free(dq_f32);
        var got_slice = try al.alloc(f32, 128);
        defer al.free(got_slice);
        for (0..128) |r_idx| {
            var acc: f32 = 0.0;
            for (0..k) |j| acc += inp.f32_host[j] * dq_f32[r_idx * k + j];
            got_slice[r_idx] = acc;
        }
        try testing.expect(cpuRelL2(full_f32[17..145], got_slice) < 8.0e-3);
    }

    // scoreShortlist exact parity vs linear
    {
        const ids_u32 = [_]u32{ 0, 1, 17, 64, 127, 255, 332 };
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 1, 1, @intCast(k) }, .bfloat16, 0x6330);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const full_y = try linear(s, inp.arr, w0.w_arr, w0.sc_arr);
        defer _ = mlx.mlx_array_free(full_y);
        const full_f32 = try test_support.evalToF32(al, full_y, n0, s);
        defer al.free(full_f32);
        const id_arr = try mlx.newData(&ids_u32, &[_]c_int{@intCast(ids_u32.len)}, .uint32);
        defer _ = mlx.mlx_array_free(id_arr);
        const sc_y = try scoreShortlist(s, inp.arr, w0.w_arr, w0.sc_arr, id_arr);
        defer _ = mlx.mlx_array_free(sc_y);
        const got = try test_support.evalToF32(al, sc_y, ids_u32.len, s);
        defer al.free(got);
        for (ids_u32, 0..) |id, idx| {
            try testing.expectApproxEqAbs(full_f32[id], got[idx], 2e-2);
        }
    }

    // non-NAX W6A8 fallback parity
    {
        const device = @import("sushi_device");
        const scope = device.withProfile(.from("applegpu_g16s", device.Os.parse("26.4"), false));
        defer scope.end();
        try testing.expect(!nax_gate.verifyQmmNaxAvailable());
        const inp = try makeSyntheticInput(al, s, &[_]c_int{ 16, @intCast(k) }, .float16, 0x6340);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const qa = try quantizeRowsG1(s, inp.arr);
        defer qa.deinit();
        const y = try linearPreQuant(s, qa, w0.w_arr, w0.sc_arr, .float16);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, 16 * n0, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefA8(al, inp.f32_host, w0, 16);
        defer al.free(ref);
        try testing.expect(cpuRelL2(ref, got) < 3.0e-3);
    }
}

test "fast6_dense: linearPreQuant rejects tight NAX tiles and mismatched scale ranks" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const g1 = try makeSyntheticFast6G1Weight(al, 32, 128, 71);
    defer g1.deinit(al);
    const v1 = try makeSyntheticFast6Weight(al, 32, 128, 72);
    defer v1.deinit(al);
    const bytes: [31 * 128]i8 = @splat(0);
    const scales: [31]f32 = @splat(0);
    for ([_]c_int{ 15, 31 }) |pad| {
        const q = try mlx.newData(&bytes, &.{ 1, pad, 128 }, .int8);
        defer _ = mlx.mlx_array_free(q);
        const xs = try mlx.newData(&scales, &.{ 1, pad }, .float32);
        defer _ = mlx.mlx_array_free(xs);
        const grouped = try mlx.newData(&scales, &.{ 1, pad, 1 }, .float32);
        defer _ = mlx.mlx_array_free(grouped);
        var qa = QuantizedActivation{ .xq = q, .xs = xs, .batch = 1, .rows = 9, .rpad = pad, .k = 128 };
        if (pad == 31) {
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, g1.w_arr, g1.sc_arr, .bfloat16));
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, v1.w_arr, v1.sc_arr, .bfloat16));
        } else {
            qa.xs = grouped;
            try expectError(error.InvalidQuantizedActivation, linearPreQuant(s, qa, v1.w_arr, v1.sc_arr, .bfloat16));
        }
    }
}

test "fast6_dense: linearRotated matches FAST6-G1 linear byte for byte" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const wt = try makeSyntheticFast6G1Weight(al, 1031, 128, 74);
    defer wt.deinit(al);
    for ([_]c_int{ 7, 9 }) |rows| {
        const dt: mlx.mlx_dtype = if (rows == 7) .bfloat16 else .float32;
        const input = try makeSyntheticInput(al, s, &.{ rows, 128 }, dt, 75);
        defer al.free(input.f32_host);
        defer _ = mlx.mlx_array_free(input.arr);
        const rot = try rotateA16Rows(s, input.arr);
        defer _ = mlx.mlx_array_free(rot);
        const expected = try linear(s, input.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(expected);
        const got = try linearRotated(s, rot, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(got);
        const count = @as(usize, @intCast(rows)) * 1031;
        const a = try test_support.evalToF32(al, expected, count, s);
        defer al.free(a);
        const b = try test_support.evalToF32(al, got, count, s);
        defer al.free(b);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
    }
}

test "fast6_dense: FAST6-G1 SG8x8 BF16 partial M and uneven K splits" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const k = 7 * 128;
    const n = 1032;
    const wt = try makeSyntheticFast6G1Weight(al, n, k, 76);
    defer wt.deinit(al);
    const input = try makeSyntheticInput(al, s, &.{ 7, k }, .bfloat16, 77);
    defer al.free(input.f32_host);
    defer _ = mlx.mlx_array_free(input.arr);
    const y = try linear(s, input.arr, wt.w_arr, wt.sc_arr);
    defer _ = mlx.mlx_array_free(y);
    const got = try test_support.evalToF32(al, y, 7 * n, s);
    defer al.free(got);
    const ref = try cpuFast6G1RefA16(al, input.f32_host, wt, 7);
    defer al.free(ref);
    try testing.expect(cpuRelL2(ref, got) < 8.0e-3);
}

test "fast6_dense: FAST6-G1 split K partial row tile and uneven groups" {
    try @import("tensor/api.zig").requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    inline for (.{ .{ .m = 9, .k = 13 * 128, .n = 1040 }, .{ .m = 17, .k = 768, .n = 19 } }) |case| {
        const k = case.k;
        const n = case.n;
        const m = case.m;
        const wt = try makeSyntheticFast6G1Weight(al, n, k, 78);
        defer wt.deinit(al);
        const input = try makeSyntheticInput(al, s, &.{ m, k }, .bfloat16, 79);
        defer al.free(input.f32_host);
        defer _ = mlx.mlx_array_free(input.arr);
        const y = try linear(s, input.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, m * n, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefA8(al, input.f32_host, wt, m);
        defer al.free(ref);
        try testing.expect(cpuRelL2(ref, got) < 8.0e-3);
    }
}

test "fast6_dense: FAST6-G1 gathered embeddings and FP32 logits" {
    try @import("tensor/api.zig").requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;
    const k = 384;
    const wt = try makeSyntheticFast6G1Weight(al, 67, k, 0x6351);
    defer wt.deinit(al);

    const indices = [_]u32{ 66, 3, 66, 0xffffffff };
    for ([_]mlx.mlx_dtype{ .int32, .uint32 }) |dt| {
        const ids = try mlx.newData(&indices, if (dt == .int32) &.{ 2, 2 } else &.{4}, dt);
        defer _ = mlx.mlx_array_free(ids);
        const y = try gatherDequantRows(s, ids, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, if (dt == .int32) &.{ 2, 2, k } else &.{ 4, k }, mlx.getShape(y));
        const got = try test_support.evalToF32(al, y, indices.len * k, s);
        defer al.free(got);
        for (indices, 0..) |id, row| {
            var ref: [k]f32 = @splat(0);
            if (id < wt.n) {
                for (&ref, 0..) |*v, j| v.* = @as(f32, @floatFromInt(wt.w_dec[id * k + j])) * wt.ws_row[id];
                for (0..k / 128) |g| cpuFwht128Inplace(ref[g * 128 ..][0..128]);
            }
            for (ref, 0..) |v, j| try testing.expect(@abs(got[row * k + j] - v * cpuSm64Sign(j)) < 1e-2);
        }
    }

    for ([_]usize{ 1, 4, 8, 16, 65 }) |m| {
        const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), k }, .bfloat16, 0x6360 + m);
        defer al.free(inp.f32_host);
        defer _ = mlx.mlx_array_free(inp.arr);
        const y = try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, &.{ @intCast(m), @intCast(wt.n) }, mlx.getShape(y));
        const got = try test_support.evalToF32(al, y, m * wt.n, s);
        defer al.free(got);
        const ref = if (m > 8 and nax_gate.verifyQmmNaxAvailable())
            try cpuFast6G1RefA8(al, inp.f32_host, wt, m)
        else
            try cpuFast6G1RefRotated(al, inp.f32_host, wt, m, .bfloat16);
        defer al.free(ref);
        try testing.expect(cpuRelL2(got, ref) < 1e-5);
    }
}

test "FAST6 verify tiles and native BF16 to FP32 bindings" {
    try testing.expectEqual(4, regSplits(1, 9, 768));
    try testing.expectEqual(8, regSplits(1, 32, 1536));
    try testing.expectEqual(4, regSplits(1, 33, 1536));
    try testing.expectEqual(4, regSplits(1, 64, 768));
    try testing.expectEqual(1, regSplits(1, 65, 1536));
    var resolved: custom.Resolved = undefined;
    const q = custom.RuntimeInput{ .name = "xq", .dtype = .int8 };
    const xs = custom.RuntimeInput{ .name = "xs", .dtype = .float32 };
    const m = custom.RuntimeInput{ .name = "M_size", .dtype = .int32, .scalar = true };
    const x = custom.RuntimeInput{ .name = "x", .dtype = .bfloat16 };
    const w = custom.RuntimeInput{ .name = "w", .dtype = .int32 };
    const sc = custom.RuntimeInput{ .name = "sc", .dtype = .float32 };
    const t = custom.RuntimeTarg{ .name = "T", .value = .{ .dtype = .bfloat16 } };
    for ([_][]const u8{ "sushi_fast6_g1_regnax16", "sushi_fast6_g1_regnax32" }) |name| {
        try testing.expect(custom.resolveSpecs(metallib_specs, name, &.{ q, xs, w, sc, m }, &.{.bfloat16}, &.{ t, .{ .name = "SPLITS", .value = .{ .int = 4 } } }, &resolved));
    }
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.bfloat16}, &.{t}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_smat_w6a16", &.{ x, w, sc }, &.{.float32}, &.{t}, &resolved));
    for ([_][]const u8{ "sushi_fast6_g1_gemv_w6a16", "sushi_fast6_g1_gemv_w6a16_splitk" }) |name| {
        try testing.expect(custom.resolveSpecs(metallib_specs, name, &.{ x, w, sc }, &.{.float32}, &.{ t, .{ .name = "BM_V", .value = .{ .int = 3 } } }, &resolved));
    }
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_w6a16", &.{ x, w, sc }, &.{.float32}, &.{}, &resolved));
}

test "fast6_dense greedy head CPU bindings" {
    var out: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_greedy", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
        .{ .name = "suppress", .dtype = .bool_ },
    }, &.{.uint32}, &.{}, &out));
    for ([_]i32{ 2, 3, 4, 5, 6, 7, 8 }) |bm_v| {
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_greedy_multi", &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w", .dtype = .int32 },
            .{ .name = "sc", .dtype = .float32 },
            .{ .name = "suppress", .dtype = .bool_ },
        }, &.{.uint32}, &.{.{ .name = "BM_V", .value = .{ .int = bm_v } }}, &out));
    }
}

test "fast6_dense: pre-dequant W16 GEMM matches fused smatG1W6A16 on non-NAX" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    // Spec resolution checks for the three new pre-dequant kernels.
    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_dequant_f16", &.{
        .{ .name = "w", .dtype = .int32 },
    }, &.{.float16}, &.{}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_cast_x_f16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
    }, &.{.float16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16", &.{
        .{ .name = "x", .dtype = .float16 },
        .{ .name = "w16", .dtype = .float16 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .float16 } }}, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w16", .dtype = .float16 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { m: c_int, n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .m = 512, .n = 193, .k = 256, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x7101 },
        .{ .m = 547, .n = 129, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x7102 },
        .{ .m = 600, .n = 67, .k = 3072, .dt = .bfloat16, .out_dt = .float32, .seed = 0x7103 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ c.m, @intCast(c.k) }, c.dt, c.seed + 10);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const wi = try validateWeight(wt.w_arr, wt.sc_arr, @intCast(c.k));

        // Reference: fused smatG1W6A16 directly.
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const threads: c_int = 256;
        const grid_x: c_int = std.math.cast(c_int, @divTrunc(@as(i64, wi.n) + 63, 64) * threads) orelse return error.ShapeOverflow;
        const grid_y: c_int = std.math.cast(c_int, @divTrunc(@as(i64, c.m) + 127, 128)) orelse return error.ShapeOverflow;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ c.m, wi.n }, 2, c.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", c.dt));
        const mk_ref = try makeKernel(&g1_smat_w6a16_kernel, "sushi_fast6_g1_smat_w6a16", &.{ "x", "w", "sc" }, &.{"y"}, G1_SMAT_W6A16_SOURCE, fast6_g1_tables.MSL_GEMV_HEADER);
        var ref_outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
        try applyKernel(mk_ref, cfg, &.{ inp.arr, wt.w_arr, wt.sc_arr }, &ref_outs, s);
        defer _ = mlx.mlx_array_free(ref_outs[0]);

        // Candidate: smatG1W6A16 dispatches pre-dequant path (non-NAX, M >= 512, W16 <= 128 MiB).
        const got_arr = try smatG1W6A16(s, inp.arr, wt.w_arr, wt.sc_arr, wi, c.m, c.out_dt);
        defer _ = mlx.mlx_array_free(got_arr);

        const count = @as(usize, @intCast(c.m)) * c.n;
        const ref = try test_support.evalToF32(al, ref_outs[0], count, s);
        defer al.free(ref);
        const got = try test_support.evalToF32(al, got_arr, count, s);
        defer al.free(got);
        try testing.expect(cpuRelL2(ref, got) < 1e-5);

        // Also verify direct non-pre-cast path when x is bfloat16.
        if (c.dt == .bfloat16) {
            const w16 = try dequantG1W16(s, wt.w_arr, wi);
            defer _ = mlx.mlx_array_free(w16);
            const got_direct_arr = try gemmG1W16(s, inp.arr, w16, wt.sc_arr, wi, c.m, c.out_dt);
            defer _ = mlx.mlx_array_free(got_direct_arr);
            const got_direct = try test_support.evalToF32(al, got_direct_arr, count, s);
            defer al.free(got_direct);
            try testing.expect(cpuRelL2(ref, got_direct) < 1e-5);
        }
    }
}

test "fast6_dense: non-NAX sg8x8_f16 matches CPU ref for M=1..8 and tail N" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "SPLITS", .value = .{ .int = 4 } },
        .{ .name = "BN_TILES", .value = .{ .int = 2 } },
    }, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_sg8x8_f16_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.float32}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "SPLITS", .value = .{ .int = 8 } },
        .{ .name = "BN_TILES", .value = .{ .int = 1 } },
    }, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .n = 1031, .k = 512, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x8101 },
        .{ .n = 193, .k = 768, .dt = .float16, .out_dt = .float16, .seed = 0x8102 },
        .{ .n = 1032, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x8103 },
        .{ .n = 4096, .k = 512, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x8104 },
        .{ .n = 4105, .k = 512, .dt = .bfloat16, .out_dt = .float32, .seed = 0x8105 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        for (1..9) |m| {
            const inp = try makeSyntheticInput(al, s, &.{ @intCast(m), @intCast(c.k) }, c.dt, c.seed + m);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y = if (c.dt == .bfloat16 and c.out_dt == .float32)
                try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
            else
                try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);
            const got = try test_support.evalToF32(al, y, m * c.n, s);
            defer al.free(got);
            const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, m, c.dt);
            defer al.free(ref);
            const tol: f32 = if (c.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
            try testing.expect(cpuRelL2(ref, got) < tol);
        }
    }
}

test "fast6_dense: CPU tiled G1 scales select the last axis for both ranks" {
    if (!mlx.enable_mlx) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const data = [_]f32{ 1, 2, 3, 4 };
    for ([_][]const c_int{ &.{4}, &.{ 1, 4 } }) |shape| {
        const sc = try mlx.newData(&data, shape, .float32);
        defer _ = mlx.mlx_array_free(sc);
        const tail = try sliceG1Scales(s, sc, 2, 4);
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_array_eval(tail));
        try testing.expectEqual(2, mlx.mlx_array_size(tail));
        try testing.expectEqualSlices(f32, data[2..], mlx.mlx_array_data_float32(tail).?[0..2]);
    }
}

test "fast6_dense: CPU tiled G1 Flash widths and warm bindings" {
    for ([_]c_int{ 5632, 22528 }) |k| {
        const n: c_int = if (k == 5632) 22528 else 5632;
        const chunk = nTileChunkForW16(n, k);
        try testing.expect(chunk > 0 and chunk < n and @mod(chunk, 64) == 0);
        try testing.expect(chunk * k * 2 <= g1_dequant_max_w16_bytes);
        try testing.expect((chunk + 64) * k * 2 > g1_dequant_max_w16_bytes);
    }
    for ([_]custom.Dtype{ .float16, .bfloat16 }) |dt| {
        var resolved: custom.Resolved = undefined;
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemm_f16_tile", &.{
            .{ .name = "x", .dtype = dt },
            .{ .name = "w16", .dtype = .float16 },
            .{ .name = "sc", .dtype = .float32 },
            .{ .name = "off", .dtype = .int32 },
        }, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = dt } }}, &resolved));
        try testing.expectEqual(0, resolved.intSlice().len + resolved.flagSlice().len);
    }
}

test "fast6_dense: non-NAX BM_V=1 tg_book parity across bf16/f16/f32, bf16->f32, and tail N" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    var resolved: custom.Resolved = undefined;
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.bfloat16}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    }, &resolved));
    try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_w6a16", &.{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    }, &.{.float32}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    }, &resolved));

    const al = testing.allocator;
    const cases = [_]struct { n: usize, k: usize, dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64 }{
        .{ .n = 1031, .k = 1024, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x9101 },
        .{ .n = 1029, .k = 640, .dt = .bfloat16, .out_dt = .float32, .seed = 0x9102 },
        .{ .n = 1035, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x9103 },
        .{ .n = 1033, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x9104 },
        .{ .n = 193, .k = 768, .dt = .bfloat16, .out_dt = .bfloat16, .seed = 0x9105 },
        .{ .n = 195, .k = 640, .dt = .bfloat16, .out_dt = .float32, .seed = 0x9106 },
        .{ .n = 197, .k = 512, .dt = .float16, .out_dt = .float16, .seed = 0x9107 },
        .{ .n = 199, .k = 256, .dt = .float32, .out_dt = .float32, .seed = 0x9108 },
    };

    for (cases) |c| {
        const wt = try makeSyntheticFast6G1Weight(al, c.n, c.k, c.seed);
        defer wt.deinit(al);
        const inp = try makeSyntheticInput(al, s, &.{ 1, @intCast(c.k) }, c.dt, c.seed + 17);
        defer {
            _ = mlx.mlx_array_free(inp.arr);
            al.free(inp.f32_host);
        }
        const y = if (c.dt == .bfloat16 and c.out_dt == .float32)
            try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
        else
            try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
        defer _ = mlx.mlx_array_free(y);
        const got = try test_support.evalToF32(al, y, c.n, s);
        defer al.free(got);
        const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, 1, c.dt);
        defer al.free(ref);
        const tol: f32 = if (c.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
        try testing.expect(cpuRelL2(ref, got) < tol);
    }
}

test "fast6_dense: non-NAX BM_V=1 NR2 parity across bf16/f16/f32, bf16->f32, and tail N >= 12288" {
    try @import("tensor/api.zig").requireGpu();
    const device = @import("sushi_device");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(.from("applegpu_g13s", device.Os.parse("26.4"), false));
    defer dev_scope.end();
    try testing.expect(!nax_gate.verifyQmmNaxAvailable());

    const resolve_cases = [_]struct { x_dt: custom.Dtype, y_dt: custom.Dtype }{
        .{ .x_dt = .bfloat16, .y_dt = .bfloat16 },
        .{ .x_dt = .bfloat16, .y_dt = .float32 },
        .{ .x_dt = .float16, .y_dt = .float16 },
        .{ .x_dt = .float32, .y_dt = .float32 },
    };
    for (resolve_cases) |rc| {
        var resolved: custom.Resolved = undefined;
        try testing.expect(custom.resolveSpecs(metallib_specs, "sushi_fast6_g1_gemv_bm1_nr2_w6a16", &.{
            .{ .name = "x", .dtype = rc.x_dt },
            .{ .name = "w", .dtype = .int32 },
            .{ .name = "sc", .dtype = .float32 },
        }, &.{rc.y_dt}, &.{
            .{ .name = "T", .value = .{ .dtype = rc.x_dt } },
        }, &resolved));
    }

    const al = testing.allocator;
    const shapes = [_]struct { n: usize, k: usize, seed: u64 }{
        .{ .n = 12288, .k = 1024, .seed = 0x9201 }, // N % 16 == 0, G = 8 (exercises g + 4 < G prefetch)
        .{ .n = 12289, .k = 640, .seed = 0x9202 }, // odd N (N % 16 == 1, has_n1 = false on tail SG)
        .{ .n = 12303, .k = 640, .seed = 0x9203 }, // N % 16 == 15 (odd tail on SG 7)
    };
    const dtypes = [_]struct { dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype }{
        .{ .dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .dt = .bfloat16, .out_dt = .float32 },
        .{ .dt = .float16, .out_dt = .float16 },
        .{ .dt = .float32, .out_dt = .float32 },
    };

    for (shapes) |sh| {
        const wt = try makeSyntheticFast6G1Weight(al, sh.n, sh.k, sh.seed);
        defer wt.deinit(al);
        for (dtypes, 0..) |d, di| {
            const inp = try makeSyntheticInput(al, s, &.{ 1, @intCast(sh.k) }, d.dt, sh.seed + 17 + di);
            defer {
                _ = mlx.mlx_array_free(inp.arr);
                al.free(inp.f32_host);
            }
            const y = if (d.dt == .bfloat16 and d.out_dt == .float32)
                try linearF32Out(s, inp.arr, wt.w_arr, wt.sc_arr)
            else
                try linear(s, inp.arr, wt.w_arr, wt.sc_arr);
            defer _ = mlx.mlx_array_free(y);
            try testing.expectEqual(d.out_dt, mlx.mlx_array_dtype(y));
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(sh.n) }, mlx.getShape(y));
            const got = try test_support.evalToF32(al, y, sh.n, s);
            defer al.free(got);
            const ref = try cpuFast6G1RefRotated(al, inp.f32_host, wt, 1, d.dt);
            defer al.free(ref);
            const tol: f32 = if (d.out_dt == .bfloat16) 8.0e-3 else 1.5e-3;
            try testing.expect(cpuRelL2(ref, got) < tol);
        }
    }
}
