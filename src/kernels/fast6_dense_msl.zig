//! Pure MSL kernel sources and metallib_specs for `src/fast6_dense.zig`.
//! Imports ONLY `../tensor/metallib_custom.zig`, `fast6_g1_tables.zig`, and `fast8_dense_msl.zig` — ZERO runtime MLX/Metal imports.
const custom = @import("../tensor/metallib_custom.zig");
const fast6_g1_tables = @import("fast6_g1_tables.zig");
const fast8_dense = @import("fast8_dense_msl.zig");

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
pub const g1_regnax_header: [:0]const u8 = g1_nax_includes ++ fast6_g1_tables.MSL_GEMV_HEADER;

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
    \\const uint k_base = uint(K_OFFSET) << 7;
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
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), uint(col) + k_base, l);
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
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), uint(col) + k_base, l);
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
    \\    const float4 rot = ROTATED ? float4(xv) : fast6_g1_rotate(float4(xv), uint(col) + k_base, l);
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
    \\const bool n_ok = n < N;
    \\const int safe_n = n_ok ? n : 0;
    \\const device uint* w_row = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\const int stride = n + 1 < N ? K_words : 0;
    \\float acc[NR][BM_V] = {};
    \\int g = int(lane >> 3u);
    \\if (n_ok && g < G) {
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

pub const greedy_source =
    \\using T = bfloat;
    \\constexpr int BM_V = 1;
++ "\n" ++ g1_dot ++ "\n" ++
    \\const float2 scores = float2(
    \\    n < N ? simd_sum(acc[0][0]) * sc[n] : -INFINITY,
    \\    n + 1 < N ? simd_sum(acc[1][0]) * sc[n + 1] : -INFINITY);
    \\const uint first = uint(n);
++ "\n" ++ fast8_dense.greedy_tile;

// Single-weight-pass multi-row greedy argmax for BM_V in 2..8.
// Reads each lm_head weight block ONCE across all BM_V rows and emits exact per-row
// IEEE-ordered (key, id) pairs identical to sushi_fast6_g1_greedy (BM_V = 1).
pub const greedy_multi_source =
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
    \\const bool n_ok = n < N;
    \\const int safe_n = n_ok ? n : 0;
    \\const device uint* w_row = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\const device ushort* meta_ptr = (const device ushort*)(w_row + int64_t(G) * 24);
    \\const int64_t stride = n + 1 < N ? int64_t(K_words) : 0;
    \\float acc0[BM_V] = {};
    \\float acc1[BM_V] = {};
    \\int g = int(lane >> 3u);
    \\if (n_ok && g < G) {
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
    \\const float ws0 = n < N ? sc[n] : 0.0f;
    \\const float ws1 = n + 1 < N ? sc[n + 1] : 0.0f;
    \\threadgroup uint2 local[4][BM_V];
    \\#pragma clang loop unroll(full)
    \\for (short r = 0; r < BM_V; r++) {
    \\  const float2 scores = float2(
    \\      n < N ? simd_sum(acc0[r]) * ws0 : -INFINITY,
    \\      n + 1 < N ? simd_sum(acc1[r]) * ws1 : -INFINITY);
    \\  if (lane == 0u) {
    \\    uint2 best = uint2(0u, UINT_MAX);
    \\    for (uint i = 0u; i < 2u; ++i) {
    \\      if (uint(n) + i >= uint(N)) break;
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
    \\  ((device uint2*)pairs)[lane * threadgroups_per_grid.x + threadgroup_position_in_grid.x] = winner;
    \\}
;

pub const greedy_pick_source =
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
    \\const int n = int(threadgroup_position_in_grid.x) * 8 + int(sg);
    \\const uint lk = lane & 7u;
    \\const uint meta_shift = (lane & 8u) << 1u;
    \\int g = int(lane >> 3u);
    \\const bool active = (n < N);
    \\const device uint* w_row = active ? (const device uint*)(w + int64_t(n) * K_words) : (const device uint*)w;
    \\const device uint* meta_u32 = w_row + int64_t(G) * 24;
    \\Fast6G1Block16 next = {};
    \\if (active && g < G) {
    \\  const uint mw = meta_u32[g >> 1];
    \\  next = fast6_g1_load16(w_row + int64_t(g) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (!active) return;
    \\const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\float acc = 0.0f;
    \\if (g < G) {
    \\  for (; g < G; g += 4) {
    \\    const device T* xp = x + g * 128 + lk * 16;
    \\    constexpr bool use_h4 = metal::is_same_v<T, half> && !metal::is_same_v<Y, float>;
    \\    uint4 p0 = uint4(0u), p1 = uint4(0u);
    \\    float4 xf0 = float4(0.0f), xf1 = float4(0.0f), xf2 = float4(0.0f), xf3 = float4(0.0f);
    \\    if constexpr (sizeof(T) == 2) {
    \\      p0 = ((const device uint4*)xp)[0];
    \\      p1 = ((const device uint4*)xp)[1];
    \\    } else {
    \\      xf0 = ((const device float4*)xp)[0];
    \\      xf1 = ((const device float4*)xp)[1];
    \\      xf2 = ((const device float4*)xp)[2];
    \\      xf3 = ((const device float4*)xp)[3];
    \\    }
    \\    const Fast6G1Block16 cur = next;
    \\    if (g + 4 < G) {
    \\      const uint mw = meta_u32[(g + 4) >> 1];
    \\      next = fast6_g1_load16(w_row + int64_t(g + 4) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\    }
    \\    half4 q0, q1, q2, q3;
    \\    fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\    if constexpr (use_h4) {
    \\      acc += (float(dot(as_type<half4>(p0.xy), q0)) + float(dot(as_type<half4>(p0.zw), q1))) +
    \\             (float(dot(as_type<half4>(p1.xy), q2)) + float(dot(as_type<half4>(p1.zw), q3)));
    \\    } else if constexpr (sizeof(T) == 2) {
    \\      acc += (dot(float4(as_type<vec<T, 4>>(p0.xy)), float4(q0)) +
    \\              dot(float4(as_type<vec<T, 4>>(p0.zw)), float4(q1))) +
    \\             (dot(float4(as_type<vec<T, 4>>(p1.xy)), float4(q2)) +
    \\              dot(float4(as_type<vec<T, 4>>(p1.zw)), float4(q3)));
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

// 8-SG 1-row/SG TG-staged FP16 LUT + meta_u32 prefetch generalized to BM_V = 1..8.
// Scalar accumulators and row temporaries keep air-opt -O2 at 0 B local alloca.
// Matches `bm1` / `bm1_nr2` FP32 reduction order identically across rows = 1..8.
pub const G1_GEMV_W6A16_SOURCE: [:0]const u8 =
    \\using Y = metal::remove_addrspace_t<metal::remove_reference_t<decltype(y[0])>>;
    \\const int M = x_shape[0];
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int K_words = w_shape[1];
    \\const int G = K >> 7;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\threadgroup uint4 tg_book_u4[256];
    \\tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid];
    \\const int n = int(threadgroup_position_in_grid.x) * 8 + int(sg);
    \\const int row_base = int(threadgroup_position_in_grid.y) * BM_V;
    \\const uint lk = lane & 7u;
    \\const uint meta_shift = (lane & 8u) << 1u;
    \\int g = int(lane >> 3u);
    \\const bool active = (n < N) && (row_base < M);
    \\const device uint* w_row = active ? (const device uint*)(w + int64_t(n) * K_words) : (const device uint*)w;
    \\const device uint* meta_u32 = w_row + int64_t(G) * 24;
    \\Fast6G1Block16 next = {};
    \\if (active && g < G) {
    \\  const uint mw = meta_u32[g >> 1];
    \\  next = fast6_g1_load16(w_row + int64_t(g) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (!active) return;
    \\const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\constexpr bool use_h4 = metal::is_same_v<T, half> && !metal::is_same_v<Y, float>;
    \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    \\#define G1_GEMV_ROW_H4(R, ACC) if constexpr (BM_V > (R)) { const int _r = (BM_V == 8) ? min(row_base + (R), M - 1) : (row_base + (R)); const device T* _xp = x + int64_t(_r) * K + k_off; const uint4 _u0 = ((const device uint4*)_xp)[0]; const uint4 _u1 = ((const device uint4*)_xp)[1]; ACC += (float(dot(as_type<half4>(_u0.xy), q0)) + float(dot(as_type<half4>(_u0.zw), q1))) + (float(dot(as_type<half4>(_u1.xy), q2)) + float(dot(as_type<half4>(_u1.zw), q3))); }
    \\#define G1_GEMV_ROW_F32(R, ACC) if constexpr (BM_V > (R)) { const int _r = (BM_V == 8) ? min(row_base + (R), M - 1) : (row_base + (R)); const device T* _xp = x + int64_t(_r) * K + k_off; const uint4 _u0 = ((const device uint4*)_xp)[0]; const uint4 _u1 = ((const device uint4*)_xp)[1]; ACC += (dot(float4(as_type<vec<T, 4>>(_u0.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(_u0.zw)), fq1)) + (dot(float4(as_type<vec<T, 4>>(_u1.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(_u1.zw)), fq3)); }
    \\#define G1_GEMV_ROW_F32IN(R, ACC) if constexpr (BM_V > (R)) { const int _r = (BM_V == 8) ? min(row_base + (R), M - 1) : (row_base + (R)); const device T* _xp = x + int64_t(_r) * K + k_off; const float4 _v0 = ((const device float4*)_xp)[0]; const float4 _v1 = ((const device float4*)_xp)[1]; const float4 _v2 = ((const device float4*)_xp)[2]; const float4 _v3 = ((const device float4*)_xp)[3]; ACC += (dot(_v0, fq0) + dot(_v1, fq1)) + (dot(_v2, fq2) + dot(_v3, fq3)); }
    \\if (g < G) {
    \\  for (; g < G; g += 4) {
    \\    const int k_off = g * 128 + int(lk) * 16;
    \\    if constexpr (sizeof(T) == 2) {
    \\      const device T* xp0 = x + int64_t(row_base) * K + k_off;
    \\      const uint4 p0_0 = ((const device uint4*)xp0)[0];
    \\      const uint4 p1_0 = ((const device uint4*)xp0)[1];
    \\      uint4 p0_1 = uint4(0u), p1_1 = uint4(0u);
    \\      if constexpr (BM_V >= 2) {
    \\        const int r1 = (BM_V == 8) ? min(row_base + 1, M - 1) : (row_base + 1);
    \\        const device T* xp1 = x + int64_t(r1) * K + k_off;
    \\        p0_1 = ((const device uint4*)xp1)[0];
    \\        p1_1 = ((const device uint4*)xp1)[1];
    \\      }
    \\      const Fast6G1Block16 cur = next;
    \\      if (g + 4 < G) {
    \\        const uint mw = meta_u32[(g + 4) >> 1];
    \\        next = fast6_g1_load16(w_row + int64_t(g + 4) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\      }
    \\      half4 q0, q1, q2, q3;
    \\      fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\      if constexpr (use_h4) {
    \\        a0 += (float(dot(as_type<half4>(p0_0.xy), q0)) + float(dot(as_type<half4>(p0_0.zw), q1))) +
    \\              (float(dot(as_type<half4>(p1_0.xy), q2)) + float(dot(as_type<half4>(p1_0.zw), q3)));
    \\        if constexpr (BM_V >= 2) {
    \\          a1 += (float(dot(as_type<half4>(p0_1.xy), q0)) + float(dot(as_type<half4>(p0_1.zw), q1))) +
    \\                (float(dot(as_type<half4>(p1_1.xy), q2)) + float(dot(as_type<half4>(p1_1.zw), q3)));
    \\        }
    \\        G1_GEMV_ROW_H4(2, a2);
    \\        G1_GEMV_ROW_H4(3, a3);
    \\        G1_GEMV_ROW_H4(4, a4);
    \\        G1_GEMV_ROW_H4(5, a5);
    \\        G1_GEMV_ROW_H4(6, a6);
    \\        G1_GEMV_ROW_H4(7, a7);
    \\      } else {
    \\        const float4 fq0 = float4(q0), fq1 = float4(q1), fq2 = float4(q2), fq3 = float4(q3);
    \\        a0 += (dot(float4(as_type<vec<T, 4>>(p0_0.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(p0_0.zw)), fq1)) +
    \\              (dot(float4(as_type<vec<T, 4>>(p1_0.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(p1_0.zw)), fq3));
    \\        if constexpr (BM_V >= 2) {
    \\          a1 += (dot(float4(as_type<vec<T, 4>>(p0_1.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(p0_1.zw)), fq1)) +
    \\                (dot(float4(as_type<vec<T, 4>>(p1_1.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(p1_1.zw)), fq3));
    \\        }
    \\        G1_GEMV_ROW_F32(2, a2);
    \\        G1_GEMV_ROW_F32(3, a3);
    \\        G1_GEMV_ROW_F32(4, a4);
    \\        G1_GEMV_ROW_F32(5, a5);
    \\        G1_GEMV_ROW_F32(6, a6);
    \\        G1_GEMV_ROW_F32(7, a7);
    \\      }
    \\    } else {
    \\      const device T* xp0 = x + int64_t(row_base) * K + k_off;
    \\      const float4 v0_0 = ((const device float4*)xp0)[0];
    \\      const float4 v1_0 = ((const device float4*)xp0)[1];
    \\      const float4 v2_0 = ((const device float4*)xp0)[2];
    \\      const float4 v3_0 = ((const device float4*)xp0)[3];
    \\      float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    \\      if constexpr (BM_V >= 2) {
    \\        const int r1 = (BM_V == 8) ? min(row_base + 1, M - 1) : (row_base + 1);
    \\        const device T* xp1 = x + int64_t(r1) * K + k_off;
    \\        v0_1 = ((const device float4*)xp1)[0];
    \\        v1_1 = ((const device float4*)xp1)[1];
    \\        v2_1 = ((const device float4*)xp1)[2];
    \\        v3_1 = ((const device float4*)xp1)[3];
    \\      }
    \\      const Fast6G1Block16 cur = next;
    \\      if (g + 4 < G) {
    \\        const uint mw = meta_u32[(g + 4) >> 1];
    \\        next = fast6_g1_load16(w_row + int64_t(g + 4) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\      }
    \\      half4 q0, q1, q2, q3;
    \\      fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\      const float4 fq0 = float4(q0), fq1 = float4(q1), fq2 = float4(q2), fq3 = float4(q3);
    \\      a0 += (dot(v0_0, fq0) + dot(v1_0, fq1)) + (dot(v2_0, fq2) + dot(v3_0, fq3));
    \\      if constexpr (BM_V >= 2) {
    \\        a1 += (dot(v0_1, fq0) + dot(v1_1, fq1)) + (dot(v2_1, fq2) + dot(v3_1, fq3));
    \\      }
    \\      G1_GEMV_ROW_F32IN(2, a2);
    \\      G1_GEMV_ROW_F32IN(3, a3);
    \\      G1_GEMV_ROW_F32IN(4, a4);
    \\      G1_GEMV_ROW_F32IN(5, a5);
    \\      G1_GEMV_ROW_F32IN(6, a6);
    \\      G1_GEMV_ROW_F32IN(7, a7);
    \\    }
    \\  }
    \\}
    \\#undef G1_GEMV_ROW_H4
    \\#undef G1_GEMV_ROW_F32
    \\#undef G1_GEMV_ROW_F32IN
    \\const float ws = sc[n];
    \\#define G1_GEMV_STORE(R, ACC) if constexpr (BM_V > (R)) { const float _sum = simd_sum(ACC); const int _row = row_base + (R); if (lane == 0u && (BM_V <= 7 || _row < M)) y[int64_t(_row) * N + n] = Y(_sum * ws); }
    \\G1_GEMV_STORE(0, a0);
    \\G1_GEMV_STORE(1, a1);
    \\G1_GEMV_STORE(2, a2);
    \\G1_GEMV_STORE(3, a3);
    \\G1_GEMV_STORE(4, a4);
    \\G1_GEMV_STORE(5, a5);
    \\G1_GEMV_STORE(6, a6);
    \\G1_GEMV_STORE(7, a7);
    \\#undef G1_GEMV_STORE
;

// Split K across eight SIMD groups uniformly for BM_V = 1..8 (256 threads, <= 5120 B TG).
// Scalar accumulators and row temporaries keep air-opt -O2 at 0 B local alloca.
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
    \\constexpr uint NSG = 8u;
    \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    \\float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    \\{
    \\  const uint tid = sg * 32u + lane;
    \\  threadgroup uint4 tg_book_u4[256];
    \\  tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_F16)[tid];
    \\  const device uint* meta_u32 = w_row + int64_t(G) * 24;
    \\  const uint meta_shift = (sg & 1u) << 4u;
    \\  int g = int(sg);
    \\  Fast6G1Block16 next = {};
    \\  if (row_base < M && g < G) {
    \\    const uint mw = meta_u32[g >> 1];
    \\    next = fast6_g1_load16(w_row + int64_t(g) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (row_base >= M) return;
    \\  const threadgroup half* tg_book = (const threadgroup half*)tg_book_u4;
    \\  #define G1_SK_ROW_F32(R, ACC) if constexpr (BM_V > (R)) { const int _r = (BM_V == 8) ? min(row_base + (R), M - 1) : (row_base + (R)); const device T* _xp = x + int64_t(_r) * K + k_off; const uint4 _u0 = ((const device uint4*)_xp)[0]; const uint4 _u1 = ((const device uint4*)_xp)[1]; ACC += (dot(float4(as_type<vec<T, 4>>(_u0.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(_u0.zw)), fq1)) + (dot(float4(as_type<vec<T, 4>>(_u1.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(_u1.zw)), fq3)); }
    \\  #define G1_SK_ROW_F32IN(R, ACC) if constexpr (BM_V > (R)) { const int _r = (BM_V == 8) ? min(row_base + (R), M - 1) : (row_base + (R)); const device T* _xp = x + int64_t(_r) * K + k_off; const float4 _v0 = ((const device float4*)_xp)[0]; const float4 _v1 = ((const device float4*)_xp)[1]; const float4 _v2 = ((const device float4*)_xp)[2]; const float4 _v3 = ((const device float4*)_xp)[3]; ACC += (dot(_v0, fq0) + dot(_v1, fq1)) + (dot(_v2, fq2) + dot(_v3, fq3)); }
    \\  if (g < G) {
    \\    for (; g < G; g += int(NSG)) {
    \\      const int k_off = g * 128 + int(lk) * 16;
    \\      if constexpr (sizeof(T) == 2) {
    \\        const device T* xp0 = x + int64_t(row_base) * K + k_off;
    \\        const uint4 p0_0 = ((const device uint4*)xp0)[0];
    \\        const uint4 p1_0 = ((const device uint4*)xp0)[1];
    \\        uint4 p0_1 = uint4(0u), p1_1 = uint4(0u);
    \\        if constexpr (BM_V >= 2) {
    \\          const int r1 = (BM_V == 8) ? min(row_base + 1, M - 1) : (row_base + 1);
    \\          const device T* xp1 = x + int64_t(r1) * K + k_off;
    \\          p0_1 = ((const device uint4*)xp1)[0];
    \\          p1_1 = ((const device uint4*)xp1)[1];
    \\        }
    \\        const Fast6G1Block16 cur = next;
    \\        if (g + int(NSG) < G) {
    \\          const uint mw = meta_u32[(g + int(NSG)) >> 1];
    \\          next = fast6_g1_load16(w_row + int64_t(g + int(NSG)) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\        }
    \\        half4 q0, q1, q2, q3;
    \\        fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\        const float4 fq0 = float4(q0), fq1 = float4(q1), fq2 = float4(q2), fq3 = float4(q3);
    \\        a0 += (dot(float4(as_type<vec<T, 4>>(p0_0.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(p0_0.zw)), fq1)) +
    \\              (dot(float4(as_type<vec<T, 4>>(p1_0.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(p1_0.zw)), fq3));
    \\        if constexpr (BM_V >= 2) {
    \\          a1 += (dot(float4(as_type<vec<T, 4>>(p0_1.xy)), fq0) + dot(float4(as_type<vec<T, 4>>(p0_1.zw)), fq1)) +
    \\                (dot(float4(as_type<vec<T, 4>>(p1_1.xy)), fq2) + dot(float4(as_type<vec<T, 4>>(p1_1.zw)), fq3));
    \\        }
    \\        G1_SK_ROW_F32(2, a2);
    \\        G1_SK_ROW_F32(3, a3);
    \\        G1_SK_ROW_F32(4, a4);
    \\        G1_SK_ROW_F32(5, a5);
    \\        G1_SK_ROW_F32(6, a6);
    \\        G1_SK_ROW_F32(7, a7);
    \\      } else {
    \\        const device T* xp0 = x + int64_t(row_base) * K + k_off;
    \\        const float4 v0_0 = ((const device float4*)xp0)[0];
    \\        const float4 v1_0 = ((const device float4*)xp0)[1];
    \\        const float4 v2_0 = ((const device float4*)xp0)[2];
    \\        const float4 v3_0 = ((const device float4*)xp0)[3];
    \\        float4 v0_1 = float4(0.0f), v1_1 = float4(0.0f), v2_1 = float4(0.0f), v3_1 = float4(0.0f);
    \\        if constexpr (BM_V >= 2) {
    \\          const int r1 = (BM_V == 8) ? min(row_base + 1, M - 1) : (row_base + 1);
    \\          const device T* xp1 = x + int64_t(r1) * K + k_off;
    \\          v0_1 = ((const device float4*)xp1)[0];
    \\          v1_1 = ((const device float4*)xp1)[1];
    \\          v2_1 = ((const device float4*)xp1)[2];
    \\          v3_1 = ((const device float4*)xp1)[3];
    \\        }
    \\        const Fast6G1Block16 cur = next;
    \\        if (g + int(NSG) < G) {
    \\          const uint mw = meta_u32[(g + int(NSG)) >> 1];
    \\          next = fast6_g1_load16(w_row + int64_t(g + int(NSG)) * 24, (mw >> meta_shift) & 0xFFFFu, lk);
    \\        }
    \\        half4 q0, q1, q2, q3;
    \\        fast6_g1_decode16_tg(cur, tg_book, lk, q0, q1, q2, q3);
    \\        const float4 fq0 = float4(q0), fq1 = float4(q1), fq2 = float4(q2), fq3 = float4(q3);
    \\        a0 += (dot(v0_0, fq0) + dot(v1_0, fq1)) + (dot(v2_0, fq2) + dot(v3_0, fq3));
    \\        if constexpr (BM_V >= 2) {
    \\          a1 += (dot(v0_1, fq0) + dot(v1_1, fq1)) + (dot(v2_1, fq2) + dot(v3_1, fq3));
    \\        }
    \\        G1_SK_ROW_F32IN(2, a2);
    \\        G1_SK_ROW_F32IN(3, a3);
    \\        G1_SK_ROW_F32IN(4, a4);
    \\        G1_SK_ROW_F32IN(5, a5);
    \\        G1_SK_ROW_F32IN(6, a6);
    \\        G1_SK_ROW_F32IN(7, a7);
    \\      }
    \\    }
    \\  }
    \\  #undef G1_SK_ROW_F32
    \\  #undef G1_SK_ROW_F32IN
    \\}
    \\constexpr int pitch = 4 * BM_V;
    \\threadgroup float red[NSG * pitch];
    \\#define G1_SK_SAVE(R, ACC) if constexpr (BM_V > (R)) { float _s = ACC; _s += simd_shuffle_xor(_s, 4); _s += simd_shuffle_xor(_s, 2); _s += simd_shuffle_xor(_s, 1); if (lk == 0u) red[sg * pitch + rn * uint(BM_V) + uint(R)] = _s; }
    \\G1_SK_SAVE(0, a0);
    \\G1_SK_SAVE(1, a1);
    \\G1_SK_SAVE(2, a2);
    \\G1_SK_SAVE(3, a3);
    \\G1_SK_SAVE(4, a4);
    \\G1_SK_SAVE(5, a5);
    \\G1_SK_SAVE(6, a6);
    \\G1_SK_SAVE(7, a7);
    \\#undef G1_SK_SAVE
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lk == 0u && n < N) {
    \\  const float ws = sc[safe_n];
    \\  #define G1_SK_STORE(R) if constexpr (BM_V > (R)) { const int _row = row_base + (R); if (_row < M) { const uint _off = rn * uint(BM_V) + uint(R); float _total = red[0u * pitch + _off]; _total += red[1u * pitch + _off]; _total += red[2u * pitch + _off]; _total += red[3u * pitch + _off]; _total += red[4u * pitch + _off]; _total += red[5u * pitch + _off]; _total += red[6u * pitch + _off]; _total += red[7u * pitch + _off]; y[int64_t(_row) * N + n] = Y(_total * ws); } }
    \\  G1_SK_STORE(0);
    \\  G1_SK_STORE(1);
    \\  G1_SK_STORE(2);
    \\  G1_SK_STORE(3);
    \\  G1_SK_STORE(4);
    \\  G1_SK_STORE(5);
    \\  G1_SK_STORE(6);
    \\  G1_SK_STORE(7);
    \\  #undef G1_SK_STORE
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

pub const G1_REGNAX16_SOURCE = "constexpr int BM = 16;\n" ++ g1_regnax_body;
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
    \\const uint n0 = uint(tile_n) * 64u;
    \\const uint sg_id = simdgroup_index_in_threadgroup;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint m0 = uint(tile_m) * uint(BM_TILE) + sg_id * 16u;
    \\const uint b_idx = uint(threadgroup_position_in_grid.z);
    \\constexpr int NSG = BM_TILE / 16;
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
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 32; ++i) c[i] = 0;
    \\
    \\device int8_t* xq_base = const_cast<device int8_t*>(xq) + (int64_t(b_idx) * RPAD + int64_t(m0)) * K;
    \\
    \\if constexpr (NSG == 8) {
    \\  // BM_TILE=128 (256 threads): BK=64 single-buffered (5,120 B) + 2 KiB LUT + 288 B mask = 7,456 B <= 8 KiB.
    \\  constexpr uint BKP = 80u;
    \\  threadgroup uint4 ws_tg_raw[64u * (BKP / 16u)];
    \\  threadgroup uint4 tg_book_u4[128];
    \\  alignas(16) threadgroup ushort tg_g1_high[128];
    \\  alignas(16) threadgroup ushort tg_g1_low[16];
    \\  threadgroup int8_t* ws_tg = (threadgroup int8_t*)ws_tg_raw;
    \\  const threadgroup char* tg_book = (const threadgroup char*)tg_book_u4;
    \\  if (tid < 128u) {
    \\    tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_I8)[tid];
    \\    tg_g1_high[tid] = g1_high[tid];
    \\  }
    \\  if (tid < 16u) tg_g1_low[tid] = g1_low[tid];
    \\  const uint w_row = tid >> 2u;
    \\  const uint w_sub = tid & 3u;
    \\  const uint safe_n = min(n0 + w_row, uint(N - 1));
    \\  const device uint* w_row_ptr = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\  const device uint* meta_u32 = w_row_ptr + int64_t(G) * 24;
    \\  const uint total_steps = G << 1u;
    \\  // Overlap step 0 global weight load with initial TG LUT setup barrier.
    \\  uint cur_meta = meta_u32[0] & 0xFFFFu;
    \\  uint2 cur_h2 = ((const device uint2*)w_row_ptr)[w_sub];
    \\  uint cur_l4 = w_row_ptr[16u + w_sub];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  {
    \\    const threadgroup char* row_lut = tg_book + ((cur_meta & 15u) << 7u);
    \\    const uint inv = popcount((cur_meta >> 8u) & (8u | w_sub)) & 1u;
    \\    const uint mask16 = uint(tg_g1_high[(cur_meta >> 12u) * 8u + w_sub]) ^ uint(tg_g1_low[(cur_meta >> 4u) & 15u]) ^ (0u - inv);
    \\    const char4 q0 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.x & 0xFFFFu), uchar( cur_l4         & 0xFFu),  mask16         & 15u);
    \\    const char4 q1 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.x >> 16u),    uchar((cur_l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\    const char4 q2 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.y & 0xFFFFu), uchar((cur_l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\    const char4 q3 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.y >> 16u),    uchar((cur_l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\    *(threadgroup uint4*)(ws_tg + w_row * BKP + w_sub * 16u) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    \\  }
    \\  // Prefetch step 1 (g=0, half=1) before barrier + back-to-back NAX MMAs.
    \\  uint next_meta = cur_meta;
    \\  uint2 next_h2 = ((const device uint2*)w_row_ptr)[4u + w_sub];
    \\  uint next_l4 = w_row_ptr[20u + w_sub];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(disable)
    \\  for (uint step = 0u; step < total_steps; ++step) {
    \\    const uint k_base = step << 6u;
    \\    #pragma clang loop unroll(disable)
    \\    for (uint sk = 0u; sk < 2u; ++sk) {
    \\      at_t a_blk(xq_base + k_base + (sk << 5u), ext_a(), array<int, 2>{1, K});
    \\      bt_t b_blk(ws_tg + (sk << 5u), ext_b(), array<int, 2>{1, int(BKP)});
    \\      op.run(a_blk, b_blk, c);
    \\    }
    \\    const uint s_next = step + 1u;
    \\    if (s_next < total_steps) {
    \\      const uint sub16 = ((s_next & 1u) << 2u) | w_sub;
    \\      const threadgroup char* row_lut = tg_book + ((next_meta & 15u) << 7u);
    \\      const uint inv = popcount((next_meta >> 8u) & (8u | sub16)) & 1u;
    \\      const uint mask16 = uint(tg_g1_high[(next_meta >> 12u) * 8u + sub16]) ^ uint(tg_g1_low[(next_meta >> 4u) & 15u]) ^ (0u - inv);
    \\      const char4 q0 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.x & 0xFFFFu), uchar( next_l4         & 0xFFu),  mask16         & 15u);
    \\      const char4 q1 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.x >> 16u),    uchar((next_l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\      const char4 q2 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.y & 0xFFFFu), uchar((next_l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\      const char4 q3 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.y >> 16u),    uchar((next_l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\      const uint4 q_pack = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      *(threadgroup uint4*)(ws_tg + w_row * BKP + w_sub * 16u) = q_pack;
    \\      const uint s_pref = step + 2u;
    \\      if (s_pref < total_steps) {
    \\        const uint g_p = s_pref >> 1u;
    \\        const uint sub_p = ((s_pref & 1u) << 2u) | w_sub;
    \\        const device uint* blk_p = w_row_ptr + int64_t(g_p) * 24;
    \\        const uint mw = meta_u32[g_p >> 1u];
    \\        next_meta = (mw >> ((g_p & 1u) << 4u)) & 0xFFFFu;
    \\        next_h2 = ((const device uint2*)blk_p)[sub_p];
    \\        next_l4 = blk_p[16u + sub_p];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\} else {
    \\  // BM_TILE=64 (128 threads): BK=32 double-buffered (6,144 B) + 2 KiB LUT = 8,192 B <= 8 KiB.
    \\  constexpr uint BKP = 48u;
    \\  threadgroup uint4 ws_tg_raw[2u * 64u * (BKP / 16u)];
    \\  threadgroup uint4 tg_book_u4[128];
    \\  threadgroup int8_t* ws_tg = (threadgroup int8_t*)ws_tg_raw;
    \\  const threadgroup char* tg_book = (const threadgroup char*)tg_book_u4;
    \\  tg_book_u4[tid] = ((const constant uint4*)FAST6_G1_BOOK_I8)[tid];
    \\  const uint w_row = tid >> 1u;
    \\  const uint w_sub = tid & 1u;
    \\  const uint safe_n = min(n0 + w_row, uint(N - 1));
    \\  const device uint* w_row_ptr = (const device uint*)(w + int64_t(safe_n) * K_words);
    \\  const device uint* meta_u32 = w_row_ptr + int64_t(G) * 24;
    \\  const uint total_steps = G << 2u;
    \\  uint cur_meta = meta_u32[0] & 0xFFFFu;
    \\  uint2 cur_h2 = ((const device uint2*)w_row_ptr)[w_sub];
    \\  uint cur_l4 = w_row_ptr[16u + w_sub];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  {
    \\    const threadgroup char* row_lut = tg_book + ((cur_meta & 15u) << 7u);
    \\    const uint mask16 = fast6_g1_ebch12_sub16_mask(cur_meta >> 4u, w_sub);
    \\    const char4 q0 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.x & 0xFFFFu), uchar( cur_l4         & 0xFFu),  mask16         & 15u);
    \\    const char4 q1 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.x >> 16u),    uchar((cur_l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\    const char4 q2 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.y & 0xFFFFu), uchar((cur_l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\    const char4 q3 = fast6_g1_decode4_tg(row_lut, ushort(cur_h2.y >> 16u),    uchar((cur_l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\    *(threadgroup uint4*)(ws_tg + w_row * BKP + w_sub * 16u) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    \\  }
    \\  uint next_meta = cur_meta;
    \\  uint2 next_h2 = ((const device uint2*)w_row_ptr)[2u + w_sub];
    \\  uint next_l4 = w_row_ptr[18u + w_sub];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(disable)
    \\  for (uint step = 0u; step < total_steps; ++step) {
    \\    threadgroup int8_t* cur_buf = ws_tg + (step & 1u) * (64u * BKP);
    \\    at_t a_blk(xq_base + (step << 5u), ext_a(), array<int, 2>{1, K});
    \\    bt_t b_blk(cur_buf, ext_b(), array<int, 2>{1, int(BKP)});
    \\    op.run(a_blk, b_blk, c);
    \\    const uint s_next = step + 1u;
    \\    if (s_next < total_steps) {
    \\      const uint sub16 = ((s_next & 3u) << 1u) | w_sub;
    \\      const threadgroup char* row_lut = tg_book + ((next_meta & 15u) << 7u);
    \\      const uint mask16 = fast6_g1_ebch12_sub16_mask(next_meta >> 4u, sub16);
    \\      const char4 q0 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.x & 0xFFFFu), uchar( next_l4         & 0xFFu),  mask16         & 15u);
    \\      const char4 q1 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.x >> 16u),    uchar((next_l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\      const char4 q2 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.y & 0xFFFFu), uchar((next_l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\      const char4 q3 = fast6_g1_decode4_tg(row_lut, ushort(next_h2.y >> 16u),    uchar((next_l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\      threadgroup int8_t* dst_buf = ws_tg + (s_next & 1u) * (64u * BKP);
    \\      *(threadgroup uint4*)(dst_buf + w_row * BKP + w_sub * 16u) = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    \\      const uint s_pref = step + 2u;
    \\      if (s_pref < total_steps) {
    \\        const uint g_p = s_pref >> 2u;
    \\        const uint sub_p = ((s_pref & 3u) << 1u) | w_sub;
    \\        const device uint* blk_p = w_row_ptr + int64_t(g_p) * 24;
    \\        const uint mw = meta_u32[g_p >> 1u];
    \\        next_meta = (mw >> ((g_p & 1u) << 4u)) & 0xFFFFu;
    \\        next_h2 = ((const device uint2*)blk_p)[sub_p];
    \\        next_l4 = blk_p[16u + sub_p];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\
    \\const int rows = min(16, M - int(m0));
    \\if (rows <= 0 || int(n0) >= N) return;
    \\const int cols = min(64, N - int(n0));
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint qid = lane >> 2u;
    \\const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    \\const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    \\const device float* xs_b = xs + int64_t(b_idx) * RPAD + m0;
    \\device T* y_out = y + (int64_t(b_idx) * M + int64_t(m0)) * N + n0;
    \\const device float* sc_n = sc + n0;
    \\if (rows == 16 && cols == 64 && (N & 3) == 0) {
    \\  const float xs0 = xs_b[fm];
    \\  const float xs1 = xs_b[fm + 8u];
    \\  #pragma clang loop unroll(full)
    \\  for (short nb = 0; nb < 4; ++nb) {
    \\    const uint c0 = uint(nb) * 16u + fn;
    \\    const float4 sw = *(const device float4*)(sc_n + c0);
    \\    const float4 v0 = float4(float(c[nb * 8 + 0]), float(c[nb * 8 + 1]), float(c[nb * 8 + 2]), float(c[nb * 8 + 3])) * (xs0 * sw);
    \\    const float4 v1 = float4(float(c[nb * 8 + 4]), float(c[nb * 8 + 5]), float(c[nb * 8 + 6]), float(c[nb * 8 + 7])) * (xs1 * sw);
    \\    *(device vec<T, 4>*)(y_out + int64_t(fm) * N + c0) = vec<T, 4>(
    \\        static_cast<T>(v0.x), static_cast<T>(v0.y), static_cast<T>(v0.z), static_cast<T>(v0.w));
    \\    *(device vec<T, 4>*)(y_out + int64_t(fm + 8u) * N + c0) = vec<T, 4>(
    \\        static_cast<T>(v1.x), static_cast<T>(v1.y), static_cast<T>(v1.z), static_cast<T>(v1.w));
    \\  }
    \\} else {
    \\  const float xs0 = (int(fm) < rows) ? xs_b[fm] : 0.0f;
    \\  const float xs1 = (int(fm + 8u) < rows) ? xs_b[fm + 8u] : 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (short nb = 0; nb < 4; ++nb) {
    \\    const uint c0 = uint(nb) * 16u + fn;
    \\    if (int(fm) < rows) {
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 4; ++j) {
    \\        if (int(c0 + uint(j)) < cols) {
    \\          y_out[int64_t(fm) * N + c0 + uint(j)] = static_cast<T>(float(c[nb * 8 + j]) * (xs0 * sc_n[c0 + uint(j)]));
    \\        }
    \\      }
    \\    }
    \\    if (int(fm + 8u) < rows) {
    \\      #pragma clang loop unroll(full)
    \\      for (short j = 0; j < 4; ++j) {
    \\        if (int(c0 + uint(j)) < cols) {
    \\          y_out[int64_t(fm + 8u) * N + c0 + uint(j)] = static_cast<T>(float(c[nb * 8 + 4 + j]) * (xs1 * sc_n[c0 + uint(j)]));
    \\        }
    \\      }
    \\    }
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
pub const g1_gather_source: [:0]const u8 = g1_dequant_grid ++ "\n" ++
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
        .params = &.{ act, .{ .name = "ROTATED", .kind = .fc_int, .ints = &.{ 0, 1 }, .default_int = 0 }, .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 } },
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
        .header = if (custom.is_codegen) g1_regnax_header else "",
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
