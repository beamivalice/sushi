//! Zero-copy affine 4/5/6/8-bit `int8 x int8 -> int32` NAX prefill (group_size in {64, 128}).
//!
//! Quantizes fp16/bf16 activations per row and 64-element group to symmetric `int8`
//! (`xq` `[rpad, K]`) plus fp32 `(scale, qsum)` pairs (`xs` `[rpad, 2 * K/64]`), then
//! unpacks standard MLX packed affine weights (`w`, `scales`, `biases`) directly into
//! threadgroup `int8_t` with zero shadow weights and zero fp16/bf16 decoded-weight
//! middleman, accumulating `int8 x int8 -> int32` on M5 NAX `matmul2d(16, 64, 32)`
//! and folding `x_scale * (w_scale * C + qsum * (offset * w_scale + w_bias))` in fp32.
//! Weight `scales`/`biases` may use group_size 64 or 128 while activations stay group-64.

const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const nax_gate = @import("nax_gate.zig");
const test_support = @import("test_support.zig");
const testing = std.testing;

/// Minimum batch row count where zero-copy INT8 NAX prefill beats stock/DQ on M5.
/// Tuned via A/B/B/A microbenchmark across M in {128, 256, 512, 1024, 2048, 4096}.
pub const MIN_M: usize = 256;

/// Minimum average rows per expert where grouped INT8 NAX beats stock gather_qmm_rhs_nax.
pub const GATHER_MIN_AVG_ROWS: usize = 16;

/// Test and A/B seam: forces INT8 NAX prefill on/off (`null` = default on when NAX is live).
pub var override: ?bool = null;

/// Test seam: counts dense and grouped INT8 NAX dispatches, and activation quantizations.
pub var engaged: u64 = 0;
pub var gather_engaged: u64 = 0;
pub var quant_calls: u64 = 0;

var logged_dense = false;
var logged_gather = false;

pub fn enabled() bool {
    return override orelse true;
}

/// Whether `(bits, group_size)` beats stock unshared/grouped NAX (`gs=64`, `bits in {4, 6, 8}`).
pub fn covers(bits: u32, group_size: u32) bool {
    return group_size == 64 and (bits == 4 or bits == 6 or bits == 8);
}

/// Whether `(bits, group_size)` is supported by the zero-copy INT8 NAX kernel when
/// reusing an already-quantized activation (`gs in {64, 128}`, `bits in {4, 5, 6, 8}`).
pub fn supportsShared(bits: u32, group_size: u32) bool {
    return (group_size == 64 or group_size == 128) and
        (bits == 4 or bits == 5 or bits == 6 or bits == 8);
}

/// Whether this machine + call geometry takes the unshared zero-copy INT8 NAX prefill route.
pub fn takes(rows: usize, bits: u32, group_size: u32) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= MIN_M and covers(bits, group_size);
}

/// Whether a projection can reuse a shared canonical-K `QuantizedActivation` in `Linear.applyShared`
/// (amortized alongside at least one `takes`-eligible sibling).
pub fn takesShared(rows: usize, bits: u32, group_size: u32) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= MIN_M and supportsShared(bits, group_size);
}

/// Whether a sorted grouped expert projection (`gatherExpertMm`) takes the grouped INT8 NAX route.
pub fn takesGather(total_rows: usize, experts: usize, bits: u32, group_size: u32, sorted: bool) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    if (!sorted or experts == 0 or total_rows < 64) return false;
    if (total_rows / experts < GATHER_MIN_AVG_ROWS) return false;
    return covers(bits, group_size);
}

fn scratchBytesPadded(rows: u64, in_dim: u64, extra_rows: u64) u64 {
    if (rows == 0 or in_dim < 64) return 0;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const rpad = ((rows +| extra_rows +| 63) / 64) * 64;
    const kg = in_dim / 64;
    return pool(rpad *| in_dim) +| pool(rpad *| 2 *| kg *| 4);
}

/// Scratch bytes held beside the output during `matmul` (`xq` + `xs`).
pub fn scratchBytes(rows: u64, in_dim: u64) u64 {
    return scratchBytesPadded(rows, in_dim, 0);
}

/// Scratch bytes held during grouped MoE matmul (`xq` + `xs` with +16 group-tail padding + `offsets`).
pub fn groupedScratchBytes(rows: u64, in_dim: u64, experts: u64) u64 {
    if (rows == 0 or in_dim < 64 or experts == 0) return 0;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    return scratchBytesPadded(rows, in_dim, 16) +| pool(experts *| 4);
}

pub const QuantizedActivation = struct {
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    rows: c_int,
    k: c_int,
    rpad: c_int,
    dtype: mlx.mlx_dtype,

    pub fn deinit(self: QuantizedActivation) void {
        _ = mlx.mlx_array_free(self.xq);
        _ = mlx.mlx_array_free(self.xs);
    }
};

pub const QUANT_SOURCE: [:0]const u8 =
    \\constexpr short lanes = 8;
    \\const int K = x_shape[1];
    \\const int KG = K >> 6;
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
    \\int qsum = 0;
    \\#pragma clang loop unroll(full)
    \\for (short j = 0; j < 4; j++) {
    \\  const float f0 = fv_arr[j];
    \\  const float f1 = fv_arr[4 + j];
    \\  const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : clamp(int(rint(f0 * inv)), -127, 127));
    \\  const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : clamp(int(rint(f1 * inv)), -127, 127));
    \\  lo[j] = static_cast<char>(q0);
    \\  hi[j] = static_cast<char>(q1);
    \\  qsum += q0 + q1;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (short o = 1; o < lanes; o *= 2) {
    \\  qsum += simd_shuffle_xor(qsum, ushort(o));
    \\}
    \\if (!valid) return;
    \\((device uint2*)xq)[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
    \\if (simd_lid % lanes == 0) {
    \\  const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
    \\  const float qsum_f = nan_grp ? NAN : float(qsum);
    \\  const int g = k >> 6;
    \\  device float* row_xs = xs + int64_t(row) * (2 * KG);
    \\  row_xs[g] = scale;
    \\  row_xs[KG + g] = qsum_f;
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
    \\template <typename T, int BITS>
    \\struct AffineInt8Loader {
    \\  static constant constexpr const int half_bytes = (32 * BITS) >> 3;
    \\  static constant constexpr const int group_bytes = (64 * BITS) >> 3;
    \\  static constant constexpr const short n_words = half_bytes / 4;
    \\  static constant constexpr const int offset = 1 << (BITS - 1);
    \\  static_assert(BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8, "4, 5, 6 and 8 bits");
    \\
    \\  short bi;
    \\  short bj;
    \\  bool row_ok;
    \\  const device uint8_t* src;
    \\  const device T* s_base;
    \\  const device T* b_base;
    \\  uint32_t raw[n_words];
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
    \\      int GS) thread {
    \\    const short tidx = short(simd_gid) * 32 + short(simd_lid);
    \\    bi = tidx >> 1;
    \\    bj = tidx & 1;
    \\    const int nrow = y_col + bi;
    \\    row_ok = aligned_n || (nrow < N);
    \\    const int K_bytes = (K * BITS) >> 3;
    \\    const int KG_w = (GS == 128) ? (K >> 7) : (K >> 6);
    \\    const int safe_row = row_ok ? nrow : 0;
    \\    src = (const device uint8_t*)w + int64_t(safe_row) * K_bytes + bj * half_bytes;
    \\    s_base = scales + int64_t(safe_row) * KG_w;
    \\    b_base = biases + int64_t(safe_row) * KG_w;
    \\  }
    \\
    \\  void fetch(int g, int GS) thread {
    \\    if (row_ok) {
    \\      const device uint32_t* p = (const device uint32_t*)(src + int64_t(g) * group_bytes);
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < n_words; i++) {
    \\        raw[i] = p[i];
    \\      }
    \\      const int wg = (GS == 128) ? (g >> 1) : g;
    \\      scale = s_base[wg];
    \\      bias = b_base[wg];
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < n_words; i++) {
    \\        raw[i] = 0u;
    \\      }
    \\      scale = T(0);
    \\      bias = T(0);
    \\    }
    \\  }
    \\
    \\  void store(threadgroup int8_t* dst, threadgroup T* sb, threadgroup T* fb) const thread {
    \\    dst += bi * 80 + bj * 32;
    \\    uint32_t q[8];
    \\    if constexpr (BITS == 4) {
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
    \\    } else if constexpr (BITS == 5) {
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
    \\    } else if constexpr (BITS == 6) {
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
    \\template <typename T, int BITS>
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
    \\    int GS) {
    \\  constexpr int BK = 64;
    \\  constexpr int BN = 64;
    \\  constexpr int SM = 16;
    \\  constexpr int BK_padded = 80;
    \\  constexpr int tile_size = BN * BK_padded;
    \\  const int KG = K >> 6;
    \\  const int sm = SM * int(simd_gid);
    \\  using loader_t = AffineInt8Loader<T, BITS>;
    \\  loader_t loader_w(w, scales, biases, K, N, y_col, simd_gid, simd_lid, aligned_n, GS);
    \\
    \\  const short qid = short(simd_lid) >> 2;
    \\  const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
    \\  const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    \\  const device uint2* x0 = (const device uint2*)(xq + int64_t(y_row + sm + fm) * K + 2 * fn);
    \\  const device uint2* x1 = x0 + K;
    \\  const device float* xs_row = xs + int64_t(y_row + sm + fm) * 2 * int64_t(KG);
    \\
    \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\      16, BN, 32, false, true, false,
    \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    \\  using b_extents = metal::extents<int, 32, BN>;
    \\  using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
    \\  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    \\  auto ct_c = gemm_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 32; i++) {
    \\    ct_c[i] = 0;
    \\  }
    \\  float d_acc[4][8];
    \\  #pragma clang loop unroll(full)
    \\  for (short n = 0; n < 4; n++) {
    \\    #pragma clang loop unroll(full)
    \\    for (short e = 0; e < 8; e++) {
    \\      d_acc[n][e] = 0.0f;
    \\    }
    \\  }
    \\  uint2 a_cur[2] = {uint2(0), uint2(0)};
    \\
    \\  loader_w.fetch(0, GS);
    \\  loader_w.store(Ws, Sb, Fb);
    \\  if (rows > 0) {
    \\    a_cur[0] = x0[0];
    \\    a_cur[1] = x1[0];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  for (int k = 0, it = 0; k < K; k += BK, it++) {
    \\    const bool more = (k + BK) < K;
    \\    if (more) {
    \\      loader_w.fetch((k + BK) >> 6, GS);
    \\    }
    \\    if (rows > 0) {
    \\      threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
    \\      const threadgroup T* sb = Sb + (it & 1) * BN;
    \\      const threadgroup T* fb = Fb + (it & 1) * BN;
    \\      const int g = k >> 6;
    \\      const float xg[2] = {xs_row[g], xs_row[16 * KG + g]};
    \\      const float xsum[2] = {xs_row[KG + g], xs_row[16 * KG + KG + g]};
    \\      #pragma clang loop unroll(full)
    \\      for (short s = 0; s < 2; s++) {
    \\        const int kn = (s == 0) ? (k + 32) : (more ? (k + BK) : k);
    \\        const uint2 a_next[2] = {x0[kn / 8], x1[kn / 8]};
    \\        #pragma clang loop unroll(full)
    \\        for (short r = 0; r < 2; r++) {
    \\          const char4 lo = as_type<char4>(a_cur[r].x);
    \\          const char4 hi = as_type<char4>(a_cur[r].y);
    \\          #pragma clang loop unroll(full)
    \\          for (short c = 0; c < 4; c++) {
    \\            ct_a[4 * r + c] = lo[c];
    \\            ct_a[8 + 4 * r + c] = hi[c];
    \\          }
    \\        }
    \\        b_tensor tB(ws + 32 * s, b_extents(), metal::array<int, 2>{1, BK_padded});
    \\        gemm_op.run(ct_a, tB, ct_c);
    \\        a_cur[0] = a_next[0];
    \\        a_cur[1] = a_next[1];
    \\      }
    \\      const threadgroup vec<T, 8>* sv = (const threadgroup vec<T, 8>*)(sb + 4 * fn);
    \\      const threadgroup vec<T, 8>* fv = (const threadgroup vec<T, 8>*)(fb + 4 * fn);
    \\      const vec<T, 8> sw[2] = {sv[0], sv[1]};
    \\      const vec<T, 8> bw[2] = {fv[0], fv[1]};
    \\      #pragma clang loop unroll(full)
    \\      for (short n = 0; n < 4; n++) {
    \\        #pragma clang loop unroll(full)
    \\        for (short e = 0; e < 8; e++) {
    \\          const float s_val = float(sw[n / 2][4 * (n % 2) + e % 4]);
    \\          const float f_val = fma(float(loader_t::offset), s_val, float(bw[n / 2][4 * (n % 2) + e % 4]));
    \\          const float xg_val = xg[e / 4];
    \\          const float xs_val = xsum[e / 4];
    \\          const float coeff = fma(float(ct_c[8 * n + e]), s_val, xs_val * f_val);
    \\          if (isnan(xg_val)) {
    \\            d_acc[n][e] = NAN;
    \\          } else if (xg_val < 0.0f) {
    \\            d_acc[n][e] = fma(ldexp(coeff, -64), -xg_val, d_acc[n][e]);
    \\          } else {
    \\            d_acc[n][e] = fma(coeff, xg_val, d_acc[n][e]);
    \\          }
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 32; i++) {
    \\        ct_c[i] = 0;
    \\      }
    \\    }
    \\    if (more) {
    \\      loader_w.store(Ws + ((it + 1) & 1) * tile_size, Sb + ((it + 1) & 1) * BN, Fb + ((it + 1) & 1) * BN);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (rows <= 0) {
    \\    return;
    \\  }
    \\  device T* y = y_out + int64_t(y_row + sm) * N + y_col;
    \\  const int cols = aligned_n ? BN : min(BN, N - y_col);
    \\  if (rows == SM && (aligned_n || (cols == BN && (N & 3) == 0))) {
    \\    #pragma clang loop unroll(full)
    \\    for (short n = 0; n < 4; n++) {
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 2; i++) {
    \\        const int r = fm + i * 8;
    \\        const int c0 = 16 * n + fn;
    \\        *(device vec<T, 4>*)(y + int64_t(r) * N + c0) = vec<T, 4>(
    \\            static_cast<T>(d_acc[n][i * 4 + 0]),
    \\            static_cast<T>(d_acc[n][i * 4 + 1]),
    \\            static_cast<T>(d_acc[n][i * 4 + 2]),
    \\            static_cast<T>(d_acc[n][i * 4 + 3]));
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(full)
    \\    for (short n = 0; n < 4; n++) {
    \\      #pragma clang loop unroll(full)
    \\      for (short i = 0; i < 2; i++) {
    \\        const int r = fm + i * 8;
    \\        if (r < rows) {
    \\          const int c0 = 16 * n + fn;
    \\          #pragma clang loop unroll(full)
    \\          for (short j = 0; j < 4; j++) {
    \\            if (c0 + j < cols) {
    \\              y[int64_t(r) * N + c0 + j] = static_cast<T>(d_acc[n][i * 4 + j]);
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
    \\affine_int8_nax_gemm_tile<T, BITS>(
    \\    xq, xs, w, scales, biases, y, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, Fb, ALIGNED_N, GS);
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
    \\affine_int8_nax_gemm_tile<T, BITS>(
    \\    xq, xs, w_g, sc_g, bi_g, y, K, N, y_row, y_col, rows, simd_gid, simd_lid, Ws, Sb, Fb, ALIGNED_N, GS);
;

var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_offsets_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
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

fn applyKernel(k: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, outs: []mlx.mlx_array, s: mlx.mlx_stream) !void {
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

/// Quantize contiguous/strided `[..., M, K]` fp16/bf16 activation rows into group-64
/// symmetric `int8` (`xq`: `[rpad, K]`) and fp32 `(scale, qsum)` (`xs`: `[rpad, 2 * K/64]`).
/// When `grouped_pad` is true, pads `rpad` past `M + 16` for unaligned expert group tiles.
pub fn quantizeRows(s: mlx.mlx_stream, x: mlx.mlx_array, grouped_pad: bool) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (x.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len < 2) return null;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return null;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = @divExact(k, 64);

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, k }, 2, s));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, 2 * kg }, 2, .float32));
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32) orelse return null;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tx, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));

    const mk = try makeKernel(&quant_kernel, "sushi_affine_int8_quant", &.{"x"}, &.{ "xq", "xs" }, QUANT_SOURCE, "");
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{x2}, &outs, s);
    quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .rows = rows, .k = k, .rpad = rpad, .dtype = dt };
}

fn validAffineWidthAndGroup(k: c_int, bits: u32, group_size: u32) bool {
    if (group_size != 64 and group_size != 128) return false;
    if (bits != 4 and bits != 5 and bits != 6 and bits != 8) return false;
    return k > 0 and @mod(k, @as(c_int, @intCast(group_size))) == 0;
}

fn weightEligible(w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, dt: mlx.mlx_dtype, bits: u32, group_size: u32, k: c_int, n: c_int) bool {
    if (!validAffineWidthAndGroup(k, bits, group_size) or n <= 0) return false;
    if (w.ctx == null or sc.ctx == null or bi.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != dt or mlx.mlx_array_dtype(bi) != dt) return false;
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(sc);
    const bsh = mlx.getShape(bi);
    if (wsh.len != 2 or ssh.len != 2 or bsh.len != 2) return false;
    if (wsh[0] != n or ssh[0] != n or bsh[0] != n) return false;
    if (@as(i64, wsh[1]) * 32 != @as(i64, k) * @as(i64, bits)) return false;
    const kg = @divExact(k, @as(c_int, @intCast(group_size)));
    return ssh[1] == kg and bsh[1] == kg;
}

fn gatherWeightEligible(w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, dt: mlx.mlx_dtype, bits: u32, group_size: u32, k: c_int, experts: c_int) bool {
    if (!validAffineWidthAndGroup(k, bits, group_size) or experts <= 0) return false;
    if (w.ctx == null or sc.ctx == null or bi.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != dt or mlx.mlx_array_dtype(bi) != dt) return false;
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(sc);
    const bsh = mlx.getShape(bi);
    if (wsh.len != 3 or ssh.len != 3 or bsh.len != 3) return false;
    const n = wsh[1];
    if (n <= 0 or wsh[0] != experts or ssh[0] != experts or bsh[0] != experts or ssh[1] != n or bsh[1] != n) return false;
    if (@as(i64, wsh[2]) * 32 != @as(i64, k) * @as(i64, bits)) return false;
    const kg = @divExact(k, @as(c_int, @intCast(group_size)));
    return ssh[2] == kg and bsh[2] == kg;
}

/// Whether `w`, `sc`, `bi` satisfy all zero-copy INT8 NAX weight invariants for
/// `dt` (`bfloat16`/`float16`), `bits`, `group_size`, and inner dimension `k`.
pub fn weightEligibleFor(
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    dt: mlx.mlx_dtype,
    bits: u32,
    group_size: u32,
    k: c_int,
) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (w.ctx == null) return false;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return false;
    return weightEligible(w, sc, bi, dt, bits, group_size, k, wsh[0]);
}

/// Whether `matmulQuantized` will accept `(rows, x_shape, x_dtype, w, sc, bi, bits, group_size)`.
pub fn canMatmulQuantized(
    rows: usize,
    x_shape: []const c_int,
    x_dtype: mlx.mlx_dtype,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) bool {
    if (x_shape.len < 2 or x_shape.len > 8) return false;
    const k = x_shape[x_shape.len - 1];
    if (!takesShared(rows, bits, group_size)) return false;
    return weightEligibleFor(w, sc, bi, x_dtype, bits, group_size, k);
}

/// Zero-copy `int8 x int8` NAX GEMM reusing an already-quantized activation `qa`.
pub fn matmulQuantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (qa.xq.ctx == null or qa.xs.ctx == null or qa.rows <= 0 or qa.k <= 0 or @mod(qa.k, 64) != 0) return null;
    if (x_shape.len < 2 or x_shape.len > 8) return null;
    if (x_shape[x_shape.len - 1] != qa.k) return null;
    var prod: i64 = 1;
    for (x_shape[0 .. x_shape.len - 1]) |d| {
        if (d <= 0) return null;
        prod = std.math.mul(i64, prod, d) catch return null;
    }
    if (prod != qa.rows) return null;
    if (w.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2) return null;
    const n = wsh[0];
    if (!weightEligible(w, sc, bi, qa.dtype, bits, group_size, qa.k, n)) return null;

    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);

    const aligned_n = @mod(n, 64) == 0;
    const grid_x = std.math.cast(c_int, @divTrunc(@as(i64, n) + 63, 64) * 128) orelse return null;
    const grid_y = std.math.cast(c_int, @divTrunc(@as(i64, qa.rows) + 63, 64)) orelse return null;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ qa.rows, n }, 2, qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&qmm_kernel, "sushi_affine_int8_qmm_nax", &.{ "xq", "xs", "w", "scales", "biases", "M_size" }, &.{"y"}, QMM_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, sc, bi, m_arr }, &outs, s);
    const y2 = outs[0];
    defer _ = mlx.mlx_array_free(y2);

    engaged +%= 1;
    if (!logged_dense) {
        logged_dense = true;
        log.info("[int8-nax] zero-copy {d}-bit (gs={d}) affine NAX prefill engaged (M={d}, K={d}, N={d})\n", .{ bits, group_size, qa.rows, qa.k, n });
    }

    if (x_shape.len == 2) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, y2));
        return out;
    }
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. x_shape.len - 1], x_shape[0 .. x_shape.len - 1]);
    out_shape[x_shape.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2, out_shape[0..x_shape.len].ptr, @intCast(x_shape.len), s));
    return out;
}

/// Zero-copy `int8 x int8` NAX prefill when the caller already read `rows` and `k` from `x`.
pub fn matmulWithRows(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    rows: usize,
    k: c_int,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    if (!takes(rows, bits, group_size)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (w.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0 or !weightEligible(w, sc, bi, dt, bits, group_size, k, wsh[0])) return null;
    const qa = (try quantizeRows(s, x, false)) orelse return null;
    defer qa.deinit();
    return try matmulQuantized(s, qa, mlx.getShape(x), w, sc, bi, bits, group_size);
}

/// Zero-copy `int8 x int8` NAX prefill for a single affine projection `[..., M, K] @ [N, K].T`.
/// Returns null if ineligible, letting the caller fall back.
pub fn matmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return null;
    const last = if (x.ctx != null) blk: {
        const sh = mlx.getShape(x);
        break :blk if (sh.len >= 2 and sh[sh.len - 1] > 0) sh[sh.len - 1] else return null;
    } else return null;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(last));
    return try matmulWithRows(s, x, rows, last, w, sc, bi, bits, group_size);
}

pub fn gatherOffsets(s: mlx.mlx_stream, sorted_inds: mlx.mlx_array, rows: c_int, experts: c_int) !mlx.mlx_array {
    const m_arr = try mlx.newInt(rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const e_arr = try mlx.newInt(experts);
    defer _ = mlx.mlx_array_free(e_arr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{experts}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, experts, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(experts, 256), 1, 1));
    const mk = try makeKernel(&gather_offsets_kernel, "sushi_affine_gather_offsets", &.{ "indices", "M_size", "E_size" }, &.{"offsets"}, GATHER_OFFSETS_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ sorted_inds, m_arr, e_arr }, &outs, s);
    return outs[0];
}

/// Grouped sorted MoE prefill `int8 x int8` NAX matmul reusing `qa` and `offsets`.
pub fn gatherMatmulQuantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (qa.xq.ctx == null or qa.xs.ctx == null or qa.rows <= 0 or qa.k <= 0 or @mod(qa.k, 64) != 0) return null;
    if (@as(i64, qa.rpad) < @as(i64, qa.rows) + 16) return null;
    if (offsets.ctx == null or w.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 3) return null;
    const experts = wsh[0];
    const n = wsh[1];
    if (!gatherWeightEligible(w, sc, bi, qa.dtype, bits, group_size, qa.k, experts)) return null;
    const osh = mlx.getShape(offsets);
    if (osh.len != 1 or osh[0] != experts or mlx.mlx_array_dtype(offsets) != .int32) return null;

    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const e_arr = try mlx.newInt(experts);
    defer _ = mlx.mlx_array_free(e_arr);

    const aligned_n = @mod(n, 64) == 0;
    const grid_x = std.math.cast(c_int, @divTrunc(@as(i64, n) + 63, 64) * 128) orelse return null;
    const grid_y: c_int = @intCast(@min(@as(i64, qa.rows), @divTrunc(@as(i64, qa.rows) + 63, 64) + @as(i64, experts) - 1));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ qa.rows, 1, n }, 3, qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&gather_qmm_kernel, "sushi_affine_int8_gather_qmm_nax", &.{ "xq", "xs", "w", "scales", "biases", "offsets", "M_size", "E_size" }, &.{"y"}, GATHER_QMM_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, sc, bi, offsets, m_arr, e_arr }, &outs, s);
    const out = outs[0];

    gather_engaged +%= 1;
    if (!logged_gather) {
        logged_gather = true;
        log.info("[int8-nax] grouped {d}-bit (gs={d}) affine NAX MoE prefill engaged (rows={d}, E={d}, K={d}, N={d})\n", .{ bits, group_size, qa.rows, experts, qa.k, n });
    }
    return out;
}

/// Grouped sorted MoE prefill `int8 x int8` NAX matmul for `x [M, 1, K]`, `rhs_idx [M]` sorted.
pub fn gatherMatmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    bits: u32,
    group_size: u32,
    sorted: bool,
) !?mlx.mlx_array {
    if (lhs_idx.ctx != null or rhs_idx.ctx == null) return null;
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (x.ctx == null or w.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(w);
    if (xsh.len != 3 or xsh[1] != 1 or wsh.len != 3) return null;
    const rows = xsh[0];
    const k = xsh[2];
    const experts = wsh[0];
    if (rows <= 0 or experts <= 0) return null;
    if (!takesGather(@intCast(rows), @intCast(experts), bits, group_size, sorted)) return null;
    if (!gatherWeightEligible(w, sc, bi, dt, bits, group_size, k, experts)) return null;
    const rsh = mlx.getShape(rhs_idx);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(rhs_idx) != .uint32) return null;
    const qa = (try quantizeRows(s, x, true)) orelse return null;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, rhs_idx, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    return try gatherMatmulQuantized(s, qa, offsets, w, sc, bi, bits, group_size);
}

/// Zero-copy grouped sorted MoE prefill for a `(gate, up)` projection pair sharing `x` and `rhs_idx`.
/// Returns false if ineligible, leaving `outs` untouched.
pub fn gatherPairMatmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    w0: mlx.mlx_array,
    sc0: mlx.mlx_array,
    bi0: mlx.mlx_array,
    bits0: u32,
    gs0: u32,
    w1: mlx.mlx_array,
    sc1: mlx.mlx_array,
    bi1: mlx.mlx_array,
    bits1: u32,
    gs1: u32,
    sorted: bool,
    outs: *[2]mlx.mlx_array,
) !bool {
    if (lhs_idx.ctx != null or rhs_idx.ctx == null) return false;
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return false;
    if (x.ctx == null or w0.ctx == null or w1.ctx == null) return false;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    const xsh = mlx.getShape(x);
    const w0sh = mlx.getShape(w0);
    const w1sh = mlx.getShape(w1);
    if (xsh.len != 3 or xsh[1] != 1 or w0sh.len != 3 or w1sh.len != 3) return false;
    const rows = xsh[0];
    const k = xsh[2];
    const experts = w0sh[0];
    if (rows <= 0 or experts <= 0 or w1sh[0] != experts) return false;
    if (!takesGather(@intCast(rows), @intCast(experts), bits0, gs0, sorted)) return false;
    if (!takesGather(@intCast(rows), @intCast(experts), bits1, gs1, sorted)) return false;
    if (!gatherWeightEligible(w0, sc0, bi0, dt, bits0, gs0, k, experts)) return false;
    if (!gatherWeightEligible(w1, sc1, bi1, dt, bits1, gs1, k, experts)) return false;
    const rsh = mlx.getShape(rhs_idx);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(rhs_idx) != .uint32) return false;
    const qa = (try quantizeRows(s, x, true)) orelse return false;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, rhs_idx, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    const y0 = (try gatherMatmulQuantized(s, qa, offsets, w0, sc0, bi0, bits0, gs0)) orelse return false;
    errdefer _ = mlx.mlx_array_free(y0);
    const y1 = (try gatherMatmulQuantized(s, qa, offsets, w1, sc1, bi1, bits1, gs1)) orelse {
        _ = mlx.mlx_array_free(y0);
        return false;
    };
    outs[0] = y0;
    outs[1] = y1;
    return true;
}

// ── Tests & Microbenchmarks ──

fn quantizeActivationRefF32(s: mlx.mlx_stream, x: mlx.mlx_array, k: c_int) !mlx.mlx_array {
    const rows: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    var x32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32);
    try mlx.check(mlx.mlx_astype(&x32, x, .float32, s));
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    try mlx.check(mlx.mlx_reshape(&xr, x32, &[_]c_int{ rows, @divExact(k, 64), 64 }, 3, s));
    var ax = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ax);
    try mlx.check(mlx.mlx_abs(&ax, xr, s));
    var amax = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(amax);
    try mlx.check(mlx.mlx_max_axis(&amax, ax, 2, true, s));
    const tiny = mlx.mlx_array_new_float(1e-30);
    defer _ = mlx.mlx_array_free(tiny);
    var amax_safe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(amax_safe);
    try mlx.check(mlx.mlx_maximum(&amax_safe, amax, tiny, s));
    const c127 = mlx.mlx_array_new_float(127.0);
    defer _ = mlx.mlx_array_free(c127);
    var inv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv);
    try mlx.check(mlx.mlx_divide(&inv, c127, amax_safe, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_divide(&sc, amax_safe, c127, s));
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, xr, inv, s));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_round(&q, scaled, 0, s));
    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_multiply(&deq, q, sc, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, deq, &[_]c_int{ rows, k }, 2, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn quantizeAffineWeight(s: mlx.mlx_stream, w_bf: mlx.mlx_array, dt: mlx.mlx_dtype, group_size: u32, bits: u32) ![3]mlx.mlx_array {
    var w_dt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_dt);
    try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w_dt, mlx.mlx_optional_int.some(@intCast(group_size)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
    var out = [3]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    for (&out, 0..) |*a, i| {
        mlx.check(mlx.mlx_vector_array_get(a, triple, i)) catch |e| {
            for (out[0..i]) |prev| _ = mlx.mlx_array_free(prev);
            return e;
        };
    }
    return out;
}

fn freeTriple(t: [3]mlx.mlx_array) void {
    for (t) |a| _ = mlx.mlx_array_free(a);
}

fn fp32AffineRef(s: mlx.mlx_stream, x32: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, group_size: u32) !mlx.mlx_array {
    var wdq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wdq);
    try mlx.check(mlx.mlx_dequantize(&wdq, w, sc, bi, mlx.mlx_optional_int.some(@intCast(group_size)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true }, s));
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, wdq, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_matmul(&y, x32, wt, s));
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

fn relL2Err(al: std.mem.Allocator, s: mlx.mlx_stream, got: mlx.mlx_array, ref: mlx.mlx_array) !f64 {
    const n = mlx.mlx_array_size(ref);
    const gf = try test_support.evalToF32(al, got, n, s);
    defer al.free(gf);
    const rf = try test_support.evalToF32(al, ref, n, s);
    defer al.free(rf);
    var num: f64 = 0;
    var den: f64 = 0;
    for (gf, rf) |g, r| {
        const d: f64 = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

test "affine_int8_nax: 4/5/6/8-bit dense parity across bf16/f16, gs=64/128, and aligned/unaligned M,N" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x12A8);
    const rnd = prng.random();

    const ShapeCase = struct { m: c_int, k: c_int, n: c_int };
    const cases = [_]ShapeCase{
        .{ .m = 300, .k = 512, .n = 384 }, // unaligned M, aligned N
        .{ .m = 256, .k = 256, .n = 300 }, // aligned M, unaligned N (N%4==0)
        .{ .m = 256, .k = 128, .n = 65 },  // aligned M, N>64 with N%4!=0 (interior tile scalar store)
        .{ .m = 277, .k = 128, .n = 130 }, // unaligned M, N>64 with N%4==2 (interior tile scalar store)
        .{ .m = 277, .k = 128, .n = 100 }, // unaligned M and N
        .{ .m = 256, .k = 64, .n = 64 },   // single K=64 group (gs=64 only)
    };
    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            for ([_]u32{ 4, 5, 6, 8 }) |bits| {
                for (cases) |c| {
                    if (@mod(c.k, @as(c_int, @intCast(gs))) != 0) continue;
                    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ c.n, c.k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(w_bf);
                    const q = try quantizeAffineWeight(s, w_bf, dt, gs, bits);
                    defer freeTriple(q);

                    const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, c.m, c.k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(x_bf);
                    var x = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x);
                    try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                    var x2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x2);
                    try mlx.check(mlx.mlx_reshape(&x2, x, &.{ c.m, c.k }, 2, s));
                    const xq_ref = try quantizeActivationRefF32(s, x2, c.k);
                    defer _ = mlx.mlx_array_free(xq_ref);
                    const truth = try fp32AffineRef(s, xq_ref, q[0], q[1], q[2], bits, gs);
                    defer _ = mlx.mlx_array_free(truth);

                    const before = engaged;
                    const got = if (covers(bits, gs))
                        (try matmul(s, x, q[0], q[1], q[2], bits, gs)) orelse return error.ExpectedInt8Nax
                    else blk: {
                        // Unshared (5, 64) and gs=128 decline direct matmul() to avoid regressing vs stock,
                        // while matmulQuantized() handles them cleanly when sharing an activation.
                        try testing.expect((try matmul(s, x, q[0], q[1], q[2], bits, gs)) == null);
                        const qa = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
                        defer qa.deinit();
                        break :blk (try matmulQuantized(s, qa, mlx.getShape(x), q[0], q[1], q[2], bits, gs)) orelse return error.ExpectedInt8Nax;
                    };
                    defer _ = mlx.mlx_array_free(got);
                    try testing.expectEqual(before + 1, engaged);
                    try testing.expectEqualSlices(c_int, &.{ 1, c.m, c.n }, mlx.getShape(got));
                    try testing.expectEqual(dt, mlx.mlx_array_dtype(got));

                    const rel = try relL2Err(al, s, got, truth);
                    try testing.expect(rel < 3.5e-3);
                }
            }
        }
    }

    // K % group_size != 0 (K=192 with gs=128) must cleanly decline without panicking.
    {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 64, 192 }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, 64, 5);
        defer freeTriple(q);
        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 256, 192 }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const qa = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        try testing.expect(!canMatmulQuantized(256, mlx.getShape(x), .bfloat16, q[0], q[1], q[2], 5, 128));
        try testing.expect((try matmulQuantized(s, qa, mlx.getShape(x), q[0], q[1], q[2], 5, 128)) == null);
    }
}

test "affine_int8_nax: grouped MoE prefill matches stock gather_qmm_rhs across 4/5/6/8-bit, gs=64/128, and unaligned tails" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9A7B);
    const rnd = prng.random();

    const experts: c_int = 4;
    const rows: c_int = 295; // unaligned per-expert splits
    const k: c_int = 256;
    const n: c_int = 196; // unaligned N
    var host_inds: [rows]u32 = undefined;
    for (&host_inds, 0..) |*id, i| {
        id.* = if (i < 73) 0 else if (i < 140) 1 else if (i < 211) 2 else 3;
    }
    const rhs = mlx.mlx_array_new_data(&host_inds, &.{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rhs);

    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            for ([_]u32{ 4, 5, 6, 8 }) |bits| {
                const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
                defer _ = mlx.mlx_array_free(w_bf);
                const q = try quantizeAffineWeight(s, w_bf, dt, gs, bits);
                defer freeTriple(q);

                const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
                defer _ = mlx.mlx_array_free(x_bf);
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                const before = gather_engaged;
                const got = if (covers(bits, gs))
                    (try gatherMatmul(s, x, q[0], q[1], q[2], .{}, rhs, bits, gs, true)) orelse return error.ExpectedGatherInt8Nax
                else blk: {
                    try testing.expect((try gatherMatmul(s, x, q[0], q[1], q[2], .{}, rhs, bits, gs, true)) == null);
                    const qa = (try quantizeRows(s, x, true)) orelse return error.ExpectedQuant;
                    defer qa.deinit();
                    const offsets = try gatherOffsets(s, rhs, rows, experts);
                    defer _ = mlx.mlx_array_free(offsets);
                    break :blk (try gatherMatmulQuantized(s, qa, offsets, q[0], q[1], q[2], bits, gs)) orelse return error.ExpectedGatherInt8Nax;
                };
                defer _ = mlx.mlx_array_free(got);
                try testing.expectEqual(before + 1, gather_engaged);

                var stock_y = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(stock_y);
                try mlx.check(mlx.mlx_gather_qmm(&stock_y, x, q[0], q[1], q[2], .{}, rhs, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", true, s));
                try mlx.check(mlx.mlx_array_eval(stock_y));

                const rel = try relL2Err(al, s, got, stock_y);
                // Includes both int8 activation quantization noise (~0.008 at 1/127) and output rounding.
                try testing.expect(rel < 2.0e-2);
            }
        }
    }
}

test "affine_int8_nax: shared activation reuse matches per-projection quantize" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A12);
    const rnd = prng.random();

    const m: c_int = 260;
    const k: c_int = 256;
    const n: c_int = 192;
    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);

    const qa = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
    defer qa.deinit();
    const qa2 = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
    defer qa2.deinit();

    const Combo = struct { bits: u32, gs: u32 };
    for ([_]Combo{
        .{ .bits = 4, .gs = 64 },
        .{ .bits = 8, .gs = 64 },
        .{ .bits = 5, .gs = 128 },
        .{ .bits = 6, .gs = 128 },
        .{ .bits = 8, .gs = 128 },
    }) |cfg| {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, cfg.gs, cfg.bits);
        defer freeTriple(q);

        const reused = (try matmulQuantized(s, qa, mlx.getShape(x), q[0], q[1], q[2], cfg.bits, cfg.gs)).?;
        defer _ = mlx.mlx_array_free(reused);
        const direct = if (covers(cfg.bits, cfg.gs))
            (try matmul(s, x, q[0], q[1], q[2], cfg.bits, cfg.gs)).?
        else
            (try matmulQuantized(s, qa2, mlx.getShape(x), q[0], q[1], q[2], cfg.bits, cfg.gs)).?;
        defer _ = mlx.mlx_array_free(direct);
        try testing.expect(try test_support.qsaArraysAllEqual(reused, direct, s));
        try testing.expect(try relL2Err(al, s, reused, direct) == 0.0);
    }
}

fn klDiv(al: std.mem.Allocator, s: mlx.mlx_stream, ref_logits: mlx.mlx_array, got_logits: mlx.mlx_array, rows: usize, cols: usize) !f64 {
    const rf = try test_support.evalToF32(al, ref_logits, rows * cols, s);
    defer al.free(rf);
    const gf = try test_support.evalToF32(al, got_logits, rows * cols, s);
    defer al.free(gf);
    var total_kld: f64 = 0;
    for (0..rows) |r| {
        const rp = rf[r * cols .. (r + 1) * cols];
        const gp = gf[r * cols .. (r + 1) * cols];
        var rmax: f64 = -std.math.inf(f64);
        var gmax: f64 = -std.math.inf(f64);
        for (rp, gp) |rv, gv| {
            rmax = @max(rmax, @as(f64, rv));
            gmax = @max(gmax, @as(f64, gv));
        }
        var rsum: f64 = 0;
        var gsum: f64 = 0;
        for (rp, gp) |rv, gv| {
            rsum += @exp(@as(f64, rv) - rmax);
            gsum += @exp(@as(f64, gv) - gmax);
        }
        const log_rz = rmax + @log(rsum);
        const log_gz = gmax + @log(gsum);
        for (rp, gp) |rv, gv| {
            const p = @exp(@as(f64, rv) - log_rz);
            if (p > 1e-12) {
                total_kld += p * ((@as(f64, rv) - log_rz) - (@as(f64, gv) - log_gz));
            }
        }
    }
    return total_kld / @as(f64, @floatFromInt(rows));
}

test "affine_int8_nax: synthetic softmax-logit KLD vs fp32 reference and metallib engine" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    mlx.engine.gatePool(.open);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const al = testing.allocator;

    var prng = std.Random.DefaultPrng.init(0x71D0);
    const rnd = prng.random();
    const m: c_int = 256;
    const k: c_int = 512;
    const n: c_int = 1024;
    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    var x2_32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2_32);
    {
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_reshape(&x2, x, &.{ m, k }, 2, s));
        try mlx.check(mlx.mlx_astype(&x2_32, x2, .float32, s));
    }

    const qa_kld = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
    defer qa_kld.deinit();
    const KldCase = struct { bits: u32, gs: u32 };
    for ([_]KldCase{
        .{ .bits = 4, .gs = 64 },
        .{ .bits = 5, .gs = 64 },
        .{ .bits = 6, .gs = 64 },
        .{ .bits = 8, .gs = 64 },
        .{ .bits = 5, .gs = 128 },
        .{ .bits = 6, .gs = 128 },
    }) |cfg| {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, cfg.gs, cfg.bits);
        defer freeTriple(q);

        const fp32_ref = try fp32AffineRef(s, x2_32, q[0], q[1], q[2], cfg.bits, cfg.gs);
        defer _ = mlx.mlx_array_free(fp32_ref);
        const got = if (covers(cfg.bits, cfg.gs))
            (try matmul(s, x, q[0], q[1], q[2], cfg.bits, cfg.gs)) orelse return error.ExpectedInt8Nax
        else
            (try matmulQuantized(s, qa_kld, mlx.getShape(x), q[0], q[1], q[2], cfg.bits, cfg.gs)) orelse return error.ExpectedInt8Nax;
        defer _ = mlx.mlx_array_free(got);

        const kld = try klDiv(al, s, fp32_ref, got, @intCast(m), @intCast(n));
        try testing.expect(kld < 5e-4);
    }
}

test "affine_int8_nax: grouped MoE multi-warp empty experts (E=64, E=300) and gatherPairMatmul" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE640);
    const rnd = prng.random();

    // Case A: E=64 (>32 warps, tests multi-iteration schedule loop) with leading, middle, and trailing empty experts.
    {
        const experts: c_int = 64;
        const k: c_int = 128;
        const n: c_int = 130; // non-multiple of 4
        var inds_list: [1088]u32 = undefined;
        var pos: usize = 0;
        // Expert 0 empty; experts 1..15 active; experts 16..35 empty; experts 36..62 active; expert 63 empty.
        for (1..16) |e| {
            for (0..25) |_| {
                inds_list[pos] = @intCast(e);
                pos += 1;
            }
        }
        for (36..63) |e| {
            for (0..26) |_| {
                inds_list[pos] = @intCast(e);
                pos += 1;
            }
        }
        const rows: c_int = @intCast(pos); // 15*25 + 27*26 = 1077 (>= 64 * 16 = 1024)
        const rhs = mlx.mlx_array_new_data(&inds_list, &.{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(rhs);

        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);

        const got = (try gatherMatmul(s, x, w, sc, bi, .{}, rhs, 4, 64, true)) orelse return error.ExpectedGatherInt8Nax;
        defer _ = mlx.mlx_array_free(got);
        var stock_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stock_y);
        try mlx.check(mlx.mlx_gather_qmm(&stock_y, x, w, sc, bi, .{}, rhs, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", true, s));
        try testing.expect((try relL2Err(al, s, got, stock_y)) < 2.0e-2);

        // gatherPairMatmul: both eligible (mixed 4-bit + 8-bit) and w1-ineligible fallback.
        const w8_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w8_bf);
        var t8 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(t8);
        try mlx.check(mlx.mlx_quantize(&t8, w8_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
        var w8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w8);
        var sc8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc8);
        var bi8 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi8);
        try mlx.check(mlx.mlx_vector_array_get(&w8, t8, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc8, t8, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi8, t8, 2));

        var pair_outs: [2]mlx.mlx_array = undefined;
        try testing.expect(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, w8, sc8, bi8, 8, 64, true, &pair_outs));
        defer {
            _ = mlx.mlx_array_free(pair_outs[0]);
            _ = mlx.mlx_array_free(pair_outs[1]);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(pair_outs[0], got, s));
        const got8 = (try gatherMatmul(s, x, w8, sc8, bi8, .{}, rhs, 8, 64, true)) orelse return error.ExpectedGatherInt8Nax;
        defer _ = mlx.mlx_array_free(got8);
        try testing.expect(try test_support.qsaArraysAllEqual(pair_outs[1], got8, s));

        // gatherMatmulQuantized: (5, 128) parity + gatherPairMatmul routing gate on gs=128 / bits=5
        const w5_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w5_bf);
        const q5 = try quantizeAffineWeight(s, w5_bf, .bfloat16, 128, 5);
        defer freeTriple(q5);

        try testing.expect((try gatherMatmul(s, x, q5[0], q5[1], q5[2], .{}, rhs, 5, 128, true)) == null);
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, q5[0], q5[1], q5[2], 5, 128, q5[0], q5[1], q5[2], 5, 128, true, &pair_outs)));
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, q5[0], q5[1], q5[2], 5, 128, true, &pair_outs)));

        const qa5 = (try quantizeRows(s, x, true)) orelse return error.ExpectedQuant;
        defer qa5.deinit();
        const off5 = try gatherOffsets(s, rhs, rows, experts);
        defer _ = mlx.mlx_array_free(off5);
        const got5 = (try gatherMatmulQuantized(s, qa5, off5, q5[0], q5[1], q5[2], 5, 128)) orelse return error.ExpectedGatherInt8Nax;
        defer _ = mlx.mlx_array_free(got5);
        var stock5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stock5);
        try mlx.check(mlx.mlx_gather_qmm(&stock5, x, q5[0], q5[1], q5[2], .{}, rhs, true, mlx.mlx_optional_int.some(128), mlx.mlx_optional_int.some(5), "affine", true, s));
        try testing.expect((try relL2Err(al, s, got5, stock5)) < 2.0e-2);

        // w1 ineligible (bits=3) -> gatherPairMatmul cleanly returns false without leaking.
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, w8, sc8, bi8, 3, 64, true, &pair_outs)));
    }

    // Case B: E=300 (>256 threadgroup limit in gatherOffsets) + gatherOffsets bounds check.
    {
        const experts: c_int = 300;
        const rows: c_int = 4800; // 300 * 16
        const k: c_int = 64;
        const n: c_int = 64;
        const host_inds = try al.alloc(u32, @intCast(rows));
        defer al.free(host_inds);
        for (host_inds, 0..) |*id, i| id.* = @intCast(i / 16);
        const rhs = mlx.mlx_array_new_data(host_inds.ptr, &.{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(rhs);

        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const got = (try gatherMatmul(s, x, w, sc, bi, .{}, rhs, 4, 64, true)) orelse return error.ExpectedGatherInt8Nax;
        defer _ = mlx.mlx_array_free(got);
        var stock_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stock_y);
        try mlx.check(mlx.mlx_gather_qmm(&stock_y, x, w, sc, bi, .{}, rhs, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", true, s));
        try testing.expect((try relL2Err(al, s, got, stock_y)) < 2.0e-2);
    }
}

test "affine_int8_nax: NaN and Inf activation edge cases propagate cleanly without silent zeroing" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xA4F0);
    const rnd = prng.random();

    const m: c_int = 256;
    const k: c_int = 64;
    const n: c_int = 64;
    // Non-zero affine weights.
    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(w_bf);
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

    const x_host = try al.alloc(f32, @intCast(m * k));
    defer al.free(x_host);
    for (x_host) |*v| v.* = 1.0;
    // Row 0: single NaN among finite 1.0 siblings.
    x_host[0 * @as(usize, @intCast(k)) + 3] = std.math.nan(f32);
    // Row 1: single +Inf among finite 1.0 siblings.
    x_host[1 * @as(usize, @intCast(k)) + 5] = std.math.inf(f32);
    // Row 2: single -Inf among finite 1.0 siblings.
    x_host[2 * @as(usize, @intCast(k)) + 7] = -std.math.inf(f32);

    const x32 = mlx.mlx_array_new_data(x_host.ptr, &.{ 1, m, k }, 3, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));

    const got = (try matmul(s, x, w, sc, bi, 8, 64)) orelse return error.ExpectedInt8Nax;
    defer _ = mlx.mlx_array_free(got);
    const out_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
    defer al.free(out_f);

    // Row 0 must be NaN (never suppressed by fmax with finite siblings).
    for (out_f[0..@intCast(n)]) |v| try testing.expect(std.math.isNan(v));
    // Rows 1 and 2 must be non-NaN Inf (depending on weight sign at col, never poisoned to NaN by Inf * 0).
    for (out_f[@intCast(n) .. @intCast(2 * n)]) |v| try testing.expect(std.math.isInf(v));
    for (out_f[@intCast(2 * n) .. @intCast(3 * n)]) |v| try testing.expect(std.math.isInf(v));
    // Row 3 (all finite 1.0) must remain finite.
    for (out_f[@intCast(3 * n) .. @intCast(4 * n)]) |v| try testing.expect(std.math.isFinite(v));
}

fn benchChainMs(comptime Arm: type, arm: Arm, s: mlx.mlx_stream, x: mlx.mlx_array, qa: QuantizedActivation, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32, iters: usize) !f64 {
    const load_clock = @import("load_clock.zig");
    {
        const y = try Arm.run(arm, s, x, qa, w, sc, bi, bits, gs);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
    }
    var ys: [16]mlx.mlx_array = undefined;
    const t0 = load_clock.now();
    for (0..iters) |i| {
        ys[i] = try Arm.run(arm, s, x, qa, w, sc, bi, bits, gs);
    }
    try mlx.check(mlx.mlx_array_eval(ys[iters - 1]));
    const dt_ns = load_clock.now() - t0;
    for (ys[0..iters]) |y| _ = mlx.mlx_array_free(y);
    return @as(f64, @floatFromInt(dt_ns)) / @as(f64, @floatFromInt(iters * std.time.ns_per_ms));
}

test "affine_int8_nax: A/B/B/A microbench for (5,64), (5,128), (6,128), (8,128) vs stock qmm and dq+gemm" {
    if (std.c.getenv("SUSHI_AFFINE_INT8_BENCH") == null) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    mlx.engine.gatePool(.open);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0xBEE5);
    const rnd = prng.random();

    const k: c_int = 4096;
    const ArmNax = struct {
        fn run(_: @This(), st: mlx.mlx_stream, x: mlx.mlx_array, _: QuantizedActivation, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32) !mlx.mlx_array {
            const qx = (try quantizeRows(st, x, false)) orelse return error.ExpectedQuant;
            defer qx.deinit();
            return (try matmulQuantized(st, qx, mlx.getShape(x), w, sc, bi, bits, gs)) orelse error.ExpectedInt8Nax;
        }
    };
    const ArmNaxShared = struct {
        fn run(_: @This(), st: mlx.mlx_stream, x: mlx.mlx_array, qa: QuantizedActivation, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32) !mlx.mlx_array {
            return (try matmulQuantized(st, qa, mlx.getShape(x), w, sc, bi, bits, gs)) orelse error.ExpectedInt8Nax;
        }
    };
    const ArmStock = struct {
        fn run(_: @This(), st: mlx.mlx_stream, x: mlx.mlx_array, _: QuantizedActivation, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32) !mlx.mlx_array {
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_quantized_matmul(&y, x, w, sc, bi, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", st));
            return y;
        }
    };
    const ArmDqGemm = struct {
        fn run(_: @This(), st: mlx.mlx_stream, x: mlx.mlx_array, _: QuantizedActivation, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32) !mlx.mlx_array {
            var dq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dq);
            try mlx.check(mlx.mlx_dequantize(&dq, w, sc, bi, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true }, st));
            var dqt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dqt);
            try mlx.check(mlx.mlx_transpose(&dqt, dq, st));
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_matmul(&y, x, dqt, st));
            return y;
        }
    };

    const iters: usize = 8;
    const Case = struct { bits: u32, gs: u32, n: c_int };
    const cases = [_]Case{
        .{ .bits = 5, .gs = 64, .n = 4096 },
        .{ .bits = 8, .gs = 128, .n = 64 },
        .{ .bits = 8, .gs = 128, .n = 512 },
        .{ .bits = 8, .gs = 128, .n = 4096 },
        .{ .bits = 5, .gs = 128, .n = 4096 },
        .{ .bits = 6, .gs = 128, .n = 4096 },
    };
    for (cases) |c| {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ c.n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, c.gs, c.bits);
        defer freeTriple(q);

        for ([_]c_int{ 256, 1024, 4096 }) |m| {
            const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            const qa = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
            defer qa.deinit();

            const a0 = try benchChainMs(ArmNax, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const b0 = try benchChainMs(ArmStock, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const b1 = try benchChainMs(ArmStock, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const a1 = try benchChainMs(ArmNax, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);

            const s0 = try benchChainMs(ArmNaxShared, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const d0 = try benchChainMs(ArmDqGemm, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const d1 = try benchChainMs(ArmDqGemm, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);
            const s1 = try benchChainMs(ArmNaxShared, .{}, s, x, qa, q[0], q[1], q[2], c.bits, c.gs, iters);

            const nax_ms = (a0 + a1) / 2.0;
            const sh_ms = (s0 + s1) / 2.0;
            const stock_ms = (b0 + b1) / 2.0;
            const dq_ms = (d0 + d1) / 2.0;
            std.debug.print(
                "[int8-nax bench] bits={d} gs={d} M={d} K={d} N={d}: nax={d:.3}ms nax_shared={d:.3}ms stock={d:.3}ms dq+gemm={d:.3}ms (vs stock={d:.2}x/{d:.2}x, vs dq={d:.2}x/{d:.2}x)\n",
                .{ c.bits, c.gs, m, k, c.n, nax_ms, sh_ms, stock_ms, dq_ms, stock_ms / nax_ms, stock_ms / sh_ms, dq_ms / nax_ms, dq_ms / sh_ms },
            );
            try testing.expect(nax_ms > 0.0 and sh_ms > 0.0 and stock_ms > 0.0 and dq_ms > 0.0);
        }
    }
}


test "affine_int8_nax: tiny and huge finite bf16 ranges and multi-group NaN/Inf across JIT and metallib" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const was_engine = mlx.engine.enabled;
    defer test_support.restoreEngine(was_engine);

    for ([_]bool{ false, true }) |use_engine| {
        mlx.engine.enabled = use_engine;
        if (use_engine) mlx.engine.gatePool(.open);
        const s = if (use_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (use_engine) mlx.engine.enter(s) else null;
        defer if (scope) |sc_tok| sc_tok.end();

        // Part A: Tiny finite BF16 (subnormal raw bits & 1.5e-38 / 2e-38 normal) quantization & GEMM parity.
        {
            const m: c_int = 256;
            const k: c_int = 64;
            const n: c_int = 64;
            // Construct raw bfloat16 u16 bit patterns directly (avoiding astype flushing subnormals).
            const x_bits = try al.alloc(u16, @intCast(m * k));
            defer al.free(x_bits);
            const bf16FromF32 = struct {
                fn f(v: f32) u16 {
                    return @intCast(@as(u32, @bitCast(v)) >> 16);
                }
            }.f;
            // Row 0: 2.0e-38 (normal BF16 > FLT_MIN, 127/2e-38 overflows FP32) with 0.5x, -1x, 0.0.
            for (0..@as(usize, @intCast(k))) |j| {
                x_bits[0 * @as(usize, @intCast(k)) + j] = switch (j) {
                    1 => bf16FromF32(1.0e-38),
                    2 => bf16FromF32(-2.0e-38),
                    3 => 0,
                    else => bf16FromF32(2.0e-38),
                };
                // Row 1: smallest BF16 subnormal 0x0001 (~9.18e-41) with -max (0x8001) and 0.0.
                x_bits[1 * @as(usize, @intCast(k)) + j] = switch (j) {
                    1, 3 => 0,
                    2 => 0x8001,
                    else => 0x0001,
                };
                // Row 2: BF16 subnormal 0x0040 (~5.88e-39) with 0.5x (0x0020), -max (0x8040), 0.0.
                x_bits[2 * @as(usize, @intCast(k)) + j] = switch (j) {
                    1 => 0x0020,
                    2 => 0x8040,
                    3 => 0,
                    else => 0x0040,
                };
            }
            for (3..@as(usize, @intCast(m))) |r| {
                for (0..@as(usize, @intCast(k))) |j| {
                    x_bits[r * @as(usize, @intCast(k)) + j] = bf16FromF32(1.5e-38);
                }
            }
            const x = mlx.mlx_array_new_data(x_bits.ptr, &.{ 1, m, k }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(x);

            const x_rt = try test_support.evalToF32(al, x, @intCast(4 * k), s);
            defer al.free(x_rt);

            const qa = (try quantizeRows(s, x, false)) orelse return error.ExpectedQuant;
            defer qa.deinit();
            const xq_f = try test_support.evalToF32(al, qa.xq, @intCast(qa.rpad * k), s);
            defer al.free(xq_f);
            const xs_f = try test_support.evalToF32(al, qa.xs, @intCast(qa.rpad * 2), s);
            defer al.free(xs_f);

            // Row 0 (2e-38): max -> 127, 0.5x subnormal -> ~63, -max -> -127, 0.0 -> 0.
            try testing.expectEqual(@as(f32, 127), xq_f[0]);
            try testing.expect(xq_f[1] >= 62 and xq_f[1] <= 65);
            try testing.expectEqual(@as(f32, -127), xq_f[2]);
            try testing.expectEqual(@as(f32, 0), xq_f[3]);
            try testing.expectEqual(@as(f32, 127), xq_f[4]);
            try testing.expect(xs_f[0] < 0.0 and std.math.isFinite(xs_f[0]));

            // Row 1 (0x0001 ~9.18e-41 subnormal): max -> 127, -max -> -127, 0.0 -> 0.
            try testing.expectEqual(@as(f32, 127), xq_f[@intCast(k)]);
            try testing.expectEqual(@as(f32, 0), xq_f[@intCast(k + 1)]);
            try testing.expectEqual(@as(f32, -127), xq_f[@intCast(k + 2)]);
            try testing.expectEqual(@as(f32, 0), xq_f[@intCast(k + 3)]);
            try testing.expectEqual(@as(f32, 127), xq_f[@intCast(k + 4)]);
            try testing.expect(xs_f[2] < 0.0 and std.math.isFinite(xs_f[2]));

            // Row 2 (0x0040 ~5.88e-39 subnormal): max -> 127, 0.5x -> 64, -max -> -127, 0.0 -> 0.
            try testing.expectEqual(@as(f32, 127), xq_f[@intCast(2 * k)]);
            try testing.expect(xq_f[@intCast(2 * k + 1)] >= 62 and xq_f[@intCast(2 * k + 1)] <= 65);
            try testing.expectEqual(@as(f32, -127), xq_f[@intCast(2 * k + 2)]);
            try testing.expectEqual(@as(f32, 0), xq_f[@intCast(2 * k + 3)]);
            try testing.expect(xs_f[4] < 0.0 and std.math.isFinite(xs_f[4]));

            // Weights: cols 0..31 = constant 4.0 (pushes even 0x0001 subnormal dot product above FLT_MIN), cols 32..63 = 0.5 / 1.5 alternating (mean 1.0, active s_val).
            const w_host = try al.alloc(f32, @intCast(n * k));
            defer al.free(w_host);
            for (0..@as(usize, @intCast(n))) |col| {
                for (0..@as(usize, @intCast(k))) |j| {
                    w_host[col * @as(usize, @intCast(k)) + j] = if (col < 32) 4.0 else if ((j & 1) == 0) 0.5 else 1.5;
                }
            }
            const w32 = mlx.mlx_array_new_data(w_host.ptr, &.{ n, k }, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var w_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_bf);
            try mlx.check(mlx.mlx_astype(&w_bf, w32, .bfloat16, s));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            var bi = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bi);
            try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
            try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

            var x2_32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_32);
            {
                var x2_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x2_bf);
                try mlx.check(mlx.mlx_reshape(&x2_bf, x, &.{ m, k }, 2, s));
                try mlx.check(mlx.mlx_astype(&x2_32, x2_bf, .float32, s));
            }
            const fp32_ref = try fp32AffineRef(s, x2_32, w, sc, bi, 8, 64);
            defer _ = mlx.mlx_array_free(fp32_ref);
            const ref_f = try test_support.evalToF32(al, fp32_ref, @intCast(m * n), s);
            defer al.free(ref_f);

            const got = (try matmulQuantized(s, qa, mlx.getShape(x), w, sc, bi, 8, 64)) orelse return error.ExpectedInt8Nax;
            defer _ = mlx.mlx_array_free(got);
            const got_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
            defer al.free(got_f);

            // Row 3 (all 1.5e-38): cols 0..31 w=4.0 (~3.83e-36), cols 32..63 w=0.5/1.5 (~9.58e-37).
            for (0..@as(usize, @intCast(n))) |col| {
                const g = got_f[3 * @as(usize, @intCast(n)) + col];
                const r = ref_f[3 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1e-37 and r > 1e-37);
                try testing.expect(@abs(g - r) / r < 2.5e-2);
            }
            // Row 2 (0x0040 subnormal ~5.88e-39): finite, non-zero, matches exact sum across both constant & alternating weights.
            for (0..@as(usize, @intCast(n))) |col| {
                const w_mean: f64 = if (col < 32) 4.0 else 1.0;
                const r2_exact: f32 = @floatCast(w_mean * (60.0 + 0.5 - 1.0) * @as(f64, x_rt[@intCast(2 * k)]));
                const g = got_f[2 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1e-37);
                try testing.expect(@abs(g - r2_exact) / r2_exact < 2.5e-2);
            }
            // Row 1 (0x0001 subnormal ~9.18e-41): with w=4.0 (cols 0..31), 60*4*9.18e-41 = ~2.20e-38 > FLT_MIN, finite & accurate!
            for (0..32) |col| {
                const r1_exact: f32 = @floatCast(4.0 * 60.0 * @as(f64, x_rt[@intCast(k)]));
                const g = got_f[1 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1.5e-38);
                try testing.expect(@abs(g - r1_exact) / r1_exact < 3.0e-2);
            }
        }

        // Part B: Huge finite BF16 (1e37 across all 64 lanes -> qsum = 8128) + multi-K-group NaN/Inf.
        {
            var prng = std.Random.DefaultPrng.init(0xBEE5);
            const rnd = prng.random();
            const m: c_int = 256;
            const k: c_int = 128;
            const n: c_int = 64;

            const w_host = try al.alloc(f32, @intCast(n * k));
            defer al.free(w_host);
            for (0..@as(usize, @intCast(n))) |col| {
                for (0..@as(usize, @intCast(k))) |j| {
                    w_host[col * @as(usize, @intCast(k)) + j] = if (col < 16)
                        0.0
                    else if (col < 32)
                        1.0e-5
                    else if (col < 48)
                        (if ((j & 1) == 0) @as(f32, 1.0) else @as(f32, -1.0))
                    else
                        (rnd.float(f32) * 2.0 - 1.0);
                }
            }
            const w32 = mlx.mlx_array_new_data(w_host.ptr, &.{ n, k }, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var w_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_bf);
            try mlx.check(mlx.mlx_astype(&w_bf, w32, .bfloat16, s));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            var bi = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bi);
            try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
            try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

            const x_host = try al.alloc(f32, @intCast(m * k));
            defer al.free(x_host);
            for (x_host) |*v| v.* = 1.0;
            // Row 0: both K-groups 1e37.
            for (0..128) |j| x_host[0 * 128 + j] = 1.0e37;
            // Row 1: group 0 = 1e37, group 1 = 0.0.
            for (0..64) |j| x_host[1 * 128 + j] = 1.0e37;
            for (64..128) |j| x_host[1 * 128 + j] = 0.0;
            // Row 2: group 0 has NaN, group 1 is finite 1.0.
            x_host[2 * 128 + 3] = std.math.nan(f32);
            // Row 3: group 0 is finite 1.0, group 1 has NaN.
            x_host[3 * 128 + 69] = std.math.nan(f32);
            // Row 4: group 0 has +Inf, group 1 has 1e37 (non-zero weight cols stay Inf).
            x_host[4 * 128 + 5] = std.math.inf(f32);
            for (64..128) |j| x_host[4 * 128 + j] = 1.0e37;
            // Row 5: group 0 has -Inf, group 1 is finite 1.0.
            x_host[5 * 128 + 7] = -std.math.inf(f32);

            const x32 = mlx.mlx_array_new_data(x_host.ptr, &.{ 1, m, k }, 3, .float32);
            defer _ = mlx.mlx_array_free(x32);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));

            const x_rt = try test_support.evalToF32(al, x, @intCast(2 * k), s);
            defer al.free(x_rt);

            var x2_32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_32);
            {
                var x2_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x2_bf);
                try mlx.check(mlx.mlx_reshape(&x2_bf, x, &.{ m, k }, 2, s));
                try mlx.check(mlx.mlx_astype(&x2_32, x2_bf, .float32, s));
            }
            const fp32_ref = try fp32AffineRef(s, x2_32, w, sc, bi, 8, 64);
            defer _ = mlx.mlx_array_free(fp32_ref);
            const ref_f = try test_support.evalToF32(al, fp32_ref, @intCast(m * n), s);
            defer al.free(ref_f);

            const got = (try matmul(s, x, w, sc, bi, 8, 64)) orelse return error.ExpectedInt8Nax;
            defer _ = mlx.mlx_array_free(got);
            const got_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
            defer al.free(got_f);

            const sc_f = try test_support.evalToF32(al, sc, @intCast(n * 2), s);
            defer al.free(sc_f);
            const bi_f = try test_support.evalToF32(al, bi, @intCast(n * 2), s);
            defer al.free(bi_f);

            for ([_]usize{ 0, 1 }) |r| {
                // Zero weights -> exact 0.0 (never NaN).
                for (0..16) |col| {
                    try testing.expectEqual(@as(f32, 0.0), got_f[r * @as(usize, @intCast(n)) + col]);
                }
                // Tiny weights (1e-5) -> finite accurate output (~1.28e34 / ~6.4e33).
                for (16..32) |col| {
                    const g = got_f[r * @as(usize, @intCast(n)) + col];
                    const ref = ref_f[r * @as(usize, @intCast(n)) + col];
                    try testing.expect(std.math.isFinite(g) and g > 1e33);
                    try testing.expect(@abs(g - ref) / ref < 2.5e-2);
                }
                // Balanced +/-1 weights -> exact FP32 sum of stored affine weights (finite, never Inf/NaN).
                for (32..48) |col| {
                    const g = got_f[r * @as(usize, @intCast(n)) + col];
                    try testing.expect(std.math.isFinite(g));
                    const ngroups: usize = if (r == 0) 2 else 1;
                    var exact_wsum: f64 = 0;
                    for (0..ngroups) |grp| {
                        const s_g: f64 = sc_f[col * 2 + grp];
                        const b_g: f64 = bi_f[col * 2 + grp];
                        exact_wsum += 32.0 * (b_g + (254.0 * s_g + b_g));
                    }
                    const exact_out: f32 = @floatCast(exact_wsum * @as(f64, x_rt[0]));
                    try testing.expect(@abs(g - exact_out) / @max(@abs(exact_out), 1.0e32) < 1.0e-3);
                }
            }
            // Exact zero-sum cancellation on 4-bit weights (-7 x 32, +8 x 28, 0 x 4 -> scale=1.0, bias=-7.0 exact).
            {
                const w4_host = try al.alloc(f32, @intCast(n * k));
                defer al.free(w4_host);
                for (0..@as(usize, @intCast(n))) |col| {
                    for (0..@as(usize, @intCast(k))) |j| {
                        const slot = j % 64;
                        w4_host[col * @as(usize, @intCast(k)) + j] = if (slot < 32) -7.0 else if (slot < 60) 8.0 else 0.0;
                    }
                }
                const w4_32 = mlx.mlx_array_new_data(w4_host.ptr, &.{ n, k }, 2, .float32);
                defer _ = mlx.mlx_array_free(w4_32);
                var w4_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w4_bf);
                try mlx.check(mlx.mlx_astype(&w4_bf, w4_32, .bfloat16, s));
                var t4 = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(t4);
                try mlx.check(mlx.mlx_quantize(&t4, w4_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
                var w4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w4);
                var sc4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc4);
                var bi4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bi4);
                try mlx.check(mlx.mlx_vector_array_get(&w4, t4, 0));
                try mlx.check(mlx.mlx_vector_array_get(&sc4, t4, 1));
                try mlx.check(mlx.mlx_vector_array_get(&bi4, t4, 2));
                const got4 = (try matmul(s, x, w4, sc4, bi4, 4, 64)) orelse return error.ExpectedInt8Nax;
                defer _ = mlx.mlx_array_free(got4);
                const got4_f = try test_support.evalToF32(al, got4, @intCast(m * n), s);
                defer al.free(got4_f);
                for (0..@as(usize, @intCast(n))) |col| {
                    try testing.expectEqual(@as(f32, 0.0), got4_f[0 * @as(usize, @intCast(n)) + col]);
                    try testing.expectEqual(@as(f32, 0.0), got4_f[1 * @as(usize, @intCast(n)) + col]);
                }
            }
            // Multi-K-group NaN rows (group 0 NaN or group 1 NaN): all 64 output cols must be NaN.
            for (0..64) |col| {
                try testing.expect(std.math.isNan(got_f[2 * 64 + col]));
                try testing.expect(std.math.isNan(got_f[3 * 64 + col]));
            }
            // Inf rows on random non-zero weight cols 48..63 must remain Inf (not NaN).
            for (48..64) |col| {
                try testing.expect(std.math.isInf(got_f[4 * 64 + col]));
                try testing.expect(std.math.isInf(got_f[5 * 64 + col]));
            }
            // Row 6 (all 1.0) remains finite.
            for (0..64) |col| {
                try testing.expect(std.math.isFinite(got_f[6 * 64 + col]));
            }
        }
    }
}

test "affine_int8_nax: production K=2560 and K=10240 multi-threadgroup quantizer across JIT and metallib" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const al = testing.allocator;
    const was_engine = mlx.engine.enabled;
    defer test_support.restoreEngine(was_engine);

    const m: c_int = 256;
    const n: c_int = 128;
    for ([_]c_int{ 2560, 10240 }) |k| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            for ([_]u32{ 4, 8 }) |bits| {
                const seed: u64 = 0x2560 +% @as(u64, @intCast(k)) *% 17 +% bits +% @as(u64, @intCast(@intFromEnum(dt)));
                var jit_f: []f32 = undefined;
                var truth_f: []f32 = undefined;
                {
                    mlx.engine.enabled = false;
                    const s = mlx.gpuStream();
                    var prng = std.Random.DefaultPrng.init(seed);
                    const rnd = prng.random();
                    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(w_bf);
                    var w_dt = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(w_dt);
                    try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));
                    var triple = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(triple);
                    try mlx.check(mlx.mlx_quantize(&triple, w_dt, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
                    var w = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(w);
                    var sc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sc);
                    var bi = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(bi);
                    try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

                    const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(x_bf);
                    var x = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x);
                    try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                    var x2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x2);
                    try mlx.check(mlx.mlx_reshape(&x2, x, &.{ m, k }, 2, s));
                    const xq_ref = try quantizeActivationRefF32(s, x2, k);
                    defer _ = mlx.mlx_array_free(xq_ref);
                    const truth = try fp32AffineRef(s, xq_ref, w, sc, bi, bits, 64);
                    defer _ = mlx.mlx_array_free(truth);
                    truth_f = try test_support.evalToF32(al, truth, @intCast(m * n), s);

                    const got = (try matmul(s, x, w, sc, bi, bits, 64)) orelse return error.ExpectedInt8Nax;
                    defer _ = mlx.mlx_array_free(got);
                    jit_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
                }
                defer al.free(truth_f);
                defer al.free(jit_f);

                // Verify JIT output against fp32 quantized-activation reference.
                var num: f64 = 0;
                var den: f64 = 0;
                for (jit_f, truth_f) |g, r| {
                    const d = @as(f64, g) - @as(f64, r);
                    num += d * d;
                    den += @as(f64, r) * @as(f64, r);
                }
                try testing.expect(@sqrt(num / den) < 3.5e-3);

                // Verify precompiled sushi.metallib engine path matches JIT byte-for-byte.
                {
                    mlx.engine.enabled = true;
                    mlx.engine.gatePool(.open);
                    const s = mlx.engine.stream();
                    const scope = mlx.engine.enter(s);
                    defer scope.end();

                    var prng = std.Random.DefaultPrng.init(seed);
                    const rnd = prng.random();
                    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(w_bf);
                    var w_dt = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(w_dt);
                    try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));
                    var triple = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(triple);
                    try mlx.check(mlx.mlx_quantize(&triple, w_dt, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
                    var w = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(w);
                    var sc = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sc);
                    var bi = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(bi);
                    try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
                    try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
                    try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

                    const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
                    defer _ = mlx.mlx_array_free(x_bf);
                    var x = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x);
                    try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                    const got_eng = (try matmul(s, x, w, sc, bi, bits, 64)) orelse return error.ExpectedInt8Nax;
                    defer _ = mlx.mlx_array_free(got_eng);
                    const eng_f = try test_support.evalToF32(al, got_eng, @intCast(m * n), s);
                    defer al.free(eng_f);
                    var eng_num: f64 = 0;
                    var eng_den: f64 = 0;
                    for (eng_f, truth_f) |g, r| {
                        const d = @as(f64, g) - @as(f64, r);
                        eng_num += d * d;
                        eng_den += @as(f64, r) * @as(f64, r);
                    }
                    try testing.expect(@sqrt(eng_num / eng_den) < 3.5e-3);
                    try testing.expectEqualSlices(f32, jit_f, eng_f);
                }
            }
        }
    }
}

test "affine_int8_nax: quant_calls seam and exact groupedScratchBytes boundaries" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const s = mlx.gpuStream();

    // 1. Exact groupedScratchBytes arithmetic & boundary deltas.
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(0, 2560, 512));
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(1024, 32, 512));
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(1024, 2560, 0));

    // sorted_rows = 10240 (% 64 == 0 -> dense rpad=10240, grouped rpad=10304): exact +1,179,648 byte delta excluding offsets.
    const dense_10240 = scratchBytes(10240, 2560);
    const grouped_10240 = groupedScratchBytes(10240, 2560, 512);
    const offsets_512 = pool(512 * 4);
    try testing.expectEqual(@as(u64, 1_179_648), (grouped_10240 - offsets_512) - dense_10240);

    // sorted_rows % 64 == 48 (8176) fits in the same 64-row block as dense (rpad=8192); 49..63 (8186) spills to 8256 and crosses the 1280-page pool step.
    try testing.expectEqual(scratchBytes(8176, 2560), groupedScratchBytes(8176, 2560, 512) - offsets_512);
    try testing.expect(groupedScratchBytes(8186, 2560, 512) - offsets_512 > scratchBytes(8186, 2560));

    // 2. Live check against quantizeRows(s, x, true) actual rpad and array byte sizes.
    for ([_]c_int{ 8240, 8250 }) |rows| {
        const k: c_int = 2560;
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &.{ rows, 1, k }, 3, .bfloat16, s));

        const q_before = quant_calls;
        const qa = (try quantizeRows(s, x, true)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        try testing.expectEqual(q_before + 1, quant_calls);

        const expected_rpad: c_int = if (rows == 8240) 8256 else 8320;
        try testing.expectEqual(expected_rpad, qa.rpad);

        const xq_bytes = mlx.mlx_array_size(qa.xq) * mlx.mlx_array_itemsize(qa.xq);
        const xs_bytes = mlx.mlx_array_size(qa.xs) * mlx.mlx_array_itemsize(qa.xs);
        try testing.expectEqual(@as(usize, @intCast(expected_rpad)) * @as(usize, @intCast(k)), xq_bytes);
        try testing.expectEqual(@as(usize, @intCast(expected_rpad)) * 2 * @as(usize, @intCast(@divExact(k, 64))) * 4, xs_bytes);
        try testing.expectEqual(@as(u64, pool(xq_bytes) + pool(xs_bytes)), groupedScratchBytes(@intCast(rows), @intCast(k), 512) - offsets_512);
    }

    // 3. quant_calls counts 1 quantization per gatherPairMatmul and 0 on ineligible fallback.
    {
        var prng = std.Random.DefaultPrng.init(0xC411);
        const rnd = prng.random();
        const experts: c_int = 4;
        const rows: c_int = 128;
        const k: c_int = 64;
        const n: c_int = 64;
        var inds: [rows]u32 = undefined;
        for (&inds, 0..) |*id, i| id.* = @intCast(i / 32);
        const rhs = mlx.mlx_array_new_data(&inds, &.{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(rhs);

        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);

        const q_before_pair = quant_calls;
        var pair_outs: [2]mlx.mlx_array = undefined;
        try testing.expect(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, w, sc, bi, 4, 64, true, &pair_outs));
        _ = mlx.mlx_array_free(pair_outs[0]);
        _ = mlx.mlx_array_free(pair_outs[1]);
        try testing.expectEqual(q_before_pair + 1, quant_calls);

        // Ineligible fallback (bits=3 or null sc1) must not call quantizeRows.
        const q_before_bad = quant_calls;
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, w, sc, bi, 3, 64, true, &pair_outs)));
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, w, .{}, bi, 4, 64, true, &pair_outs)));
        try testing.expect((try gatherMatmul(s, x, w, .{}, bi, .{}, rhs, 4, 64, true)) == null);
        try testing.expect((try gatherMatmul(s, .{}, w, sc, bi, .{}, rhs, 4, 64, true)) == null);
        try testing.expectEqual(q_before_bad, quant_calls);

        // Defensive null returns on matmulQuantized / gatherMatmulQuantized with malformed inputs.
        const qa = (try quantizeRows(s, x, true)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        const scalar_w = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(scalar_w);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows, k }, .{}, sc, bi, 4, 64)) == null);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows, k }, scalar_w, sc, bi, 4, 64)) == null);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows + 1, k }, w, sc, bi, 4, 64)) == null);
        try testing.expect((try gatherMatmulQuantized(s, qa, rhs, w, sc, bi, 4, 64)) == null); // rhs is uint32 with len=rows, not int32 offsets[E]
    }
}
