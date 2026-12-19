//! Zero-copy FP8 (`fp8_block` & `mxfp8`) `int8 x int8 -> int32` NAX prefill.
//!
//! Quantizes fp16/bf16 activations per row and group (`GS=128` for `fp8_block`, `GS=32` for `mxfp8`)
//! to symmetric `int8` (`xq` `[B, rpad, K]`) plus fp32 scale (`xs` `[B, rpad, ceil(K/GS)]`), then
//! decodes `e4m3fn` weights (`fp8_block` `[N, K]` u8 + f32 128x128 tile scales, or `mxfp8`
//! `[..., N, K/4]` u32 + u8 e8m0 group-32 scales) directly into double-buffered `BK=128`
//! threadgroup `int8_t` via exponent-cancelled `half2` LUTs with zero shadow weights and zero
//! bf16/fp16 decoded-weight middleman, accumulating `int8 x int8 -> int32` on M5 NAX
//! `matmul2d(16, 64, 32)` (`BM=64` 4 SGs or `BM=128` 8 SGs) and folding `x_scale * w_scale` in fp32.

const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const nax_gate = @import("nax_gate.zig");
const affine_int8_nax = @import("affine_int8_nax.zig");
const fp8_block = @import("fp8_block.zig");
const test_support = @import("test_support.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

/// Optimal routing bounds tuned via A/B/B/A microbenchmark (`shared.fp8_int8_prefill`):
/// - `fp8_block`: `tile` owns 9..128; `>= 129` beats BF16-dequant middleman through M=4096+ (up to 99 TFLOP/s).
/// - `mxfp8`: beats `mlx_quantized_matmul` for `M >= 64` through M=4096+ (K>=1024); batched `B>1` wins from M>=512.
pub var block_min_m: usize = 129;
pub var block_max_m: usize = std.math.maxInt(usize);
pub var mxfp8_min_m: usize = 64;
pub var mxfp8_max_m: usize = std.math.maxInt(usize);
pub var mxfp8_wide_n_threshold: usize = 8192;
pub var mxfp8_wide_n_max_m: usize = std.math.maxInt(usize);
pub var mxfp8_batched_min_m: usize = 512;
pub var mxfp8_min_k: usize = 1024;

/// Minimum/maximum average rows per expert where grouped sorted INT8 NAX MoE prefill takes over.
/// - `fp8_block` grouped MoE beats dequant+gather_mm 1.25x-3.68x across M=64..4096.
/// - `mxfp8` grouped MoE is slower than stock MLX `mlx_gather_qmm` on M5 Ultra, so default off (`max=0`).
pub var block_gather_min_avg_rows: usize = 8;
pub var mxfp8_gather_min_avg_rows: usize = 1;
pub var mxfp8_gather_max_avg_rows: usize = 0;

/// Test and A/B seams: force INT8 NAX prefill on/off (`null` = default on when NAX is live).
pub var block_override: ?bool = null;
pub var mxfp8_override: ?bool = null;

/// Test seams: count dense/batched, grouped INT8 NAX dispatches, and activation quantizations.
pub var block_engaged: u64 = 0;
pub var block_gather_engaged: u64 = 0;
pub var mxfp8_engaged: u64 = 0;
pub var mxfp8_gather_engaged: u64 = 0;
pub var quant_calls: u64 = 0;
pub var fused_swiglu_quant_calls: u64 = 0;
pub var fused_rmsnorm_quant_calls: u64 = 0;

var logged_block = false;
var logged_block_gather = false;
var logged_mxfp8 = false;
var logged_mxfp8_gather = false;

pub fn blockEnabled() bool {
    return block_override orelse true;
}

pub fn mxfp8Enabled() bool {
    return mxfp8_override orelse true;
}

/// Whether `fp8_block` takes the zero-copy INT8 NAX prefill route at `rows` rows.
pub fn takesBlock(rows: usize) bool {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= block_min_m and rows <= block_max_m;
}

/// Whether `mxfp8` takes the zero-copy INT8 NAX prefill route at `rows` rows.
pub fn takesMxfp8(rows: usize) bool {
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= mxfp8_min_m and rows <= mxfp8_max_m;
}

/// Shape-aware `mxfp8` routing check enforcing `(M, K, N)` crossover bounds.
pub fn takesMxfp8Dims(rows: usize, k: usize, n: usize) bool {
    if (!takesMxfp8(rows)) return false;
    if (k < mxfp8_min_k) return false;
    if (n > mxfp8_wide_n_threshold and rows > mxfp8_wide_n_max_m) return false;
    return true;
}

/// Shape-aware batched (`B > 1`) `mxfp8` routing check enforcing batched row floor.
pub fn takesMxfp8BatchedDims(rows: usize, k: usize, n: usize) bool {
    if (rows < mxfp8_batched_min_m) return false;
    return takesMxfp8Dims(rows, k, n);
}

/// Whether a sorted grouped `fp8_block` MoE projection takes the grouped INT8 NAX route.
/// `gather_min_total_rows` mirrors the affine INT8 route's `#1678` decode-band floor: at
/// C=16..64 sorted decode/verify rows the grouped NAX tile beats the per-slot scatter.
pub var gather_min_total_rows: usize = 64;
pub fn takesBlockGather(total_rows: usize, experts: usize, sorted: bool) bool {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    if (!sorted or experts == 0 or total_rows < gather_min_total_rows) return false;
    return total_rows / experts >= block_gather_min_avg_rows;
}

/// Whether a sorted grouped `mxfp8` MoE projection takes the grouped INT8 NAX route.
pub fn takesMxfp8Gather(total_rows: usize, experts: usize, sorted: bool) bool {
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    if (!sorted or experts == 0 or total_rows < gather_min_total_rows) return false;
    const avg = total_rows / experts;
    return avg >= mxfp8_gather_min_avg_rows and avg <= mxfp8_gather_max_avg_rows;
}

/// Scratch bytes held beside the output during quantized projection (`xq` + `xs`) for group size `gs` (32 or 128).
pub fn scratchBytesGs(batch: u64, rows: u64, in_dim: u64, gs: u64) u64 {
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const rpad = ((rows + 63) / 64) * 64;
    const kg = (in_dim + gs - 1) / gs;
    return pool(batch * rpad * in_dim) + pool(batch * rpad * kg * 4);
}

/// Scratch bytes held beside the output during `fp8_block` (`GS=128`) quantized projection (`xq` + `xs`).
pub fn scratchBytesBlock(rows: u64, in_dim: u64) u64 {
    return scratchBytesGs(1, rows, in_dim, 128);
}

/// Scratch bytes held beside the output during `mxfp8` (`GS=32`) quantized projection (`xq` + `xs`).
pub fn scratchBytes(rows: u64, in_dim: u64) u64 {
    return scratchBytesBatched(1, rows, in_dim);
}

pub fn scratchBytesBatched(batch: u64, rows: u64, in_dim: u64) u64 {
    return scratchBytesGs(batch, rows, in_dim, 32);
}

pub const QuantizedActivation = struct {
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    batch: c_int,
    rows: c_int,
    k: c_int,
    rpad: c_int,
    dtype: mlx.mlx_dtype,
    group_size: u32 = 32,

    pub fn deinit(self: QuantizedActivation) void {
        _ = mlx.mlx_array_free(self.xq);
        _ = mlx.mlx_array_free(self.xs);
    }
};

/// Symmetric per-`GS` (32 or 128) activation quantizer (`[B, M, K]` fp16/bf16 -> `xq` `[B, rpad, K]` int8 +
/// `xs` `[B, rpad, ceil(K/GS)]` fp32). Shared by `fp8_block` (`GS=128`) and `mxfp8` (`GS=32`).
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

var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rmsnorm_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var add_rmsnorm_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_offsets_kernel: ?mlx.mlx_fast_metal_kernel = null;
var block_qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var block_qmm3_kernel: ?mlx.mlx_fast_metal_kernel = null;
var block_gather_qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mxfp8_qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mxfp8_gather_qmm_kernel: ?mlx.mlx_fast_metal_kernel = null;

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

fn bf16Rne(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    // Preserve NaNs as quiet BF16 NaNs (cf. `proof/pair1/Pair1SWAR.lean`: `bf16FromF32Safe_correct`).
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @as(u16, @truncate(bits >> 16)) | 0x0040;
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn roundedTo(dtype: mlx.mlx_dtype, v: f32) f32 {
    return switch (dtype) {
        .bfloat16 => bfToF32(bf16Rne(v)),
        .float16 => @floatCast(@as(f16, @floatCast(v))),
        else => v,
    };
}

/// Quantize `[..., M, K]` fp16/bf16 activation rows into group-`gs` (`32` or `128`) symmetric `int8`
/// (`xq`: `[1, rpad, K]`) and fp32 scales (`xs`: `[1, rpad, ceil(K/gs)]`).
pub fn quantizeRows(s: mlx.mlx_stream, x: mlx.mlx_array, grouped_pad: bool) !?QuantizedActivation {
    return try quantizeRowsGs(s, x, grouped_pad, 32);
}

pub fn quantizeRowsGs(s: mlx.mlx_stream, x: mlx.mlx_array, grouped_pad: bool, gs: c_int) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (x.ctx == null or (gs != 32 and gs != 128)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len < 2) return null;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return null;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ 1, rows, k }, 3, s));
    return try quantize3D(s, x3, dt, 1, rows, k, grouped_pad, gs);
}

/// Quantize batched `[B, M, K]` fp16/bf16 activations into `[B, rpad, K]` int8 + `[B, rpad, K/32]` fp32.
pub fn quantizeRowsBatched(s: mlx.mlx_stream, x: mlx.mlx_array) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (x.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len != 3) return null;
    const batch = xsh[0];
    const rows = xsh[1];
    const k = xsh[2];
    if (batch <= 0 or rows <= 0 or k <= 0 or @mod(k, 64) != 0) return null;
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, x, false, s));
    return try quantize3D(s, xc, dt, batch, rows, k, false, 32);
}

fn quantize3D(s: mlx.mlx_stream, x3: mlx.mlx_array, dt: mlx.mlx_dtype, batch: c_int, rows: c_int, k: c_int, grouped_pad: bool, gs: c_int) !QuantizedActivation {
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return error.ShapeOverflow;
    const kg: c_int = if (gs == 128) @divTrunc(k + 127, 128) else @divExact(k, 32);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, rpad, kg }, 3, .float32));
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32) orelse return error.ShapeOverflow;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tx, rpad, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));

    const mk = try makeKernel(&quant_kernel, "sushi_fp8_int8_quant", &.{"x"}, &.{ "xq", "xs" }, QUANT_SOURCE, "");
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{x3}, &outs, s);
    quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .batch = batch, .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = @intCast(gs) };
}

pub const AddRmsNormQuant = struct {
    sum: mlx.mlx_array,
    qa: QuantizedActivation,

    pub fn deinit(self: AddRmsNormQuant) void {
        _ = mlx.mlx_array_free(self.sum);
        self.qa.deinit();
    }
};

/// Fused `SwiGLU -> int8` (`GS=32` for `mxfp8` or `GS=128` for `fp8_block`), with optional `clamp_limit`.
/// Never materializes the intermediate BF16/F16 `silu(gate) * up` tensor.
pub fn quantizeSwigluRowsGs(
    s: mlx.mlx_stream,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    grouped_pad: bool,
    gs: c_int,
    clamp_limit: ?f32,
) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (gate.ctx == null or up.ctx == null or (gs != 32 and gs != 128)) return null;
    if (clamp_limit) |lim| {
        if (!(lim > 0.0) or !std.math.isFinite(lim)) return null;
    }
    const dt = mlx.mlx_array_dtype(gate);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(up) != dt) return null;
    var gb: [8]c_int = undefined;
    var ub: [8]c_int = undefined;
    const gsh = readShape(gate, &gb) orelse return null;
    const ush = readShape(up, &ub) orelse return null;
    if (gsh.len < 2 or !std.mem.eql(c_int, gsh, ush)) return null;
    const k = gsh[gsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return null;
    const rows_usize = mlx.mlx_array_size(gate) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = if (gs == 128) @divTrunc(k + 127, 128) else @divExact(k, 32);

    var g3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g3);
    try mlx.check(mlx.mlx_reshape(&g3, gate, &[_]c_int{ 1, rows, k }, 3, s));
    var up3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up3);
    try mlx.check(mlx.mlx_reshape(&up3, up, &[_]c_int{ 1, rows, k }, 3, s));
    const sigtab = try affine_int8_nax.swigluSigTable(s, dt, std.heap.c_allocator);
    const lim_arr = try mlx.newFloat(clamp_limit orelse 0.0);
    defer _ = mlx.mlx_array_free(lim_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, kg }, 3, .float32));
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32) orelse return null;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tx, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "CLAMP", clamp_limit != null));

    const mk = try makeKernel(&swiglu_quant_kernel, "sushi_fp8_swiglu_int8_quant", &.{ "gate", "up", "sigtab", "limit" }, &.{ "xq", "xs" }, SWIGLU_QUANT_SOURCE, QUANT_HEADER);
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ g3, up3, sigtab, lim_arr }, &outs, s);
    fused_swiglu_quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .batch = 1, .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = @intCast(gs) };
}

/// Fused `RMSNorm -> int8` (`GS=32` or `GS=128`): computes `rms_norm(x, w, eps)` and quantizes directly
/// into `(xq, xs)` without materializing the intermediate BF16/F16 normalized activation buffer.
pub fn quantizeRmsNormRowsGs(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    eps: f32,
    grouped_pad: bool,
    gs: c_int,
) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (x.ctx == null or w.ctx == null or (gs != 32 and gs != 128)) return null;
    if (!std.math.isFinite(eps) or eps < 0.0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(w) != dt) return null;
    var xb: [8]c_int = undefined;
    var wb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return null;
    const wsh = readShape(w, &wb) orelse return null;
    if (xsh.len < 2 or wsh.len != 1) return null;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or wsh[0] != k or @mod(k, 64) != 0) return null;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = if (gs == 128) @divTrunc(k + 127, 128) else @divExact(k, 32);
    const tg: c_int = @min(512, @as(c_int, @intCast(@divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32)));

    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ 1, rows, k }, 3, s));
    const eps_arr = try mlx.newFloat(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, kg }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));

    const mk = try makeKernel(&rmsnorm_quant_kernel, "sushi_fp8_rmsnorm_int8_quant", &.{ "x", "w", "eps" }, &.{ "xq", "xs" }, RMSNORM_QUANT_SOURCE, QUANT_HEADER);
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ x3, w, eps_arr }, &outs, s);
    fused_rmsnorm_quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .batch = 1, .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = @intCast(gs) };
}

/// Fused `Add + RMSNorm -> (sum, int8)` (`GS=32` or `GS=128`): computes `sum = a + b` and quantizes
/// `rms_norm(sum, w, eps)` directly into `(xq, xs)` without materializing the BF16/F16 normed buffer.
pub fn quantizeAddRmsNormRowsGs(
    s: mlx.mlx_stream,
    a: mlx.mlx_array,
    b: mlx.mlx_array,
    w: mlx.mlx_array,
    eps: f32,
    grouped_pad: bool,
    gs: c_int,
) !?AddRmsNormQuant {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (a.ctx == null or b.ctx == null or w.ctx == null or (gs != 32 and gs != 128)) return null;
    if (!std.math.isFinite(eps) or eps < 0.0) return null;
    const dt = mlx.mlx_array_dtype(a);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(b) != dt or mlx.mlx_array_dtype(w) != dt) return null;
    var ab: [8]c_int = undefined;
    var bb: [8]c_int = undefined;
    var wb: [8]c_int = undefined;
    const ash = readShape(a, &ab) orelse return null;
    const bsh = readShape(b, &bb) orelse return null;
    const wsh = readShape(w, &wb) orelse return null;
    if (ash.len < 2 or !std.mem.eql(c_int, ash, bsh) or wsh.len != 1) return null;
    const k = ash[ash.len - 1];
    if (k <= 0 or wsh[0] != k or @mod(k, 64) != 0) return null;
    const rows_usize = mlx.mlx_array_size(a) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = if (gs == 128) @divTrunc(k + 127, 128) else @divExact(k, 32);
    const tg: c_int = @min(512, @as(c_int, @intCast(@divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32)));

    var a3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a3);
    try mlx.check(mlx.mlx_reshape(&a3, a, &[_]c_int{ 1, rows, k }, 3, s));
    var b3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b3);
    try mlx.check(mlx.mlx_reshape(&b3, b, &[_]c_int{ 1, rows, k }, 3, s));
    const eps_arr = try mlx.newFloat(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rows, k }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, k }, 3, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rpad, kg }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs));

    const mk = try makeKernel(&add_rmsnorm_quant_kernel, "sushi_fp8_add_rmsnorm_int8_quant", &.{ "a", "b", "w", "eps" }, &.{ "sum", "xq", "xs" }, ADD_RMSNORM_QUANT_SOURCE, QUANT_HEADER);
    var outs: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ a3, b3, w, eps_arr }, &outs, s);
    errdefer {
        _ = mlx.mlx_array_free(outs[1]);
        _ = mlx.mlx_array_free(outs[2]);
    }
    var sum_out = mlx.mlx_array_new();
    if (ash.len == 3 and ash[0] == 1) {
        sum_out = outs[0];
    } else {
        defer _ = mlx.mlx_array_free(outs[0]);
        errdefer _ = mlx.mlx_array_free(sum_out);
        try mlx.check(mlx.mlx_reshape(&sum_out, outs[0], ash.ptr, ash.len, s));
    }
    fused_rmsnorm_quant_calls +%= 1;
    return .{
        .sum = sum_out,
        .qa = .{ .xq = outs[1], .xs = outs[2], .batch = 1, .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = @intCast(gs) },
    };
}

fn exactRowCount(x_shape: []const c_int, qa_batch: c_int, qa_rows: c_int) bool {
    if (x_shape.len < 2 or qa_batch <= 0 or qa_rows <= 0) return false;
    if (qa_batch > 1) return x_shape.len == 3 and x_shape[0] == qa_batch and x_shape[1] == qa_rows;
    var prod: i64 = 1;
    for (x_shape[0 .. x_shape.len - 1]) |d| {
        if (d <= 0) return false;
        prod = std.math.mul(i64, prod, d) catch return false;
    }
    return prod == qa_rows;
}

fn gridX(n: c_int, tg_threads: c_int) ?c_int {
    return std.math.cast(c_int, @divTrunc(@as(i64, n) + 63, 64) * @as(i64, tg_threads));
}

fn gridY(rows: c_int, bm: c_int) ?c_int {
    return std.math.cast(c_int, @divTrunc(@as(i64, rows) + @as(i64, bm) - 1, @as(i64, bm)));
}

fn gatherGridY(rows: c_int, experts: c_int, bm: c_int) ?c_int {
    const tiles = @divTrunc(@as(i64, rows) + @as(i64, bm) - 1, @as(i64, bm)) + @as(i64, experts) - 1;
    return std.math.cast(c_int, @min(@as(i64, rows), tiles));
}

fn readShape(arr: mlx.mlx_array, buf: *[8]c_int) ?[]const c_int {
    const sh = mlx.getShape(arr);
    if (sh.len > 8) return null;
    @memcpy(buf[0..sh.len], sh);
    return buf[0..sh.len];
}

fn blockWeightEligible(w: mlx.mlx_array, scales: mlx.mlx_array, split: fp8_block.RowSplit, k: c_int) bool {
    if (w.ctx == null or scales.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(scales) != .float32) return false;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = readShape(w, &wb) orelse return false;
    const ssh = readShape(scales, &sb) orelse return false;
    if (wsh.len != 2 or ssh.len != 2) return false;
    if (wsh[1] != k or @mod(k, 64) != 0) return false;
    if (wsh[0] != split.tp * split.rowsPerRank()) return false;
    return ssh[1] == @divTrunc(k + 127, 128) and ssh[0] >= split.tp * split.blocksPerRank();
}

/// Whether `blockQmmPreQuant` will accept a `fp8_block` projection for `(rows, k, dt, w, scales, split)`.
pub fn canProjectBlock(
    rows: usize,
    k: c_int,
    dt: mlx.mlx_dtype,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: fp8_block.RowSplit,
) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (!takesBlock(rows)) return false;
    return blockWeightEligible(w, scales, split, k);
}

/// Zero-copy `int8 x int8` NAX `fp8_block` projection reusing an already-quantized `qa` (`batch == 1`, `group_size == 128`).
/// Returns `false` if ineligible, leaving `out` untouched.
pub fn projectBlockQuantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: fp8_block.RowSplit,
    out: []mlx.mlx_array,
) !bool {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (qa.group_size != 128) return false;
    if (qa.batch != 1 or x_shape.len < 2 or x_shape.len > 8) return false;
    if (x_shape[x_shape.len - 1] != qa.k or !exactRowCount(x_shape, qa.batch, qa.rows)) return false;
    if (out.len < split.outputs()) return false;
    if (!blockWeightEligible(w, scales, split, qa.k)) return false;

    const nrows: c_int = @intCast(split.tp * split.rowsPerRank());
    if (nrows <= 0) return false;
    const use_128 = qa.rows >= 128;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x = gridX(nrows, tg_threads) orelse return false;
    const grid_y = gridY(qa.rows, bm) orelse return false;
    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const aligned_n = @mod(nrows, 64) == 0;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (0..split.outputs()) |p| {
        const rows_p: c_int = @intCast(split.partRows(p));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ qa.rows, rows_p }, 2, qa.dtype));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const three = split.outputs() == 3;
    if (three) {
        const vsb: u32 = @bitCast(roundedTo(qa.dtype, split.v_scale));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TP", @intCast(split.tp)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P0", @intCast(split.parts[0])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P1", @intCast(split.parts[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P2", @intCast(split.parts[2])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BPR", @intCast(split.blocksPerRank())));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VSB", @bitCast(vsb)));
    }

    const mk = if (three)
        try makeKernel(&block_qmm3_kernel, "sushi_fp8_block_int8_qmm3_nax", &.{ "xq", "xs", "w", "scales", "M_size" }, &.{ "yq", "yk", "yv" }, BLOCK_QMM3_SOURCE, NAX_HEADER)
    else
        try makeKernel(&block_qmm_kernel, "sushi_fp8_block_int8_qmm_nax", &.{ "xq", "xs", "w", "scales", "M_size" }, &.{"y"}, BLOCK_QMM_SOURCE, NAX_HEADER);

    var flat: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    defer for (&flat) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
    };
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, scales, m_arr }, flat[0..split.outputs()], s);

    @memset(out[0..split.outputs()], .{});
    errdefer for (out[0..split.outputs()]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. x_shape.len - 1], x_shape[0 .. x_shape.len - 1]);
    for (0..split.outputs()) |p| {
        out_shape[x_shape.len - 1] = @intCast(split.partRows(p));
        try mlx.check(mlx.mlx_reshape(&out[p], flat[p], out_shape[0..x_shape.len].ptr, @intCast(x_shape.len), s));
    }

    block_engaged +%= 1;
    if (!logged_block) {
        logged_block = true;
        log.info("[int8-nax] zero-copy fp8_block NAX prefill engaged (M={d}, K={d}, N={d}, parts={d}/{d}/{d})\n", .{
            qa.rows, qa.k, nrows, split.parts[0], split.parts[1], split.parts[2],
        });
    }
    return true;
}

/// Direct consumer entrypoint for fused Producer -> `int8` `fp8_block` dense/split-QKV NAX projections.
pub fn blockQmmPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: fp8_block.RowSplit,
    out: []mlx.mlx_array,
) !bool {
    return try projectBlockQuantized(s, qa, x_shape, w, scales, split, out);
}

/// Shared-input `fp8_block` projections reusing an already-quantized `qa` (`GS=128`).
pub fn blockQmmMultiPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    weights: []const mlx.mlx_array,
    scales: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !bool {
    if (weights.len == 0 or weights.len != scales.len or outs.len < weights.len) return false;
    if (qa.group_size != 128 or qa.batch != 1) return false;
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    for (weights, scales) |w, sc| {
        if (w.ctx == null) return false;
        const wsh = mlx.getShape(w);
        if (wsh.len != 2 or wsh[0] <= 0) return false;
        if (!blockWeightEligible(w, sc, fp8_block.RowSplit.dense(@intCast(wsh[0])), qa.k)) return false;
    }
    @memset(outs[0..weights.len], .{});
    errdefer for (outs[0..weights.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (weights, scales, 0..) |w, sc, i| {
        const wsh = mlx.getShape(w);
        var one: [1]mlx.mlx_array = .{.{}};
        if (!(try projectBlockQuantized(s, qa, x_shape, w, sc, fp8_block.RowSplit.dense(@intCast(wsh[0])), &one))) {
            return error.ProjectBlockMultiIneligible;
        }
        outs[i] = one[0];
    }
    return true;
}

/// Zero-copy `int8 x int8` NAX `fp8_block` projection for `x` (`[..., M, K]`).
/// Returns `false` if ineligible, leaving `out` untouched.
pub fn projectBlock(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: fp8_block.RowSplit,
    out: []mlx.mlx_array,
) !bool {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (x.ctx == null) return false;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    var xb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return false;
    if (xsh.len < 2) return false;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return false;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (!takesBlock(rows)) return false;
    if (!blockWeightEligible(w, scales, split, k)) return false;
    const qa = (try quantizeRowsGs(s, x, false, 128)) orelse return false;
    defer qa.deinit();
    return try projectBlockQuantized(s, qa, xsh, w, scales, split, out);
}

/// Shared-input `fp8_block` projections: quantizes `x` once into `int8` and reuses `qa` across all weights.
pub fn projectBlockMulti(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    weights: []const mlx.mlx_array,
    scales: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !bool {
    if (weights.len == 0 or weights.len != scales.len or outs.len < weights.len) return false;
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (x.ctx == null) return false;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    var xb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return false;
    if (xsh.len < 2) return false;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return false;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (!takesBlock(rows)) return false;
    for (weights, scales) |w, sc| {
        if (w.ctx == null) return false;
        const wsh = mlx.getShape(w);
        if (wsh.len != 2 or wsh[0] <= 0) return false;
        if (!blockWeightEligible(w, sc, fp8_block.RowSplit.dense(@intCast(wsh[0])), k)) return false;
    }
    const qa = (try quantizeRowsGs(s, x, false, 128)) orelse return false;
    defer qa.deinit();
    @memset(outs[0..weights.len], .{});
    errdefer for (outs[0..weights.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (weights, scales, 0..) |w, sc, i| {
        const wsh = mlx.getShape(w);
        var one: [1]mlx.mlx_array = .{.{}};
        if (!(try projectBlockQuantized(s, qa, xsh, w, sc, fp8_block.RowSplit.dense(@intCast(wsh[0])), &one))) {
            return error.ProjectBlockMultiIneligible;
        }
        outs[i] = one[0];
    }
    return true;
}

fn mxfp8WeightEligible(w: mlx.mlx_array, scales: mlx.mlx_array, batch: c_int, k: c_int) ?c_int {
    if (w.ctx == null or scales.ctx == null) return null;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return null;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = readShape(w, &wb) orelse return null;
    const ssh = readShape(scales, &sb) orelse return null;
    if (wsh.len != ssh.len) return null;
    if (batch == 1) {
        if (wsh.len != 2) return null;
    } else {
        if (wsh.len != 3 or wsh[0] != batch or ssh[0] != batch) return null;
    }
    const n = wsh[wsh.len - 2];
    const kw = wsh[wsh.len - 1];
    const ks = ssh[ssh.len - 1];
    if (n <= 0 or ssh[ssh.len - 2] != n) return null;
    if (kw != @divExact(k, 4) or ks != @divExact(k, 32)) return null;
    return n;
}

/// Whether `mxfp8QmmPreQuant` will accept a dense (`batch == 1`) `mxfp8` projection.
pub fn canMatmulMxfp8(
    rows: usize,
    k: c_int,
    dt: mlx.mlx_dtype,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (k <= 0 or @mod(k, 64) != 0) return false;
    const n = mxfp8WeightEligible(w, scales, 1, k) orelse return false;
    return takesMxfp8Dims(rows, @intCast(k), @intCast(n));
}

/// Zero-copy `int8 x int8` NAX `mxfp8` matmul reusing an already-quantized `qa` (dense `B=1` or batched `B=G`, `GS=32`).
pub fn matmulMxfp8Quantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (qa.group_size != 32) return null;
    if (x_shape.len < 2 or x_shape.len > 8) return null;
    if (x_shape[x_shape.len - 1] != qa.k or !exactRowCount(x_shape, qa.batch, qa.rows)) return null;
    const n = mxfp8WeightEligible(w, scales, qa.batch, qa.k) orelse return null;

    const use_128 = qa.rows >= 128;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x = gridX(n, tg_threads) orelse return null;
    const grid_y = gridY(qa.rows, bm) orelse return null;
    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const aligned_n = @mod(n, 64) == 0;

    var out_flat_shape: [3]c_int = .{ qa.batch, qa.rows, n };
    const out_flat_slice: []const c_int = if (qa.batch == 1) out_flat_shape[1..3] else out_flat_shape[0..3];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_flat_slice.ptr, out_flat_slice.len, qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, qa.batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&mxfp8_qmm_kernel, "sushi_mxfp8_int8_qmm_nax", &.{ "xq", "xs", "w", "scales", "M_size" }, &.{"y"}, MXFP8_QMM_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, scales, m_arr }, &outs, s);
    const y_raw = outs[0];

    mxfp8_engaged +%= 1;
    if (!logged_mxfp8) {
        logged_mxfp8 = true;
        log.info("[int8-nax] zero-copy mxfp8 NAX prefill engaged (B={d}, M={d}, K={d}, N={d})\n", .{ qa.batch, qa.rows, qa.k, n });
    }

    if ((qa.batch == 1 and x_shape.len == 2) or (qa.batch > 1 and x_shape.len == 3)) {
        return y_raw;
    }
    defer _ = mlx.mlx_array_free(y_raw);
    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0 .. x_shape.len - 1], x_shape[0 .. x_shape.len - 1]);
    out_shape[x_shape.len - 1] = n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y_raw, out_shape[0..x_shape.len].ptr, @intCast(x_shape.len), s));
    return out;
}

/// Direct consumer entrypoint for fused Producer -> `int8` `mxfp8` NAX projections (`GS=32`).
pub fn mxfp8QmmPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    return try matmulMxfp8Quantized(s, qa, x_shape, w, scales);
}

/// Shared-input `mxfp8` projections reusing an already-quantized `qa` (`GS=32`).
pub fn mxfp8QmmMultiPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    weights: []const mlx.mlx_array,
    scales: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !bool {
    if (weights.len == 0 or weights.len != scales.len or outs.len < weights.len) return false;
    if (qa.group_size != 32 or qa.batch != 1) return false;
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    for (weights, scales) |w, sc| {
        if (mxfp8WeightEligible(w, sc, 1, qa.k) == null) return false;
    }
    @memset(outs[0..weights.len], .{});
    errdefer for (outs[0..weights.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (weights, scales, 0..) |w, sc, i| {
        outs[i] = (try matmulMxfp8Quantized(s, qa, x_shape, w, sc)) orelse return error.Mxfp8MultiIneligible;
    }
    return true;
}

/// Zero-copy `int8 x int8` NAX `mxfp8` matmul for dense `[..., M, K] @ [N, K]^T` or batched `[B, M, K] @ [B, N, K]^T`.
pub fn matmulMxfp8(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or w.ctx == null or scales.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    var xb: [8]c_int = undefined;
    var wb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return null;
    const wsh = readShape(w, &wb) orelse return null;
    if (xsh.len < 2) return null;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return null;

    if (wsh.len == 3) {
        if (xsh.len != 3 or xsh[0] != wsh[0]) return null;
        const rows = xsh[1];
        if (rows <= 0) return null;
        const n = mxfp8WeightEligible(w, scales, xsh[0], k) orelse return null;
        if (!takesMxfp8BatchedDims(@intCast(rows), @intCast(k), @intCast(n))) return null;
        const qa = (try quantizeRowsBatched(s, x)) orelse return null;
        defer qa.deinit();
        return try matmulMxfp8Quantized(s, qa, xsh, w, scales);
    }
    if (wsh.len != 2) return null;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    const n = mxfp8WeightEligible(w, scales, 1, k) orelse return null;
    if (!takesMxfp8Dims(rows, @intCast(k), @intCast(n))) return null;
    const qa = (try quantizeRows(s, x, false)) orelse return null;
    defer qa.deinit();
    return try matmulMxfp8Quantized(s, qa, xsh, w, scales);
}

/// Shared-input `mxfp8` matmuls: quantizes `x` once into `int8` and reuses `qa` across all weights.
pub fn matmulMxfp8Multi(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    weights: []const mlx.mlx_array,
    scales: []const mlx.mlx_array,
    outs: []mlx.mlx_array,
) !bool {
    if (weights.len == 0 or weights.len != scales.len or outs.len < weights.len) return false;
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (x.ctx == null) return false;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    var xb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return false;
    if (xsh.len < 2) return false;
    const k = xsh[xsh.len - 1];
    if (k <= 0 or @mod(k, 64) != 0) return false;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (!takesMxfp8(rows)) return false;
    for (weights, scales) |w, sc| {
        const n = mxfp8WeightEligible(w, sc, 1, k) orelse return false;
        if (!takesMxfp8Dims(rows, @intCast(k), @intCast(n))) return false;
    }
    const qa = (try quantizeRows(s, x, false)) orelse return false;
    defer qa.deinit();
    @memset(outs[0..weights.len], .{});
    errdefer for (outs[0..weights.len]) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (weights, scales, 0..) |w, sc, i| {
        outs[i] = (try matmulMxfp8Quantized(s, qa, xsh, w, sc)) orelse return error.Mxfp8MultiIneligible;
    }
    return true;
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
    const mk = try makeKernel(&gather_offsets_kernel, "sushi_fp8_gather_offsets", &.{ "indices", "M_size", "E_size" }, &.{"offsets"}, GATHER_OFFSETS_SOURCE, "");
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ sorted_inds, m_arr, e_arr }, &outs, s);
    return outs[0];
}

fn gatherBlockWeightEligible(w: mlx.mlx_array, scales: mlx.mlx_array, experts: c_int, k: c_int) ?c_int {
    if (w.ctx == null or scales.ctx == null or experts <= 0 or k <= 0 or @mod(k, 64) != 0) return null;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(scales) != .float32) return null;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = readShape(w, &wb) orelse return null;
    const ssh = readShape(scales, &sb) orelse return null;
    if (wsh.len != 3 or ssh.len != 3) return null;
    const n = wsh[1];
    if (wsh[0] != experts or n <= 0 or wsh[2] != k) return null;
    if (ssh[0] != experts or ssh[1] < @divTrunc(n + 127, 128) or ssh[2] != @divTrunc(k + 127, 128)) return null;
    return n;
}

/// Whether `blockGatherPreQuant` will accept a sorted grouped `fp8_block` MoE projection.
pub fn canGatherBlock(
    total_rows: usize,
    experts: c_int,
    k: c_int,
    dt: mlx.mlx_dtype,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    sorted: bool,
) bool {
    if (experts <= 0 or (dt != .bfloat16 and dt != .float16)) return false;
    if (!takesBlockGather(total_rows, @intCast(experts), sorted)) return false;
    return gatherBlockWeightEligible(w, scales, experts, k) != null;
}

/// Direct consumer entrypoint for fused Producer -> `int8` grouped `fp8_block` MoE NAX projections (`GS=128`).
pub fn blockGatherPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    return try gatherBlockMatmulQuantized(s, qa, offsets, w, scales);
}

/// Grouped sorted `fp8_block` MoE prefill `int8 x int8` NAX matmul reusing `qa` (`GS=128`) and `offsets`.
pub fn gatherBlockMatmulQuantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (qa.group_size != 128) return null;
    if (qa.batch != 1 or qa.rows <= 0 or @as(i64, qa.rpad) < @as(i64, qa.rows) + 16 or @mod(qa.k, 64) != 0) return null;
    if (offsets.ctx == null or mlx.mlx_array_dtype(offsets) != .int32) return null;
    const osh = mlx.getShape(offsets);
    if (osh.len != 1 or osh[0] <= 0) return null;
    const experts = osh[0];
    const n = gatherBlockWeightEligible(w, scales, experts, qa.k) orelse return null;

    const use_128 = @divTrunc(qa.rows, experts) >= 96;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x = gridX(n, tg_threads) orelse return null;
    const grid_y = gatherGridY(qa.rows, experts, bm) orelse return null;
    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const e_arr = try mlx.newInt(experts);
    defer _ = mlx.mlx_array_free(e_arr);
    const aligned_n = @mod(n, 64) == 0;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ qa.rows, 1, n }, 3, qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&block_gather_qmm_kernel, "sushi_fp8_block_int8_gather_qmm_nax", &.{ "xq", "xs", "w", "scales", "offsets", "M_size", "E_size" }, &.{"y"}, BLOCK_GATHER_QMM_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, scales, offsets, m_arr, e_arr }, &outs, s);

    block_gather_engaged +%= 1;
    if (!logged_block_gather) {
        logged_block_gather = true;
        log.info("[int8-nax] grouped fp8_block NAX MoE prefill engaged (rows={d}, E={d}, K={d}, N={d})\n", .{ qa.rows, experts, qa.k, n });
    }
    return outs[0];
}

pub fn gatherBlockMatmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    sorted_inds: mlx.mlx_array,
    sorted: bool,
) !?mlx.mlx_array {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or w.ctx == null or sorted_inds.ctx == null) return null;
    var xb: [8]c_int = undefined;
    var wb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return null;
    const wsh = readShape(w, &wb) orelse return null;
    if (xsh.len != 3 or xsh[1] != 1 or wsh.len != 3) return null;
    const rows = xsh[0];
    const experts = wsh[0];
    if (rows <= 0 or experts <= 0 or !takesBlockGather(@intCast(rows), @intCast(experts), sorted)) return null;
    if (gatherBlockWeightEligible(w, scales, experts, xsh[2]) == null) return null;
    const rsh = mlx.getShape(sorted_inds);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(sorted_inds) != .uint32) return null;
    const qa = (try quantizeRowsGs(s, x, true, 128)) orelse return null;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, sorted_inds, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    return try gatherBlockMatmulQuantized(s, qa, offsets, w, scales);
}

pub fn gatherBlockPairMatmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    sorted_inds: mlx.mlx_array,
    w0: mlx.mlx_array,
    sc0: mlx.mlx_array,
    w1: mlx.mlx_array,
    sc1: mlx.mlx_array,
    sorted: bool,
    outs: *[2]mlx.mlx_array,
) !bool {
    if (!blockEnabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (x.ctx == null or w0.ctx == null or w1.ctx == null or sorted_inds.ctx == null) return false;
    var xb: [8]c_int = undefined;
    var w0b: [8]c_int = undefined;
    var w1b: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return false;
    const w0sh = readShape(w0, &w0b) orelse return false;
    const w1sh = readShape(w1, &w1b) orelse return false;
    if (xsh.len != 3 or xsh[1] != 1 or w0sh.len != 3 or w1sh.len != 3) return false;
    const rows = xsh[0];
    const experts = w0sh[0];
    if (rows <= 0 or experts <= 0 or w1sh[0] != experts) return false;
    if (!takesBlockGather(@intCast(rows), @intCast(experts), sorted)) return false;
    if (gatherBlockWeightEligible(w0, sc0, experts, xsh[2]) == null) return false;
    if (gatherBlockWeightEligible(w1, sc1, experts, xsh[2]) == null) return false;
    const rsh = mlx.getShape(sorted_inds);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(sorted_inds) != .uint32) return false;
    const qa = (try quantizeRowsGs(s, x, true, 128)) orelse return false;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, sorted_inds, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    const y0 = (try gatherBlockMatmulQuantized(s, qa, offsets, w0, sc0)) orelse return false;
    errdefer _ = mlx.mlx_array_free(y0);
    const y1 = (try gatherBlockMatmulQuantized(s, qa, offsets, w1, sc1)) orelse {
        _ = mlx.mlx_array_free(y0);
        return false;
    };
    outs[0] = y0;
    outs[1] = y1;
    return true;
}

fn gatherMxfp8WeightEligible(w: mlx.mlx_array, scales: mlx.mlx_array, experts: c_int, k: c_int) ?c_int {
    if (w.ctx == null or scales.ctx == null or experts <= 0 or k <= 0 or @mod(k, 64) != 0) return null;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return null;
    var wb: [8]c_int = undefined;
    var sb: [8]c_int = undefined;
    const wsh = readShape(w, &wb) orelse return null;
    const ssh = readShape(scales, &sb) orelse return null;
    if (wsh.len != 3 or ssh.len != 3) return null;
    const n = wsh[1];
    if (wsh[0] != experts or n <= 0 or ssh[0] != experts or ssh[1] != n) return null;
    if (wsh[2] != @divExact(k, 4) or ssh[2] != @divExact(k, 32)) return null;
    return n;
}

/// Whether `mxfp8GatherPreQuant` will accept a sorted grouped `mxfp8` MoE projection.
pub fn canGatherMxfp8(
    total_rows: usize,
    experts: c_int,
    k: c_int,
    dt: mlx.mlx_dtype,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    sorted: bool,
) bool {
    if (experts <= 0 or (dt != .bfloat16 and dt != .float16)) return false;
    if (!takesMxfp8Gather(total_rows, @intCast(experts), sorted)) return false;
    return gatherMxfp8WeightEligible(w, scales, experts, k) != null;
}

/// Direct consumer entrypoint for fused Producer -> `int8` grouped `mxfp8` MoE NAX projections (`GS=32`).
pub fn mxfp8GatherPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    return try gatherMxfp8MatmulQuantized(s, qa, offsets, w, scales);
}

/// Grouped sorted `mxfp8` MoE prefill `int8 x int8` NAX matmul reusing `qa` (`GS=32`) and `offsets`.
pub fn gatherMxfp8MatmulQuantized(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (qa.group_size != 32) return null;
    if (qa.batch != 1 or qa.rows <= 0 or @as(i64, qa.rpad) < @as(i64, qa.rows) + 16 or @mod(qa.k, 64) != 0) return null;
    if (offsets.ctx == null or mlx.mlx_array_dtype(offsets) != .int32) return null;
    const osh = mlx.getShape(offsets);
    if (osh.len != 1 or osh[0] <= 0) return null;
    const experts = osh[0];
    const n = gatherMxfp8WeightEligible(w, scales, experts, qa.k) orelse return null;

    const use_128 = @divTrunc(qa.rows, experts) >= 96;
    const bm: c_int = if (use_128) 128 else 64;
    const tg_threads: c_int = if (use_128) 256 else 128;
    const grid_x = gridX(n, tg_threads) orelse return null;
    const grid_y = gatherGridY(qa.rows, experts, bm) orelse return null;
    const m_arr = try mlx.newInt(qa.rows);
    defer _ = mlx.mlx_array_free(m_arr);
    const e_arr = try mlx.newInt(experts);
    defer _ = mlx.mlx_array_free(e_arr);
    const aligned_n = @mod(n, 64) == 0;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ qa.rows, 1, n }, 3, qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", qa.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGNED_N", aligned_n));

    const mk = try makeKernel(&mxfp8_gather_qmm_kernel, "sushi_mxfp8_int8_gather_qmm_nax", &.{ "xq", "xs", "w", "scales", "offsets", "M_size", "E_size" }, &.{"y"}, MXFP8_GATHER_QMM_SOURCE, NAX_HEADER);
    var outs = [_]mlx.mlx_array{mlx.mlx_array_new()};
    try applyKernel(mk, cfg, &.{ qa.xq, qa.xs, w, scales, offsets, m_arr, e_arr }, &outs, s);

    mxfp8_gather_engaged +%= 1;
    if (!logged_mxfp8_gather) {
        logged_mxfp8_gather = true;
        log.info("[int8-nax] grouped mxfp8 NAX MoE prefill engaged (rows={d}, E={d}, K={d}, N={d})\n", .{ qa.rows, experts, qa.k, n });
    }
    return outs[0];
}

pub fn gatherMxfp8Matmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    sorted: bool,
) !?mlx.mlx_array {
    if (lhs_idx.ctx != null or rhs_idx.ctx == null) return null;
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or w.ctx == null or scales.ctx == null) return null;
    var xb: [8]c_int = undefined;
    var wb: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return null;
    const wsh = readShape(w, &wb) orelse return null;
    if (xsh.len != 3 or xsh[1] != 1 or wsh.len != 3) return null;
    const rows = xsh[0];
    const experts = wsh[0];
    if (rows <= 0 or experts <= 0 or !takesMxfp8Gather(@intCast(rows), @intCast(experts), sorted)) return null;
    if (gatherMxfp8WeightEligible(w, scales, experts, xsh[2]) == null) return null;
    const rsh = mlx.getShape(rhs_idx);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(rhs_idx) != .uint32) return null;
    const qa = (try quantizeRows(s, x, true)) orelse return null;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, rhs_idx, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    return try gatherMxfp8MatmulQuantized(s, qa, offsets, w, scales);
}

pub fn gatherMxfp8PairMatmul(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    w0: mlx.mlx_array,
    sc0: mlx.mlx_array,
    w1: mlx.mlx_array,
    sc1: mlx.mlx_array,
    sorted: bool,
    outs: *[2]mlx.mlx_array,
) !bool {
    if (lhs_idx.ctx != null or rhs_idx.ctx == null) return false;
    if (!mxfp8Enabled() or !nax_gate.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return false;
    if (x.ctx == null or w0.ctx == null or w1.ctx == null) return false;
    var xb: [8]c_int = undefined;
    var w0b: [8]c_int = undefined;
    var w1b: [8]c_int = undefined;
    const xsh = readShape(x, &xb) orelse return false;
    const w0sh = readShape(w0, &w0b) orelse return false;
    const w1sh = readShape(w1, &w1b) orelse return false;
    if (xsh.len != 3 or xsh[1] != 1 or w0sh.len != 3 or w1sh.len != 3) return false;
    const rows = xsh[0];
    const experts = w0sh[0];
    if (rows <= 0 or experts <= 0 or w1sh[0] != experts) return false;
    if (!takesMxfp8Gather(@intCast(rows), @intCast(experts), sorted)) return false;
    if (gatherMxfp8WeightEligible(w0, sc0, experts, xsh[2]) == null) return false;
    if (gatherMxfp8WeightEligible(w1, sc1, experts, xsh[2]) == null) return false;
    const rsh = mlx.getShape(rhs_idx);
    if (rsh.len != 1 or rsh[0] != rows or mlx.mlx_array_dtype(rhs_idx) != .uint32) return false;
    const qa = (try quantizeRows(s, x, true)) orelse return false;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, rhs_idx, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    const y0 = (try gatherMxfp8MatmulQuantized(s, qa, offsets, w0, sc0)) orelse return false;
    errdefer _ = mlx.mlx_array_free(y0);
    const y1 = (try gatherMxfp8MatmulQuantized(s, qa, offsets, w1, sc1)) orelse {
        _ = mlx.mlx_array_free(y0);
        return false;
    };
    outs[0] = y0;
    outs[1] = y1;
    return true;
}

/// Which legacy MLX JIT `sushi_fp8_int8_*` / `sushi_mxfp8_int8_*` specializations to pre-compile at load warmup.
pub const WarmSpec = struct {
    dtype: mlx.mlx_dtype = .bfloat16,
    fp8_block_dense: bool = false,
    fp8_block_qkv_splits: []const fp8_block.RowSplit = &.{},
    fp8_block_gather: bool = false,
    mxfp8_dense: bool = false,
    mxfp8_gather: bool = false,
};

/// Pre-compile active `fp8_block` / `mxfp8` INT8 NAX kernels on legacy MLX paths (`!mlx.engine.isStream(s)`),
/// running tiny synthetic `[64, 128]` (`BM=64`) and `[128, 128]` (`BM=128`) dispatches so the first prefill
/// request pays zero Metal JIT compile latency. No-op on Cooler (precompiled in `sushi.metallib`) or non-NAX GPUs.
pub fn warmMlxKernels(s: mlx.mlx_stream, spec: WarmSpec) !void {
    if (mlx.engine.isStream(s) or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable() or fp8_block.reference_route) return;
    if (spec.dtype != .bfloat16 and spec.dtype != .float16) return;
    if (!spec.fp8_block_dense and spec.fp8_block_qkv_splits.len == 0 and !spec.fp8_block_gather and !spec.mxfp8_dense and !spec.mxfp8_gather) return;

    const k: c_int = 128;
    const prev_bmin = block_min_m;
    const prev_bmax = block_max_m;
    const prev_bgmin = block_gather_min_avg_rows;
    const prev_mmin = mxfp8_min_m;
    const prev_mmax = mxfp8_max_m;
    const prev_mk = mxfp8_min_k;
    const prev_mbmin = mxfp8_batched_min_m;
    const prev_gmin = mxfp8_gather_min_avg_rows;
    const prev_gmax = mxfp8_gather_max_avg_rows;
    const prev_logged_b = logged_block;
    const prev_logged_bg = logged_block_gather;
    const prev_logged_m = logged_mxfp8;
    const prev_logged_mg = logged_mxfp8_gather;
    const prev_eng_b = block_engaged;
    const prev_eng_bg = block_gather_engaged;
    const prev_eng_m = mxfp8_engaged;
    const prev_eng_mg = mxfp8_gather_engaged;
    const prev_qc = quant_calls;
    const prev_fsw = fused_swiglu_quant_calls;
    const prev_frn = fused_rmsnorm_quant_calls;
    defer {
        block_min_m = prev_bmin;
        block_max_m = prev_bmax;
        block_gather_min_avg_rows = prev_bgmin;
        mxfp8_min_m = prev_mmin;
        mxfp8_max_m = prev_mmax;
        mxfp8_min_k = prev_mk;
        mxfp8_batched_min_m = prev_mbmin;
        mxfp8_gather_min_avg_rows = prev_gmin;
        mxfp8_gather_max_avg_rows = prev_gmax;
        logged_block = prev_logged_b;
        logged_block_gather = prev_logged_bg;
        logged_mxfp8 = prev_logged_m;
        logged_mxfp8_gather = prev_logged_mg;
        block_engaged = prev_eng_b;
        block_gather_engaged = prev_eng_bg;
        mxfp8_engaged = prev_eng_m;
        mxfp8_gather_engaged = prev_eng_mg;
        quant_calls = prev_qc;
        fused_swiglu_quant_calls = prev_fsw;
        fused_rmsnorm_quant_calls = prev_frn;
    }
    block_min_m = 64;
    block_max_m = std.math.maxInt(usize);
    block_gather_min_avg_rows = 1;
    mxfp8_min_m = 64;
    mxfp8_max_m = std.math.maxInt(usize);
    mxfp8_min_k = 64;
    mxfp8_batched_min_m = 64;
    mxfp8_gather_min_avg_rows = 1;
    mxfp8_gather_max_avg_rows = std.math.maxInt(usize);
    logged_block = true;
    logged_block_gather = true;
    logged_mxfp8 = true;
    logged_mxfp8_gather = true;

    const ns = [_]c_int{ 64, 96 };

    if (spec.fp8_block_dense and blockEnabled()) {
        for (ns) |n| {
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k }, 2, .uint8, s));
            try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 1, 1 }, 2, .float32, s));
            for ([_]c_int{ 64, 128 }) |m| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, m, k }, 3, spec.dtype, s));
                var out: [1]mlx.mlx_array = .{.{}};
                if (try projectBlock(s, x, w, sc, fp8_block.RowSplit.dense(@intCast(n)), &out)) {
                    defer _ = mlx.mlx_array_free(out[0]);
                    try mlx.check(mlx.mlx_array_eval(out[0]));
                }
            }
        }
    }

    if (spec.fp8_block_qkv_splits.len > 0 and blockEnabled()) {
        for (spec.fp8_block_qkv_splits) |split| {
            if (split.outputs() != 3) continue;
            const nrows_u = split.tp * split.rowsPerRank();
            const srows_u = split.tp * split.blocksPerRank();
            if (nrows_u == 0 or srows_u == 0) continue;
            const nrows: c_int = @intCast(nrows_u);
            const srows: c_int = @intCast(srows_u);
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ nrows, k }, 2, .uint8, s));
            try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ srows, 1 }, 2, .float32, s));
            for ([_]c_int{ 64, 128 }) |m| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, m, k }, 3, spec.dtype, s));
                var outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
                if (try projectBlock(s, x, w, sc, split, &outs)) {
                    defer for (&outs) |*a| if (a.ctx != null) {
                        _ = mlx.mlx_array_free(a.*);
                    };
                    try mlx.check(mlx.mlx_array_eval(outs[0]));
                }
            }
        }
    }

    if (spec.fp8_block_gather and blockEnabled()) {
        const experts: c_int = 2;
        for (ns) |n| {
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ experts, n, k }, 3, .uint8, s));
            try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ experts, 1, 1 }, 3, .float32, s));
            for ([_]c_int{ 64, 200 }) |rows| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                var inds = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inds);
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ rows, 1, k }, 3, spec.dtype, s));
                try mlx.check(mlx.mlx_zeros(&inds, &[_]c_int{rows}, 1, .uint32, s));
                if (try gatherBlockMatmul(s, x, w, sc, inds, true)) |y| {
                    defer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(y));
                }
            }
        }
    }

    if (spec.mxfp8_dense and mxfp8Enabled()) {
        for (ns) |n| {
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, @divExact(k, 4) }, 2, .uint32, s));
            try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ n, @divExact(k, 32) }, 2, .uint8, s));
            for ([_]c_int{ 64, 128 }) |m| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, m, k }, 3, spec.dtype, s));
                if (try matmulMxfp8(s, x, w, sc)) |y| {
                    defer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(y));
                }
            }
        }
    }

    if (spec.mxfp8_gather and mxfp8Enabled()) {
        const experts: c_int = 2;
        for (ns) |n| {
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ experts, n, @divExact(k, 4) }, 3, .uint32, s));
            try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ experts, n, @divExact(k, 32) }, 3, .uint8, s));
            for ([_]c_int{ 64, 200 }) |rows| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                var inds = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inds);
                try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ rows, 1, k }, 3, spec.dtype, s));
                try mlx.check(mlx.mlx_zeros(&inds, &[_]c_int{rows}, 1, .uint32, s));
                if (try gatherMxfp8Matmul(s, x, w, sc, .{ .ctx = null }, inds, true)) |y| {
                    defer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(y));
                }
            }
        }
    }

    // Warm fused Producer -> int8 kernels for active group sizes.
    const want_block_producers = (spec.fp8_block_dense or spec.fp8_block_qkv_splits.len > 0 or spec.fp8_block_gather) and blockEnabled();
    const want_mxfp8_producers = (spec.mxfp8_dense or spec.mxfp8_gather) and mxfp8Enabled();
    if (want_block_producers or want_mxfp8_producers) {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        var nw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nw);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, 64, k }, 3, spec.dtype, s));
        try mlx.check(mlx.mlx_ones(&nw, &[_]c_int{k}, 1, spec.dtype, s));
        if (want_block_producers) {
            if (try quantizeSwigluRowsGs(s, x, x, false, 128, null)) |qa| {
                defer qa.deinit();
                try mlx.check(mlx.mlx_array_eval(qa.xq));
            }
            if (try quantizeSwigluRowsGs(s, x, x, false, 128, 10.0)) |qa| {
                defer qa.deinit();
                try mlx.check(mlx.mlx_array_eval(qa.xq));
            }
            if (try quantizeRmsNormRowsGs(s, x, nw, 1e-6, false, 128)) |qa| {
                defer qa.deinit();
                try mlx.check(mlx.mlx_array_eval(qa.xq));
            }
            if (try quantizeAddRmsNormRowsGs(s, x, x, nw, 1e-6, false, 128)) |ar| {
                defer ar.deinit();
                try mlx.check(mlx.mlx_array_eval(ar.qa.xq));
            }
        }
        if (want_mxfp8_producers) {
            if (try quantizeSwigluRowsGs(s, x, x, false, 32, null)) |qa| {
                defer qa.deinit();
                try mlx.check(mlx.mlx_array_eval(qa.xq));
            }
            if (try quantizeRmsNormRowsGs(s, x, nw, 1e-6, false, 32)) |qa| {
                defer qa.deinit();
                try mlx.check(mlx.mlx_array_eval(qa.xq));
            }
            if (try quantizeAddRmsNormRowsGs(s, x, x, nw, 1e-6, false, 32)) |ar| {
                defer ar.deinit();
                try mlx.check(mlx.mlx_array_eval(ar.qa.xq));
            }
        }
    }
}

// ── Tests ──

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

fn makeRandomFp8Block(s: mlx.mlx_stream, split: fp8_block.RowSplit, k: c_int, seed: u64) !struct { w: mlx.mlx_array, sc: mlx.mlx_array } {
    const n: c_int = @intCast(split.tp * split.rowsPerRank());
    const srows: c_int = @intCast(split.tp * split.blocksPerRank());
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    try mlx.check(mlx.mlx_random_key(&k0, seed));
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    try mlx.check(mlx.mlx_random_key(&k1, seed + 1));
    var bits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bits);
    const lo = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = try mlx.newInt(254);
    defer _ = mlx.mlx_array_free(hi);
    try mlx.check(mlx.mlx_random_randint(&bits, lo, hi, &[_]c_int{ n, k }, 2, .int32, k0, s));
    const nan_lo = try mlx.newInt(0x7f);
    defer _ = mlx.mlx_array_free(nan_lo);
    var is_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_nan);
    try mlx.check(mlx.mlx_equal(&is_nan, bits, nan_lo, s));
    const zero = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(zero);
    var fixed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fixed);
    try mlx.check(mlx.mlx_where(&fixed, is_nan, zero, bits, s));
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_astype(&w, fixed, .uint8, s));
    const s_lo = try mlx.newFloat(2e-5);
    defer _ = mlx.mlx_array_free(s_lo);
    const s_hi = try mlx.newFloat(1e-3);
    defer _ = mlx.mlx_array_free(s_hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, s_lo, s_hi, &[_]c_int{ srows, @divTrunc(k + 127, 128) }, 2, .float32, k1, s));
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_contiguous(&sc, u, false, s));
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(sc));
    return .{ .w = w, .sc = sc };
}

test "fp8_int8_nax: fp8_block dense & QKV RowSplit parity across bf16/f16 and unaligned M,N" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF8B10);
    const rnd = prng.random();

    const Case = struct { m: c_int, k: c_int, split: fp8_block.RowSplit };
    const cases = [_]Case{
        .{ .m = 130, .k = 256, .split = fp8_block.RowSplit.dense(256) },
        .{ .m = 256, .k = 256, .split = fp8_block.RowSplit.dense(256) },
        .{ .m = 300, .k = 512, .split = fp8_block.RowSplit.dense(130) },
        .{ .m = 277, .k = 256, .split = fp8_block.RowSplit.dense(65) },
        .{ .m = 300, .k = 512, .split = .{ .tp = 4, .parts = .{ 96, 24, 16 }, .v_scale = 0.707 } },
        .{ .m = 260, .k = 256, .split = .{ .tp = 2, .parts = .{ 128, 96, 64 }, .v_scale = 1.0 } },
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for (cases, 0..) |c, ci| {
            const tw = try makeRandomFp8Block(s, c.split, c.k, 0xF800 + ci);
            defer _ = mlx.mlx_array_free(tw.w);
            defer _ = mlx.mlx_array_free(tw.sc);

            const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, c.m, c.k }, 1.0, s);
            defer _ = mlx.mlx_array_free(x_bf);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

            var ref_outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            defer for (&ref_outs) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
            };
            try fp8_block.project(s, x, tw.w, tw.sc, c.split, &ref_outs);

            const before = block_engaged;
            var got_outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            defer for (&got_outs) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
            };
            try testing.expect(try projectBlock(s, x, tw.w, tw.sc, c.split, &got_outs));
            try testing.expectEqual(before + 1, block_engaged);

            for (0..c.split.outputs()) |p| {
                try testing.expectEqualSlices(c_int, mlx.getShape(ref_outs[p]), mlx.getShape(got_outs[p]));
                try testing.expectEqual(dt, mlx.mlx_array_dtype(got_outs[p]));
                const rel = try relL2Err(al, s, got_outs[p], ref_outs[p]);
                try testing.expect(rel < 1.2e-2);
            }
        }
    }
}

test "fp8_int8_nax: mxfp8 dense & batched wo_a parity across bf16/f16 and unaligned M,N" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_min_k = mxfp8_min_k;
    const saved_bmin = mxfp8_batched_min_m;
    mxfp8_min_k = 64;
    mxfp8_batched_min_m = 64;
    defer {
        mxfp8_min_k = saved_min_k;
        mxfp8_batched_min_m = saved_bmin;
    }
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xAA88);
    const rnd = prng.random();

    const Case = struct { b: c_int, m: c_int, k: c_int, n: c_int };
    const cases = [_]Case{
        .{ .b = 1, .m = 64, .k = 256, .n = 256 },
        .{ .b = 1, .m = 128, .k = 192, .n = 65 },
        .{ .b = 1, .m = 256, .k = 256, .n = 256 },
        .{ .b = 1, .m = 300, .k = 512, .n = 130 },
        .{ .b = 1, .m = 277, .k = 256, .n = 65 },
        .{ .b = 8, .m = 300, .k = 512, .n = 128 },
        .{ .b = 4, .m = 260, .k = 256, .n = 100 },
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for (cases) |c| {
            const w_shape: [3]c_int = .{ c.b, c.n, c.k };
            const x_shape: [3]c_int = .{ c.b, c.m, c.k };
            const w_slice: []const c_int = if (c.b == 1) w_shape[1..3] else w_shape[0..3];
            const x_slice: []const c_int = if (c.b == 1) x_shape[1..3] else x_shape[0..3];

            const w_bf = try test_support.attn256RandBf16Scaled(rnd, w_slice, 1.0, s);
            defer _ = mlx.mlx_array_free(w_bf);
            var w_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_dt);
            try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));

            var pair = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(pair);
            try mlx.check(mlx.mlx_quantize(&pair, w_dt, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            try mlx.check(mlx.mlx_vector_array_get(&w, pair, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, pair, 1));

            const x_bf = try test_support.attn256RandBf16Scaled(rnd, x_slice, 1.0, s);
            defer _ = mlx.mlx_array_free(x_bf);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_quantized_matmul(&ref, x, w, sc, .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", s));

            const before = mxfp8_engaged;
            const got = (try matmulMxfp8(s, x, w, sc)) orelse return error.ExpectedMxfp8Int8Nax;
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(before + 1, mxfp8_engaged);
            try testing.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
            try testing.expectEqual(dt, mlx.mlx_array_dtype(got));

            const rel = try relL2Err(al, s, got, ref);
            try testing.expect(rel < 1.2e-2);
        }
    }
}

test "fp8_int8_nax: grouped sorted fp8_block and mxfp8 MoE parity" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_gmax = mxfp8_gather_max_avg_rows;
    mxfp8_gather_max_avg_rows = 64;
    defer mxfp8_gather_max_avg_rows = saved_gmax;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE8F8);
    const rnd = prng.random();

    const experts: c_int = 4;
    const rows: c_int = 140;
    const k: c_int = 256;
    const n: c_int = 130;

    const inds_host = try al.alloc(u32, @intCast(rows));
    defer al.free(inds_host);
    for (inds_host, 0..) |*v, i| {
        v.* = @intCast((i * @as(usize, @intCast(experts))) / @as(usize, @intCast(rows)));
    }
    const sorted_inds = mlx.mlx_array_new_data(inds_host.ptr, &.{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted_inds);

    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);

    // 1. mxfp8 grouped MoE
    {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var pair = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pair);
        try mlx.check(mlx.mlx_quantize(&pair, w_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_vector_array_get(&w, pair, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, pair, 1));

        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_gather_qmm(&ref, x, w, sc, .{}, .{}, sorted_inds, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", true, s));

        const before = mxfp8_gather_engaged;
        const got = (try gatherMxfp8Matmul(s, x, w, sc, .{ .ctx = null }, sorted_inds, true)) orelse return error.ExpectedMxfp8Gather;
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(before + 1, mxfp8_gather_engaged);
        const rel = try relL2Err(al, s, got, ref);
        try testing.expect(rel < 1.2e-2);
    }

    // 2. fp8_block grouped MoE
    {
        const flat_split = fp8_block.RowSplit.dense(@intCast(experts * n));
        const flat_tw = try makeRandomFp8Block(s, flat_split, k, 0xB10C);
        defer _ = mlx.mlx_array_free(flat_tw.w);
        defer _ = mlx.mlx_array_free(flat_tw.sc);
        var w3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w3);
        try mlx.check(mlx.mlx_reshape(&w3, flat_tw.w, &.{ experts, n, k }, 3, s));

        const srows_per_e: c_int = @divTrunc(n + 127, 128);
        const sc_raw = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(experts * srows_per_e * 128)), k, 0xB10D);
        defer _ = mlx.mlx_array_free(sc_raw.w);
        defer _ = mlx.mlx_array_free(sc_raw.sc);
        var sc3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc3);
        try mlx.check(mlx.mlx_reshape(&sc3, sc_raw.sc, &.{ experts, srows_per_e, @divExact(k, 128) }, 3, s));

        // Build per-expert dequantized [E, K, N] reference cleanly.
        var dq_list: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
        defer for (&dq_list) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        for (0..@intCast(experts)) |e_idx| {
            const ei: c_int = @intCast(e_idx);
            var we = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(we);
            var se = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(se);
            try mlx.check(mlx.mlx_slice(&we, w3, &.{ ei, 0, 0 }, 3, &.{ ei + 1, n, k }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&se, sc3, &.{ ei, 0, 0 }, 3, &.{ ei + 1, srows_per_e, @divExact(k, 128) }, 3, &.{ 1, 1, 1 }, 3, s));
            var we2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(we2);
            var se2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(se2);
            try mlx.check(mlx.mlx_reshape(&we2, we, &.{ n, k }, 2, s));
            try mlx.check(mlx.mlx_reshape(&se2, se, &.{ srows_per_e, @divExact(k, 128) }, 2, s));
            var one_dq: [1]mlx.mlx_array = .{.{}};
            try fp8_block.dequantize(s, we2, se2, fp8_block.RowSplit.dense(@intCast(n)), &one_dq);
            defer _ = mlx.mlx_array_free(one_dq[0]);
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, one_dq[0], s));
            try mlx.check(mlx.mlx_reshape(&dq_list[e_idx], wt, &.{ 1, k, n }, 3, s));
        }
        const vec = mlx.mlx_vector_array_new_data(&dq_list, experts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var w_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_ref);
        try mlx.check(mlx.mlx_concatenate_axis(&w_ref, vec, 0, s));
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_gather_mm(&ref, x, w_ref, .{}, sorted_inds, false, s));

        const before = block_gather_engaged;
        const got = (try gatherBlockMatmul(s, x, w3, sc3, sorted_inds, true)) orelse return error.ExpectedBlockGather;
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(before + 1, block_gather_engaged);
        const rel = try relL2Err(al, s, got, ref);
        try testing.expect(rel < 1.2e-2);
    }
}

fn synthKld(al: std.mem.Allocator, s: mlx.mlx_stream, ref: mlx.mlx_array, got: mlx.mlx_array, rows: usize, cols: usize) !f64 {
    const gf = try test_support.evalToF32(al, got, rows * cols, s);
    defer al.free(gf);
    const rf = try test_support.evalToF32(al, ref, rows * cols, s);
    defer al.free(rf);
    var total_kld: f64 = 0;
    for (0..rows) |r| {
        const rr = rf[r * cols ..][0..cols];
        const gr = gf[r * cols ..][0..cols];
        var mr: f64 = -std.math.inf(f64);
        var mg: f64 = -std.math.inf(f64);
        for (rr) |v| mr = @max(mr, @as(f64, v));
        for (gr) |v| mg = @max(mg, @as(f64, v));
        var sr: f64 = 0;
        var sg: f64 = 0;
        for (rr) |v| sr += @exp(@as(f64, v) - mr);
        for (gr) |v| sg += @exp(@as(f64, v) - mg);
        const lsr = @log(sr) + mr;
        const lsg = @log(sg) + mg;
        var kld_r: f64 = 0;
        for (rr, gr) |vr, vg| {
            const lr = @as(f64, vr) - lsr;
            const lg = @as(f64, vg) - lsg;
            kld_r += @exp(lr) * (lr - lg);
        }
        total_kld += kld_r;
    }
    return total_kld / @as(f64, @floatFromInt(rows));
}

test "fp8_int8_nax: shared-input reuse, synthetic KLD <= 0.002, and zero persistent weight growth" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_min_k = mxfp8_min_k;
    mxfp8_min_k = 64;
    defer mxfp8_min_k = saved_min_k;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC1D8);
    const rnd = prng.random();

    const m: c_int = 136;
    const k: c_int = 512;
    const n: c_int = 256;
    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));

    // 1. fp8_block shared gate+up reuse
    {
        const t0 = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(n)), k, 0x101);
        defer _ = mlx.mlx_array_free(t0.w);
        defer _ = mlx.mlx_array_free(t0.sc);
        const t1 = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(n)), k, 0x102);
        defer _ = mlx.mlx_array_free(t1.w);
        defer _ = mlx.mlx_array_free(t1.sc);

        var r0: [1]mlx.mlx_array = .{.{}};
        var r1: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(r0[0]);
        defer _ = mlx.mlx_array_free(r1[0]);
        try fp8_block.project(s, x, t0.w, t0.sc, fp8_block.RowSplit.dense(@intCast(n)), &r0);
        try fp8_block.project(s, x, t1.w, t1.sc, fp8_block.RowSplit.dense(@intCast(n)), &r1);
        try mlx.check(mlx.mlx_array_eval(r0[0]));
        try mlx.check(mlx.mlx_array_eval(r1[0]));
        try mlx.check(mlx.mlx_synchronize(s));

        var active0: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&active0));
        var outs: [2]mlx.mlx_array = .{ .{}, .{} };
        try testing.expect(try projectBlockMulti(s, x, &.{ t0.w, t1.w }, &.{ t0.sc, t1.sc }, &outs));
        try testing.expect((try synthKld(al, s, r0[0], outs[0], @intCast(m), @intCast(n))) < 2e-3);
        try testing.expect((try synthKld(al, s, r1[0], outs[1], @intCast(m), @intCast(n))) < 2e-3);
        _ = mlx.mlx_array_free(outs[0]);
        _ = mlx.mlx_array_free(outs[1]);
        try mlx.check(mlx.mlx_synchronize(s));
        var active1: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&active1));
        try testing.expectEqual(active0, active1);
    }

    // 2. mxfp8 shared reuse + synthetic KLD
    {
        const w0_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w0_bf);
        const w1_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w1_bf);
        var p0 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(p0);
        var p1 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(p1);
        try mlx.check(mlx.mlx_quantize(&p0, w0_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
        try mlx.check(mlx.mlx_quantize(&p1, w1_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
        var w0 = mlx.mlx_array_new();
        var s0 = mlx.mlx_array_new();
        var w1 = mlx.mlx_array_new();
        var s1 = mlx.mlx_array_new();
        defer {
            _ = mlx.mlx_array_free(w0);
            _ = mlx.mlx_array_free(s0);
            _ = mlx.mlx_array_free(w1);
            _ = mlx.mlx_array_free(s1);
        }
        try mlx.check(mlx.mlx_vector_array_get(&w0, p0, 0));
        try mlx.check(mlx.mlx_vector_array_get(&s0, p0, 1));
        try mlx.check(mlx.mlx_vector_array_get(&w1, p1, 0));
        try mlx.check(mlx.mlx_vector_array_get(&s1, p1, 1));
        try mlx.check(mlx.mlx_array_eval(w0));
        try mlx.check(mlx.mlx_array_eval(s0));
        try mlx.check(mlx.mlx_array_eval(w1));
        try mlx.check(mlx.mlx_array_eval(s1));

        var r0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r0);
        try mlx.check(mlx.mlx_quantized_matmul(&r0, x, w0, s0, .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", s));
        try mlx.check(mlx.mlx_array_eval(r0));
        try mlx.check(mlx.mlx_synchronize(s));

        var active0: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&active0));
        var outs: [2]mlx.mlx_array = .{ .{}, .{} };
        try testing.expect(try matmulMxfp8Multi(s, x, &.{ w0, w1 }, &.{ s0, s1 }, &outs));
        try testing.expect((try synthKld(al, s, r0, outs[0], @intCast(m), @intCast(n))) < 2e-3);
        _ = mlx.mlx_array_free(outs[0]);
        _ = mlx.mlx_array_free(outs[1]);
        try mlx.check(mlx.mlx_synchronize(s));
        var active1: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&active1));
        try testing.expectEqual(active0, active1);
    }
}

test "fp8_int8_nax: routing bounds enforce crossover windows and K/N guards" {
    const nax = nax_gate.verifyQmmNaxAvailable();
    try testing.expect(!takesBlock(128));
    try testing.expectEqual(nax, takesBlock(129));
    try testing.expectEqual(nax, takesBlock(512));
    try testing.expectEqual(nax, takesBlock(4096));

    try testing.expect(!takesMxfp8(63));
    try testing.expectEqual(nax, takesMxfp8(64));
    try testing.expectEqual(nax, takesMxfp8(384));
    try testing.expectEqual(nax, takesMxfp8(4096));

    try testing.expectEqual(nax, takesMxfp8Dims(64, 1024, 4096));
    try testing.expect(!takesMxfp8Dims(64, 512, 4096));
    try testing.expectEqual(nax, takesMxfp8Dims(64, 4096, 12288));
    try testing.expectEqual(nax, takesMxfp8Dims(4096, 4096, 12288));

    try testing.expect(!takesMxfp8BatchedDims(256, 4096, 512));
    try testing.expectEqual(nax, takesMxfp8BatchedDims(512, 4096, 512));
    try testing.expectEqual(nax, takesMxfp8BatchedDims(4096, 4096, 512));

    try testing.expect(!takesBlockGather(256, 64, true));
    try testing.expectEqual(nax, takesBlockGather(512, 64, true));
    try testing.expectEqual(nax, takesBlockGather(4096, 64, true));

    // MXFP8 grouped MoE is off by default (`mxfp8_gather_max_avg_rows = 0`) because stock MLX gather_qmm wins.
    try testing.expect(!takesMxfp8Gather(512, 64, true));
    try testing.expect(!takesMxfp8Gather(4096, 64, true));
}

test "fp8_int8_nax: ultra-tiny E4M3 weight blocks (mcode < 0x30) FP32 fallback and BM=64/128 gather parity" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_bmin = block_min_m;
    const saved_min_k = mxfp8_min_k;
    const saved_gmax = mxfp8_gather_max_avg_rows;
    block_min_m = 64;
    mxfp8_min_k = 64;
    mxfp8_gather_max_avg_rows = 256;
    defer {
        block_min_m = saved_bmin;
        mxfp8_min_k = saved_min_k;
        mxfp8_gather_max_avg_rows = saved_gmax;
    }
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x002F);
    const rnd = prng.random();

    // Test mcode in {0x01, 0x10, 0x20, 0x2f, 0x30} across BM=64 (M=64) and BM=128 (M=128).
    const tiny_codes = [_]u8{ 0x01, 0x10, 0x20, 0x2f, 0x30 };
    const k: c_int = 256;
    const n: c_int = 64;
    for ([_]c_int{ 64, 128 }) |m| {
        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);

        // 1. fp8_block with rows whose E4M3 codes stay strictly within each tiny mcode (alternating sign).
        const w_host = try al.alloc(u8, @intCast(n * k));
        defer al.free(w_host);
        for (0..@intCast(n)) |row| {
            const max_c = tiny_codes[row % tiny_codes.len];
            for (0..@intCast(k)) |col| {
                const mag: u8 = @intCast((col % @as(usize, max_c)) + 1);
                const sign: u8 = if (((row + col) & 1) != 0) 0x80 else 0x00;
                w_host[row * @as(usize, @intCast(k)) + col] = sign | mag;
            }
        }
        const w_blk = mlx.mlx_array_new_data(w_host.ptr, &.{ n, k }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w_blk);
        const sc_host = [_]f32{ 1.0, 2.0 };
        const sc_blk = mlx.mlx_array_new_data(&sc_host, &.{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc_blk);

        var ref_b: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(ref_b[0]);
        try fp8_block.project(s, x, w_blk, sc_blk, fp8_block.RowSplit.dense(@intCast(n)), &ref_b);
        var got_b: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(got_b[0]);
        try testing.expect(try projectBlock(s, x, w_blk, sc_blk, fp8_block.RowSplit.dense(@intCast(n)), &got_b));
        try testing.expect((try relL2Err(al, s, got_b[0], ref_b[0])) < 1.2e-2);

        // 2. mxfp8 with identical ultra-tiny E4M3 codes (packed into u32) and unit e8m0 scale 0x7f.
        const w_mx = mlx.mlx_array_new_data(w_host.ptr, &.{ n, @divExact(k, 4) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(w_mx);
        const smx_host = try al.alloc(u8, @intCast(n * @divExact(k, 32)));
        defer al.free(smx_host);
        @memset(smx_host, 0x7f);
        const sc_mx = mlx.mlx_array_new_data(smx_host.ptr, &.{ n, @divExact(k, 32) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(sc_mx);

        var ref_m = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_m);
        try mlx.check(mlx.mlx_quantized_matmul(&ref_m, x, w_mx, sc_mx, .{}, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", s));
        const got_m = (try matmulMxfp8(s, x, w_mx, sc_mx)) orelse return error.ExpectedMxfp8Int8Nax;
        defer _ = mlx.mlx_array_free(got_m);
        try testing.expect((try relL2Err(al, s, got_m, ref_m)) < 1.2e-2);
    }

    // 3. BM=128 grouped gather parity (rows=400, experts=4 -> avg=100 >= 96 triggers BM=128 gather).
    const experts: c_int = 4;
    const rows: c_int = 400;
    const inds_host = try al.alloc(u32, @intCast(rows));
    defer al.free(inds_host);
    for (inds_host, 0..) |*v, i| v.* = @intCast((i * @as(usize, @intCast(experts))) / @as(usize, @intCast(rows)));
    const sorted_inds = mlx.mlx_array_new_data(inds_host.ptr, &.{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted_inds);
    const xg = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(xg);
    const wg_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(wg_bf);
    var gpair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gpair);
    try mlx.check(mlx.mlx_quantize(&gpair, wg_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
    var wg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wg);
    var scg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scg);
    try mlx.check(mlx.mlx_vector_array_get(&wg, gpair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&scg, gpair, 1));
    var ref_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_g);
    try mlx.check(mlx.mlx_gather_qmm(&ref_g, xg, wg, scg, .{}, .{}, sorted_inds, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", true, s));
    const got_g = (try gatherMxfp8Matmul(s, xg, wg, scg, .{ .ctx = null }, sorted_inds, true)) orelse return error.ExpectedMxfp8Gather;
    defer _ = mlx.mlx_array_free(got_g);
    try testing.expect((try relL2Err(al, s, got_g, ref_g)) < 1.2e-2);

    // 4. warmMlxKernels runs cleanly across all four variants on MLX GPU stream.
    try warmMlxKernels(s, .{
        .dtype = .bfloat16,
        .fp8_block_dense = true,
        .fp8_block_gather = true,
        .mxfp8_dense = true,
        .mxfp8_gather = true,
    });
}

test "fp8_int8_nax: e8m0 0xff NaN, 0x00 subnormal, Inf/NaN scales, and non-128 K/N tails" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_min_k = mxfp8_min_k;
    mxfp8_min_k = 64;
    defer mxfp8_min_k = saved_min_k;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE8F0);
    const rnd = prng.random();

    // 1. mxfp8 with e8m0=0xff (NaN) on row 0, e8m0=0x00 on row 1, normal 0x7f on row 2, N=65, K=192
    {
        const m: c_int = 64;
        const k: c_int = 192;
        const n: c_int = 65;
        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        // Constant 0x38383838 (e4m3 +1.0 packed x4) in all weights.
        const w_len: usize = @intCast(n * @divExact(k, 4));
        const w_host = try al.alloc(u32, w_len);
        defer al.free(w_host);
        @memset(w_host, 0x38383838);
        const w = mlx.mlx_array_new_data(w_host.ptr, &.{ n, @divExact(k, 4) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(w);

        const s_cols: usize = @intCast(@divExact(k, 32));
        const s_host = try al.alloc(u8, @as(usize, @intCast(n)) * s_cols);
        defer al.free(s_host);
        @memset(s_host, 0x7f); // 1.0
        @memset(s_host[0..s_cols], 0xff); // row 0 -> NaN
        @memset(s_host[s_cols .. 2 * s_cols], 0x00); // row 1 -> 2^-128 subnormal
        const sc = mlx.mlx_array_new_data(s_host.ptr, &.{ n, @intCast(s_cols) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(sc);

        const got = (try matmulMxfp8(s, x, w, sc)) orelse return error.ExpectedMxfp8Int8Nax;
        defer _ = mlx.mlx_array_free(got);
        const gf = try test_support.evalToF32(al, got, @intCast(m * n), s);
        defer al.free(gf);
        try testing.expect(std.math.isNan(gf[0]));
        try testing.expect(std.math.isFinite(gf[1]));
        try testing.expect(std.math.isFinite(gf[2]));
    }

    // 2. fp8_block +Inf scale with finite non-zero weight produces +Inf (never 0 * Inf = NaN),
    //    and qmm3 with N % 128 != 0 and K = 192 (K % 128 != 0) matches reference.
    {
        const m: c_int = 130;
        const k: c_int = 192;
        const split = fp8_block.RowSplit{ .tp = 2, .parts = .{ 96, 48, 24 }, .v_scale = 0.707 };
        const n_tot: usize = split.tp * split.rowsPerRank(); // 2 * 168 = 336 (N % 128 != 0)
        const srows: usize = split.tp * split.blocksPerRank(); // 2 * 2 = 4

        const w_host = try al.alloc(u8, n_tot * @as(usize, @intCast(k)));
        defer al.free(w_host);
        @memset(w_host, 0x38); // +1.0 e4m3
        const w = mlx.mlx_array_new_data(w_host.ptr, &.{ @intCast(n_tot), k }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);

        const sc_host = try al.alloc(f32, srows * 2);
        defer al.free(sc_host);
        @memset(sc_host, 1.0e-3);
        sc_host[0] = std.math.inf(f32); // tile (0,0) = +Inf
        sc_host[1] = std.math.inf(f32);
        const sc = mlx.mlx_array_new_data(sc_host.ptr, &.{ @intCast(srows), 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc);

        const x_host = try al.alloc(u16, @as(usize, @intCast(m)) * @as(usize, @intCast(k)));
        defer al.free(x_host);
        @memset(x_host, 0x3f80); // bf16 +1.0
        const x = mlx.mlx_array_new_data(x_host.ptr, &.{ 1, m, k }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x);

        var outs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (&outs) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        try testing.expect(try projectBlock(s, x, w, sc, split, &outs));
        const q_f = try test_support.evalToF32(al, outs[0], @intCast(@as(usize, @intCast(m)) * split.partRows(0)), s);
        defer al.free(q_f);
        try testing.expect(std.math.isPositiveInf(q_f[0])); // col 0 is in +Inf scale tile

        // Also test finite K=256, N%128!=0 parity against fp8_block.project
        const k_blk: c_int = 256;
        const tw = try makeRandomFp8Block(s, split, k_blk, 0x192B);
        defer _ = mlx.mlx_array_free(tw.w);
        defer _ = mlx.mlx_array_free(tw.sc);
        const xr = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k_blk }, 1.0, s);
        defer _ = mlx.mlx_array_free(xr);
        var refs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (&refs) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        try fp8_block.project(s, xr, tw.w, tw.sc, split, &refs);
        var gots: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (&gots) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        try testing.expect(try projectBlock(s, xr, tw.w, tw.sc, split, &gots));
        for (0..3) |p| {
            const rel = try relL2Err(al, s, gots[p], refs[p]);
            try testing.expect(rel < 1.2e-2);
        }
    }
}

test "fp8_int8_nax: gather E > 32 with leading, middle, and trailing empty experts" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_min = mxfp8_gather_min_avg_rows;
    const saved_max = mxfp8_gather_max_avg_rows;
    const saved_bmin = block_gather_min_avg_rows;
    mxfp8_gather_min_avg_rows = 1;
    mxfp8_gather_max_avg_rows = 64;
    block_gather_min_avg_rows = 1;
    defer {
        mxfp8_gather_min_avg_rows = saved_min;
        mxfp8_gather_max_avg_rows = saved_max;
        block_gather_min_avg_rows = saved_bmin;
    }

    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE40);
    const rnd = prng.random();

    const experts: c_int = 40; // > 32 to exercise multi-simdgroup offset schedule loop
    const rows: c_int = 128;
    const k: c_int = 192; // non-128 K
    const n: c_int = 65; // non-64 N

    // Leading empty (0..2), middle empty (15..24), trailing empty (35..39).
    const inds_host = try al.alloc(u32, @intCast(rows));
    defer al.free(inds_host);
    for (inds_host, 0..) |*v, i| {
        v.* = if (i < 64) @intCast(3 + (i % 12)) else @intCast(25 + (i % 10));
    }
    std.mem.sort(u32, inds_host, {}, std.sort.asc(u32));
    const sorted_inds = mlx.mlx_array_new_data(inds_host.ptr, &.{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted_inds);

    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);

    // 1. mxfp8 gather
    {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var pair = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pair);
        try mlx.check(mlx.mlx_quantize(&pair, w_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_vector_array_get(&w, pair, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, pair, 1));
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_gather_qmm(&ref, x, w, sc, .{}, .{}, sorted_inds, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", true, s));
        const got = (try gatherMxfp8Matmul(s, x, w, sc, .{ .ctx = null }, sorted_inds, true)) orelse return error.ExpectedMxfp8Gather;
        defer _ = mlx.mlx_array_free(got);
        try testing.expect((try relL2Err(al, s, got, ref)) < 1.2e-2);
    }

    // 2. fp8_block gather (fp8_block.dequantize requires K % 128 == 0)
    {
        const kb: c_int = 256;
        const xb = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, kb }, 1.0, s);
        defer _ = mlx.mlx_array_free(xb);
        const srows_per_e: c_int = @divTrunc(n + 127, 128);
        const flat_tw = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(experts * n)), kb, 0xE41);
        defer _ = mlx.mlx_array_free(flat_tw.w);
        defer _ = mlx.mlx_array_free(flat_tw.sc);
        var w3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w3);
        try mlx.check(mlx.mlx_reshape(&w3, flat_tw.w, &.{ experts, n, kb }, 3, s));
        const sc_raw = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(experts * srows_per_e * 128)), kb, 0xE42);
        defer _ = mlx.mlx_array_free(sc_raw.w);
        defer _ = mlx.mlx_array_free(sc_raw.sc);
        var sc3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc3);
        try mlx.check(mlx.mlx_reshape(&sc3, sc_raw.sc, &.{ experts, srows_per_e, @divTrunc(kb + 127, 128) }, 3, s));

        var dq_list: [40]mlx.mlx_array = @splat(.{});
        defer for (&dq_list) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        const sk: c_int = @divTrunc(kb + 127, 128);
        for (0..@intCast(experts)) |e_idx| {
            const ei: c_int = @intCast(e_idx);
            var we = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(we);
            var se = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(se);
            try mlx.check(mlx.mlx_slice(&we, w3, &.{ ei, 0, 0 }, 3, &.{ ei + 1, n, kb }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&se, sc3, &.{ ei, 0, 0 }, 3, &.{ ei + 1, srows_per_e, sk }, 3, &.{ 1, 1, 1 }, 3, s));
            var we2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(we2);
            var se2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(se2);
            try mlx.check(mlx.mlx_reshape(&we2, we, &.{ n, kb }, 2, s));
            try mlx.check(mlx.mlx_reshape(&se2, se, &.{ srows_per_e, sk }, 2, s));
            var one_dq: [1]mlx.mlx_array = .{.{}};
            try fp8_block.dequantize(s, we2, se2, fp8_block.RowSplit.dense(@intCast(n)), &one_dq);
            defer _ = mlx.mlx_array_free(one_dq[0]);
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, one_dq[0], s));
            try mlx.check(mlx.mlx_reshape(&dq_list[e_idx], wt, &.{ 1, kb, n }, 3, s));
        }
        const vec = mlx.mlx_vector_array_new_data(&dq_list, experts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var w_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_ref);
        try mlx.check(mlx.mlx_concatenate_axis(&w_ref, vec, 0, s));
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_gather_mm(&ref, xb, w_ref, .{}, sorted_inds, false, s));

        const got = (try gatherBlockMatmul(s, xb, w3, sc3, sorted_inds, true)) orelse return error.ExpectedBlockGather;
        defer _ = mlx.mlx_array_free(got);
        try testing.expect((try relL2Err(al, s, got, ref)) < 1.2e-2);
    }
}

test "fp8_int8_nax: bf16 tiny/subnormal/huge/Inf/NaN activation edge cases and quant_calls reuse" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const saved_min_k = mxfp8_min_k;
    mxfp8_min_k = 64;
    defer mxfp8_min_k = saved_min_k;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const m: c_int = 130;
    const k: c_int = 128;
    const n: c_int = 64;

    // Constant +8.0 weight (fp8_block & mxfp8) so even a 32-K subnormal partial sum (32 * 2^-133 * 8 = 2^-125) stays above FP32 FTZ.
    const w_blk_host = try al.alloc(u8, @intCast(n * k));
    defer al.free(w_blk_host);
    @memset(w_blk_host, 0x38); // +1.0
    const w_blk = mlx.mlx_array_new_data(w_blk_host.ptr, &.{ n, k }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w_blk);
    const sc_blk_data = [_]f32{8.0};
    const sc_blk = mlx.mlx_array_new_data(&sc_blk_data, &.{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc_blk);

    const w_mx_host = try al.alloc(u32, @intCast(n * @divExact(k, 4)));
    defer al.free(w_mx_host);
    @memset(w_mx_host, 0x38383838);
    const w_mx = mlx.mlx_array_new_data(w_mx_host.ptr, &.{ n, @divExact(k, 4) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_mx);
    const sc_mx_host = try al.alloc(u8, @intCast(n * @divExact(k, 32)));
    defer al.free(sc_mx_host);
    @memset(sc_mx_host, 0x82); // 8.0
    const sc_mx = mlx.mlx_array_new_data(sc_mx_host.ptr, &.{ n, @divExact(k, 32) }, 2, .uint8);
    defer _ = mlx.mlx_array_free(sc_mx);

    // Build BF16 activation rows exercising:
    // row 0: tiny normal (~2e-38, 0x0100)
    // row 1: subnormal (0x0001)
    // row 2: huge normal (0x7e80, ~1e38)
    // row 3: +Inf (0x7f80)
    // row 4: NaN (0x7fc0)
    const x_host = try al.alloc(u16, @intCast(m * k));
    defer al.free(x_host);
    @memset(x_host, 0);
    @memset(x_host[0..@intCast(k)], 0x0100);
    @memset(x_host[@intCast(k)..@intCast(2 * k)], 0x0001);
    @memset(x_host[@intCast(2 * k)..@intCast(3 * k)], 0x7e80);
    x_host[3 * @as(usize, @intCast(k))] = 0x7f80;
    x_host[4 * @as(usize, @intCast(k))] = 0x7fc0;
    const x = mlx.mlx_array_new_data(x_host.ptr, &.{ 1, m, k }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x);

    // 1. fp8_block multi reuse (quant_calls == before + 1) + edge rows
    const q0 = quant_calls;
    var blk_outs: [2]mlx.mlx_array = .{ .{}, .{} };
    defer for (&blk_outs) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
    };
    try testing.expect(try projectBlockMulti(s, x, &.{ w_blk, w_blk }, &.{ sc_blk, sc_blk }, &blk_outs));
    try testing.expectEqual(q0 + 1, quant_calls);
    const blk_f = try test_support.evalToF32(al, blk_outs[0], @intCast(m * n), s);
    defer al.free(blk_f);
    const nc: usize = @intCast(n);
    try testing.expect(std.math.isFinite(blk_f[0]) and blk_f[0] > 0);
    try testing.expect(std.math.isFinite(blk_f[1 * nc]) and blk_f[1 * nc] > 0);
    try testing.expect(std.math.isPositiveInf(blk_f[2 * nc]) or (std.math.isFinite(blk_f[2 * nc]) and blk_f[2 * nc] > 0));
    try testing.expect(std.math.isPositiveInf(blk_f[3 * nc]));
    try testing.expect(std.math.isNan(blk_f[4 * nc]));

    // 2. mxfp8 multi reuse (quant_calls == before + 1) + edge rows
    const q1 = quant_calls;
    var mx_outs: [2]mlx.mlx_array = .{ .{}, .{} };
    defer for (&mx_outs) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
    };
    try testing.expect(try matmulMxfp8Multi(s, x, &.{ w_mx, w_mx }, &.{ sc_mx, sc_mx }, &mx_outs));
    try testing.expectEqual(q1 + 1, quant_calls);
    const mx_f = try test_support.evalToF32(al, mx_outs[0], @intCast(m * n), s);
    defer al.free(mx_f);
    try testing.expect(std.math.isFinite(mx_f[0]) and mx_f[0] > 0);
    try testing.expect(std.math.isFinite(mx_f[1 * nc]) and mx_f[1 * nc] > 0);
    try testing.expect(std.math.isPositiveInf(mx_f[3 * nc]));
    try testing.expect(std.math.isNan(mx_f[4 * nc]));
}

test "fp8_int8_nax: warmMlxKernels compiles active kernels silently and restores routing bounds" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();

    const prev_bmin = block_min_m;
    const prev_bmax = block_max_m;
    const prev_mmin = mxfp8_min_m;
    const prev_mmax = mxfp8_max_m;
    const prev_eng_b = block_engaged;
    const prev_eng_bg = block_gather_engaged;
    const prev_eng_m = mxfp8_engaged;
    const prev_eng_mg = mxfp8_gather_engaged;
    const prev_qc = quant_calls;
    const prev_logged_b = logged_block;
    const prev_logged_bg = logged_block_gather;
    const prev_logged_m = logged_mxfp8;
    const prev_logged_mg = logged_mxfp8_gather;
    defer {
        logged_block = prev_logged_b;
        logged_block_gather = prev_logged_bg;
        logged_mxfp8 = prev_logged_m;
        logged_mxfp8_gather = prev_logged_mg;
    }
    logged_block = false;
    logged_block_gather = false;
    logged_mxfp8 = false;
    logged_mxfp8_gather = false;

    const qkv_split: fp8_block.RowSplit = .{ .tp = 2, .parts = .{ 128, 64, 64 }, .v_scale = 0.707 };
    try warmMlxKernels(s, .{
        .dtype = .bfloat16,
        .fp8_block_dense = true,
        .fp8_block_qkv_splits = &.{qkv_split},
        .fp8_block_gather = true,
        .mxfp8_dense = true,
        .mxfp8_gather = true,
    });

    try testing.expectEqual(prev_bmin, block_min_m);
    try testing.expectEqual(prev_bmax, block_max_m);
    try testing.expectEqual(prev_mmin, mxfp8_min_m);
    try testing.expectEqual(prev_mmax, mxfp8_max_m);
    try testing.expectEqual(prev_eng_b, block_engaged);
    try testing.expectEqual(prev_eng_bg, block_gather_engaged);
    try testing.expectEqual(prev_eng_m, mxfp8_engaged);
    try testing.expectEqual(prev_eng_mg, mxfp8_gather_engaged);
    try testing.expectEqual(prev_qc, quant_calls);
    try testing.expect(!logged_block);
    try testing.expect(!logged_block_gather);
    try testing.expect(!logged_mxfp8);
    try testing.expect(!logged_mxfp8_gather);
}

fn swigluRefFp8(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array, clamp_limit: ?f32) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(gate);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    if (clamp_limit) |lim| {
        const hi_f = mlx.mlx_array_new_float(lim);
        defer _ = mlx.mlx_array_free(hi_f);
        var hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hi);
        try mlx.check(mlx.mlx_astype(&hi, hi_f, dt, s));
        const lo_f = mlx.mlx_array_new_float(-lim);
        defer _ = mlx.mlx_array_free(lo_f);
        var lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lo);
        try mlx.check(mlx.mlx_astype(&lo, lo_f, dt, s));
        try mlx.check(mlx.mlx_minimum(&g, gate, hi, s));
        var u_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_hi);
        try mlx.check(mlx.mlx_minimum(&u_hi, up, hi, s));
        try mlx.check(mlx.mlx_maximum(&u, u_hi, lo, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&g, gate));
        try mlx.check(mlx.mlx_array_set(&u, up));
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g, sig, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, silu, u, s));
    return out;
}

test "fp8_int8_nax: fused SwiGLU -> int8 (unclamped + clamped) parity across fp8_block (gs=128) and mxfp8 (gs=32)" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF8A1);
    const rnd = prng.random();

    // 1. fp8_block dense (including K % 128 == 64 tail K=192 and K=512) & grouped MoE.
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for ([_]c_int{ 192, 512 }) |k| {
            for ([_]?f32{ null, 10.0 }) |clamp_lim| {
                const m: c_int = 135;
                const n: c_int = 260;
                const g_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 3.5, s);
                defer _ = mlx.mlx_array_free(g_bf);
                const u_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 3.5, s);
                defer _ = mlx.mlx_array_free(u_bf);
                var g = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g);
                var u = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(u);
                try mlx.check(mlx.mlx_astype(&g, g_bf, dt, s));
                try mlx.check(mlx.mlx_astype(&u, u_bf, dt, s));

                const split = fp8_block.RowSplit.dense(@intCast(n));
                const wp = try makeRandomFp8Block(s, split, k, 0x901);
                defer _ = mlx.mlx_array_free(wp.w);
                defer _ = mlx.mlx_array_free(wp.sc);

                const act_ref = try swigluRefFp8(s, g, u, clamp_lim);
                defer _ = mlx.mlx_array_free(act_ref);
                var y_ref: [1]mlx.mlx_array = .{.{}};
                defer _ = mlx.mlx_array_free(y_ref[0]);
                try testing.expect(try projectBlock(s, act_ref, wp.w, wp.sc, split, &y_ref));

                const q_before = quant_calls;
                const sw_before = fused_swiglu_quant_calls;
                const qa = (try quantizeSwigluRowsGs(s, g, u, false, 128, clamp_lim)).?;
                defer qa.deinit();
                try testing.expectEqual(q_before, quant_calls);
                try testing.expectEqual(sw_before + 1, fused_swiglu_quant_calls);
                try testing.expectEqual(@as(u32, 128), qa.group_size);
                var y_got: [1]mlx.mlx_array = .{.{}};
                defer _ = mlx.mlx_array_free(y_got[0]);
                try testing.expect(try blockQmmPreQuant(s, qa, &.{ 1, m, k }, wp.w, wp.sc, split, &y_got));
                const err = try relL2Err(al, s, y_got[0], y_ref[0]);
                try testing.expect(err == 0.0);

                // Wrong group_size (GS=32) must be rejected cleanly by blockQmmPreQuant.
                const qa32 = (try quantizeSwigluRowsGs(s, g, u, false, 32, clamp_lim)).?;
                defer qa32.deinit();
                var bad: [1]mlx.mlx_array = .{.{}};
                try testing.expect(!(try blockQmmPreQuant(s, qa32, &.{ 1, m, k }, wp.w, wp.sc, split, &bad)));
            }
        }
    }

    // 2. fp8_block grouped MoE (clamped SwiGLU -> int8 -> blockGatherPreQuant).
    {
        const experts: c_int = 4;
        const total_rows: c_int = 128;
        const k: c_int = 256;
        const n: c_int = 256;
        const g3 = try test_support.attn256RandBf16Scaled(rnd, &.{ total_rows, 1, k }, 3.0, s);
        defer _ = mlx.mlx_array_free(g3);
        const up3 = try test_support.attn256RandBf16Scaled(rnd, &.{ total_rows, 1, k }, 3.0, s);
        defer _ = mlx.mlx_array_free(up3);
        const wp_flat = try makeRandomFp8Block(s, fp8_block.RowSplit.dense(@intCast(experts * n)), k, 0x902);
        defer _ = mlx.mlx_array_free(wp_flat.w);
        defer _ = mlx.mlx_array_free(wp_flat.sc);
        var w3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w3);
        try mlx.check(mlx.mlx_reshape(&w3, wp_flat.w, &[_]c_int{ experts, n, k }, 3, s));
        var sc3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc3);
        try mlx.check(mlx.mlx_reshape(&sc3, wp_flat.sc, &[_]c_int{ experts, @divTrunc(n + 127, 128), @divExact(k, 128) }, 3, s));

        var inds_h: [128]u32 = undefined;
        for (&inds_h, 0..) |*v, i| v.* = @intCast(i / 32);
        const inds = mlx.mlx_array_new_data(&inds_h, &[_]c_int{total_rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds);

        const act_ref = try swigluRefFp8(s, g3, up3, 10.0);
        defer _ = mlx.mlx_array_free(act_ref);
        const y_ref = (try gatherBlockMatmul(s, act_ref, w3, sc3, inds, true)).?;
        defer _ = mlx.mlx_array_free(y_ref);

        const qa = (try quantizeSwigluRowsGs(s, g3, up3, true, 128, 10.0)).?;
        defer qa.deinit();
        const offsets = try gatherOffsets(s, inds, total_rows, experts);
        defer _ = mlx.mlx_array_free(offsets);
        const y_got = (try blockGatherPreQuant(s, qa, offsets, w3, sc3)).?;
        defer _ = mlx.mlx_array_free(y_got);
        try testing.expect((try relL2Err(al, s, y_got, y_ref)) < 1e-3);
    }

    // 3. mxfp8 dense (GS=32): quantizeSwigluRowsGs -> mxfp8QmmPreQuant & group_size mismatch rejection.
    {
        const m: c_int = 128;
        const k: c_int = 1024;
        const n: c_int = 256;
        const g = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 2.0, s);
        defer _ = mlx.mlx_array_free(g);
        const u = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 2.0, s);
        defer _ = mlx.mlx_array_free(u);
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 0.25, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var pair = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pair);
        try mlx.check(mlx.mlx_quantize(&pair, w_bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
        var w_mx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_mx);
        var sc_mx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_mx);
        try mlx.check(mlx.mlx_vector_array_get(&w_mx, pair, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc_mx, pair, 1));

        const act_ref = try swigluRefFp8(s, g, u, null);
        defer _ = mlx.mlx_array_free(act_ref);
        const y_ref = (try matmulMxfp8(s, act_ref, w_mx, sc_mx)).?;
        defer _ = mlx.mlx_array_free(y_ref);

        const qa32 = (try quantizeSwigluRowsGs(s, g, u, false, 32, null)).?;
        defer qa32.deinit();
        const y_got = (try mxfp8QmmPreQuant(s, qa32, &.{ 1, m, k }, w_mx, sc_mx)).?;
        defer _ = mlx.mlx_array_free(y_got);
        try testing.expect((try relL2Err(al, s, y_got, y_ref)) < 1e-3);

        const qa128 = (try quantizeSwigluRowsGs(s, g, u, false, 128, null)).?;
        defer qa128.deinit();
        try testing.expect((try mxfp8QmmPreQuant(s, qa128, &.{ 1, m, k }, w_mx, sc_mx)) == null);
    }
}

test "fp8_int8_nax: fused RMSNorm and Add+RMSNorm -> int8 parity across tail K, QKV split, and multi-pass K" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF8B2);
    const rnd = prng.random();
    const eps: f32 = 1e-6;

    // Test tail K=192 (K % 128 == 64), K=1536, and multi-pass K=6144 (> 512*8).
    for ([_]c_int{ 192, 1536, 6144 }) |k| {
        const m: c_int = 135;
        const a = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.5, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.5, s);
        defer _ = mlx.mlx_array_free(b);
        const nw = try test_support.attn256RandBf16Scaled(rnd, &.{k}, 1.0, s);
        defer _ = mlx.mlx_array_free(nw);

        const qkv_split: fp8_block.RowSplit = .{ .tp = 2, .parts = .{ 128, 64, 64 }, .v_scale = 0.707 };
        const wp = try makeRandomFp8Block(s, qkv_split, k, 0x910 + @as(u64, @intCast(k)));
        defer _ = mlx.mlx_array_free(wp.w);
        defer _ = mlx.mlx_array_free(wp.sc);

        // 1. RMSNorm -> int8 -> 3-part QKV split.
        var normed_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(normed_ref);
        try mlx.check(mlx.mlx_fast_rms_norm(&normed_ref, a, nw, eps, s));
        var qkv_ref: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (qkv_ref) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        try testing.expect(try projectBlock(s, normed_ref, wp.w, wp.sc, qkv_split, &qkv_ref));

        const rn_before = fused_rmsnorm_quant_calls;
        const qa_rn = (try quantizeRmsNormRowsGs(s, a, nw, eps, false, 128)).?;
        defer qa_rn.deinit();
        try testing.expectEqual(rn_before + 1, fused_rmsnorm_quant_calls);
        var qkv_got: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (qkv_got) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        try testing.expect(try blockQmmPreQuant(s, qa_rn, &.{ 1, m, k }, wp.w, wp.sc, qkv_split, &qkv_got));
        for (0..3) |p| try testing.expect((try relL2Err(al, s, qkv_got[p], qkv_ref[p])) < 1e-3);

        // 2. Add + RMSNorm -> (sum, int8) -> 3-part QKV split.
        var sum_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum_ref);
        try mlx.check(mlx.mlx_add(&sum_ref, a, b, s));
        var an_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(an_ref);
        try mlx.check(mlx.mlx_fast_rms_norm(&an_ref, sum_ref, nw, eps, s));
        var qkv_an_ref: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (qkv_an_ref) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        try testing.expect(try projectBlock(s, an_ref, wp.w, wp.sc, qkv_split, &qkv_an_ref));

        const ar = (try quantizeAddRmsNormRowsGs(s, a, b, nw, eps, false, 128)).?;
        defer ar.deinit();
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, ar.sum, sum_ref, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);

        var qkv_an_got: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (qkv_an_got) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        try testing.expect(try blockQmmPreQuant(s, ar.qa, &.{ 1, m, k }, wp.w, wp.sc, qkv_split, &qkv_an_got));
        for (0..3) |p| try testing.expect((try relL2Err(al, s, qkv_an_got[p], qkv_an_ref[p])) < 1e-3);
    }

    // 3. Edge cases for GS=32 and GS=128 (zero, tiny_grp subnormal, NaN, +/-Inf).
    const rows: c_int = 6;
    const ke: c_int = 128;
    var g_bits: [rows * ke]u16 = @splat(0);
    var u_bits: [rows * ke]u16 = @splat(0x3f80);
    for (0..ke) |c| g_bits[1 * ke + c] = 0x0200;
    for (0..ke) |c| g_bits[2 * ke + c] = 0x4000;
    for (0..ke) |c| g_bits[3 * ke + c] = 0x7f80;
    for (0..ke) |c| g_bits[4 * ke + c] = 0xff80;
    for (0..ke) |c| g_bits[5 * ke + c] = 0x7fc0;
    const ge = mlx.mlx_array_new_data(&g_bits, &[_]c_int{ rows, ke }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(ge);
    const ue = mlx.mlx_array_new_data(&u_bits, &[_]c_int{ rows, ke }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(ue);
    const nwe = mlx.mlx_array_new_data(&u_bits, &[_]c_int{ke}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(nwe);

    for ([_]c_int{ 32, 128 }) |gs| {
        const kg: usize = @intCast(@divExact(ke, gs));
        const qa = (try quantizeSwigluRowsGs(s, ge, ue, false, gs, null)).?;
        defer qa.deinit();
        const xs_f = try test_support.evalToF32(al, qa.xs, @intCast(qa.rpad * @as(c_int, @intCast(kg))), s);
        defer al.free(xs_f);
        try testing.expectEqual(@as(f32, 0.0), xs_f[0 * kg]);
        try testing.expect(xs_f[1 * kg] < 0.0 and std.math.isFinite(xs_f[1 * kg]));
        try testing.expect(xs_f[2 * kg] > 0.0 and std.math.isFinite(xs_f[2 * kg]));
        try testing.expect(std.math.isPositiveInf(xs_f[3 * kg]));
        try testing.expect(std.math.isNan(xs_f[4 * kg]));
        try testing.expect(std.math.isNan(xs_f[5 * kg]));

        const qrn = (try quantizeRmsNormRowsGs(s, ge, nwe, 1e-6, false, gs)).?;
        defer qrn.deinit();
        const xsr_f = try test_support.evalToF32(al, qrn.xs, @intCast(qrn.rpad * @as(c_int, @intCast(kg))), s);
        defer al.free(xsr_f);
        try testing.expectEqual(@as(f32, 0.0), xsr_f[0 * kg]);
        try testing.expect(xsr_f[1 * kg] < 0.0 and std.math.isFinite(xsr_f[1 * kg]));
        try testing.expect(std.math.isNan(xsr_f[3 * kg]));
        try testing.expect(std.math.isNan(xsr_f[5 * kg]));
    }
}

test "fp8_int8_nax: Cooler metallib engine parity across all 6 fused producers and SideCache dropAll(1) teardown" {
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

    const side_cache = @import("sushi_exl3").side_cache;
    const core = @import("tensor/core.zig");
    const plan = @import("tensor/plan/plan_api.zig");
    side_cache.dropAll(1);
    try testing.expect(!affine_int8_nax.swigluSigTableCached(1, .bfloat16));

    // Uncached dry probe must refuse to build/cache the sigtab LUT cleanly.
    {
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        try expectError(error.CacheFillDry, affine_int8_nax.swigluSigTable(s, .bfloat16, al));
    }
    try testing.expect(!affine_int8_nax.swigluSigTableCached(1, .bfloat16));

    var prng = std.Random.DefaultPrng.init(0xC001);
    const rnd = prng.random();
    const m: c_int = 256;
    const k: c_int = 512;
    const n: c_int = 512;

    const g = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 2.5, s);
    defer _ = mlx.mlx_array_free(g);
    const u = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 2.5, s);
    defer _ = mlx.mlx_array_free(u);
    const nw = try test_support.attn256RandBf16Scaled(rnd, &.{k}, 1.0, s);
    defer _ = mlx.mlx_array_free(nw);
    const w_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 0.25, s);
    defer _ = mlx.mlx_array_free(w_raw);

    // Affine weights (GS=64 and GS=128) on Cooler stream.
    for ([_]u32{ 64, 128 }) |gs| {
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_raw, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(4), "affine", .{}, s));
        var qw = [3]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (qw) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&qw, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, triple, i));

        // 1. sushi_affine_swiglu_int8_quant (unclamped + clamped) -> qmatmulPreQuant
        for ([_]?f32{ null, 10.0 }) |lim| {
            const act_ref = try swigluRefFp8(s, g, u, lim);
            defer _ = mlx.mlx_array_free(act_ref);
            const qa_ref = (try affine_int8_nax.quantizeRows(s, act_ref, gs, false)).?;
            defer qa_ref.deinit();
            const y_ref = (try affine_int8_nax.matmulQuantized(s, qa_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_ref);

            const qa_got = (try affine_int8_nax.quantizeSwigluRows(s, g, u, gs, false, lim)).?;
            defer qa_got.deinit();
            const y_got = (try affine_int8_nax.qmatmulPreQuant(s, qa_got, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_got);
            try testing.expect((try relL2Err(al, s, y_got, y_ref)) == 0.0);
        }

        // 2. sushi_affine_rmsnorm_int8_quant -> qmatmulPreQuant
        {
            var rn_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rn_ref);
            try mlx.check(mlx.mlx_fast_rms_norm(&rn_ref, g, nw, 1e-6, s));
            const qa_ref = (try affine_int8_nax.quantizeRows(s, rn_ref, gs, false)).?;
            defer qa_ref.deinit();
            const y_ref = (try affine_int8_nax.matmulQuantized(s, qa_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_ref);

            const qa_got = (try affine_int8_nax.quantizeRmsNormRows(s, g, nw, 1e-6, gs, false)).?;
            defer qa_got.deinit();
            const y_got = (try affine_int8_nax.qmatmulPreQuant(s, qa_got, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_got);
            try testing.expect((try relL2Err(al, s, y_got, y_ref)) < 1e-3);
        }

        // 3. sushi_affine_add_rmsnorm_int8_quant -> (sum, qmatmulPreQuant)
        {
            var sum_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum_ref);
            try mlx.check(mlx.mlx_add(&sum_ref, g, u, s));
            var rn_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rn_ref);
            try mlx.check(mlx.mlx_fast_rms_norm(&rn_ref, sum_ref, nw, 1e-6, s));
            const qa_ref = (try affine_int8_nax.quantizeRows(s, rn_ref, gs, false)).?;
            defer qa_ref.deinit();
            const y_ref = (try affine_int8_nax.matmulQuantized(s, qa_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_ref);

            const ar = (try affine_int8_nax.quantizeAddRmsNormRows(s, g, u, nw, 1e-6, gs, false)).?;
            defer ar.deinit();
            try testing.expect((try relL2Err(al, s, ar.sum, sum_ref)) == 0.0);
            const y_got = (try affine_int8_nax.qmatmulPreQuant(s, ar.qa, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
            defer _ = mlx.mlx_array_free(y_got);
            try testing.expect((try relL2Err(al, s, y_got, y_ref)) < 1e-3);
        }
    }

    // FP8 block128 weights on Cooler stream (host-generated via newData so Cooler needs no mlx_random).
    const split = fp8_block.RowSplit.dense(@intCast(n));
    const srows: c_int = @intCast(split.tp * split.blocksPerRank());
    const scols: c_int = @divTrunc(k + 127, 128);
    const w_host = try al.alloc(u8, @intCast(n * k));
    defer al.free(w_host);
    for (w_host) |*b| {
        const v = rnd.int(u8);
        b.* = if ((v & 0x7f) == 0x7f) 0 else v;
    }
    const sc_host = try al.alloc(f32, @intCast(srows * scols));
    defer al.free(sc_host);
    for (sc_host) |*v| v.* = 0.01 + rnd.float(f32) * 0.19;
    const wp_w = try mlx.newData(w_host.ptr, &[_]c_int{ n, k }, .uint8);
    defer _ = mlx.mlx_array_free(wp_w);
    const wp_sc = try mlx.newData(sc_host.ptr, &[_]c_int{ srows, scols }, .float32);
    defer _ = mlx.mlx_array_free(wp_sc);
    const wp = .{ .w = wp_w, .sc = wp_sc };

    // 4. sushi_fp8_swiglu_int8_quant (unclamped + clamped) -> blockQmmPreQuant
    for ([_]?f32{ null, 10.0 }) |lim| {
        const act_ref = try swigluRefFp8(s, g, u, lim);
        defer _ = mlx.mlx_array_free(act_ref);
        var y_ref: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_ref[0]);
        try testing.expect(try projectBlock(s, act_ref, wp.w, wp.sc, split, &y_ref));

        const qa = (try quantizeSwigluRowsGs(s, g, u, false, 128, lim)).?;
        defer qa.deinit();
        var y_got: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_got[0]);
        try testing.expect(try blockQmmPreQuant(s, qa, &.{ 1, m, k }, wp.w, wp.sc, split, &y_got));
        try testing.expect((try relL2Err(al, s, y_got[0], y_ref[0])) == 0.0);
    }

    // 5. sushi_fp8_rmsnorm_int8_quant -> blockQmmPreQuant
    {
        var rn_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rn_ref);
        try mlx.check(mlx.mlx_fast_rms_norm(&rn_ref, g, nw, 1e-6, s));
        var y_ref: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_ref[0]);
        try testing.expect(try projectBlock(s, rn_ref, wp.w, wp.sc, split, &y_ref));

        const qa = (try quantizeRmsNormRowsGs(s, g, nw, 1e-6, false, 128)).?;
        defer qa.deinit();
        var y_got: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_got[0]);
        try testing.expect(try blockQmmPreQuant(s, qa, &.{ 1, m, k }, wp.w, wp.sc, split, &y_got));
        try testing.expect((try relL2Err(al, s, y_got[0], y_ref[0])) < 1e-3);
    }

    // 6. sushi_fp8_add_rmsnorm_int8_quant -> (sum, blockQmmPreQuant)
    {
        var sum_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum_ref);
        try mlx.check(mlx.mlx_add(&sum_ref, g, u, s));
        var rn_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rn_ref);
        try mlx.check(mlx.mlx_fast_rms_norm(&rn_ref, sum_ref, nw, 1e-6, s));
        var y_ref: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_ref[0]);
        try testing.expect(try projectBlock(s, rn_ref, wp.w, wp.sc, split, &y_ref));

        const ar = (try quantizeAddRmsNormRowsGs(s, g, u, nw, 1e-6, false, 128)).?;
        defer ar.deinit();
        try testing.expect((try relL2Err(al, s, ar.sum, sum_ref)) == 0.0);
        var y_got: [1]mlx.mlx_array = .{.{}};
        defer _ = mlx.mlx_array_free(y_got[0]);
        try testing.expect(try blockQmmPreQuant(s, ar.qa, &.{ 1, m, k }, wp.w, wp.sc, split, &y_got));
        try testing.expect((try relL2Err(al, s, y_got[0], y_ref[0])) < 1e-3);
    }

    // SideCache must hold side-1 LUT, serve dry probes once warmed, and release on dropAll(1).
    try testing.expect(affine_int8_nax.swigluSigTableCached(1, .bfloat16));
    {
        var rec = plan.Recorder.begin(al);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = al };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        const hit = try affine_int8_nax.swigluSigTable(s, .bfloat16, al);
        try testing.expect(hit.ctx != null);
    }
    side_cache.dropAll(1);
    try testing.expect(!affine_int8_nax.swigluSigTableCached(1, .bfloat16));
}

test "fp8_int8_nax: gather entrypoints guard malformed offsets, row overflow, and null handles" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const saved_blk = block_override;
    const saved_mx = mxfp8_override;
    defer {
        block_override = saved_blk;
        mxfp8_override = saved_mx;
    }
    block_override = true;
    mxfp8_override = true;

    const w_zeros: [2 * 64 * 128]u8 = @splat(0);
    const dummy_w = try mlx.newData(&w_zeros, &[_]c_int{ 2, 64, 128 }, .uint8);
    defer _ = mlx.mlx_array_free(dummy_w);
    const dummy_sc = try mlx.newData(&[_]f32{ 1.0, 1.0 }, &[_]c_int{ 2, 1, 1 }, .float32);
    defer _ = mlx.mlx_array_free(dummy_sc);
    const mx_w_zeros: [2 * 64 * 32]u32 = @splat(0);
    const dummy_mx_w = try mlx.newData(&mx_w_zeros, &[_]c_int{ 2, 64, 32 }, .uint32);
    defer _ = mlx.mlx_array_free(dummy_mx_w);
    const mx_sc_ones: [2 * 64 * 4]u8 = @splat(127);
    const dummy_mx_sc = try mlx.newData(&mx_sc_ones, &[_]c_int{ 2, 64, 4 }, .uint8);
    defer _ = mlx.mlx_array_free(dummy_mx_sc);

    const qa128: QuantizedActivation = .{ .xq = dummy_w, .xs = dummy_sc, .batch = 1, .rows = 64, .k = 128, .rpad = 128, .dtype = .bfloat16, .group_size = 128 };
    const qa32: QuantizedActivation = .{ .xq = dummy_w, .xs = dummy_sc, .batch = 1, .rows = 64, .k = 128, .rpad = 128, .dtype = .bfloat16, .group_size = 32 };

    // 0-D scalar offsets, 2-D offsets, and non-int32 offsets must decline cleanly with null (never panic OOB).
    const off_0d = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(off_0d);
    const off_2d = try mlx.newData(&[_]i32{ 0, 32 }, &[_]c_int{ 2, 1 }, .int32);
    defer _ = mlx.mlx_array_free(off_2d);
    const off_u32 = try mlx.newData(&[_]u32{ 0, 32 }, &[_]c_int{2}, .uint32);
    defer _ = mlx.mlx_array_free(off_u32);
    for ([_]mlx.mlx_array{ off_0d, off_2d, off_u32 }) |bad_off| {
        try testing.expect((try gatherBlockMatmulQuantized(s, qa128, bad_off, dummy_w, dummy_sc)) == null);
        try testing.expect((try gatherMxfp8MatmulQuantized(s, qa32, bad_off, dummy_mx_w, dummy_mx_sc)) == null);
    }

    // Near-maxInt(c_int) rows must not trigger signed overflow UB in rpad < rows + 16.
    const valid_off = try mlx.newData(&[_]i32{ 0, 32 }, &[_]c_int{2}, .int32);
    defer _ = mlx.mlx_array_free(valid_off);
    var huge_qa128 = qa128;
    huge_qa128.rows = std.math.maxInt(c_int);
    huge_qa128.rpad = std.math.maxInt(c_int);
    try testing.expect((try gatherBlockMatmulQuantized(s, huge_qa128, valid_off, dummy_w, dummy_sc)) == null);
    var huge_qa32 = qa32;
    huge_qa32.rows = std.math.maxInt(c_int);
    huge_qa32.rpad = std.math.maxInt(c_int);
    try testing.expect((try gatherMxfp8MatmulQuantized(s, huge_qa32, valid_off, dummy_mx_w, dummy_mx_sc)) == null);

    // Null-ctx x, w, or scales in gatherMxfp8Matmul must decline cleanly with null.
    const null_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(null_arr);
    try testing.expect((try gatherMxfp8Matmul(s, null_arr, dummy_mx_w, dummy_mx_sc, null_arr, off_u32, true)) == null);
    try testing.expect((try gatherMxfp8Matmul(s, dummy_w, null_arr, dummy_mx_sc, null_arr, off_u32, true)) == null);
    try testing.expect((try gatherMxfp8Matmul(s, dummy_w, dummy_mx_w, null_arr, null_arr, off_u32, true)) == null);
}

test "fp8_int8_nax: proof-anchored m=47 fallback boundary, LUT ceiling, and NaN-safe bf16Rne" {
    // Anchors `proof/nax-i8/FoldedFmaInt8.lean`: `fp8_fallback_needed`, `fp8_lut_bound`, `fp8_rounding_ceiling`,
    // and `proof/pair1/Pair1SWAR.lean`: `bf16FromF32Safe_correct`.
    // `mcode - 1u < 0x2Fu` selects the exact FP32 fallback for m in 1..47 and excludes m = 0, 48..127.
    try testing.expect(!((@as(u32, 0) -% 1) < 0x2F));
    try testing.expect((@as(u32, 1) -% 1) < 0x2F);
    try testing.expect((@as(u32, 47) -% 1) < 0x2F);
    try testing.expect(!((@as(u32, 48) -% 1) < 0x2F));
    try testing.expect(!((@as(u32, 127) -% 1) < 0x2F));

    // At m = 47 (0x2F, E4M3 = 15/32 = 0.46875), half(127 / (0.46875 / 256)) overflows f16 (> 65504),
    // proving the m <= 47 FP32 fallback is mandatory; every fallback code m in 1..47 rounds cleanly to 127.
    const m47_scaled: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 47 << 7))));
    try testing.expect(127.0 / m47_scaled > @as(f32, std.math.floatMax(f16)));
    for (1..48) |m| {
        const amax: f32 = @as(f32, @floatCast(@as(f16, @bitCast(@as(u16, @intCast(m << 7)))))) * 256.0;
        const inv: f32 = 127.0 / amax;
        const q: i32 = @intFromFloat(@round(amax * inv));
        try testing.expectEqual(@as(i32, 127), q);
    }

    // At m = 48 (0x30, E4M3 = 0.5), LUT entry 0x7BF0 (65024.0h) hits 127.0h exactly without wrapping.
    const m48_h: f16 = @bitCast(@as(u16, 48 << 7));
    const inv48_h: f16 = @bitCast(@as(u16, 0x7BF0));
    try testing.expectEqual(@as(f16, 127.0), m48_h * inv48_h);

    // `bf16Rne` preserves NaN bit patterns as quiet BF16 NaNs (never 0.0 or +/-Inf).
    for ([_]u32{ 0xFFFF_FFFF, 0x7FFF_FFFF, 0x7F80_0001, 0xFF80_0001 }) |nan_bits| {
        const bf = bf16Rne(@bitCast(nan_bits));
        try testing.expect((bf & 0x7FFF) > 0x7F80);
    }
    try testing.expectEqual(@as(u16, 0x3F80), bf16Rne(1.0));
}
