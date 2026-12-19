//! Zero-copy affine 4/5/6/8-bit `int8 x int8 -> int32` NAX prefill (group_size in {64, 128}).
//!
//! Quantizes fp16/bf16 activations per row and `group_size` (64 or 128) to symmetric `int8`
//! (`xq` `[rpad, K]`) plus fp32 `(scale, qsum)` pairs (`xs` `[rpad, 2 * K/group_size]`), then
//! unpacks standard MLX packed affine weights (`w`, `scales`, `biases`) directly into
//! threadgroup `int8_t` with zero shadow weights and zero fp16/bf16 decoded-weight
//! middleman, accumulating `int8 x int8 -> int32` on M5 NAX `matmul2d(16, 64, 32)`
//! and folding `x_scale * (w_scale * C + qsum * (offset * w_scale + w_bias))` in fp32.

const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const nax_gate = @import("nax_gate.zig");
const test_support = @import("test_support.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

/// Minimum batch row count where zero-copy INT8 NAX prefill beats stock/DQ on M5.
/// Tuned via A/B/B/A microbenchmark across M in {128, 256, 512, 1024, 2048, 4096}.
pub const MIN_M: usize = 256;

/// Minimum output columns `N` for standalone (unshared) INT8 NAX to amortize `quantizeRows`.
/// Shared projections (`Linear.applyShared`) amortize `quantizeRows` across siblings down to `MIN_SHARED_N`.
pub const MIN_UNSHARED_N: usize = 512;
pub const MIN_SHARED_N: usize = 64;

/// Minimum average rows per expert where grouped INT8 NAX beats stock gather_qmm_rhs_nax.
pub const GATHER_MIN_AVG_ROWS: usize = 16;

/// Test and A/B seam: forces INT8 NAX prefill on/off (`null` = default on when NAX is live).
pub var override: ?bool = null;

/// Test seam: counts dense and grouped INT8 NAX dispatches, and activation quantizations.
pub var engaged: u64 = 0;
pub var gather_engaged: u64 = 0;
pub var quant_calls: u64 = 0;
pub var fused_swiglu_quant_calls: u64 = 0;
pub var fused_rmsnorm_quant_calls: u64 = 0;

var logged_dense = false;
var logged_gather = false;

pub fn enabled() bool {
    return override orelse true;
}

/// Whether `(bits, group_size)` is supported by zero-copy INT8 NAX (`gs in {64, 128}`, `bits in {4, 5, 6, 8}`).
pub fn covers(bits: u32, group_size: u32) bool {
    return (group_size == 64 or group_size == 128) and
        (bits == 4 or bits == 5 or bits == 6 or bits == 8);
}

/// Alias matching `covers`: shared projections support all covered `(bits, group_size)`.
pub fn supportsShared(bits: u32, group_size: u32) bool {
    return covers(bits, group_size);
}

/// Whether this machine + call geometry takes the unshared zero-copy INT8 NAX prefill route.
pub fn takes(rows: usize, n: usize, bits: u32, group_size: u32) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= MIN_M and n >= MIN_UNSHARED_N and covers(bits, group_size);
}

/// Whether a projection can reuse a shared `QuantizedActivation` in `Linear.applyShared`.
pub fn takesShared(rows: usize, n: usize, bits: u32, group_size: u32) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    return rows >= MIN_M and n >= MIN_SHARED_N and supportsShared(bits, group_size);
}

/// The sorted-gather route's row floors: a global row floor and a per-expert average floor.
/// Defaults to the prefill-safe pair (>= 64 rows, >= 16 rows/expert). `SUSHI_MOE_NAX_GATHER_MIN_ROWS`
/// lowers the floors for the sorted-MoE decode/verify band (`#1678`): at C=16..64 joined rows
/// (rows = C*top_k, e.g. 128..512 at top_k 8) the BM=64 grouped tile streams one weight block
/// per expert group and beats the per-slot scatter `mlx_gather_qmm` once NAX is live; a value
/// of 0 disables the lowering (the default pair).
pub const GatherFloors = struct {
    min_total: usize = 64,
    min_avg: usize = GATHER_MIN_AVG_ROWS,
};
pub var gather_floors_override: ?GatherFloors = null;
/// Atomically cached `(min_total << 32) | min_avg` parsed from `SUSHI_MOE_NAX_GATHER_MIN_ROWS` (0 = uncached).
var gather_floors_env_packed: std.atomic.Value(u64) = .init(0);

/// Parses `SUSHI_MOE_NAX_GATHER_MIN_ROWS` into sorted-gather row floors.
/// Only strictly positive values `< 64` lower the floors for the decode band; `0`, invalid,
/// negative, overflowing, or `>= 64` values keep the tested prefill-safe defaults (`64`, `16`).
pub fn parseGatherFloors(raw_opt: ?[]const u8) GatherFloors {
    var floors = GatherFloors{};
    const raw = raw_opt orelse return floors;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const v = std.fmt.parseInt(usize, trimmed, 10) catch return floors;
    if (v > 0 and v < 64) {
        floors.min_total = v;
        floors.min_avg = @min(floors.min_avg, @max(@divTrunc(v, 8), 1));
    }
    return floors;
}

fn gatherFloors() GatherFloors {
    if (gather_floors_override) |f| return f;
    const cached = gather_floors_env_packed.load(.acquire);
    if (cached != 0) {
        return .{
            .min_total = @intCast(cached >> 32),
            .min_avg = @intCast(cached & 0xffff_ffff),
        };
    }
    const raw: ?[]const u8 = if (std.c.getenv("SUSHI_MOE_NAX_GATHER_MIN_ROWS")) |p| std.mem.sliceTo(p, 0) else null;
    const floors = parseGatherFloors(raw);
    const packed_val: u64 = (@as(u64, @intCast(floors.min_total)) << 32) | @as(u64, @intCast(floors.min_avg));
    gather_floors_env_packed.store(packed_val, .release);
    return floors;
}

/// Whether a sorted grouped expert projection (`gatherExpertMm`) takes the grouped INT8 NAX route.
pub fn takesGather(total_rows: usize, experts: usize, bits: u32, group_size: u32, sorted: bool) bool {
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return false;
    if (!sorted or experts == 0) return false;
    const floors = gatherFloors();
    if (total_rows < floors.min_total) return false;
    if (total_rows / experts < floors.min_avg) return false;
    return covers(bits, group_size);
}

fn scratchBytesPadded(rows: u64, in_dim: u64, extra_rows: u64, group_size: u32) u64 {
    const gs: u64 = if (group_size == 128) 128 else 64;
    if (rows == 0 or in_dim < gs) return 0;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const rpad = ((rows +| extra_rows +| 63) / 64) * 64;
    const kg = in_dim / gs;
    return pool(rpad *| in_dim) +| pool(rpad *| 2 *| kg *| 4);
}

/// Scratch bytes held beside the output during `matmul` (`xq` + `xs`) for `group_size` in `{64, 128}`.
pub fn scratchBytesForGroup(rows: u64, in_dim: u64, group_size: u32) u64 {
    return scratchBytesPadded(rows, in_dim, 0, group_size);
}

/// Scratch bytes held beside the output during `matmul` (`xq` + `xs`, conservative gs=64 default).
pub fn scratchBytes(rows: u64, in_dim: u64) u64 {
    return scratchBytesForGroup(rows, in_dim, 64);
}

/// Scratch bytes held during grouped MoE matmul (`xq` + `xs` with +16 group-tail padding + `offsets`) for `group_size`.
pub fn groupedScratchBytesForGroup(rows: u64, in_dim: u64, experts: u64, group_size: u32) u64 {
    const gs: u64 = if (group_size == 128) 128 else 64;
    if (rows == 0 or in_dim < gs or experts == 0) return 0;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    return scratchBytesPadded(rows, in_dim, 16, group_size) +| pool(experts *| 4);
}

/// Scratch bytes held during grouped MoE matmul (`xq` + `xs` with +16 group-tail padding + `offsets`, gs=64 default).
pub fn groupedScratchBytes(rows: u64, in_dim: u64, experts: u64) u64 {
    return groupedScratchBytesForGroup(rows, in_dim, experts, 64);
}

pub const QuantizedActivation = struct {
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    rows: c_int,
    k: c_int,
    rpad: c_int,
    dtype: mlx.mlx_dtype,
    group_size: u32,

    pub fn deinit(self: QuantizedActivation) void {
        _ = mlx.mlx_array_free(self.xq);
        _ = mlx.mlx_array_free(self.xs);
    }
};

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

var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rmsnorm_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var add_rmsnorm_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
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

/// Quantize contiguous/strided `[..., M, K]` fp16/bf16 activation rows into per-`group_size`
/// (64 or 128) symmetric `int8` (`xq`: `[rpad, K]`) and fp32 `(scale, qsum)` (`xs`: `[rpad, 2 * K/group_size]`).
/// When `grouped_pad` is true, pads `rpad` past `M + 16` for unaligned expert group tiles.
pub fn quantizeRows(s: mlx.mlx_stream, x: mlx.mlx_array, group_size: u32, grouped_pad: bool) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (group_size != 64 and group_size != 128) return null;
    if (x.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len < 2) return null;
    const k = xsh[xsh.len - 1];
    const gs_c: c_int = @intCast(group_size);
    if (k <= 0 or @mod(k, gs_c) != 0) return null;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = @divExact(k, gs_c);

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
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs_c));

    const mk = try makeKernel(&quant_kernel, "sushi_affine_int8_quant", &.{"x"}, &.{ "xq", "xs" }, QUANT_SOURCE, "");
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{x2}, &outs, s);
    quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = group_size };
}

pub const AddRmsNormQuant = struct {
    sum: mlx.mlx_array,
    qa: QuantizedActivation,

    pub fn deinit(self: AddRmsNormQuant) void {
        _ = mlx.mlx_array_free(self.sum);
        self.qa.deinit();
    }
};

var swiglu_sig_tables: @import("sushi_exl3").side_cache.SideCache(mlx.mlx_dtype, 2) = .{};

/// Test-only helper: whether `swiglu_sig_tables` currently holds a cached LUT for `(side, dt)`.
pub fn swigluSigTableCached(side: u1, dt: mlx.mlx_dtype) bool {
    return swiglu_sig_tables.get(side, dt) != null;
}

/// Bit-exact 65536-entry `mlx_sigmoid` LUT over every 16-bit pattern of `dt`
/// (one 128 KB resident table per stream side `{MLX, Cooler}` x `{bf16, f16}`),
/// shared with `trunk_kernels.swigluSigTable` and backed by `sushi_exl3.side_cache.SideCache`
/// so Cooler unloads reclaim it via `side_cache.dropAll(1)` and uncached dry probes return
/// `error.CacheFillDry`.
pub fn swigluSigTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype, allocator: std.mem.Allocator) !mlx.mlx_array {
    const side: u1 = @intFromBool(mlx.engine.isStream(s));
    if (dt != .bfloat16 and dt != .float16) return error.UnsupportedSwigluDtype;
    if (swiglu_sig_tables.get(side, dt)) |t| return t;
    if (mlx.engine.dryOn() or (mlx.engine.isStream(s) and mlx.engine.planActive())) return error.CacheFillDry;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const n_vals: usize = 1 << 16;
    const buf = try allocator.alloc(f32, n_vals);
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = switch (dt) {
        .bfloat16 => @bitCast(@as(u32, @intCast(i)) << 16),
        else => @floatCast(@as(f16, @bitCast(@as(u16, @intCast(i))))),
    };
    const sh = [_]c_int{@intCast(n_vals)};
    const v32 = try mlx.newData(buf.ptr, &sh, .float32);
    defer _ = mlx.mlx_array_free(v32);
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    try mlx.check(mlx.mlx_astype(&vals, v32, dt, s));
    const table = blk: {
        var t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_sigmoid(&t, vals, s));
        try mlx.check(mlx.mlx_array_eval(t));
        break :blk t;
    };
    return swiglu_sig_tables.put(side, dt, table);
}

/// Fused `SwiGLU -> int8`: computes `silu(gate) * up` (with optional `clamp_limit` matching
/// `min(gate, lim)` and `clamp(up, -lim, lim)`) and quantizes directly into `(xq, xs)` without
/// materializing the intermediate BF16/F16 activation buffer.
pub fn quantizeSwigluRows(
    s: mlx.mlx_stream,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    group_size: u32,
    grouped_pad: bool,
    clamp_limit: ?f32,
) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (group_size != 64 and group_size != 128) return null;
    if (gate.ctx == null or up.ctx == null) return null;
    if (clamp_limit) |lim| {
        if (!(lim > 0.0) or !std.math.isFinite(lim)) return null;
    }
    const dt = mlx.mlx_array_dtype(gate);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(up) != dt) return null;
    const gsh = mlx.getShape(gate);
    const ush = mlx.getShape(up);
    if (gsh.len < 2 or !std.mem.eql(c_int, gsh, ush)) return null;
    const k = gsh[gsh.len - 1];
    const gs_c: c_int = @intCast(group_size);
    if (k <= 0 or @mod(k, gs_c) != 0) return null;
    const rows_usize = mlx.mlx_array_size(gate) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = @divExact(k, gs_c);

    var g2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g2);
    try mlx.check(mlx.mlx_reshape(&g2, gate, &[_]c_int{ rows, k }, 2, s));
    var up2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up2);
    try mlx.check(mlx.mlx_reshape(&up2, up, &[_]c_int{ rows, k }, 2, s));
    const sigtab = try swigluSigTable(s, dt, std.heap.c_allocator);
    const lim_arr = try mlx.newFloat(clamp_limit orelse 0.0);
    defer _ = mlx.mlx_array_free(lim_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, 2 * kg }, 2, .float32));
    const tx: c_int = std.math.cast(c_int, @divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32) orelse return null;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tx, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(tx, 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs_c));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "CLAMP", clamp_limit != null));

    const mk = try makeKernel(&swiglu_quant_kernel, "sushi_affine_swiglu_int8_quant", &.{ "gate", "up", "sigtab", "limit" }, &.{ "xq", "xs" }, SWIGLU_QUANT_SOURCE, QUANT_HEADER);
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ g2, up2, sigtab, lim_arr }, &outs, s);
    fused_swiglu_quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = group_size };
}

/// Fused `RMSNorm -> int8`: computes `rms_norm(x, w, eps)` and quantizes directly into `(xq, xs)`
/// without materializing the intermediate BF16/F16 normalized activation buffer.
pub fn quantizeRmsNormRows(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    eps: f32,
    group_size: u32,
    grouped_pad: bool,
) !?QuantizedActivation {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (group_size != 64 and group_size != 128) return null;
    if (x.ctx == null or w.ctx == null) return null;
    if (!std.math.isFinite(eps) or eps < 0.0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(w) != dt) return null;
    const xsh = mlx.getShape(x);
    const wsh = mlx.getShape(w);
    if (xsh.len < 2 or wsh.len != 1) return null;
    const k = xsh[xsh.len - 1];
    const gs_c: c_int = @intCast(group_size);
    if (k <= 0 or wsh[0] != k or @mod(k, gs_c) != 0) return null;
    const rows_usize = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = @divExact(k, gs_c);
    const tg: c_int = @min(512, @as(c_int, @intCast(@divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32)));

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, k }, 2, s));
    const eps_arr = try mlx.newFloat(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, 2 * kg }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs_c));

    const mk = try makeKernel(&rmsnorm_quant_kernel, "sushi_affine_rmsnorm_int8_quant", &.{ "x", "w", "eps" }, &.{ "xq", "xs" }, RMSNORM_QUANT_SOURCE, QUANT_HEADER);
    var outs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ x2, w, eps_arr }, &outs, s);
    fused_rmsnorm_quant_calls +%= 1;
    return .{ .xq = outs[0], .xs = outs[1], .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = group_size };
}

/// Fused `Add + RMSNorm -> (sum, int8)`: computes `sum = a + b` and quantizes `rms_norm(sum, w, eps)`
/// directly into `(xq, xs)` in one dispatch without materializing the BF16/F16 normalized tensor.
pub fn quantizeAddRmsNormRows(
    s: mlx.mlx_stream,
    a: mlx.mlx_array,
    b: mlx.mlx_array,
    w: mlx.mlx_array,
    eps: f32,
    group_size: u32,
    grouped_pad: bool,
) !?AddRmsNormQuant {
    if (!mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (group_size != 64 and group_size != 128) return null;
    if (a.ctx == null or b.ctx == null or w.ctx == null) return null;
    if (!std.math.isFinite(eps) or eps < 0.0) return null;
    const dt = mlx.mlx_array_dtype(a);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(b) != dt or mlx.mlx_array_dtype(w) != dt) return null;
    const ash = mlx.getShape(a);
    const bsh = mlx.getShape(b);
    const wsh = mlx.getShape(w);
    if (ash.len < 2 or ash.len > 8 or !std.mem.eql(c_int, ash, bsh) or wsh.len != 1) return null;
    const k = ash[ash.len - 1];
    const gs_c: c_int = @intCast(group_size);
    if (k <= 0 or wsh[0] != k or @mod(k, gs_c) != 0) return null;
    const rows_usize = mlx.mlx_array_size(a) / @as(usize, @intCast(k));
    if (rows_usize == 0) return null;
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    const extra: i64 = if (grouped_pad) 16 else 0;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, rows) + extra + 63, 64) * 64) orelse return null;
    const kg: c_int = @divExact(k, gs_c);
    const tg: c_int = @min(512, @as(c_int, @intCast(@divTrunc(@as(i64, @divExact(k, 8)) + 31, 32) * 32)));

    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_reshape(&a2, a, &[_]c_int{ rows, k }, 2, s));
    var b2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b2);
    try mlx.check(mlx.mlx_reshape(&b2, b, &[_]c_int{ rows, k }, 2, s));
    const eps_arr = try mlx.newFloat(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, k }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, 2 * kg }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", gs_c));

    const mk = try makeKernel(&add_rmsnorm_quant_kernel, "sushi_affine_add_rmsnorm_int8_quant", &.{ "a", "b", "w", "eps" }, &.{ "sum", "xq", "xs" }, ADD_RMSNORM_QUANT_SOURCE, QUANT_HEADER);
    var outs: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    try applyKernel(mk, cfg, &.{ a2, b2, w, eps_arr }, &outs, s);
    errdefer {
        _ = mlx.mlx_array_free(outs[1]);
        _ = mlx.mlx_array_free(outs[2]);
    }
    var sum_out = mlx.mlx_array_new();
    if (ash.len == 2) {
        sum_out = outs[0];
    } else {
        defer _ = mlx.mlx_array_free(outs[0]);
        errdefer _ = mlx.mlx_array_free(sum_out);
        try mlx.check(mlx.mlx_reshape(&sum_out, outs[0], ash.ptr, ash.len, s));
    }
    fused_rmsnorm_quant_calls +%= 1;
    return .{
        .sum = sum_out,
        .qa = .{ .xq = outs[1], .xs = outs[2], .rows = rows, .k = k, .rpad = rpad, .dtype = dt, .group_size = group_size },
    };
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

/// Whether `matmulQuantized` will accept `(rows, x_shape, x_dtype, w, sc, bi, bits, group_size)` in `applyShared`.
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
    if (w.ctx == null) return false;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return false;
    const k = x_shape[x_shape.len - 1];
    if (!takesShared(rows, @intCast(wsh[0]), bits, group_size)) return false;
    return weightEligible(w, sc, bi, x_dtype, bits, group_size, k, wsh[0]);
}

/// Whether `qmatmulPreQuant` will accept a single (`shared=false`) or shared (`shared=true`) pre-quantized projection.
pub fn canMatmulPreQuant(
    rows: usize,
    k: c_int,
    x_dtype: mlx.mlx_dtype,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
    shared: bool,
) bool {
    if (x_dtype != .bfloat16 and x_dtype != .float16) return false;
    if (w.ctx == null) return false;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return false;
    const n: usize = @intCast(wsh[0]);
    if (shared) {
        if (!takesShared(rows, n, bits, group_size)) return false;
    } else {
        if (!takes(rows, n, bits, group_size)) return false;
    }
    return weightEligible(w, sc, bi, x_dtype, bits, group_size, k, wsh[0]);
}

/// Whether `gatherQmmPreQuant` will accept a grouped sorted MoE projection on pre-quantized `(xq, xs)`.
pub fn canGatherQuantized(
    total_rows: usize,
    experts: c_int,
    k: c_int,
    x_dtype: mlx.mlx_dtype,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
    sorted: bool,
) bool {
    if (experts <= 0 or (x_dtype != .bfloat16 and x_dtype != .float16)) return false;
    if (!takesGather(total_rows, @intCast(experts), bits, group_size, sorted)) return false;
    return gatherWeightEligible(w, sc, bi, x_dtype, bits, group_size, k, experts);
}

/// Direct consumer entrypoint for fused Producer -> `int8` dense NAX projections (`(xq, xs)` -> `y`).
pub fn qmatmulPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    x_shape: []const c_int,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    return try matmulQuantized(s, qa, x_shape, w, sc, bi, bits, group_size);
}

/// Direct consumer entrypoint for fused Producer -> `int8` grouped MoE NAX projections (`(xq, xs)` -> `y`).
pub fn gatherQmmPreQuant(
    s: mlx.mlx_stream,
    qa: QuantizedActivation,
    offsets: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    return try gatherMatmulQuantized(s, qa, offsets, w, sc, bi, bits, group_size);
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
    if (qa.group_size != group_size) return null;
    if (qa.xq.ctx == null or qa.xs.ctx == null or qa.rows <= 0 or qa.k <= 0 or @mod(qa.k, @as(c_int, @intCast(group_size))) != 0) return null;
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
    if (!enabled() or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (w.ctx == null) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return null;
    if (!takes(rows, @intCast(wsh[0]), bits, group_size)) return null;
    if (!weightEligible(w, sc, bi, dt, bits, group_size, k, wsh[0])) return null;
    const qa = (try quantizeRows(s, x, group_size, false)) orelse return null;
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
    if (qa.group_size != group_size) return null;
    if (qa.xq.ctx == null or qa.xs.ctx == null or qa.rows <= 0 or qa.k <= 0 or @mod(qa.k, @as(c_int, @intCast(group_size))) != 0) return null;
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
    const qa = (try quantizeRows(s, x, group_size, true)) orelse return null;
    defer qa.deinit();
    const offsets = try gatherOffsets(s, rhs_idx, rows, experts);
    defer _ = mlx.mlx_array_free(offsets);
    return try gatherMatmulQuantized(s, qa, offsets, w, sc, bi, bits, group_size);
}

/// Zero-copy grouped sorted MoE prefill for a `(gate, up)` projection pair sharing `x` and `rhs_idx`.
/// Returns false if ineligible (or mismatched group sizes), leaving `outs` untouched.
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
    if (gs0 != gs1) return false;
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
    const qa = (try quantizeRows(s, x, gs0, true)) orelse return false;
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

pub const WarmSpec = struct {
    dtype: mlx.mlx_dtype = .bfloat16,
    bits: u32,
    group_size: u32,
    aligned_n: bool = true,
    has_dense: bool = true,
    has_gather: bool = false,
};

/// Pre-compiles legacy MLX Metal JIT pipelines for the given active `(dtype, bits, gs, aligned_n, has_gather)`
/// specs on tiny synthetic `[256, 128] @ [128, 128]` tensors (< 0.1 ms GPU run) so cold prefills do not hit
/// a ~570 ms first-touch Metal JIT stall. No-op on Sushi Cooler (uses precompiled `sushi.metallib`).
pub fn warmMlxKernels(s: mlx.mlx_stream, specs: []const WarmSpec) !void {
    if (specs.len == 0 or mlx.engine.isStream(s) or !mlx.streamIsGpu(s) or !enabled() or !nax_gate.verifyQmmNaxAvailable()) return;
    var dense_mask: u32 = 0;
    var gather_mask: u32 = 0;
    for (specs) |sp| {
        if (sp.dtype != .bfloat16 and sp.dtype != .float16) continue;
        const bit = model_mod.AffinePrefillProfile.specBit(sp.dtype == .float16, sp.bits, sp.group_size, sp.aligned_n) orelse continue;
        if (sp.has_dense) dense_mask |= @as(u32, 1) << bit;
        if (sp.has_gather) gather_mask |= @as(u32, 1) << bit;
    }
    try warmMlxKernelMasks(s, dense_mask, gather_mask);
}

/// Pre-compiles legacy MLX Metal JIT pipelines for all affine INT8 specs recorded on `config`.
pub fn warmMlxKernelsForConfig(s: mlx.mlx_stream, config: *const model_mod.ModelConfig) !void {
    if (mlx.engine.isStream(s) or !mlx.streamIsGpu(s) or !enabled() or !nax_gate.verifyQmmNaxAvailable()) return;
    var dense_mask = config.affine_prefill.int8_dense_mask;
    var gather_mask = config.affine_prefill.int8_gather_mask;
    if (dense_mask == 0 and gather_mask == 0 and !config.affine_prefill.scanned and
        config.quant_mode == .affine and covers(config.quant_bits, config.quant_group_size))
    {
        if (model_mod.AffinePrefillProfile.specBit(false, config.quant_bits, config.quant_group_size, true)) |bit| {
            dense_mask |= @as(u32, 1) << bit;
            if (config.isMoe() and !config.expert_streaming and config.expert_layout != .exl3_k4) {
                gather_mask |= @as(u32, 1) << bit;
            }
        }
    }
    try warmMlxKernelMasks(s, dense_mask, gather_mask);
}

fn warmMlxKernelMasks(s: mlx.mlx_stream, dense_mask: u32, gather_mask: u32) !void {
    const any_mask = dense_mask | gather_mask;
    if (any_mask == 0) return;

    const saved_engaged = engaged;
    const saved_gather = gather_engaged;
    const saved_quant = quant_calls;
    const saved_fused_swiglu = fused_swiglu_quant_calls;
    const saved_fused_rms = fused_rmsnorm_quant_calls;
    const saved_logged_dense = logged_dense;
    const saved_logged_gather = logged_gather;
    logged_dense = true;
    logged_gather = true;
    defer {
        engaged = saved_engaged;
        gather_engaged = saved_gather;
        quant_calls = saved_quant;
        fused_swiglu_quant_calls = saved_fused_swiglu;
        fused_rmsnorm_quant_calls = saved_fused_rms;
        logged_dense = saved_logged_dense;
        logged_gather = saved_logged_gather;
    }

    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    var outs_buf: [96]mlx.mlx_array = undefined;
    var n_outs: usize = 0;
    defer for (outs_buf[0..n_outs]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var offsets = mlx.mlx_array_new();
    defer if (offsets.ctx != null) {
        _ = mlx.mlx_array_free(offsets);
    };
    if (gather_mask != 0) {
        var rhs_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rhs_idx);
        try mlx.check(mlx.mlx_zeros(&rhs_idx, &[_]c_int{256}, 1, .uint32, s));
        offsets = try gatherOffsets(s, rhs_idx, 256, 1);
    }

    const dtypes = [_]mlx.mlx_dtype{ .bfloat16, .float16 };
    const bits_tbl = [_]u32{ 4, 5, 6, 8 };
    const gs_tbl = [_]u32{ 64, 128 };
    const x_shape = [_]c_int{ 256, 128 };

    for (dtypes, 0..) |dt, dt_i| {
        for (gs_tbl, 0..) |gs, gs_i| {
            var has_pair = false;
            for (0..4) |b_i| {
                for (0..2) |al_i| {
                    const bit: u5 = @intCast((dt_i << 4) | (b_i << 2) | (gs_i << 1) | al_i);
                    if ((any_mask & (@as(u32, 1) << bit)) != 0) has_pair = true;
                }
            }
            if (!has_pair) continue;

            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &x_shape, 2, dt, s));
            const qa = (try quantizeRows(s, x, gs, true)) orelse continue;
            defer qa.deinit();

            // Warm fused SwiGLU -> int8 (unclamped + clamped for gs=128), RMSNorm -> int8, and Add+RMSNorm -> int8.
            if (try quantizeSwigluRows(s, x, x, gs, false, null)) |q_sw| {
                defer _ = mlx.mlx_array_free(q_sw.xs);
                outs_buf[n_outs] = q_sw.xq;
                n_outs += 1;
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, q_sw.xq));
            }
            if (gs == 128) {
                if (try quantizeSwigluRows(s, x, x, gs, false, 10.0)) |q_swc| {
                    defer _ = mlx.mlx_array_free(q_swc.xs);
                    outs_buf[n_outs] = q_swc.xq;
                    n_outs += 1;
                    try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, q_swc.xq));
                }
            }
            var nw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nw);
            try mlx.check(mlx.mlx_ones(&nw, &[_]c_int{128}, 1, dt, s));
            if (try quantizeRmsNormRows(s, x, nw, 1e-6, gs, false)) |q_rn| {
                defer _ = mlx.mlx_array_free(q_rn.xs);
                outs_buf[n_outs] = q_rn.xq;
                n_outs += 1;
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, q_rn.xq));
            }
            if (try quantizeAddRmsNormRows(s, x, x, nw, 1e-6, gs, false)) |q_arn| {
                defer _ = mlx.mlx_array_free(q_arn.sum);
                defer _ = mlx.mlx_array_free(q_arn.qa.xs);
                outs_buf[n_outs] = q_arn.qa.xq;
                n_outs += 1;
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, q_arn.qa.xq));
            }

            const kg: c_int = @divExact(@as(c_int, 128), @as(c_int, @intCast(gs)));
            for (bits_tbl, 0..) |bits, b_i| {
                const k_words: c_int = @intCast(4 * bits);
                for ([_]bool{ false, true }, 0..) |aligned_n, al_i| {
                    const bit: u5 = @intCast((dt_i << 4) | (b_i << 2) | (gs_i << 1) | al_i);
                    const m_bit = @as(u32, 1) << bit;
                    const want_dense = (dense_mask & m_bit) != 0;
                    const want_gather = (gather_mask & m_bit) != 0;
                    if (!want_dense and !want_gather) continue;

                    const n: c_int = if (aligned_n) 128 else 100;
                    if (want_dense) {
                        var w = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w);
                        var sc = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sc);
                        var bi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(bi);
                        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ n, k_words }, 2, .uint32, s));
                        try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ n, kg }, 2, dt, s));
                        try mlx.check(mlx.mlx_zeros(&bi, &[_]c_int{ n, kg }, 2, dt, s));
                        if (try matmulQuantized(s, qa, &x_shape, w, sc, bi, bits, gs)) |y| {
                            outs_buf[n_outs] = y;
                            n_outs += 1;
                            try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, y));
                        }
                    }
                    if (want_gather) {
                        var w = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w);
                        var sc = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sc);
                        var bi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(bi);
                        try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 1, n, k_words }, 3, .uint32, s));
                        try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 1, n, kg }, 3, dt, s));
                        try mlx.check(mlx.mlx_zeros(&bi, &[_]c_int{ 1, n, kg }, 3, dt, s));
                        if (try gatherMatmulQuantized(s, qa, offsets, w, sc, bi, bits, gs)) |y| {
                            outs_buf[n_outs] = y;
                            n_outs += 1;
                            try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, y));
                        }
                    }
                }
            }
        }
    }
    if (n_outs > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
        _ = mlx.mlx_clear_cache();
    }
}

// ── Tests & Microbenchmarks ──

fn quantizeActivationRefF32(s: mlx.mlx_stream, x: mlx.mlx_array, k: c_int, group_size: u32) !mlx.mlx_array {
    const rows: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    const gs: c_int = @intCast(group_size);
    var x32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32);
    try mlx.check(mlx.mlx_astype(&x32, x, .float32, s));
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    try mlx.check(mlx.mlx_reshape(&xr, x32, &[_]c_int{ rows, @divExact(k, gs), gs }, 3, s));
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
    return y;
}

fn f32Contig(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    if (mlx.mlx_array_dtype(a) == .float32) {
        try mlx.check(mlx.mlx_array_set(&f, a));
    } else {
        try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    }
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    return c;
}

fn relL2FromSlices(gf: []const f32, rf: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (gf, rf) |g, r| {
        const d: f64 = @as(f64, g) - @as(f64, r);
        num += d * d;
        den += @as(f64, r) * @as(f64, r);
    }
    return if (den > 0) @sqrt(num / den) else @sqrt(num);
}

fn relL2Err(al: std.mem.Allocator, s: mlx.mlx_stream, got: mlx.mlx_array, ref: mlx.mlx_array) !f64 {
    _ = al;
    const gc = try f32Contig(s, got);
    defer _ = mlx.mlx_array_free(gc);
    const rc = try f32Contig(s, ref);
    defer _ = mlx.mlx_array_free(rc);
    const vec = mlx.mlx_vector_array_new_data(&.{ gc, rc }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const n = mlx.mlx_array_size(rc);
    const gf = (mlx.mlx_array_data_float32(gc) orelse return error.F32Unreadable)[0..n];
    const rf = (mlx.mlx_array_data_float32(rc) orelse return error.F32Unreadable)[0..n];
    return relL2FromSlices(gf, rf);
}

const RelL2Pair = struct {
    got: mlx.mlx_array,
    ref: mlx.mlx_array,
    limit: f64,
    exact_zero: bool = false,
};

fn expectRelL2Batch(s: mlx.mlx_stream, pairs: []const RelL2Pair) !void {
    if (pairs.len == 0) return;
    var gc_buf: [64]mlx.mlx_array = undefined;
    var rc_buf: [64]mlx.mlx_array = undefined;
    std.debug.assert(pairs.len <= gc_buf.len);
    var made: usize = 0;
    defer for (0..made) |i| {
        _ = mlx.mlx_array_free(gc_buf[i]);
        _ = mlx.mlx_array_free(rc_buf[i]);
    };
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    for (pairs) |p| {
        const gc = try f32Contig(s, p.got);
        errdefer _ = mlx.mlx_array_free(gc);
        const rc = try f32Contig(s, p.ref);
        gc_buf[made] = gc;
        rc_buf[made] = rc;
        made += 1;
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, gc));
        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, rc));
    }
    try mlx.check(mlx.mlx_eval(eval_vec));
    for (pairs, 0..) |p, i| {
        const n = mlx.mlx_array_size(rc_buf[i]);
        const gf = (mlx.mlx_array_data_float32(gc_buf[i]) orelse return error.F32Unreadable)[0..n];
        const rf = (mlx.mlx_array_data_float32(rc_buf[i]) orelse return error.F32Unreadable)[0..n];
        const rel = relL2FromSlices(gf, rf);
        if (p.exact_zero) {
            try testing.expect(rel == 0.0);
        } else {
            try testing.expect(rel < p.limit);
        }
    }
}

test "affine_int8_nax: 4/5/6/8-bit dense parity across bf16/f16, gs=64/128, and aligned/unaligned M,N" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x12A8);
    const rnd = prng.random();

    const ShapeCase = struct { m: c_int, k: c_int, n: c_int };
    const cases = [_]ShapeCase{
        .{ .m = 300, .k = 512, .n = 512 }, // unaligned M, aligned wide N (direct matmul)
        .{ .m = 256, .k = 256, .n = 515 }, // aligned M, unaligned wide N%4!=0 (direct matmul)
        .{ .m = 256, .k = 128, .n = 65 }, // aligned M, narrow N>64 with N%4!=0 (shared path)
        .{ .m = 277, .k = 128, .n = 130 }, // unaligned M, narrow N>64 with N%4==2 (shared path)
        .{ .m = 277, .k = 128, .n = 100 }, // unaligned M and narrow N
        .{ .m = 256, .k = 64, .n = 64 }, // single K=64 group (gs=64 only)
    };
    // Build synthetic weights/activations once per shape and reuse across (gs, dt, bits).
    var w_bfs: [cases.len]mlx.mlx_array = undefined;
    var x_bfs: [cases.len]mlx.mlx_array = undefined;
    var base_made: usize = 0;
    defer for (0..base_made) |ci| {
        _ = mlx.mlx_array_free(w_bfs[ci]);
        _ = mlx.mlx_array_free(x_bfs[ci]);
    };
    for (cases, 0..) |c, ci| {
        w_bfs[ci] = try test_support.attn256RandBf16Scaled(rnd, &.{ c.n, c.k }, 1.0, s);
        x_bfs[ci] = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, c.m, c.k }, 1.0, s);
        base_made += 1;
    }

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var xs: [cases.len]mlx.mlx_array = undefined;
        var x2s: [cases.len]mlx.mlx_array = undefined;
        var dt_made: usize = 0;
        defer for (0..dt_made) |ci| {
            _ = mlx.mlx_array_free(xs[ci]);
            _ = mlx.mlx_array_free(x2s[ci]);
        };
        for (cases, 0..) |c, ci| {
            xs[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&xs[ci], x_bfs[ci], dt, s));
            x2s[ci] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&x2s[ci], xs[ci], &.{ c.m, c.k }, 2, s));
            dt_made += 1;
        }

        for ([_]u32{ 64, 128 }) |gs| {
            var pairs: [cases.len * 4]RelL2Pair = undefined;
            var n_pairs: usize = 0;
            defer for (pairs[0..n_pairs]) |p| {
                _ = mlx.mlx_array_free(p.got);
                _ = mlx.mlx_array_free(p.ref);
            };
            for (cases, 0..) |c, ci| {
                if (@mod(c.k, @as(c_int, @intCast(gs))) != 0) continue;
                const xq_ref = try quantizeActivationRefF32(s, x2s[ci], c.k, gs);
                defer _ = mlx.mlx_array_free(xq_ref);
                const qa_narrow: ?QuantizedActivation = if (c.n < @as(c_int, @intCast(MIN_UNSHARED_N)))
                    (try quantizeRows(s, xs[ci], gs, false)) orelse return error.ExpectedQuant
                else
                    null;
                defer if (qa_narrow) |qa| qa.deinit();

                for ([_]u32{ 4, 5, 6, 8 }) |bits| {
                    const q = try quantizeAffineWeight(s, w_bfs[ci], dt, gs, bits);
                    defer freeTriple(q);
                    const truth = try fp32AffineRef(s, xq_ref, q[0], q[1], q[2], bits, gs);
                    errdefer _ = mlx.mlx_array_free(truth);

                    const before = engaged;
                    const got = if (qa_narrow) |qa| blk: {
                        // Narrow standalone N < MIN_UNSHARED_N declines direct matmul() to avoid paying
                        // unshared quantizeRows overhead, while matmulQuantized() handles shared reuse.
                        try testing.expect((try matmul(s, xs[ci], q[0], q[1], q[2], bits, gs)) == null);
                        break :blk (try matmulQuantized(s, qa, mlx.getShape(xs[ci]), q[0], q[1], q[2], bits, gs)) orelse return error.ExpectedInt8Nax;
                    } else (try matmul(s, xs[ci], q[0], q[1], q[2], bits, gs)) orelse return error.ExpectedInt8Nax;
                    errdefer _ = mlx.mlx_array_free(got);
                    try testing.expectEqual(before + 1, engaged);
                    try testing.expectEqualSlices(c_int, &.{ 1, c.m, c.n }, mlx.getShape(got));
                    try testing.expectEqual(dt, mlx.mlx_array_dtype(got));

                    pairs[n_pairs] = .{ .got = got, .ref = truth, .limit = 3.5e-3 };
                    n_pairs += 1;
                }
            }
            try expectRelL2Batch(s, pairs[0..n_pairs]);
        }
    }

    // K % group_size != 0 (K=192 with gs=128) and mismatched qa.group_size must cleanly decline.
    {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 64, 192 }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, 64, 5);
        defer freeTriple(q);
        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 256, 192 }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const qa = (try quantizeRows(s, x, 64, false)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        try testing.expect((try quantizeRows(s, x, 128, false)) == null);
        try testing.expect(!canMatmulQuantized(256, mlx.getShape(x), .bfloat16, q[0], q[1], q[2], 5, 128));
        try testing.expect((try matmulQuantized(s, qa, mlx.getShape(x), q[0], q[1], q[2], 5, 128)) == null);

        // Mismatched qa.group_size (64 vs 128) cleanly returns null.
        const w128 = try test_support.attn256RandBf16Scaled(rnd, &.{ 64, 256 }, 1.0, s);
        defer _ = mlx.mlx_array_free(w128);
        const q128 = try quantizeAffineWeight(s, w128, .bfloat16, 128, 4);
        defer freeTriple(q128);
        const x256 = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, 256, 256 }, 1.0, s);
        defer _ = mlx.mlx_array_free(x256);
        const qa64 = (try quantizeRows(s, x256, 64, false)) orelse return error.ExpectedQuant;
        defer qa64.deinit();
        try testing.expect((try matmulQuantized(s, qa64, mlx.getShape(x256), q128[0], q128[1], q128[2], 4, 128)) == null);
    }
}

test "affine_int8_nax: sorted-gather row floors (#1678 decode band) gate takesGather" {
    const floors = GatherFloors{};
    try testing.expectEqual(@as(usize, 64), floors.min_total);
    try testing.expectEqual(GATHER_MIN_AVG_ROWS, floors.min_avg);
    const saved = gather_floors_override;
    defer gather_floors_override = saved;

    // Default: the prefill floors — 64 total rows and 16 rows/expert minimum.
    gather_floors_override = floors;
    try testing.expect(!takesGather(63, 8, 4, 64, true));
    try testing.expect(takesGather(64, 4, 4, 64, true)); // avg 16
    try testing.expect(!takesGather(128, 64, 4, 64, true)); // avg 2 < 16
    try testing.expect(!takesGather(1024, 8, 4, 64, false)); // unsorted never takes

    // The decode band C=16..64 (rows = C*top_k = 128..512 at top_k 8) on many-expert packs:
    // lowering the floors admits exactly that band.
    gather_floors_override = .{ .min_total = 32, .min_avg = 1 };
    try testing.expect(!takesGather(31, 8, 4, 64, true));
    try testing.expect(takesGather(32, 8, 4, 64, true));
    try testing.expect(takesGather(128, 64, 4, 64, true)); // C=16 verify band
    try testing.expect(takesGather(512, 64, 8, 128, true)); // C=64
    try testing.expect(!takesGather(512, 64, 3, 64, true)); // bits outside `covers`

    // Env parsing: defaults preserved on null/0/negative/invalid/overflow/>=64; lowers cleanly on 1..63.
    const def = GatherFloors{};
    try testing.expectEqual(def, parseGatherFloors(null));
    try testing.expectEqual(def, parseGatherFloors(""));
    try testing.expectEqual(def, parseGatherFloors("0"));
    try testing.expectEqual(def, parseGatherFloors("-16"));
    try testing.expectEqual(def, parseGatherFloors("abc"));
    try testing.expectEqual(def, parseGatherFloors("64"));
    try testing.expectEqual(def, parseGatherFloors("99999999999999999999999999"));
    try testing.expectEqual(GatherFloors{ .min_total = 1, .min_avg = 1 }, parseGatherFloors("1"));
    try testing.expectEqual(GatherFloors{ .min_total = 16, .min_avg = 2 }, parseGatherFloors(" 16\n"));
    try testing.expectEqual(GatherFloors{ .min_total = 32, .min_avg = 4 }, parseGatherFloors("32"));
    try testing.expectEqual(GatherFloors{ .min_total = 63, .min_avg = 7 }, parseGatherFloors("63"));
}

test "affine_int8_nax: decode-band sorted gather (rows=128, experts=64) matches stock gather_qmm" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x1678);
    const rnd = prng.random();

    const experts: c_int = 64; // C=16..64 band on a many-expert pack (qwen4_moe 64E, qwen4_exp 128E)
    const rows: c_int = 128;
    const k: c_int = 256;
    const n: c_int = 192;
    var host_inds: [rows]u32 = undefined;
    for (&host_inds, 0..) |*id, i| id.* = @intCast(i / 2); // sorted, avg 2 rows/expert
    const rhs = mlx.mlx_array_new_data(&host_inds, &.{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rhs);

    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(w_bf);
    const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x_bf);

    const saved = gather_floors_override;
    defer gather_floors_override = saved;

    var pairs: [2]RelL2Pair = undefined;
    var n_pairs: usize = 0;
    defer for (pairs[0..n_pairs]) |p| {
        _ = mlx.mlx_array_free(p.got);
        _ = mlx.mlx_array_free(p.ref);
    };
    for ([_]u32{ 64, 128 }) |gs| {
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, gs, 4);
        defer freeTriple(q);

        // The default floors decline this width (avg 2 < 16): the band is opt-in.
        gather_floors_override = GatherFloors{};
        try testing.expect((try gatherMatmul(s, x_bf, q[0], q[1], q[2], .{}, rhs, 4, gs, true)) == null);

        gather_floors_override = .{ .min_total = 32, .min_avg = 1 };
        const before = gather_engaged;
        const got = (try gatherMatmul(s, x_bf, q[0], q[1], q[2], .{}, rhs, 4, gs, true)) orelse return error.ExpectedGatherInt8Nax;
        errdefer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(before + 1, gather_engaged);

        var stock_y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(stock_y);
        try mlx.check(mlx.mlx_gather_qmm(&stock_y, x_bf, q[0], q[1], q[2], .{}, rhs, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(4), "affine", true, s));
        pairs[n_pairs] = .{ .got = got, .ref = stock_y, .limit = 2.0e-2 };
        n_pairs += 1;
    }
    try expectRelL2Batch(s, pairs[0..n_pairs]);
}

test "affine_int8_nax: grouped MoE prefill matches stock gather_qmm_rhs across 4/5/6/8-bit, gs=64/128, and unaligned tails" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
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

    const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(w_bf);
    const x_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x_bf);

    var pairs: [16]RelL2Pair = undefined;
    var n_pairs: usize = 0;
    defer for (pairs[0..n_pairs]) |p| {
        _ = mlx.mlx_array_free(p.got);
        _ = mlx.mlx_array_free(p.ref);
    };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));
        for ([_]u32{ 64, 128 }) |gs| {
            for ([_]u32{ 4, 5, 6, 8 }) |bits| {
                const q = try quantizeAffineWeight(s, w_bf, dt, gs, bits);
                defer freeTriple(q);

                const before = gather_engaged;
                const got = (try gatherMatmul(s, x, q[0], q[1], q[2], .{}, rhs, bits, gs, true)) orelse return error.ExpectedGatherInt8Nax;
                errdefer _ = mlx.mlx_array_free(got);
                try testing.expectEqual(before + 1, gather_engaged);

                var stock_y = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(stock_y);
                try mlx.check(mlx.mlx_gather_qmm(&stock_y, x, q[0], q[1], q[2], .{}, rhs, true, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", true, s));

                // Includes both int8 activation quantization noise (~0.008 at 1/127) and output rounding.
                pairs[n_pairs] = .{ .got = got, .ref = stock_y, .limit = 2.0e-2 };
                n_pairs += 1;
            }
        }
    }
    try expectRelL2Batch(s, pairs[0..n_pairs]);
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
    const n: c_int = 512;
    const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);

    for ([_]u32{ 64, 128 }) |gs| {
        const qa = (try quantizeRows(s, x, gs, false)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        for ([_]u32{ 4, 5, 6, 8 }) |bits| {
            const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
            defer _ = mlx.mlx_array_free(w_bf);
            const q = try quantizeAffineWeight(s, w_bf, .bfloat16, gs, bits);
            defer freeTriple(q);

            const reused = (try matmulQuantized(s, qa, mlx.getShape(x), q[0], q[1], q[2], bits, gs)).?;
            defer _ = mlx.mlx_array_free(reused);
            const direct = (try matmul(s, x, q[0], q[1], q[2], bits, gs)).?;
            defer _ = mlx.mlx_array_free(direct);
            try testing.expect(try test_support.qsaArraysAllEqual(reused, direct, s));
            try testing.expect(try relL2Err(al, s, reused, direct) == 0.0);
        }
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

    const KldCase = struct { bits: u32, gs: u32 };
    for ([_]KldCase{
        .{ .bits = 4, .gs = 64 },
        .{ .bits = 5, .gs = 64 },
        .{ .bits = 6, .gs = 64 },
        .{ .bits = 8, .gs = 64 },
        .{ .bits = 4, .gs = 128 },
        .{ .bits = 5, .gs = 128 },
        .{ .bits = 6, .gs = 128 },
        .{ .bits = 8, .gs = 128 },
    }) |cfg| {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, cfg.gs, cfg.bits);
        defer freeTriple(q);

        const fp32_ref = try fp32AffineRef(s, x2_32, q[0], q[1], q[2], cfg.bits, cfg.gs);
        defer _ = mlx.mlx_array_free(fp32_ref);
        const got = (try matmul(s, x, q[0], q[1], q[2], cfg.bits, cfg.gs)) orelse return error.ExpectedInt8Nax;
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

        // gatherMatmul & gatherPairMatmul: (5, 128) now engages directly; mixed gs=(64, 128) pair declines cleanly.
        const w5_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w5_bf);
        const q5 = try quantizeAffineWeight(s, w5_bf, .bfloat16, 128, 5);
        defer freeTriple(q5);

        const got5 = (try gatherMatmul(s, x, q5[0], q5[1], q5[2], .{}, rhs, 5, 128, true)) orelse return error.ExpectedGatherInt8Nax;
        defer _ = mlx.mlx_array_free(got5);
        var pair5: [2]mlx.mlx_array = undefined;
        const q_before_pair5 = quant_calls;
        try testing.expect(try gatherPairMatmul(s, x, .{}, rhs, q5[0], q5[1], q5[2], 5, 128, q5[0], q5[1], q5[2], 5, 128, true, &pair5));
        defer {
            _ = mlx.mlx_array_free(pair5[0]);
            _ = mlx.mlx_array_free(pair5[1]);
        }
        try testing.expectEqual(q_before_pair5 + 1, quant_calls);
        try testing.expect(try test_support.qsaArraysAllEqual(pair5[0], got5, s));
        try testing.expect(try test_support.qsaArraysAllEqual(pair5[1], got5, s));
        // Mixed group_size (64 vs 128) declines gatherPairMatmul cleanly so caller falls back per-projection.
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, w, sc, bi, 4, 64, q5[0], q5[1], q5[2], 5, 128, true, &pair_outs)));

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
    const n: c_int = 512;
    for ([_]u32{ 64, 128 }) |gs| {
        const k: c_int = @intCast(gs);
        // Strictly non-zero affine weights so Inf * w never hits IEEE 0 * Inf = NaN.
        const w_host = try al.alloc(f32, @intCast(n * k));
        defer al.free(w_host);
        for (w_host) |*v| {
            const sign: f32 = if (rnd.boolean()) 1.0 else -1.0;
            v.* = sign * (0.25 + 0.75 * rnd.float(f32));
        }
        const w32 = mlx.mlx_array_new_data(w_host.ptr, &.{ n, k }, 2, .float32);
        defer _ = mlx.mlx_array_free(w32);
        var w_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_bf);
        try mlx.check(mlx.mlx_astype(&w_bf, w32, .bfloat16, s));
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(8), "affine", .{}, s));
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

        const got = (try matmul(s, x, w, sc, bi, 8, gs)) orelse return error.ExpectedInt8Nax;
        defer _ = mlx.mlx_array_free(got);
        const out_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
        defer al.free(out_f);

        // Row 0 must be NaN (never suppressed by fmax with finite siblings).
        for (out_f[0..@intCast(n)]) |v| try testing.expect(std.math.isNan(v));
        // Rows 1 and 2 must be non-NaN Inf (depending on weight sign at col, never poisoned to NaN by Inf * 0).
        for (out_f[@intCast(n)..@intCast(2 * n)]) |v| try testing.expect(std.math.isInf(v));
        for (out_f[@intCast(2 * n)..@intCast(3 * n)]) |v| try testing.expect(std.math.isInf(v));
        // Row 3 (all finite 1.0) and Row 8 (paired with Row 0 NaN in NAX tile) must remain finite.
        for (out_f[@intCast(3 * n)..@intCast(4 * n)]) |v| try testing.expect(std.math.isFinite(v));
        for (out_f[@intCast(8 * n)..@intCast(9 * n)]) |v| try testing.expect(std.math.isFinite(v));
    }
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

test "affine_int8_nax: A/B/B/A microbench across (4/5/6/8, 64/128) vs stock qmm and dq+gemm" {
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
            const qx = (try quantizeRows(st, x, gs, false)) orelse return error.ExpectedQuant;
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
        .{ .bits = 4, .gs = 64, .n = 4096 },
        .{ .bits = 5, .gs = 64, .n = 4096 },
        .{ .bits = 6, .gs = 64, .n = 4096 },
        .{ .bits = 8, .gs = 64, .n = 4096 },
        .{ .bits = 4, .gs = 128, .n = 4096 },
        .{ .bits = 5, .gs = 128, .n = 4096 },
        .{ .bits = 6, .gs = 128, .n = 4096 },
        .{ .bits = 8, .gs = 128, .n = 4096 },
        .{ .bits = 8, .gs = 128, .n = 64 },
        .{ .bits = 8, .gs = 128, .n = 256 },
        .{ .bits = 8, .gs = 128, .n = 512 },
    };
    for (cases) |c| {
        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ c.n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q = try quantizeAffineWeight(s, w_bf, .bfloat16, c.gs, c.bits);
        defer freeTriple(q);

        for ([_]c_int{ 256, 1024, 4096 }) |m| {
            const x = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
            defer _ = mlx.mlx_array_free(x);
            const qa = (try quantizeRows(s, x, c.gs, false)) orelse return error.ExpectedQuant;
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
            const ops_g: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(k)) * @as(f64, @floatFromInt(c.n)) / 1.0e9;
            std.debug.print(
                "[int8-nax bench] bits={d} gs={d} M={d} K={d} N={d}: nax={d:.3}ms ({d:.1}T) sh={d:.3}ms ({d:.1}T) stock={d:.3}ms ({d:.1}T) dq={d:.3}ms ({d:.1}T) | vs stock={d:.2}x/{d:.2}x vs dq={d:.2}x/{d:.2}x\n",
                .{ c.bits, c.gs, m, k, c.n, nax_ms, ops_g / nax_ms, sh_ms, ops_g / sh_ms, stock_ms, ops_g / stock_ms, dq_ms, ops_g / dq_ms, stock_ms / nax_ms, stock_ms / sh_ms, dq_ms / nax_ms, dq_ms / sh_ms },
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

        // Part A: Tiny finite BF16 (subnormal raw bits & 1.5e-38 / 2e-38 normal) quantization & GEMM parity for GS=64 and GS=128.
        for ([_]u32{ 64, 128 }) |gs| {
            const m: c_int = 256;
            const k: c_int = @intCast(gs);
            const n: c_int = 64;
            const ku: usize = @intCast(k);
            // Construct raw bfloat16 u16 bit patterns directly (avoiding astype flushing subnormals).
            const x_bits = try al.alloc(u16, @intCast(m * k));
            defer al.free(x_bits);
            const bf16FromF32 = struct {
                fn f(v: f32) u16 {
                    return @intCast(@as(u32, @bitCast(v)) >> 16);
                }
            }.f;
            // Row 0: 2.0e-38 (normal BF16 > FLT_MIN, 127/2e-38 overflows FP32) with 0.5x, -1x, 0.0.
            for (0..ku) |j| {
                x_bits[0 * ku + j] = switch (j) {
                    1 => bf16FromF32(1.0e-38),
                    2 => bf16FromF32(-2.0e-38),
                    3 => 0,
                    else => bf16FromF32(2.0e-38),
                };
                // Row 1: smallest BF16 subnormal 0x0001 (~9.18e-41) with -max (0x8001) and 0.0.
                x_bits[1 * ku + j] = switch (j) {
                    1, 3 => 0,
                    2 => 0x8001,
                    else => 0x0001,
                };
                // Row 2: BF16 subnormal 0x0040 (~5.88e-39) with 0.5x (0x0020), -max (0x8040), 0.0.
                x_bits[2 * ku + j] = switch (j) {
                    1 => 0x0020,
                    2 => 0x8040,
                    3 => 0,
                    else => 0x0040,
                };
            }
            for (3..@as(usize, @intCast(m))) |r| {
                // Row 8 is paired with Row 0 (tiny) in the NAX output tile: use normal finite 1.0 to exercise mixed tiny+normal slow path.
                const fill = if (r == 8) bf16FromF32(1.0) else bf16FromF32(1.5e-38);
                for (0..ku) |j| {
                    x_bits[r * ku + j] = fill;
                }
            }
            const x = mlx.mlx_array_new_data(x_bits.ptr, &.{ 1, m, k }, 3, .bfloat16);
            defer _ = mlx.mlx_array_free(x);

            const x_rt = try test_support.evalToF32(al, x, @intCast(4 * k), s);
            defer al.free(x_rt);

            const qa = (try quantizeRows(s, x, gs, false)) orelse return error.ExpectedQuant;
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
            try testing.expectEqual(@as(f32, 127), xq_f[ku]);
            try testing.expectEqual(@as(f32, 0), xq_f[ku + 1]);
            try testing.expectEqual(@as(f32, -127), xq_f[ku + 2]);
            try testing.expectEqual(@as(f32, 0), xq_f[ku + 3]);
            try testing.expectEqual(@as(f32, 127), xq_f[ku + 4]);
            try testing.expect(xs_f[2] < 0.0 and std.math.isFinite(xs_f[2]));

            // Row 2 (0x0040 ~5.88e-39 subnormal): max -> 127, 0.5x -> 64, -max -> -127, 0.0 -> 0.
            try testing.expectEqual(@as(f32, 127), xq_f[2 * ku]);
            try testing.expect(xq_f[2 * ku + 1] >= 62 and xq_f[2 * ku + 1] <= 65);
            try testing.expectEqual(@as(f32, -127), xq_f[2 * ku + 2]);
            try testing.expectEqual(@as(f32, 0), xq_f[2 * ku + 3]);
            try testing.expect(xs_f[4] < 0.0 and std.math.isFinite(xs_f[4]));

            // Weights: cols 0..31 = constant 4.0 (pushes even 0x0001 subnormal dot product above FLT_MIN), cols 32..63 = 0.5 / 1.5 alternating (mean 1.0, active s_val).
            const w_host = try al.alloc(f32, @intCast(n * k));
            defer al.free(w_host);
            for (0..@as(usize, @intCast(n))) |col| {
                for (0..ku) |j| {
                    w_host[col * ku + j] = if (col < 32) 4.0 else if ((j & 1) == 0) 0.5 else 1.5;
                }
            }
            const w32 = mlx.mlx_array_new_data(w_host.ptr, &.{ n, k }, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var w_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_bf);
            try mlx.check(mlx.mlx_astype(&w_bf, w32, .bfloat16, s));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(8), "affine", .{}, s));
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
            const fp32_ref = try fp32AffineRef(s, x2_32, w, sc, bi, 8, gs);
            defer _ = mlx.mlx_array_free(fp32_ref);
            const ref_f = try test_support.evalToF32(al, fp32_ref, @intCast(m * n), s);
            defer al.free(ref_f);

            const got = (try matmulQuantized(s, qa, mlx.getShape(x), w, sc, bi, 8, gs)) orelse return error.ExpectedInt8Nax;
            defer _ = mlx.mlx_array_free(got);
            const got_f = try test_support.evalToF32(al, got, @intCast(m * n), s);
            defer al.free(got_f);

            // Row 3 (all 1.5e-38): cols 0..31 w=4.0, cols 32..63 w=0.5/1.5.
            for (0..@as(usize, @intCast(n))) |col| {
                const g = got_f[3 * @as(usize, @intCast(n)) + col];
                const r = ref_f[3 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1e-37 and r > 1e-37);
                try testing.expect(@abs(g - r) / r < 2.5e-2);
            }
            // Row 8 (normal finite 1.0 paired with Row 0 tiny in NAX tile): stays finite & accurate without tiny scaling leakage.
            for (0..@as(usize, @intCast(n))) |col| {
                const g = got_f[8 * @as(usize, @intCast(n)) + col];
                const r = ref_f[8 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1.0);
                try testing.expect(@abs(g - r) / r < 2.5e-2);
            }
            // Row 2 (0x0040 subnormal ~5.88e-39): finite, non-zero, matches exact sum across both constant & alternating weights.
            const net_row2: f64 = @as(f64, @floatFromInt(ku - 4)) + 0.5;
            for (0..@as(usize, @intCast(n))) |col| {
                const w_mean: f64 = if (col < 32) 4.0 else 1.0;
                const r2_exact: f32 = @floatCast(w_mean * net_row2 * @as(f64, x_rt[2 * ku]));
                const g = got_f[2 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1e-37);
                try testing.expect(@abs(g - r2_exact) / r2_exact < 2.5e-2);
            }
            // Row 1 (0x0001 subnormal ~9.18e-41): with w=4.0 (cols 0..31), (k-4)*4*9.18e-41 > FLT_MIN, finite & accurate!
            const net_row1: f64 = @floatFromInt(ku - 4);
            for (0..32) |col| {
                const r1_exact: f32 = @floatCast(4.0 * net_row1 * @as(f64, x_rt[ku]));
                const g = got_f[1 * @as(usize, @intCast(n)) + col];
                try testing.expect(std.math.isFinite(g) and g > 1.5e-38);
                try testing.expect(@abs(g - r1_exact) / r1_exact < 3.0e-2);
            }
        }

        // Part B: Huge finite BF16 (1e37 across all lanes) + multi-K-group NaN/Inf for GS=64 and GS=128.
        for ([_]u32{ 64, 128 }) |gs| {
            var prng = std.Random.DefaultPrng.init(0xBEE5 +% gs);
            const rnd = prng.random();
            const m: c_int = 256;
            const k: c_int = @intCast(gs * 2);
            const n: c_int = 64;
            const ku: usize = @intCast(k);
            const gsu: usize = gs;

            const w_host = try al.alloc(f32, @intCast(n * k));
            defer al.free(w_host);
            for (0..@as(usize, @intCast(n))) |col| {
                for (0..ku) |j| {
                    w_host[col * ku + j] = if (col < 16)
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
            try mlx.check(mlx.mlx_quantize(&triple, w_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(8), "affine", .{}, s));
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
            for (0..ku) |j| x_host[0 * ku + j] = 1.0e37;
            // Row 1: group 0 = 1e37, group 1 = 0.0.
            for (0..gsu) |j| x_host[1 * ku + j] = 1.0e37;
            for (gsu..ku) |j| x_host[1 * ku + j] = 0.0;
            // Row 2: group 0 has NaN, group 1 is finite 1.0.
            x_host[2 * ku + 3] = std.math.nan(f32);
            // Row 3: group 0 is finite 1.0, group 1 has NaN.
            x_host[3 * ku + gsu + 5] = std.math.nan(f32);
            // Row 4: group 0 has +Inf, group 1 has 1e37 (non-zero weight cols stay Inf).
            x_host[4 * ku + 5] = std.math.inf(f32);
            for (gsu..ku) |j| x_host[4 * ku + j] = 1.0e37;
            // Row 5: group 0 has -Inf, group 1 is finite 1.0.
            x_host[5 * ku + 7] = -std.math.inf(f32);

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
            const fp32_ref = try fp32AffineRef(s, x2_32, w, sc, bi, 8, gs);
            defer _ = mlx.mlx_array_free(fp32_ref);
            const ref_f = try test_support.evalToF32(al, fp32_ref, @intCast(m * n), s);
            defer al.free(ref_f);

            const qa = (try quantizeRows(s, x, gs, false)) orelse return error.ExpectedQuant;
            defer qa.deinit();
            const got = (try matmulQuantized(s, qa, mlx.getShape(x), w, sc, bi, 8, gs)) orelse return error.ExpectedInt8Nax;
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
                // Tiny weights (1e-5) -> finite accurate output.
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
                        exact_wsum += @as(f64, @floatFromInt(gsu / 2)) * (b_g + (254.0 * s_g + b_g));
                    }
                    const exact_out: f32 = @floatCast(exact_wsum * @as(f64, x_rt[0]));
                    try testing.expect(@abs(g - exact_out) / @max(@abs(exact_out), 1.0e32) < 1.0e-3);
                }
            }
            // Exact zero-sum cancellation on 4-bit weights (-7 x 32, +8 x 28, 0 x 4 per 64 lanes -> scale=1.0, bias=-7.0 exact).
            {
                const w4_host = try al.alloc(f32, @intCast(n * k));
                defer al.free(w4_host);
                for (0..@as(usize, @intCast(n))) |col| {
                    for (0..ku) |j| {
                        const slot = j % 64;
                        w4_host[col * ku + j] = if (slot < 32) -7.0 else if (slot < 60) 8.0 else 0.0;
                    }
                }
                const w4_32 = mlx.mlx_array_new_data(w4_host.ptr, &.{ n, k }, 2, .float32);
                defer _ = mlx.mlx_array_free(w4_32);
                var w4_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w4_bf);
                try mlx.check(mlx.mlx_astype(&w4_bf, w4_32, .bfloat16, s));
                var t4 = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(t4);
                try mlx.check(mlx.mlx_quantize(&t4, w4_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(4), "affine", .{}, s));
                var w4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w4);
                var sc4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc4);
                var bi4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bi4);
                try mlx.check(mlx.mlx_vector_array_get(&w4, t4, 0));
                try mlx.check(mlx.mlx_vector_array_get(&sc4, t4, 1));
                try mlx.check(mlx.mlx_vector_array_get(&bi4, t4, 2));
                const got4 = (try matmulQuantized(s, qa, mlx.getShape(x), w4, sc4, bi4, 4, gs)) orelse return error.ExpectedInt8Nax;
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
            // Rows 10 & 11 (finite 1.0 paired with NaN rows 2 & 3 in NAX tile): must stay finite & accurate.
            for ([_]usize{ 10, 11 }) |r| {
                for (16..64) |col| {
                    const g = got_f[r * 64 + col];
                    const ref = ref_f[r * 64 + col];
                    try testing.expect(std.math.isFinite(g));
                    try testing.expect(@abs(g - ref) <= 2.5e-2 * @max(@abs(ref), 1.0));
                }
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
    const n: c_int = 512;
    for ([_]c_int{ 2560, 10240 }) |k| {
        // Hoist fixtures ONCE per k (outside gs/dt/bits loops). Both arms reuse
        // the same evaluated w_bf/x_bf; per-combo seed only affects the JIT arm.
        var w_bf_hoist: mlx.mlx_array = undefined;
        var x_bf_hoist: mlx.mlx_array = undefined;
        {
            mlx.engine.enabled = false;
            const s = mlx.gpuStream();
            var prng = std.Random.DefaultPrng.init(0x2560 +% @as(u64, @intCast(k)) *% 17);
            const rnd = prng.random();
            w_bf_hoist = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 1.0, s);
            errdefer _ = mlx.mlx_array_free(w_bf_hoist);
            x_bf_hoist = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.0, s);
            errdefer _ = mlx.mlx_array_free(x_bf_hoist);
            const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ w_bf_hoist, x_bf_hoist }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
        defer _ = mlx.mlx_array_free(w_bf_hoist);
        defer _ = mlx.mlx_array_free(x_bf_hoist);
        for ([_]u32{ 64, 128 }) |gs| {
            for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
                for ([_]u32{ 4, 8 }) |bits| {
                    var jit_f: []f32 = undefined;
                    var truth_f: []f32 = undefined;
                    {
                        mlx.engine.enabled = false;
                        const s = mlx.gpuStream();
                        const w_bf = w_bf_hoist;
                        var w_dt = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w_dt);
                        try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));
                        var triple = mlx.mlx_vector_array_new();
                        defer _ = mlx.mlx_vector_array_free(triple);
                        try mlx.check(mlx.mlx_quantize(&triple, w_dt, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
                        var w = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w);
                        var sc = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sc);
                        var bi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(bi);
                        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
                        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
                        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

                        const x_bf = x_bf_hoist;
                        var x = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x);
                        try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                        var x2 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x2);
                        try mlx.check(mlx.mlx_reshape(&x2, x, &.{ m, k }, 2, s));
                        const xq_ref = try quantizeActivationRefF32(s, x2, k, gs);
                        defer _ = mlx.mlx_array_free(xq_ref);
                        const truth = try fp32AffineRef(s, xq_ref, w, sc, bi, bits, gs);
                        defer _ = mlx.mlx_array_free(truth);

                        const got = (try matmul(s, x, w, sc, bi, bits, gs)) orelse return error.ExpectedInt8Nax;
                        defer _ = mlx.mlx_array_free(got);
                        // Single GPU sync for both arrays.
                        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ truth, got }, 2);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        truth_f = try test_support.evalToF32(al, truth, @intCast(m * n), s);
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

                        const w_bf = w_bf_hoist;
                        var w_dt = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w_dt);
                        try mlx.check(mlx.mlx_astype(&w_dt, w_bf, dt, s));
                        var triple = mlx.mlx_vector_array_new();
                        defer _ = mlx.mlx_vector_array_free(triple);
                        try mlx.check(mlx.mlx_quantize(&triple, w_dt, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
                        var w = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(w);
                        var sc = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sc);
                        var bi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(bi);
                        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
                        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
                        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

                        const x_bf = x_bf_hoist;
                        var x = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x);
                        try mlx.check(mlx.mlx_astype(&x, x_bf, dt, s));

                        const got_eng = (try matmul(s, x, w, sc, bi, bits, gs)) orelse return error.ExpectedInt8Nax;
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
}

test "affine_int8_nax: quant_calls seam and exact groupedScratchBytes boundaries" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const pool = @import("tensor/pool_class.zig").poolBytes;
    const s = mlx.gpuStream();

    // 1. Exact groupedScratchBytes arithmetic & boundary deltas (both GS=64 and GS=128).
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(0, 2560, 512));
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(1024, 32, 512));
    try testing.expectEqual(@as(u64, 0), groupedScratchBytes(1024, 2560, 0));
    try testing.expectEqual(@as(u64, 0), scratchBytesForGroup(1024, 64, 128));
    try testing.expect(scratchBytesForGroup(1024, 2560, 128) < scratchBytesForGroup(1024, 2560, 64));

    // sorted_rows = 10240 (% 64 == 0 -> dense rpad=10240, grouped rpad=10304): exact +1,179,648 byte delta excluding offsets.
    const dense_10240 = scratchBytes(10240, 2560);
    const grouped_10240 = groupedScratchBytes(10240, 2560, 512);
    const offsets_512 = pool(512 * 4);
    try testing.expectEqual(@as(u64, 1_179_648), (grouped_10240 - offsets_512) - dense_10240);

    // sorted_rows % 64 == 48 (8176) fits in the same 64-row block as dense (rpad=8192); 49..63 (8186) spills to 8256 and crosses the 1280-page pool step.
    try testing.expectEqual(scratchBytes(8176, 2560), groupedScratchBytes(8176, 2560, 512) - offsets_512);
    try testing.expect(groupedScratchBytes(8186, 2560, 512) - offsets_512 > scratchBytes(8186, 2560));

    // 2. Live check against quantizeRows(s, x, gs, true) actual rpad and array byte sizes for both GS=64 and GS=128.
    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]c_int{ 8240, 8250 }) |rows| {
            const k: c_int = 2560;
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &.{ rows, 1, k }, 3, .bfloat16, s));

            const q_before = quant_calls;
            const qa = (try quantizeRows(s, x, gs, true)) orelse return error.ExpectedQuant;
            defer qa.deinit();
            try testing.expectEqual(q_before + 1, quant_calls);
            try testing.expectEqual(gs, qa.group_size);

            const expected_rpad: c_int = if (rows == 8240) 8256 else 8320;
            try testing.expectEqual(expected_rpad, qa.rpad);

            const xq_bytes = mlx.mlx_array_size(qa.xq) * mlx.mlx_array_itemsize(qa.xq);
            const xs_bytes = mlx.mlx_array_size(qa.xs) * mlx.mlx_array_itemsize(qa.xs);
            try testing.expectEqual(@as(usize, @intCast(expected_rpad)) * @as(usize, @intCast(k)), xq_bytes);
            try testing.expectEqual(@as(usize, @intCast(expected_rpad)) * 2 * @as(usize, @intCast(@divExact(k, @as(c_int, @intCast(gs))))) * 4, xs_bytes);
            try testing.expectEqual(@as(u64, pool(xq_bytes) + pool(xs_bytes)), groupedScratchBytesForGroup(@intCast(rows), @intCast(k), 512, gs) - offsets_512);
        }
    }

    // 3. quant_calls counts 1 quantization per gatherPairMatmul and 0 on ineligible fallback.
    {
        var prng = std.Random.DefaultPrng.init(0xC411);
        const rnd = prng.random();
        const experts: c_int = 4;
        const rows: c_int = 128;
        const k: c_int = 128;
        const n: c_int = 64;
        var inds: [rows]u32 = undefined;
        for (&inds, 0..) |*id, i| id.* = @intCast(i / 32);
        const rhs = mlx.mlx_array_new_data(&inds, &.{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(rhs);

        const w_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const q64 = try quantizeAffineWeight(s, w_bf, .bfloat16, 64, 4);
        defer freeTriple(q64);
        const q128 = try quantizeAffineWeight(s, w_bf, .bfloat16, 128, 4);
        defer freeTriple(q128);

        const x = try test_support.attn256RandBf16Scaled(rnd, &.{ rows, 1, k }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);

        const q_before_pair = quant_calls;
        var pair_outs: [2]mlx.mlx_array = undefined;
        try testing.expect(try gatherPairMatmul(s, x, .{}, rhs, q64[0], q64[1], q64[2], 4, 64, q64[0], q64[1], q64[2], 4, 64, true, &pair_outs));
        _ = mlx.mlx_array_free(pair_outs[0]);
        _ = mlx.mlx_array_free(pair_outs[1]);
        try testing.expectEqual(q_before_pair + 1, quant_calls);

        // GS=128 pair engages with 1 quantization call too.
        try testing.expect(try gatherPairMatmul(s, x, .{}, rhs, q128[0], q128[1], q128[2], 4, 128, q128[0], q128[1], q128[2], 4, 128, true, &pair_outs));
        _ = mlx.mlx_array_free(pair_outs[0]);
        _ = mlx.mlx_array_free(pair_outs[1]);
        try testing.expectEqual(q_before_pair + 2, quant_calls);

        // Ineligible fallback (bits=3, null sc1, or mismatched gs0 != gs1) must not call quantizeRows.
        const q_before_bad = quant_calls;
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, q64[0], q64[1], q64[2], 4, 64, q64[0], q64[1], q64[2], 3, 64, true, &pair_outs)));
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, q64[0], q64[1], q64[2], 4, 64, q64[0], .{}, q64[2], 4, 64, true, &pair_outs)));
        try testing.expect(!(try gatherPairMatmul(s, x, .{}, rhs, q64[0], q64[1], q64[2], 4, 64, q128[0], q128[1], q128[2], 4, 128, true, &pair_outs)));
        try testing.expect((try gatherMatmul(s, x, q64[0], .{}, q64[2], .{}, rhs, 4, 64, true)) == null);
        try testing.expect((try gatherMatmul(s, .{}, q64[0], q64[1], q64[2], .{}, rhs, 4, 64, true)) == null);
        try testing.expectEqual(q_before_bad, quant_calls);

        // Defensive null returns on matmulQuantized / gatherMatmulQuantized with malformed inputs or mismatched group_size.
        const qa = (try quantizeRows(s, x, 64, true)) orelse return error.ExpectedQuant;
        defer qa.deinit();
        const scalar_w = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(scalar_w);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows, k }, .{}, q64[1], q64[2], 4, 64)) == null);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows, k }, scalar_w, q64[1], q64[2], 4, 64)) == null);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows + 1, k }, q64[0], q64[1], q64[2], 4, 64)) == null);
        try testing.expect((try matmulQuantized(s, qa, &.{ rows, k }, q128[0], q128[1], q128[2], 4, 128)) == null);
        try testing.expect((try gatherMatmulQuantized(s, qa, rhs, q64[0], q64[1], q64[2], 4, 64)) == null); // rhs is uint32 with len=rows, not int32 offsets[E]
        try testing.expect((try gatherMatmulQuantized(s, qa, rhs, q128[0], q128[1], q128[2], 4, 128)) == null);
    }
}

test "affine_int8_nax: warmMlxKernels compiles MLX JIT specs without mutating telemetry or touching Cooler" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was_engine = mlx.engine.enabled;
    defer test_support.restoreEngine(was_engine);

    const eng_before = engaged;
    const gath_before = gather_engaged;
    const q_before = quant_calls;
    const saved_ld = logged_dense;
    const saved_lg = logged_gather;
    logged_dense = false;
    logged_gather = false;
    defer {
        logged_dense = saved_ld;
        logged_gather = saved_lg;
    }

    // 1. MLX stream compiles and executes tiny synthetic specs cleanly with zero telemetry mutation.
    mlx.engine.enabled = false;
    const s_mlx = mlx.gpuStream();
    const specs = [_]WarmSpec{
        .{ .dtype = .bfloat16, .bits = 4, .group_size = 64, .aligned_n = true, .has_dense = true, .has_gather = false },
        .{ .dtype = .bfloat16, .bits = 5, .group_size = 128, .aligned_n = true, .has_dense = true, .has_gather = true },
        .{ .dtype = .bfloat16, .bits = 8, .group_size = 128, .aligned_n = false, .has_dense = true, .has_gather = false },
        .{ .dtype = .float16, .bits = 6, .group_size = 64, .aligned_n = true, .has_dense = true, .has_gather = false },
    };
    try warmMlxKernels(s_mlx, &specs);
    try testing.expectEqual(eng_before, engaged);
    try testing.expectEqual(gath_before, gather_engaged);
    try testing.expectEqual(q_before, quant_calls);
    try testing.expect(!logged_dense and !logged_gather);

    // 2. warmMlxKernelsForConfig warms recorded profile masks on MLX stream, and is a no-op when disabled or on Cooler.
    var cfg = @import("model.zig").ModelConfig{};
    cfg.quant_mode = .affine;
    cfg.quant_bits = 8;
    cfg.quant_group_size = 128;
    cfg.affine_prefill.recordDenseSpec(false, 8, 128, true);
    cfg.affine_prefill.recordGatherSpec(false, 4, 128, true);
    try warmMlxKernelsForConfig(s_mlx, &cfg);
    try testing.expectEqual(eng_before, engaged);
    try testing.expectEqual(gath_before, gather_engaged);
    try testing.expectEqual(q_before, quant_calls);

    {
        const prev = override;
        override = false;
        defer override = prev;
        try warmMlxKernelsForConfig(s_mlx, &cfg);
    }

    mlx.engine.enabled = true;
    mlx.engine.gatePool(.open);
    const s_eng = mlx.engine.stream();
    const scope = mlx.engine.enter(s_eng);
    defer scope.end();
    try warmMlxKernelsForConfig(s_eng, &cfg);
    try testing.expectEqual(eng_before, engaged);
    try testing.expectEqual(gath_before, gather_engaged);
    try testing.expectEqual(q_before, quant_calls);
}

fn swigluRef(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array, clamp_limit: ?f32) !mlx.mlx_array {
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

test "affine_int8_nax: fused SwiGLU -> int8 (unclamped + clamped) parity across bf16/f16, gs=64/128, dense & grouped" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x51A8);
    const rnd = prng.random();

    const m: c_int = 259;
    const k: c_int = 512;
    const n: c_int = 530;
    const g_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 4.0, s);
    defer _ = mlx.mlx_array_free(g_raw);
    const u_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 4.0, s);
    defer _ = mlx.mlx_array_free(u_raw);
    const w_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 0.25, s);
    defer _ = mlx.mlx_array_free(w_raw);

    const experts: c_int = 4;
    const total_rows: c_int = 256;
    const k_moe: c_int = 256;
    const n_moe: c_int = 512;
    const g3_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ total_rows, 1, k_moe }, 3.0, s);
    defer _ = mlx.mlx_array_free(g3_raw);
    const u3_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ total_rows, 1, k_moe }, 3.0, s);
    defer _ = mlx.mlx_array_free(u3_raw);
    const w3_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ experts, n_moe, k_moe }, 0.25, s);
    defer _ = mlx.mlx_array_free(w3_raw);

    var inds_host: [256]u32 = undefined;
    for (&inds_host, 0..) |*v, i| v.* = @intCast(i / 64);
    const rhs_idx = mlx.mlx_array_new_data(&inds_host, &[_]c_int{total_rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rhs_idx);
    const offsets = try gatherOffsets(s, rhs_idx, total_rows, experts);
    defer _ = mlx.mlx_array_free(offsets);

    var pairs: [12]RelL2Pair = undefined;
    var n_pairs: usize = 0;
    defer for (pairs[0..n_pairs]) |p| {
        _ = mlx.mlx_array_free(p.got);
        _ = mlx.mlx_array_free(p.ref);
    };

    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g);
        var u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u);
        try mlx.check(mlx.mlx_astype(&g, g_raw, dt, s));
        try mlx.check(mlx.mlx_astype(&u, u_raw, dt, s));

        var g3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g3);
        var up3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up3);
        try mlx.check(mlx.mlx_astype(&g3, g3_raw, dt, s));
        try mlx.check(mlx.mlx_astype(&up3, u3_raw, dt, s));

        const act3_ref = try swigluRef(s, g3, up3, null);
        defer _ = mlx.mlx_array_free(act3_ref);

        for ([_]u32{ 64, 128 }) |gs| {
            const qw = try quantizeAffineWeight(s, w_raw, dt, gs, 4);
            defer freeTriple(qw);
            for ([_]?f32{ null, 10.0 }) |clamp_lim| {
                // Unfused baseline: SwiGLU BF16/F16 -> quantizeRows -> matmulQuantized.
                const act_ref = try swigluRef(s, g, u, clamp_lim);
                defer _ = mlx.mlx_array_free(act_ref);
                const qa_ref = (try quantizeRows(s, act_ref, gs, false)).?;
                defer qa_ref.deinit();
                const y_unfused = (try matmulQuantized(s, qa_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                errdefer _ = mlx.mlx_array_free(y_unfused);

                // Fused: quantizeSwigluRows -> qmatmulPreQuant (zero standalone quantizeRows).
                const q_before = quant_calls;
                const sw_before = fused_swiglu_quant_calls;
                const qa_fused = (try quantizeSwigluRows(s, g, u, gs, false, clamp_lim)).?;
                defer qa_fused.deinit();
                try testing.expectEqual(q_before, quant_calls);
                try testing.expectEqual(sw_before + 1, fused_swiglu_quant_calls);
                const y_fused = (try qmatmulPreQuant(s, qa_fused, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                errdefer _ = mlx.mlx_array_free(y_fused);

                pairs[n_pairs] = .{ .got = y_fused, .ref = y_unfused, .limit = 0.0, .exact_zero = true };
                n_pairs += 1;
            }

            // Grouped sorted MoE: quantizeSwigluRows(grouped_pad=true) -> gatherQmmPreQuant.
            const qw3 = try quantizeAffineWeight(s, w3_raw, dt, gs, 6);
            defer freeTriple(qw3);
            try testing.expect(canGatherQuantized(@intCast(total_rows), experts, k_moe, dt, qw3[0], qw3[1], qw3[2], 6, gs, true));

            const y3_unfused = (try gatherMatmul(s, act3_ref, qw3[0], qw3[1], qw3[2], .{}, rhs_idx, 6, gs, true)).?;
            errdefer _ = mlx.mlx_array_free(y3_unfused);

            const qa3 = (try quantizeSwigluRows(s, g3, up3, gs, true, null)).?;
            defer qa3.deinit();
            const y3_fused = (try gatherQmmPreQuant(s, qa3, offsets, qw3[0], qw3[1], qw3[2], 6, gs)).?;
            errdefer _ = mlx.mlx_array_free(y3_fused);

            pairs[n_pairs] = .{ .got = y3_fused, .ref = y3_unfused, .limit = 1e-3 };
            n_pairs += 1;
        }
    }
    try expectRelL2Batch(s, pairs[0..n_pairs]);
}

test "affine_int8_nax: fused RMSNorm and Add+RMSNorm -> int8 parity across single-pass and multi-pass K" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7410);
    const rnd = prng.random();
    const eps: f32 = 1e-6;

    // K=1536 (single-pass), K=6144 (multi-pass > 512*8=4096).
    for ([_]c_int{ 1536, 6144 }) |k| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            for ([_]u32{ 64, 128 }) |gs| {
                const m: c_int = 259;
                const n: c_int = 512;
                const a_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.5, s);
                defer _ = mlx.mlx_array_free(a_bf);
                const b_bf = try test_support.attn256RandBf16Scaled(rnd, &.{ 1, m, k }, 1.5, s);
                defer _ = mlx.mlx_array_free(b_bf);
                const nw_bf = try test_support.attn256RandBf16Scaled(rnd, &.{k}, 1.0, s);
                defer _ = mlx.mlx_array_free(nw_bf);
                var a = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(a);
                var b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b);
                var nw = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nw);
                try mlx.check(mlx.mlx_astype(&a, a_bf, dt, s));
                try mlx.check(mlx.mlx_astype(&b, b_bf, dt, s));
                try mlx.check(mlx.mlx_astype(&nw, nw_bf, dt, s));

                const w_raw = try test_support.attn256RandBf16Scaled(rnd, &.{ n, k }, 0.25, s);
                defer _ = mlx.mlx_array_free(w_raw);
                const qw = try quantizeAffineWeight(s, w_raw, dt, gs, 4);
                defer freeTriple(qw);

                // 1. RMSNorm -> int8 vs unfused rms_norm -> quantizeRows -> matmulQuantized.
                var normed_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(normed_ref);
                try mlx.check(mlx.mlx_fast_rms_norm(&normed_ref, a, nw, eps, s));
                const qa_ref = (try quantizeRows(s, normed_ref, gs, false)).?;
                defer qa_ref.deinit();
                const y_ref = (try matmulQuantized(s, qa_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                defer _ = mlx.mlx_array_free(y_ref);

                const rn_before = fused_rmsnorm_quant_calls;
                const qa_rn = (try quantizeRmsNormRows(s, a, nw, eps, gs, false)).?;
                defer qa_rn.deinit();
                try testing.expectEqual(rn_before + 1, fused_rmsnorm_quant_calls);
                const y_rn = (try qmatmulPreQuant(s, qa_rn, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                defer _ = mlx.mlx_array_free(y_rn);
                try testing.expect((try relL2Err(al, s, y_rn, y_ref)) < 1e-3);

                // 2. Add + RMSNorm -> (sum, int8): sum bit-exact to a + b, GEMM matches unfused.
                var sum_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sum_ref);
                try mlx.check(mlx.mlx_add(&sum_ref, a, b, s));
                var an_ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(an_ref);
                try mlx.check(mlx.mlx_fast_rms_norm(&an_ref, sum_ref, nw, eps, s));
                const qa_an_ref = (try quantizeRows(s, an_ref, gs, false)).?;
                defer qa_an_ref.deinit();
                const y_an_ref = (try matmulQuantized(s, qa_an_ref, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                defer _ = mlx.mlx_array_free(y_an_ref);

                const ar = (try quantizeAddRmsNormRows(s, a, b, nw, eps, gs, false)).?;
                defer ar.deinit();
                var sum_eq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sum_eq);
                try mlx.check(mlx.mlx_array_equal(&sum_eq, ar.sum, sum_ref, false, s));
                var sum_same = false;
                try mlx.check(mlx.mlx_array_item_bool(&sum_same, sum_eq));
                try testing.expect(sum_same);

                const y_an = (try qmatmulPreQuant(s, ar.qa, &.{ 1, m, k }, qw[0], qw[1], qw[2], 4, gs)).?;
                defer _ = mlx.mlx_array_free(y_an);
                try testing.expect((try relL2Err(al, s, y_an, y_an_ref)) < 1e-3);
            }
        }
    }
}

test "affine_int8_nax: fused producer edge cases (zero, tiny_grp subnormal, NaN, +/-Inf)" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const al = testing.allocator;

    const rows: c_int = 6;
    const k: c_int = 128;
    var g_bits: [rows * k]u16 = @splat(0);
    var u_bits: [rows * k]u16 = @splat(0x3f80); // 1.0 bf16
    // Row 0: all zeros
    // Row 1: normal tiny bf16 (0x0200 ~ 4.7e-37, < 0x0E00, avoids Apple GPU subnormal FTZ) -> tiny_grp negative scale
    for (0..k) |c| g_bits[1 * k + c] = 0x0200;
    // Row 2: normal 2.0
    for (0..k) |c| g_bits[2 * k + c] = 0x4000;
    // Row 3: +Inf gate
    for (0..k) |c| g_bits[3 * k + c] = 0x7f80;
    // Row 4: -Inf gate -> silu(-inf) = NaN
    for (0..k) |c| g_bits[4 * k + c] = 0xff80;
    // Row 5: NaN gate
    for (0..k) |c| g_bits[5 * k + c] = 0x7fc0;

    const g = mlx.mlx_array_new_data(&g_bits, &[_]c_int{ rows, k }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(g);
    const u = mlx.mlx_array_new_data(&u_bits, &[_]c_int{ rows, k }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(u);

    for ([_]u32{ 64, 128 }) |gs| {
        const kg: usize = @intCast(@divExact(k, @as(c_int, @intCast(gs))));
        // Unclamped SwiGLU -> int8
        const qa = (try quantizeSwigluRows(s, g, u, gs, false, null)).?;
        defer qa.deinit();
        const xs_f = try test_support.evalToF32(al, qa.xs, @intCast(qa.rpad * @as(c_int, @intCast(2 * kg))), s);
        defer al.free(xs_f);
        try testing.expectEqual(@as(f32, 0.0), xs_f[0 * 2 * kg]); // zero row
        try testing.expect(xs_f[1 * 2 * kg] < 0.0 and std.math.isFinite(xs_f[1 * 2 * kg])); // tiny_grp negative scale
        try testing.expect(xs_f[2 * 2 * kg] > 0.0 and std.math.isFinite(xs_f[2 * 2 * kg])); // normal row
        try testing.expect(std.math.isPositiveInf(xs_f[3 * 2 * kg])); // +Inf row
        try testing.expect(std.math.isNan(xs_f[4 * 2 * kg])); // -Inf -> NaN
        try testing.expect(std.math.isNan(xs_f[5 * 2 * kg])); // NaN -> NaN

        // Clamped SwiGLU (limit=10.0) clamps +Inf row 3 to finite!
        const qac = (try quantizeSwigluRows(s, g, u, gs, false, 10.0)).?;
        defer qac.deinit();
        const xsc_f = try test_support.evalToF32(al, qac.xs, @intCast(qac.rpad * @as(c_int, @intCast(2 * kg))), s);
        defer al.free(xsc_f);
        try testing.expect(xsc_f[3 * 2 * kg] > 0.0 and std.math.isFinite(xsc_f[3 * 2 * kg]));
        try testing.expect(std.math.isNan(xsc_f[4 * 2 * kg]));
        try testing.expect(std.math.isNan(xsc_f[5 * 2 * kg]));

        // RMSNorm -> int8 edge cases: zero, tiny_grp, normal, +Inf -> NaN, NaN -> NaN.
        const nw = mlx.mlx_array_new_data(&u_bits, &[_]c_int{k}, 1, .bfloat16);
        defer _ = mlx.mlx_array_free(nw);
        const qrn = (try quantizeRmsNormRows(s, g, nw, 1e-6, gs, false)).?;
        defer qrn.deinit();
        const xsr_f = try test_support.evalToF32(al, qrn.xs, @intCast(qrn.rpad * @as(c_int, @intCast(2 * kg))), s);
        defer al.free(xsr_f);
        try testing.expectEqual(@as(f32, 0.0), xsr_f[0 * 2 * kg]);
        try testing.expect(xsr_f[1 * 2 * kg] < 0.0 and std.math.isFinite(xsr_f[1 * 2 * kg]));
        try testing.expect(xsr_f[2 * 2 * kg] > 0.0 and std.math.isFinite(xsr_f[2 * 2 * kg]));
        try testing.expect(std.math.isNan(xsr_f[3 * 2 * kg]));
        try testing.expect(std.math.isNan(xsr_f[5 * 2 * kg]));
    }
}

test "affine_int8_nax: swigluSigTable refuses active arena miss without double-free or capture" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const side_cache = @import("sushi_exl3").side_cache;
    const was = mlx.engine.enabled;
    mlx.engine.enable();
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    side_cache.dropAll(1);
    const dr0 = core.double_releases;
    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try expectError(error.CacheFillDry, swigluSigTable(s, .bfloat16, testing.allocator));
        try testing.expect(!swigluSigTableCached(1, .bfloat16));
        try core.endNarrow();
    }
    try testing.expectEqual(dr0, core.double_releases);
}

test "affine_int8_nax: proof-anchored 8-bit XOR centering, affine correction, and GS=128 int32 bounds" {
    // Anchors `proof/nax-i8/NaxInt32Bounds.lean`: `affine_byte`, `affine_correction`, `affine_gs128`, `partial_exact_f32`.
    for (0..256) |raw_u| {
        const b: u8 = @intCast(raw_u);
        const centered: i8 = @bitCast(b ^ 0x80);
        try testing.expectEqual(@as(i16, @intCast(raw_u)) - 128, @as(i16, centered));
    }
    // 4/5/6-bit SWAR centering `(b + bias) ^ 0x80` endpoints (zero inter-lane carry).
    inline for (.{
        .{ .bits = 4, .bias = @as(u8, 0x78), .off = @as(i16, 8) },
        .{ .bits = 5, .bias = @as(u8, 0x70), .off = @as(i16, 16) },
        .{ .bits = 6, .bias = @as(u8, 0x60), .off = @as(i16, 32) },
    }) |spec| {
        const max_q: u8 = (@as(u8, 1) << spec.bits) - 1;
        for ([_]u8{ 0, @intCast(spec.off), max_q }) |q| {
            const centered: i8 = @bitCast((q +% spec.bias) ^ 0x80);
            try testing.expectEqual(@as(i16, q) - spec.off, @as(i16, centered));
        }
    }
    // Exact offset+bias correction identity and GS=128 mixed bound (x in [-127, 127], w in [-128, 127]).
    for ([_]i64{ -127, 0, 127 }) |x| {
        for ([_]i64{ 0, 128, 255 }) |raw| {
            const off: i64 = 128;
            const s: i64 = 7;
            const bias: i64 = -13;
            try testing.expectEqual(x * (raw * s + bias), x * (raw - off) * s + x * (off * s + bias));
        }
    }
    const max_gs128_mixed: i64 = 128 * 127 * 128;
    try testing.expectEqual(@as(i64, 2_080_768), max_gs128_mixed);
    try testing.expect(max_gs128_mixed < (1 << 24));
    try testing.expect(max_gs128_mixed <= std.math.maxInt(i32));
}
