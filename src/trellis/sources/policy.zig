//! Unified EXL3 MoE, shared-expert, and dense-rows dispatch policy core (pure, MLX-free, host-testable).
//!
//! Every ragged/uniform decode, verify, prefill-routing, shared-expert, and dense-rows arm decision
//! lives here as a single source of truth, parameterized strictly by tensor geometry, `SharedMode`,
//! row/slot counts, `device.Profile`, and explicit test/bench overrides — zero architecture names.
const std = @import("std");
const device = @import("sushi_device");

/// Maximum rows routed to the decode GEMV chain before switching to the prefill GEMM arm.
pub const DECODE_ROWS_MAX: usize = 16;
/// Maximum rows served by the widened prepared-grouped `g2_2` decode window (`17..32` joined rows on
/// uniform `2048x512` and ragged `2560x640` `.none`); gated-rider / shared-fused chains stay capped
/// at `DECODE_ROWS_MAX`.
pub const PREPARED_GROUPED_ROWS_MAX: c_int = 32;
/// Maximum rows a single SIMD multi-row dense projection serves.
pub const PROJECT_ROWS_MAX: c_int = 8;
/// Maximum rows a single legacy BF16 NAX 16-row MMA tile serves (`ROWS_NAX_SOURCE`).
pub const ROWS_NAX_BF16_MAX: c_int = 16;
/// Maximum rows a single SIMD `simdgroup_matrix<half,8,8>` multi-row launch serves (`ROWS_SMAT_SOURCE`).
pub const ROWS_SMAT_MAX: c_int = ROWS_NAX_BF16_MAX;
/// Maximum joined decode rows served on NAX hardware (`1..16` BF16 NAX tile, `17..32` INT8 NAX row-32 or 2x16 BF16
/// fallback, `33..64` as 2-4 chunks of the same arms; mlx-serve #1673 64-slot port). Non-NAX keeps `ROWS_SMAT_MAX`.
pub const NAX_ROWS_MAX: c_int = 64;
/// Maximum joined verify rows served on NAX hardware via sorted MoE + dense GEMM (`32x6 = 192`).
pub const NAX_WIDE_JOINED_MAX: c_int = 192;
/// Minimum rows for redirecting narrow ragged MoE decode onto the sorted BF16 NAX GEMM arm
/// (strictly above `PROJECT_ROWS_MAX` so `1..8`-row BF16 verify blocks keep SIMD decode exactness).
pub const ROUTED_NAX_MIN_ROWS: c_int = PROJECT_ROWS_MAX + 1;
/// Minimum flat slots (`rows * topk`) where sorted BF16 NAX beats `group = 2` SIMD decode on matrix-unit GPUs.
pub const ROUTED_NAX_MIN_SLOTS: c_int = 96;
/// Minimum rows for redirecting narrow ragged MoE decode onto the sorted `BM=16` INT8 NAX arm
/// (strictly above 4 rows so `M = 1..4` decode / MTP-3 keep FP GEMV with zero regression).
pub const ROUTED_NAX_I8_MIN_ROWS: c_int = 5;
/// Minimum flat slots (`rows * topk`) where sorted `BM=16` INT8 NAX beats FP GEMV on matrix-unit GPUs
/// (covers DSv4.1 `M=5..8, topk=8` and `M=7..8, topk=6`; small-E MoE also qualifies at `nslots >= 4 * experts`).
pub const ROUTED_NAX_I8_MIN_SLOTS: c_int = 40;

/// Routed MoE INT8 NAX kernel schedule selected by per-expert token count `M_expert` and silicon class.
pub const MoeI8Schedule = enum {
    /// Register-direct `BM=16, BN=128` (`16x32x32`, 4 SGs, 0 B TG): `M_expert <= 16` & sparse verify.
    bm16_bn128,
    /// Register-direct `BM=32, BN=64` (`32x16x32`, 4 SGs, 0 B TG): `M_expert in [17..24]` (non-Ultra).
    bm32_bn64,
    /// 4-SG (`128`t) pair-major `BM=64, BN=64`: wide 64-core M5 Ultra (`Class.d`) prefill where 8-SG (`256`t)
    /// and `BM=16 BN=128` regress prefill throughput by `-16.5%` on real DSv4.1 prompts.
    bm64_bn64_4sg,
    /// Double-buffered `8-SG 64x64` (`16x32x32`, 8 SGs = 256t, 16 KB TG): `M_expert > 24` on M5 Max (`Class.s`).
    bm64_bn64_8sg,
    /// Fallback `BM=64, BN=32` (`16x32x32`, 4 SGs, 8 KB TG) when `out_dim` is not a multiple of 64 (or `.pack` on `Class.d`).
    bm64_bn32,
};

/// Selects the routed MoE INT8 NAX schedule strictly monotonically from `(rows, experts, topk)` for `class`:
/// - `Class.d` (M5 Ultra, 64-core GPU): `nslots <= 16 * experts` (and `rows <= 16`) -> `.bm16_bn128`
///   (`+10.8%..+14.1%` on `rows/expert <= 16`); heavy prefill `> 16 * experts` -> `.bm64_bn64_4sg`
///   (`.tile_major`) or `.bm64_bn32` (`.pack`), preserving M5 Ultra `5.36–5.62k tok/s` prefill without BM32 dips.
/// - Non-`Class.d` (e.g. M5 Max `Class.s`): 3-tier M-schedule (`<=16 -> .bm16_bn128`, `17..24 -> .bm32_bn64`,
///   `>24 -> .bm64_bn64_8sg`).
pub fn moeI8ScheduleFor(rows: c_int, experts: u32, topk: c_int, tile_major: bool, class: device.Class) MoeI8Schedule {
    if (rows <= 0 or experts == 0 or topk <= 0) return .bm64_bn32;
    if (rows <= @as(c_int, @intCast(DECODE_ROWS_MAX))) return .bm16_bn128;
    const nslots: i64 = @as(i64, rows) * @as(i64, topk);
    const exp: i64 = experts;
    if (nslots <= 16 * exp) return .bm16_bn128;
    if (class == .d) return if (tile_major) .bm64_bn64_4sg else .bm64_bn32;
    if (nslots <= 24 * exp) return .bm32_bn64;
    return .bm64_bn64_8sg;
}

pub fn gemmWindowsFirst(in_dim: c_int, out_dim: c_int, nwin: c_int, win: c_int, min_rows: c_int, class: device.Class) bool {
    // A 64-row activation tile spans 96 KiB at width 1536 and feeds 24 adjacent BN64 groups.
    const square = class == .d and win == 64 and in_dim == 1536 and out_dim == in_dim;
    return (out_dim >= in_dim and !square) or @as(i64, nwin) * win < min_rows;
}

/// Default non-Ultra (`Class.s` / M5 Max) 3-tier schedule helper.
pub fn moeI8Schedule(rows: c_int, experts: u32, topk: c_int, tile_major: bool) MoeI8Schedule {
    return moeI8ScheduleFor(rows, experts, topk, tile_major, .s);
}

/// Whether sparse `M_expert <= 16` (`nslots <= 16 * experts`) PAIR1 prefill on `Class.d` should
/// run lossless F16 `16x32x32` `KPAR=8/4` (`GEMM_NAX_KPAR_TM_SOURCE`) instead of routed INT8.
pub fn preferM16F16Kpar(class: device.Class, is_pair1: bool, tile_major: bool, rows: c_int, experts: u32, topk: c_int, force: ?bool) bool {
    if (!tile_major or rows <= 0 or experts == 0 or topk <= 0) return false;
    if (force) |v| return v;
    if (class != .d or !is_pair1) return false;
    return @as(i64, rows) * @as(i64, topk) <= 16 * @as(i64, experts);
}

/// Whether routed INT8 prefill runs for a ragged MoE bank on `class`. `Class.s` keeps lossless F16/bf16
/// sorted GEMM on pair-major `tile_major` banks and below `32 * experts` slots (`nslots >= 32 * E` engages
/// INT8, 32 tokens/expert); other classes keep their existing selection. Explicit `force`
/// (`SUSHI_TRELLIS_INT8_MOE` / test seam) wins when set.
pub fn routedInt8PrefillOn(class: device.Class, tile_major: bool, rows: c_int, experts: u32, topk: c_int, force: ?bool) bool {
    if (rows <= 0 or experts == 0 or topk <= 0) return false;
    if (force) |v| return v;
    if (class != .s) return true;
    if (tile_major) return false;
    return @as(i64, rows) * @as(i64, topk) >= 32 * @as(i64, experts);
}

/// Boundary prefill row widths `{ floor - 1, floor }` strictly below `max_rows` (`0` when unused)
/// whenever `max_rows` crosses `Class.s` pack-order's `32 * experts` routed INT8 gate:
/// - `floor - 1`: widest lossless F16/bf16 prefill width below the gate (sizes D97 arenas and admission
///   bills for the larger F16 activation scratch, and warms F16 `grid_yx` transitions).
/// - `floor = ceil(32 * experts / topk)`: narrowest INT8 `.bm64_bn64_8sg` width at the gate (warms
///   `grid_yx = true` / `WIN = 65600` when `max_rows` only hits `grid_yx = false` / `WIN = 64`).
/// Returns `{ 0, 0 }` outside `Class.s` pack-order, under an explicit `force`, or when `max_rows < floor`.
pub fn routedInt8GateWarmRowsFor(max_rows: usize, experts: u32, topk: c_int, class: device.Class, tile_major: bool, force: ?bool) [2]usize {
    if (class != .s or tile_major or force != null or max_rows <= DECODE_ROWS_MAX + 1 or experts == 0 or topk <= 0) return .{ 0, 0 };
    const k: u64 = @intCast(topk);
    const e: u64 = experts;
    const floor: u64 = (32 * e + k - 1) / k;
    if (max_rows < floor) return .{ 0, 0 };
    const lo: usize = if (floor > DECODE_ROWS_MAX + 1 and floor - 1 < max_rows) @intCast(floor - 1) else 0;
    const hi: usize = if (floor > DECODE_ROWS_MAX and floor < max_rows) @intCast(floor) else 0;
    return .{ lo, hi };
}

/// Representative mid-tier `rows` width in `[17 .. max_rows - 1]` that exercises `.bm32_bn64`
/// whenever `max_rows` crosses past `.bm32_bn64` into `.bm64_bn64_8sg` on `class`.
/// Returns `0` on `Class.d` (which skips `.bm32_bn64`) or when `max_rows` does not enter `.bm64_bn64_8sg`.
pub fn moeI8Bm32WarmRowsFor(max_rows: usize, experts: u32, topk: c_int, class: device.Class) usize {
    if (class == .d) return 0;
    return moeI8Bm32WarmRows(max_rows, experts, topk);
}

pub fn moeI8Bm32WarmRows(max_rows: usize, experts: u32, topk: c_int) usize {
    if (max_rows <= 17 or experts == 0 or topk <= 0) return 0;
    const max_c: c_int = @intCast(@min(max_rows, std.math.maxInt(c_int)));
    if (moeI8Schedule(max_c, experts, topk, true) != .bm64_bn64_8sg) return 0;
    const k: u64 = @intCast(topk);
    const e: u64 = experts;
    const lo: u64 = @max(@as(u64, 17), (16 * e) / k + 1);
    const hi: u64 = (24 * e) / k;
    if (lo > hi or lo >= max_rows) return 0;
    return @intCast(lo);
}

/// Boundary prefill row widths `{ cut, cut + 1 }` on either side of `Class.d`'s `16 * experts`
/// schedule crossover (`0` when unused) whenever `max_rows` crosses from `.bm16_bn128` into
/// `.bm64_bn64_4sg` / `.bm64_bn32`:
/// - `cut = (16 * experts) / topk`: widest `.bm16_bn128` width (covers `grid_yx = false` / `WIN = 64`
///   on large-E banks such as 512-expert Qwen4 when `nwin * 64 >= 32768`).
/// - `cut + 1`: narrowest `.bm64_bn64_4sg` / `.bm64_bn32` width (covers `grid_yx = true` / `WIN = 65600`
///   on narrowing gate/up projections when `beside`/`wide_chunk` only hit `grid_yx = false` / `WIN = 64`).
pub fn moeI8CutoverWarmRowsFor(max_rows: usize, experts: u32, topk: c_int, class: device.Class) [2]usize {
    if (class != .d or max_rows <= DECODE_ROWS_MAX + 1 or experts == 0 or topk <= 0) return .{ 0, 0 };
    const max_c: c_int = @intCast(@min(max_rows, std.math.maxInt(c_int)));
    if (moeI8ScheduleFor(max_c, experts, topk, true, .d) != .bm64_bn64_4sg) return .{ 0, 0 };
    const k: u64 = @intCast(topk);
    const e: u64 = experts;
    const cut: u64 = (16 * e) / k;
    const lo: usize = if (cut > DECODE_ROWS_MAX and cut < max_rows) @intCast(cut) else 0;
    const hi: usize = if (cut + 1 > DECODE_ROWS_MAX and cut + 1 < max_rows) @intCast(cut + 1) else 0;
    return .{ lo, hi };
}
/// Maximum rows served by the gated shared-expert rider chain.
pub const GATED_FOLD_MAX_ROWS: c_int = ROWS_NAX_BF16_MAX;
/// Maximum top-k per row held by the finish-reduce threadgroup (one simdgroup per slot).
pub const REDUCE_MAX_TOPK: c_int = 32;
/// Default member bucket for expert-grouped multi-row decode (pairs keep two output tiles per TG).
pub const DECODE_GROUP_MEMBERS: c_int = 2;
/// Maximum flat slots covered by one-ballot-per-32-slots grouped decode kernels.
pub const DECODE_GROUP_MAX_SLOTS: c_int = 512;
/// Member capacities built for grouped decode kernels; buckets > 2 drop to one output tile per TG.
pub const GROUP_BUCKETS = [_]c_int{ 2, 4, 8, 16 };
/// Allowed simdgroup counts (`NSG` function constant) for wide-SG prepared decode kernels.
pub const DECODE_NSG_CHOICES = [_]u32{ 4, 6, 8, 16 };
/// Maximum `2 * (in_dim / nsplit)` half elements held by the self-preparing pair GEMV threadgroup buffer.
pub const PAIR_PREPARED_CAP: u32 = 7680;
/// Maximum experts served by the single-threadgroup GPU window-table builder.
pub const GPU_WINDOW_MAX_EXPERTS: c_int = 512;
/// Threadgroup staging byte budget for dense multi-row projections (`project_rows`).
pub const ROWS_TG_BYTES: c_int = 8192;

/// How a layer's shared expert (if any) rides the routed EXL3 decode launches.
pub const SharedMode = enum {
    /// Standalone routed MoE decode (no shared expert fused into routed pair/down launches).
    none,
    /// Ungated trellis shared expert fused alongside the prepared routed stages.
    ungated_fused,
    /// Gated shared expert (affine or trellis) riding the routed pair/down launches.
    gated_rider,
};

/// Geometry and bank capability properties of an EXL3 routed MoE layer.
pub const Geometry = struct {
    hidden: c_int,
    inter: c_int,
    experts: c_int = 0,
    topk: c_int = 0,
    tile_major: bool = false,
    prefill_only: bool = false,
};

/// Preparation schedule selected for a `.gated_rider` ragged decode chain.
pub const GatedFoldMode = enum { fused, down_prep, both_prep, split_down_prep };

/// Routed pair GEMV variant selected for a ragged decode chain.
pub const PairKind = enum { fused, split, prepared };

/// Routed down GEMV variant selected for a ragged decode chain.
pub const DownKind = enum { fused, prepared };

/// How a decode GEMV threadgroup (`FUNNEL`, `OTPT`) reads the bank.
pub const GemvLayout = struct { funnel: bool, tiles: c_int };

/// Explicit test, bench, and runtime-latch overrides (`null` / `false` = follow policy).
pub const Overrides = struct {
    /// Overrides prepared-chain selection on ragged banks.
    prepared: ?bool = null,
    /// Overrides expert-grouping bucket (`0` = ungrouped, `2|4|8|16` = bucket).
    group: ?c_int = null,
    /// Overrides prepared-mid selection on uniform-rate banks.
    prepared_mid: ?bool = null,
    /// Overrides `.gated_rider` preparation mode when dims are multiples of 128.
    gated_fold: ?GatedFoldMode = null,
    /// Forces non-funnel generic window GEMV (`FUNNEL = 0`, `OTPT = 1`).
    funnel_off: bool = false,
    /// Disables expert-grouped decode on uniform-rate banks.
    grouped_off: bool = false,
    /// Forces self-preparing pair GEMV on multi-row prepared uniform banks.
    pair_selfprep: bool = false,
    /// Disables multi-row NAX shared expert.
    shared_nax_off: bool = false,
    /// Disables `9..64`-row sorted NAX routing (preserves one-row SIMD decode sum order).
    routed_nax_off: bool = false,
    /// Runtime NAX compile/launch failure latch.
    gemm_nax_failed: bool = false,
    /// Overrides fused grid ordering (`true` = shared part listed first).
    shared_first: ?bool = null,
    /// Overrides pair K-split count.
    pair_splits: ?u32 = null,
    /// Overrides prepared pair simdgroup count (`4`, `6`, `8`, or `16`).
    pair_sgs: ?u32 = null,
    /// Overrides prepared down simdgroup count (`4`, `6`, `8`, or `16`).
    down_sgs: ?u32 = null,
    /// Disables one-row cooperative GEMV.
    one_row_coop_off: bool = false,
    /// Test/bench override for the SIMD `simdgroup_matrix<half,8,8>` dense-rows arm (`null` = follow policy).
    smat_force: ?bool = null,
};

/// Resolved decode/verify policy for a ragged EXL3 MoE bank.
pub const DecodePolicy = struct {
    /// Whether this `SharedMode` arm is admitted for the bank geometry, funnel state, and row count.
    eligible: bool,
    /// Whether routed stages run prepared (`pair_prepare` + `mid` for `.none`/`.ungated_fused`;
    /// `down_prepared` for `.gated_rider`).
    prepared: bool,
    /// Routed pair GEMV variant (`fused`, `split`, or `prepared`).
    pair_kind: PairKind,
    /// Routed down GEMV variant (`fused` or `prepared`).
    down_kind: DownKind,
    /// Preparation mode for `.gated_rider` (always resolved for inspection).
    gated_mode: GatedFoldMode,
    /// Expert-grouping member bucket (`0` = ungrouped, else `2`, `4`, `8`, or `16`).
    group: c_int,
    /// Pair GEMV `(funnel, tiles)` before group adjustment (`inter / 16` output tiles).
    pair_base_layout: GemvLayout,
    /// Down GEMV `(funnel, tiles)` before group adjustment (`hidden / 16` output tiles).
    down_base_layout: GemvLayout,
    /// Pair GEMV `(funnel, tiles)` after member grouping.
    pair_layout: GemvLayout,
    /// Down GEMV `(funnel, tiles)` after member grouping.
    down_layout: GemvLayout,
    /// H128-aligned K-split count for self-preparing / split / prepared pair kernels.
    pair_nsplit: u32,
    /// Simdgroup count (`NSG`) for prepared pair decode (`4`, `6`, `8`, or `16`; `4` = 128t legacy).
    pair_sgs: u32 = 4,
    /// Simdgroup count (`NSG`) for prepared down decode (`4`, `6`, `8`, or `16`; `4` = 128t legacy).
    down_sgs: u32 = 4,
    /// Whether the multi-row NAX shared expert engages (`.ungated_fused` only).
    shared_nax: bool,
    /// Whether the single-pass `ROWS_SMAT` shared expert engages on non-NAX (`9..16` rows, `.ungated_fused` only).
    shared_smat: bool = false,
    /// K-split count for the NAX or SMAT shared pair projection (`1` when scalar SIMD).
    shared_pair_nsplit: c_int,
    /// K-split count for the NAX or SMAT shared down projection (`1` when scalar SIMD).
    shared_down_nsplit: c_int,
    /// Rows served per threadgroup on the SIMD shared-rows arm (`2`, `3`, or `4`).
    shared_rows_span: c_int,
    /// Whether fused stages place the shared part's threadgroups ahead of the routed part's.
    shared_first: bool,
    /// Whether `9..16`-row (`.ungated_fused`) or `9..64`-row (`.none`) routed decode redirects to the sorted BF16 NAX prefill chain.
    routed_nax_prefill: bool,
    /// Hardware and occupancy eligibility for sorted INT8 NAX, independent of activation precision.
    routed_nax_i8: bool = false,

    /// Decode keeps floating-point activations even when a dense batch fills an INT8 tile.
    /// Only a test/bench override can opt into quantization at decode widths.
    pub fn wantsRoutedI8(self: DecodePolicy, rows: c_int, force: ?bool) bool {
        return self.routed_nax_i8 and (force orelse (rows > DECODE_ROWS_MAX));
    }
};

/// Resolved decode/verify/prefill policy for a uniform-rate EXL3 MoE bank.
pub const UniformDecodePolicy = struct {
    /// Whether prepared-mid (`midSwigluPrep` + `downGemvPreparedMid`) engages.
    prepared_mid: bool,
    /// Whether `pairPrepare` + `pairGemvPrepared` engages (`prepared_mid and rows >= 2 and !pair_selfprep`).
    pair_prepared: bool,
    /// Requested expert-grouping bucket before funnel gating.
    group_ask: c_int,
    /// Effective expert-grouping bucket after funnel gating (`0` when `funnel_off`).
    group: c_int,
    /// Pair GEMV layout after grouping.
    pair_layout: GemvLayout,
    /// Down GEMV layout after grouping.
    down_layout: GemvLayout,
    /// Pair K-split count.
    pair_nsplit: u32,
    /// Whether non-verify `rows > DECODE_ROWS_MAX` routes to the prefill GEMM arm (`root.zig:238`).
    uses_prefill_arm: bool,
    /// Whether GPU window metadata and inverse-indexed finish engage on the prefill arm.
    gpu_window_prefill: bool,
};

/// Per-call launch mode for dense multi-row trellis projections (`project_rows`).
pub const RowsMode = struct {
    /// A row has the same bytes at every width: NAX at 1 row too, except vocab heads where SIMD stays bit-exact.
    exact: bool = false,
    /// Spec-verify wide mode: with `exact` on NAX hardware, serves up to `NAX_ROWS_MAX` rows on the NAX arm.
    wide: bool = false,
    /// Input arrives f32, rounds to bf16 on read, and stores bf16-rounded f32 outputs.
    thru_bf16: bool = false,
    /// Input stays in its dtype (e.g. bf16, widened to f32 in-register on read) and output leaves as exact unrounded `.float32`.
    out_f32: bool = false,
    /// When `exact` is set and `rows > PROJECT_ROWS_MAX`, allows vocab-head shapes onto one NAX launch (`<= 16` rows) or row-32 INT8 NAX (`17..32` rows).
    lm_head_nax: bool = false,
    /// When `exact` is set, routes vocab-head shapes onto the bit-identical BF16 NAX launch across all `1..16` rows.
    lm_head_nax_all: bool = false,
    /// Routes `17..32`-row dense projections through precompiled INT8 NAX (`sushi_trellis_dense_row32_i8`) when eligible instead of `2x16` BF16 chunks.
    i8_row32: bool = false,
};

/// Resolved launch geometry for a dense multi-row trellis projection (`project_rows`).
pub const RowsGeom = struct {
    tgrp: c_int,
    kph: c_int,
    nsplit: c_int,
    chunk: c_int,
    nax: bool = false,
    smat: bool = false,
    unr: c_int = 1,
    r32: bool = false,
    sw: bool = false,
};

/// Maximum rows a single launch with geometry `g` serves without row chunking.
pub fn geomRowsMax(g: RowsGeom) c_int {
    return if (g.nax or g.smat) ROWS_NAX_BF16_MAX else PROJECT_ROWS_MAX;
}

/// Shape-keyed SIMD `simdgroup_matrix<half,8,8>` dense-rows tuning entry (`tgrp == 4`, 128 cols/TG).
/// Shared-expert shapes (`2560 -> 1280`, `640 -> 2560`, `2048 -> 1024`, `512 -> 2048`) stay off this
/// table so `shared_trellis` always receives `kph == 1` and `nsplit >= 2`.
pub const SimdTuned = struct {
    in_dim: c_int,
    out_dim: c_int,
    groups: c_int,
    kph: c_int,
    nsplit: c_int,
};

pub const SIMD_TUNED = [_]SimdTuned{
    // Qwen4-exp (hidden=2560) trunk shapes: kph=1 (128t/TG, zero K-partial barrier, direct store).
    .{ .in_dim = 2560, .out_dim = 16384, .groups = 1, .kph = 1, .nsplit = 5 },
    .{ .in_dim = 2560, .out_dim = 13312, .groups = 1, .kph = 1, .nsplit = 5 },
    .{ .in_dim = 6144, .out_dim = 2560, .groups = 1, .kph = 1, .nsplit = 16 },
    .{ .in_dim = 2560, .out_dim = 640, .groups = 1, .kph = 1, .nsplit = 20 },
    .{ .in_dim = 2560, .out_dim = 248320, .groups = 1, .kph = 1, .nsplit = 1 },
    // Qwen4-MoE (hidden=2048) trunk shapes.
    .{ .in_dim = 2048, .out_dim = 9216, .groups = 1, .kph = 1, .nsplit = 8 },
    .{ .in_dim = 4096, .out_dim = 2048, .groups = 1, .kph = 1, .nsplit = 16 },
    .{ .in_dim = 2048, .out_dim = 12288, .groups = 1, .kph = 1, .nsplit = 4 },
    // 5120-hidden head shapes.
    .{ .in_dim = 5120, .out_dim = 129280, .groups = 1, .kph = 1, .nsplit = 1 },
    .{ .in_dim = 3072, .out_dim = 120832, .groups = 1, .kph = 1, .nsplit = 1 },
};

/// Shape-keyed scalar SIMD (`!nax and !smat`) dense-rows tuning table (`tgrp == 4`, 128 cols/TG, `kph == 2`,
/// 256 threads/TG). Replaces the generic `tgrp=1/2, kph=4` fallback (32/64 cols/TG, `BT=4/2`, heavy split-K
/// counter contention and redundant input prep) on non-NAX Qwen4 and 5120-hidden trunk/head projections
/// while keeping `rows=1..8` bit-identical across widths and leaving shared-expert and unmeasured shapes untouched.
pub const SIMD_SCALAR_TUNED = [_]SimdTuned{
    // Qwen4-MoE (hidden=2048) trunk shapes.
    .{ .in_dim = 2048, .out_dim = 12288, .groups = 1, .kph = 2, .nsplit = 1 },
    .{ .in_dim = 4096, .out_dim = 2048, .groups = 1, .kph = 2, .nsplit = 8 },
    .{ .in_dim = 2048, .out_dim = 9216, .groups = 1, .kph = 2, .nsplit = 4 },
    .{ .in_dim = 2048, .out_dim = 640, .groups = 1, .kph = 2, .nsplit = 16 },
    // Qwen4-exp (hidden=2560) trunk shapes.
    .{ .in_dim = 2560, .out_dim = 16384, .groups = 1, .kph = 2, .nsplit = 5 },
    .{ .in_dim = 2560, .out_dim = 13312, .groups = 1, .kph = 2, .nsplit = 4 },
    .{ .in_dim = 6144, .out_dim = 2560, .groups = 1, .kph = 2, .nsplit = 8 },
    .{ .in_dim = 2560, .out_dim = 640, .groups = 1, .kph = 2, .nsplit = 10 },
    // 5120-hidden trunk & head shapes.
    .{ .in_dim = 5120, .out_dim = 129280, .groups = 1, .kph = 2, .nsplit = 1 },
    .{ .in_dim = 5120, .out_dim = 64640, .groups = 1, .kph = 2, .nsplit = 1 },
    .{ .in_dim = 1280, .out_dim = 32768, .groups = 1, .kph = 2, .nsplit = 1 },
    .{ .in_dim = 1280, .out_dim = 16384, .groups = 1, .kph = 2, .nsplit = 2 },
    .{ .in_dim = 8192, .out_dim = 5120, .groups = 1, .kph = 2, .nsplit = 8 },
    .{ .in_dim = 5120, .out_dim = 1792, .groups = 1, .kph = 2, .nsplit = 10 },
    .{ .in_dim = 5120, .out_dim = 2304, .groups = 1, .kph = 2, .nsplit = 10 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 8, .kph = 2, .nsplit = 4 },
    .{ .in_dim = 1280, .out_dim = 4096, .groups = 1, .kph = 2, .nsplit = 5 },
    .{ .in_dim = 6144, .out_dim = 25600, .groups = 1, .kph = 2, .nsplit = 2 },
};

/// Tuned `(kph, nsplit)` pair for the NAX dense-rows arm.
pub const NaxSplit = struct { kph: c_int, nsplit: c_int };

/// Shape-keyed NAX dense-rows tuning entry.
/// `ultra_k5` (`n == 80`) / `ultra_k6` (`n == 96`) override `(kph, nsplit)` on desktop `Class.d`;
/// `skip_ultra` leaves unmeasured `Class.d` shapes on the fallback heuristic.
pub const NaxTuned = struct {
    in_dim: c_int,
    out_dim: c_int,
    groups: c_int,
    kph: c_int,
    nsplit: c_int,
    ultra_all: ?NaxSplit = null,
    ultra_k5: ?NaxSplit = null,
    ultra_k6: ?NaxSplit = null,
    skip_ultra: bool = false,
};

/// Tuned dense trunk shapes on the NAX arm (`kph` simdgroups share a threadgroup's k range).
/// Shared-expert shapes (`2560 -> 1280`, `640 -> 2560`) stay off this table so `shared_trellis`
/// always receives `kph == 1` and `nsplit >= 2`.
pub const NAX_TUNED = [_]NaxTuned{
    .{ .in_dim = 5120, .out_dim = 1792, .groups = 1, .kph = 4, .nsplit = 5, .ultra_all = .{ .kph = 4, .nsplit = 10 } },
    .{ .in_dim = 1280, .out_dim = 32768, .groups = 1, .kph = 2, .nsplit = 1, .ultra_all = .{ .kph = 2, .nsplit = 2 } },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 8, .kph = 2, .nsplit = 8, .ultra_k5 = .{ .kph = 4, .nsplit = 2 } },
    .{ .in_dim = 8192, .out_dim = 5120, .groups = 1, .kph = 2, .nsplit = 4, .ultra_all = .{ .kph = 4, .nsplit = 8 }, .ultra_k5 = .{ .kph = 1, .nsplit = 8 } },
    .{ .in_dim = 6144, .out_dim = 25600, .groups = 1, .kph = 2, .nsplit = 4, .ultra_k5 = .{ .kph = 2, .nsplit = 4 } },
    .{ .in_dim = 5120, .out_dim = 129280, .groups = 1, .kph = 1, .nsplit = 2, .ultra_k6 = .{ .kph = 2, .nsplit = 1 } },
    .{ .in_dim = 3072, .out_dim = 120832, .groups = 1, .kph = 1, .nsplit = 2, .ultra_k6 = .{ .kph = 1, .nsplit = 1 } },
    // Hy4.1-Flash 3072-hidden dense trunk on M5 Max Class.s (avoids kph=1 nsplit=27..32 over-splitting; preserves Ultra K3..K6 via skip_ultra).
    .{ .in_dim = 16384, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 8, .skip_ultra = true },
    .{ .in_dim = 13824, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 9, .skip_ultra = true },
    .{ .in_dim = 3072, .out_dim = 16384, .groups = 1, .kph = 1, .nsplit = 3, .skip_ultra = true },
    .{ .in_dim = 3072, .out_dim = 13824, .groups = 1, .kph = 1, .nsplit = 3, .skip_ultra = true },
    .{ .in_dim = 6144, .out_dim = 2560, .groups = 1, .kph = 4, .nsplit = 6, .skip_ultra = true },
    .{ .in_dim = 2560, .out_dim = 16384, .groups = 1, .kph = 4, .nsplit = 5, .skip_ultra = true },
    .{ .in_dim = 2560, .out_dim = 13312, .groups = 1, .kph = 4, .nsplit = 5, .skip_ultra = true },
    .{ .in_dim = 2560, .out_dim = 248320, .groups = 1, .kph = 2, .nsplit = 1, .skip_ultra = true },
    // 2048-hidden trunk shapes on M5 Max (keeps Ultra fallback untouched via skip_ultra).
    .{ .in_dim = 4096, .out_dim = 2048, .groups = 1, .kph = 4, .nsplit = 8, .skip_ultra = true },
    .{ .in_dim = 2048, .out_dim = 12288, .groups = 1, .kph = 4, .nsplit = 4, .skip_ultra = true },
    .{ .in_dim = 2048, .out_dim = 9216, .groups = 1, .kph = 4, .nsplit = 4, .skip_ultra = true },
    .{ .in_dim = 2048, .out_dim = 248320, .groups = 1, .kph = 2, .nsplit = 1, .skip_ultra = true },
};

/// K4 (`n == 64`) dense trunk, DFly2.1 drafter, and 5120-hidden TP2/TP4/Aux/MTP overrides on `Class.d` GPUs (M5 Ultra).
/// Eliminates fallback `nsplit >= 16` over-splitting on Hy4.1-Flash K4 trunk, DFly2.1, and DeepSeek-V4.1 projections.
pub const NAX_ULTRA_K4 = [_]NaxTuned{
    // Hy4.1-Flash K4 trunk & DFly2.1 drafter
    .{ .in_dim = 16384, .out_dim = 3072, .groups = 1, .kph = 4, .nsplit = 16 },
    .{ .in_dim = 3072, .out_dim = 18432, .groups = 1, .kph = 2, .nsplit = 6 },
    .{ .in_dim = 9216, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 9 },
    .{ .in_dim = 6144, .out_dim = 3072, .groups = 1, .kph = 4, .nsplit = 12 },
    .{ .in_dim = 8192, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 8 },
    .{ .in_dim = 3072, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 12 },
    .{ .in_dim = 1024, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 2 },
    // 5120-hidden TP2/TP4 (wq_b, wo_a, wo_b)
    .{ .in_dim = 1280, .out_dim = 16384, .groups = 1, .kph = 2, .nsplit = 5 },
    .{ .in_dim = 1280, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 4, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 2, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 4096, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 8 },
    .{ .in_dim = 2048, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 8 },
    // 5120-hidden Aux/MTP (in_shared_comp, comp_shared, idx_wq_b, idx_wk, mtp_main_proj, shared_dn)
    .{ .in_dim = 5120, .out_dim = 2304, .groups = 1, .kph = 4, .nsplit = 8 },
    .{ .in_dim = 5120, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 10 },
    .{ .in_dim = 1280, .out_dim = 4096, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 512, .out_dim = 128, .groups = 1, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 15360, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 10 },
    .{ .in_dim = 2304, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 6 },
};

/// K5 (`n == 80`) dense trunk overrides on `Class.d` GPUs (M5 Ultra).
pub const NAX_ULTRA_K5 = [_]NaxTuned{
    // 5120-hidden TP4 (wq_b, wo_a, wo_b)
    .{ .in_dim = 1280, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 2, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 2048, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 4 },
    // 5120-hidden TP2 (wq_b, wo_a, wo_b)
    .{ .in_dim = 1280, .out_dim = 16384, .groups = 1, .kph = 4, .nsplit = 1 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 4, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 4096, .out_dim = 5120, .groups = 1, .kph = 2, .nsplit = 4 },
    // 5120-hidden Aux/MTP (in_shared_comp, comp_shared, idx_wq_b, idx_wk, mtp_main_proj, shared_dn)
    .{ .in_dim = 5120, .out_dim = 2304, .groups = 1, .kph = 4, .nsplit = 8 },
    .{ .in_dim = 5120, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 10 },
    .{ .in_dim = 1280, .out_dim = 4096, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 512, .out_dim = 128, .groups = 1, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 15360, .out_dim = 5120, .groups = 1, .kph = 2, .nsplit = 5 },
    .{ .in_dim = 2304, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 6 },
    // Hy4.1-Flash dense trunk (384-TG wave-aligned wide splits + tuned narrow splits)
    .{ .in_dim = 16384, .out_dim = 3072, .groups = 1, .kph = 1, .nsplit = 16 },
    .{ .in_dim = 8192, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 8 },
    .{ .in_dim = 1024, .out_dim = 16384, .groups = 1, .kph = 4, .nsplit = 1 },
    .{ .in_dim = 3072, .out_dim = 16384, .groups = 1, .kph = 1, .nsplit = 3 },
    .{ .in_dim = 3072, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 2 },
    .{ .in_dim = 3072, .out_dim = 13824, .groups = 1, .kph = 1, .nsplit = 3 },
    .{ .in_dim = 13824, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 9 },
    .{ .in_dim = 3072, .out_dim = 1536, .groups = 1, .kph = 2, .nsplit = 12 },
    .{ .in_dim = 1536, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 6 },
    .{ .in_dim = 3072, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 12 },
    .{ .in_dim = 1024, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 2 },
};

/// Default-ON K6 (`n == 96`) 5120-hidden TP1/TP2/TP4 trunk & `lm_head` overrides on `matrix_g17` `Class.d` (M5 Ultra);
/// explicit `SUSHI_TRELLIS_M5U_K6_TRUNK=0` or `SUSHI_M5U_KERNEL_OPT=0` opts out back to fallback / `NAX_TUNED` schedules.
pub const NAX_ULTRA_K6_WIDE = [_]NaxTuned{
    // 5120-hidden TP2 sharded lm_head (5120 -> 64640) — 1010 TGs (kph=2, nsplit=2).
    .{ .in_dim = 5120, .out_dim = 64640, .groups = 1, .kph = 2, .nsplit = 2 },
    // 5120-hidden in_shared (wq_a + wkv: 5120 -> 1792) — 140 TGs (kph=4, nsplit=10).
    .{ .in_dim = 5120, .out_dim = 1792, .groups = 1, .kph = 4, .nsplit = 10 },
    // 5120-hidden TP2 (wq_b, wo_a, wo_b) — wo_b uses 4/8 (320 TGs = 4.0/5.0 waves on 80c/64c).
    .{ .in_dim = 1280, .out_dim = 16384, .groups = 1, .kph = 4, .nsplit = 1 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 4, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 4096, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 8 },
    // 5120-hidden TP1 (wq_b, wo_a) — wq_b uses 4/2 (512 TGs); wo_a keeps 4/2 for safe 64c+80c R=1 wo_pair parity.
    .{ .in_dim = 1280, .out_dim = 32768, .groups = 1, .kph = 4, .nsplit = 2 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 8, .kph = 4, .nsplit = 2 },
    // 5120-hidden TP4 (wq_b, wo_a, wo_b)
    .{ .in_dim = 1280, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 4096, .out_dim = 1024, .groups = 2, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 2048, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 8 },
};

pub fn m5uOptEnvBool(raw: ?[*:0]const u8) ?bool {
    const p = raw orelse return null;
    const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    if (s.len == 0) return null;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return null;
}

/// Default-ON on `matrix_g17` `Class.d` (`rowsLaunch` gates on `nax and n == 96 and profile.class == .d`).
/// Honors explicit `SUSHI_TRELLIS_M5U_K6_TRUNK` (`0`/`1`/`false`/`true`/`off`/`on`), falling back to
/// `SUSHI_M5U_KERNEL_OPT` so explicit `=0` opts out cleanly.
pub fn m5uK6TrunkOn() bool {
    if (m5uOptEnvBool(std.c.getenv("SUSHI_TRELLIS_M5U_K6_TRUNK"))) |v| return v;
    return m5uOptEnvBool(std.c.getenv("SUSHI_M5U_KERNEL_OPT")) orelse true;
}

/// K6 (`n == 96`) dense trunk and 5120-hidden Aux/MTP overrides on `Class.d` GPUs (M5 Ultra).
pub const NAX_ULTRA_K6 = [_]NaxTuned{
    // Hy4.1-Flash dense trunk
    .{ .in_dim = 16384, .out_dim = 3072, .groups = 1, .kph = 4, .nsplit = 16 },
    .{ .in_dim = 8192, .out_dim = 3072, .groups = 1, .kph = 4, .nsplit = 16 },
    .{ .in_dim = 1024, .out_dim = 16384, .groups = 1, .kph = 4, .nsplit = 1 },
    .{ .in_dim = 3072, .out_dim = 16384, .groups = 1, .kph = 2, .nsplit = 3 },
    .{ .in_dim = 3072, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 2 },
    .{ .in_dim = 3072, .out_dim = 13824, .groups = 1, .kph = 4, .nsplit = 2 },
    .{ .in_dim = 13824, .out_dim = 3072, .groups = 1, .kph = 4, .nsplit = 9 },
    .{ .in_dim = 3072, .out_dim = 1536, .groups = 1, .kph = 2, .nsplit = 12 },
    .{ .in_dim = 1536, .out_dim = 3072, .groups = 1, .kph = 2, .nsplit = 6 },
    .{ .in_dim = 3072, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 6 },
    .{ .in_dim = 1024, .out_dim = 8192, .groups = 1, .kph = 4, .nsplit = 2 },
    // 5120-hidden Aux/MTP (safe because `preferUltraScalarRow1` checks `NAX_ULTRA_SCALAR_R1` explicitly)
    .{ .in_dim = 5120, .out_dim = 2304, .groups = 1, .kph = 4, .nsplit = 8 },
    .{ .in_dim = 5120, .out_dim = 1024, .groups = 1, .kph = 4, .nsplit = 10 },
    .{ .in_dim = 1280, .out_dim = 4096, .groups = 1, .kph = 4, .nsplit = 5 },
    .{ .in_dim = 512, .out_dim = 128, .groups = 1, .kph = 4, .nsplit = 4 },
    .{ .in_dim = 15360, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 10 },
    .{ .in_dim = 2304, .out_dim = 5120, .groups = 1, .kph = 4, .nsplit = 6 },
    .{ .in_dim = 5120, .out_dim = 4608, .groups = 1, .kph = 4, .nsplit = 10 },
};

/// Explicit wide Hy4.1-Flash dense trunk shapes that route to single-row scalar SIMD (`rows_thru_counted_1_1_4`)
/// at `rows == 1` on `Class.d` NAX (`n == 80 or n == 96`, `groups == 1`), avoiding 16-row MMA lane padding
/// while narrow Hy4 shapes and all 5120-hidden DS4.1 shapes stay strictly on tuned `rows_nax`.
pub const NAX_ULTRA_SCALAR_R1 = [_]struct { in_dim: c_int, out_dim: c_int }{
    .{ .in_dim = 16384, .out_dim = 3072 },
    .{ .in_dim = 3072, .out_dim = 16384 },
    .{ .in_dim = 3072, .out_dim = 8192 },
    .{ .in_dim = 13824, .out_dim = 3072 },
    .{ .in_dim = 3072, .out_dim = 13824 },
};

// ---- Shared low-level predicates ----

pub fn usesPrefillArm(rows: usize) bool {
    return rows > DECODE_ROWS_MAX;
}

pub fn naxAvailable(profile: device.Profile, overrides: Overrides) bool {
    return !overrides.gemm_nax_failed and profile.has(.matrix_g17);
}

pub fn gemvLayout(out_tiles: c_int, funnel_off: bool) GemvLayout {
    const funnel = !funnel_off;
    return .{ .funnel = funnel, .tiles = if (funnel and @rem(out_tiles, 2) == 0) 2 else 1 };
}

/// Buckets wider than a pair keep member accumulators in registers, dropping to one output tile per TG.
pub fn groupedLayout(layout: GemvLayout, group: c_int) GemvLayout {
    return if (group > DECODE_GROUP_MEMBERS) .{ .funnel = layout.funnel, .tiles = 1 } else layout;
}

/// 64-GPR occupancy cliff (generation 17 / Apple10 and later): the group-2 SIMD pair GEMV
/// uses its low-register accumulator-reuse body there; earlier generations keep the unrolled body.
pub fn lowRegPairG2(profile: device.Profile) bool {
    return profile.generation >= 17;
}

/// Tile-major banks are read exclusively by the funnel decode kernels.
pub fn tileMajorAdmitted(geo: Geometry, funnel_off: bool) bool {
    return !geo.tile_major or !funnel_off;
}

/// Pair-GEMV K-split count: cuts `in_dim` on a 128-wide Hadamard block boundary and keeps
/// `2 * (in_dim / s) <= PAIR_PREPARED_CAP`.
pub fn pairSplitCount(in_dim: c_int, force: ?u32) u32 {
    const n: u32 = force orelse 2;
    if (in_dim <= 0 or @rem(in_dim, 128) != 0) return 1;
    const dim: u32 = @intCast(in_dim);
    const blocks: u32 = dim / 128;
    const base: u32 = if (n > 0 and blocks % n == 0) n else 1;
    if (2 * @as(u64, dim / base) <= PAIR_PREPARED_CAP) return base;
    const min_s: u32 = @intCast((2 * @as(u64, dim) + PAIR_PREPARED_CAP - 1) / PAIR_PREPARED_CAP);
    var s: u32 = @max(base, min_s);
    while (s <= blocks) : (s += 1) {
        if (blocks % s == 0 and 2 * @as(u64, dim / s) <= PAIR_PREPARED_CAP) return s;
    }
    return base;
}

/// Pair-GEMV K-split count for a specific bank geometry and GPU profile. On 64-core desktop GPUs (`Class.d`),
/// TP4-narrow `5120 -> <=640` banks expose only 16..20 output tile-pairs per slot; 4 K-splits hide DRAM
/// latency better than 2 across decode and verify widths while keeping a constant split order across rows.
pub fn pairSplitCountForGeo(geo: Geometry, profile: device.Profile, force: ?u32) u32 {
    if (force != null) return pairSplitCount(geo.hidden, force);
    if (profile.class == .d and geo.hidden == 5120 and geo.inter > 0 and geo.inter <= 640) {
        return pairSplitCount(geo.hidden, 4);
    }
    return pairSplitCount(geo.hidden, null);
}

/// Whether `sgs` is a supported `NSG` choice (`4`, `6`, `8`, `16`) and cleanly tiles `k_tiles`
/// (`4` uses the strided 4-SG loop; `> 4` uses the contiguous block-2 loop requiring `k_tiles % (2 * sgs) == 0`).
pub fn validDecodeSgs(sgs: u32, k_tiles: c_int) bool {
    if (k_tiles <= 0) return false;
    if (sgs == 4) return true;
    const ok = for (DECODE_NSG_CHOICES) |c| {
        if (c == sgs) break true;
    } else false;
    if (!ok) return false;
    return @rem(k_tiles, @as(c_int, @intCast(2 * sgs))) == 0;
}

/// Wide-SG prepared MoE geometry (`5120x2304` full or `5120x1152` TP2), where `pair_prepared`
/// runs single-split `NSPLIT=1, NSG=16` (512t) and `down_prepared` runs `NSG=6` (192t) on wide
/// desktop GPUs (`Class.d`), while `5120x1536` (`E=256`) and `5120x640` (TP4) stay on their tuned grids.
pub fn isWideSgsGeometry(geo: Geometry) bool {
    return geo.hidden == 5120 and (geo.inter == 2304 or geo.inter == 1152);
}

/// Square 1536x1536 routed MoE geometry (`hidden == 1536, inter == 1536`, 96 K-tiles):
/// prepares inputs from `rows == 1` up, runs `NSG = 8` (256t/TG, contiguous `block2` loop) on
/// `rg_down_prepared{,_g2}` across `group <= 2`, and runs `NSG = 8, NSPLIT = 1` on `rg_pair_prepared`
/// (`group == 0`, plus `group == 2` off-`lowRegPairG2`; `lowRegPairG2` keeps `NSG = 4, NSPLIT = 2` on `group == 2`).
pub fn isSquare1536Geometry(geo: Geometry) bool {
    return geo.hidden == 1536 and geo.inter == 1536;
}

/// Pair-GEMV K-split count for device-prepared `NSG` paths (no threadgroup `prepared[]` buffer):
/// admits `NSPLIT=1` on 128-multiple `hidden` when `allow_split1` is set, falling back to `pairSplitCountForGeo`.
pub fn pairSplitCountForPrepared(geo: Geometry, profile: device.Profile, allow_split1: bool, default_split1: bool, force: ?u32) u32 {
    if (!allow_split1) return pairSplitCountForGeo(geo, profile, force);
    const ask: u32 = force orelse if (default_split1) 1 else return pairSplitCountForGeo(geo, profile, null);
    if (ask == 1 and geo.hidden > 0 and @rem(geo.hidden, 128) == 0) return 1;
    return pairSplitCountForGeo(geo, profile, ask);
}

/// Whole H128 blocks (`in_tiles % 8 == 0`) and even output tile counts (`out_tiles % 2 == 0`).
pub fn oneRowCoopServes(in_tiles: c_int, out_tiles: c_int, off: bool) bool {
    return !off and in_tiles > 0 and out_tiles > 0 and @mod(in_tiles, 8) == 0 and @mod(out_tiles, 2) == 0;
}

pub fn maxTopkFor(mode: SharedMode) c_int {
    return switch (mode) {
        .ungated_fused => REDUCE_MAX_TOPK - 1,
        .none, .gated_rider => REDUCE_MAX_TOPK,
    };
}

// ---- Geometry classifiers ----

/// Wide prepared MoE geometry (`hidden == 5120`, `inter >= 512`, `inter % 128 == 0`), covering
/// full width (`5120x2304`) and TP2-sharded (`5120x1152`) while guarding non-128-multiple TP4 (`5120x576`)
/// and sub-512 slices (`5120x384`).
pub fn isWidePreparedGeometry(hidden: c_int, inter: c_int) bool {
    return hidden == 5120 and inter >= 512 and @rem(inter, 128) == 0;
}

/// Narrow gated-shared MoE geometry (`2560x640`): uses `.gated_rider` with internal preparation when
/// folded, prepared standalone decode when unfolded, and skips default `group = 2`.
pub fn isNarrowGatedGeometry(hidden: c_int, inter: c_int) bool {
    return hidden == 2560 and inter == 640;
}

/// Smallest narrow gated MoE geometry (`2048x512`, `Qwen4-35B`): prepared multi-row decode from
/// 2 rows up, engaging `group = 2` at `rows >= 9` (`c=4` batched verify) where cross-row expert
/// overlap amortizes the ballot selection.
pub fn isNarrow2048Geometry(hidden: c_int, inter: c_int) bool {
    return hidden == 2048 and inter == 512;
}

/// Large square-scale MoE geometry (`hidden >= 1536`, `inter >= 1536`, both 128-multiples): enables
/// prepared standalone decode from 2 rows up.
pub fn isLargeSquareScaleGeometry(hidden: c_int, inter: c_int) bool {
    return hidden >= 1536 and inter >= 1536 and @rem(hidden, 128) == 0 and @rem(inter, 128) == 0;
}

/// Whether a prepared multi-row decode chain is eligible for default `group = 2` outside the
/// `2560x640` narrow-gated geometry (`groupedMinRows` further gates both `2560x640` and `2048x512`
/// to `ROUTED_NAX_MIN_ROWS = 9` so `c=1` `2..8` rows stay ungrouped).
pub fn groupedEligible(geo: Geometry) bool {
    return !isNarrowGatedGeometry(geo.hidden, geo.inter);
}

/// Minimum row count at which a prepared decode chain engages default `group = 2` expert
/// deduplication. Narrow `2560x640` (512 experts) and `2048x512` (256 experts) stay ungrouped
/// across `2..8` rows (`c=1` decode/verify) and engage `group = 2` from `9` rows up (`c=4`
/// continuous-batched verify, `72..160` slots).
pub fn groupedMinRows(geo: Geometry) c_int {
    return if (isNarrowGatedGeometry(geo.hidden, geo.inter) or isNarrow2048Geometry(geo.hidden, geo.inter))
        ROUTED_NAX_MIN_ROWS
    else
        2;
}

/// Whether `(geo, rows)` falls inside the widened prepared-grouped `g2_2` window: uniform-rate
/// `2048x512` at `2..32` rows (prepared-mid), ragged `2560x640` `.none` at `9..32` rows, or
/// ragged `1536x1536` (`experts >= 512`) `.none` at `2..32` rows.
/// Gated-rider and shared-fused chains never enter this window (capped at `DECODE_ROWS_MAX`),
/// and the wide `5120x*` `17..32` fallback keeps `group = 4`.
pub fn preparedGroupedWindowOn(geo: Geometry, rows: c_int) bool {
    if (isNarrow2048Geometry(geo.hidden, geo.inter)) return rows >= 2 and rows <= PREPARED_GROUPED_ROWS_MAX;
    if (isNarrowGatedGeometry(geo.hidden, geo.inter)) return rows >= ROUTED_NAX_MIN_ROWS and rows <= PREPARED_GROUPED_ROWS_MAX;
    if (isSquare1536Geometry(geo) and geo.experts >= 512) return rows >= 2 and rows <= PREPARED_GROUPED_ROWS_MAX;
    return false;
}

// ---- Ragged MoE & shared-expert decode policy ----

/// Whether `.ungated_fused` prepared decode engages (and `.gated_rider` defers).
pub fn ungatedFusedPrepared(geo: Geometry, overrides: Overrides) bool {
    if (overrides.prepared) |v| return v;
    return isWidePreparedGeometry(geo.hidden, geo.inter);
}

/// Whether standalone `.none` ragged decode prepares inputs (`pair_prepare` + `mid`) once per slot.
pub fn standalonePrepared(geo: Geometry, rows: c_int, overrides: Overrides) bool {
    if (overrides.prepared) |v| return v;
    if (isWidePreparedGeometry(geo.hidden, geo.inter)) return true;
    if (isNarrowGatedGeometry(geo.hidden, geo.inter)) return true;
    if (isSquare1536Geometry(geo)) return true;
    return rows >= 2 and isLargeSquareScaleGeometry(geo.hidden, geo.inter);
}

/// Preparation mode for a `.gated_rider` ragged decode chain:
/// - non-128-multiple dims stay `.fused` (even under override),
/// - `rows == 1` picks `.split_down_prep` (avoids the extra `pair_prepare` barrier),
/// - `rows >= 2` picks `.both_prep` (prepares once per slot across verify widths).
pub fn gatedFoldMode(geo: Geometry, rows: c_int, overrides: Overrides) GatedFoldMode {
    if (geo.hidden <= 0 or geo.inter <= 0 or @rem(geo.hidden, 128) != 0 or @rem(geo.inter, 128) != 0) return .fused;
    if (overrides.gated_fold) |m| return m;
    return if (rows == 1) .split_down_prep else .both_prep;
}

/// Expert-grouping bucket for a prepared ragged decode chain (`.none` and `.ungated_fused`).
/// `2..16` rows keep `group = 2` (`OTPT = 2`, zero `1..16` regression); the narrow `2560x640`
/// `.none` window keeps `group = 2` (`OTPT = 2`) through `17..32` rows instead of `group = 4`
/// (`OTPT = 1`); other `17..32` fallback rows widen to `group = 4` (`OTPT = 1`) so `m >= 3` expert
/// hits coalesce on non-NAX / SIMD paths.
pub fn raggedGroup(geo: Geometry, rows: c_int, nslots: c_int, prepared: bool, overrides: Overrides) c_int {
    if (!prepared) return 0;
    if (rows < 2 or nslots < 0 or nslots > DECODE_GROUP_MAX_SLOTS or overrides.funnel_off) return 0;
    if (overrides.group) |g| return g;
    if (rows < groupedMinRows(geo)) return 0;
    if (rows > PREPARED_GROUPED_ROWS_MAX) return GROUP_BUCKETS[1];
    if (rows > @as(c_int, @intCast(DECODE_ROWS_MAX)) and !preparedGroupedWindowOn(geo, rows)) return GROUP_BUCKETS[1];
    return GROUP_BUCKETS[0];
}

/// Whether multi-row NAX matmul2d(16, 32, 16) runs for the ungated shared expert (`rows` in `1..16`,
/// `inter >= 512`, both `hidden` and `inter` 128-multiples, shared scales present, NAX available).
/// Running the same fixed-split NAX path from `rows == 1` up keeps rows bit-exact across widths.
pub fn sharedNaxActive(geo: Geometry, rows: c_int, profile: device.Profile, has_shared_scales: bool, overrides: Overrides) bool {
    return naxAvailable(profile, overrides) and !overrides.shared_nax_off and
        rows >= 1 and rows <= ROWS_NAX_BF16_MAX and
        geo.hidden > 0 and geo.inter >= 512 and
        @rem(geo.inter, 128) == 0 and @rem(geo.hidden, 128) == 0 and
        has_shared_scales;
}

/// Reads a canonical `SUSHI_TRELLIS_<suffix>` env var, falling back to legacy `SUSHI_EXL3_<suffix>`
/// when the canonical var is unset. Canonical wins even if set to an empty value.
pub fn trellisEnv(comptime suffix: []const u8) ?[*:0]const u8 {
    return std.c.getenv("SUSHI_TRELLIS_" ++ suffix) orelse std.c.getenv("SUSHI_EXL3_" ++ suffix);
}

/// Reads `SUSHI_TRELLIS_<suffix>` (legacy fallback `SUSHI_EXL3_<suffix>`) as a slice, or `null` when both are unset.
pub fn trellisEnvSlice(comptime suffix: []const u8) ?[]const u8 {
    return if (trellisEnv(suffix)) |raw| std.mem.span(raw) else null;
}

/// Optional test overrides for `SUSHI_TRELLIS_SMAT_MIN_ROWS` and `SUSHI_TRELLIS_SHARED_SMAT_MIN_ROWS`
/// (legacy `SUSHI_EXL3_*`). Under `-Dunits=true` (`test_seams=true`), backed by `shared_cells_test.o`.
var local_smat_min_rows_override: if (@import("build_options").test_seams and !@import("build_options").units) ?c_int else void = if (@import("build_options").test_seams and !@import("build_options").units) null else {};
var local_shared_smat_min_rows_override: if (@import("build_options").test_seams and !@import("build_options").units) ?c_int else void = if (@import("build_options").test_seams and !@import("build_options").units) null else {};

pub inline fn smatMinRowsOverridePtr() *?c_int {
    const bo = @import("build_options");
    comptime std.debug.assert(bo.test_seams);
    if (comptime bo.units) {
        const f = @extern(*const fn () callconv(.c) *?c_int, .{ .name = "sushi_test_seam_trellis_smat_min_rows_ptr" });
        return f();
    }
    return &local_smat_min_rows_override;
}

pub inline fn sharedSmatMinRowsOverridePtr() *?c_int {
    const bo = @import("build_options");
    comptime std.debug.assert(bo.test_seams);
    if (comptime bo.units) {
        const f = @extern(*const fn () callconv(.c) *?c_int, .{ .name = "sushi_test_seam_trellis_shared_smat_min_rows_ptr" });
        return f();
    }
    return &local_shared_smat_min_rows_override;
}
var smat_min_rows_cached = std.atomic.Value(i32).init(-1);
var shared_smat_min_rows_cached = std.atomic.Value(i32).init(-1);

fn clampMinRows(val: c_int, default_val: c_int) c_int {
    return if (val >= 1 and val <= ROWS_SMAT_MAX + 1) val else default_val;
}

/// Default `shared_smat` row threshold on wide non-NAX Pro/Max/Ultra tile-major DSv4.1 MoE.
pub const WIDE_NON_NAX_SHARED_SMAT_MIN_ROWS: c_int = 4;

fn isWideNonNaxDs41(geo: Geometry, profile: device.Profile) bool {
    const wide_class = profile.class == .s or profile.class == .c or profile.class == .d;
    return !profile.has(.matrix_g17) and wide_class and geo.tile_major and isWideSgsGeometry(geo);
}

fn envMinRows(cache: *std.atomic.Value(i32), comptime suffix: []const u8, default_val: c_int) c_int {
    const v = cache.load(.acquire);
    if (v >= 0) return v;
    const raw = trellisEnvSlice(suffix) orelse {
        cache.store(default_val, .release);
        return default_val;
    };
    const parsed = std.fmt.parseInt(c_int, raw, 10) catch default_val;
    const clamped = clampMinRows(parsed, default_val);
    cache.store(clamped, .release);
    return clamped;
}

fn envMinRowsOverride(cache: *std.atomic.Value(i32), comptime suffix: []const u8) ?c_int {
    const v = cache.load(.acquire);
    if (v == 0) return null;
    if (v > 0) return v;
    const raw = trellisEnvSlice(suffix) orelse {
        cache.store(0, .release);
        return null;
    };
    const parsed = std.fmt.parseInt(c_int, raw, 10) catch {
        cache.store(0, .release);
        return null;
    };
    const clamped = clampMinRows(parsed, PROJECT_ROWS_MAX + 1);
    cache.store(clamped, .release);
    return clamped;
}

fn sharedSmatMinRowsOverride() ?c_int {
    if (comptime @import("build_options").test_seams) if (sharedSmatMinRowsOverridePtr().*) |v| return clampMinRows(v, PROJECT_ROWS_MAX + 1);
    return envMinRowsOverride(&shared_smat_min_rows_cached, "SHARED_SMAT_MIN_ROWS");
}

/// Minimum row count where non-NAX dense `project_rows` switches from scalar SIMD to `ROWS_SMAT`
/// (`SUSHI_TRELLIS_SMAT_MIN_ROWS`, legacy `SUSHI_EXL3_SMAT_MIN_ROWS`, default `PROJECT_ROWS_MAX + 1 = 9`, clamped to `1..ROWS_SMAT_MAX + 1`).
pub fn smatMinRows() c_int {
    if (comptime @import("build_options").test_seams) if (smatMinRowsOverridePtr().*) |v| return clampMinRows(v, PROJECT_ROWS_MAX + 1);
    return envMinRows(&smat_min_rows_cached, "SMAT_MIN_ROWS", PROJECT_ROWS_MAX + 1);
}

/// Minimum row count where non-NAX ungated shared experts switch from scalar SIMD to `ROWS_SMAT`
/// (`SUSHI_TRELLIS_SHARED_SMAT_MIN_ROWS`, legacy `SUSHI_EXL3_SHARED_SMAT_MIN_ROWS`, default `PROJECT_ROWS_MAX + 1 = 9`, clamped to `1..ROWS_SMAT_MAX + 1`).
pub fn sharedSmatMinRows() c_int {
    return sharedSmatMinRowsOverride() orelse PROJECT_ROWS_MAX + 1;
}

/// Effective `shared_smat` row threshold for `(geo, profile, exact_routed)`: honors an explicit override,
/// else lowers to `WIDE_NON_NAX_SHARED_SMAT_MIN_ROWS` (`4`) on non-exact (`!exact_routed`) wide non-NAX
/// Pro/Max/Ultra tile-major DSv4.1 while keeping `PROJECT_ROWS_MAX + 1` (`9`) when `1..8` bit-exactness is active.
pub fn sharedSmatMinRowsFor(geo: Geometry, profile: device.Profile, exact_routed: bool) c_int {
    if (sharedSmatMinRowsOverride()) |v| return v;
    if (!exact_routed and isWideNonNaxDs41(geo, profile)) return WIDE_NON_NAX_SHARED_SMAT_MIN_ROWS;
    return PROJECT_ROWS_MAX + 1;
}

/// Whether single-pass `ROWS_SMAT` runs for the non-NAX ungated shared expert (`rows` in `min_r..16`,
/// `inter >= 512`, both `hidden` and `inter` 128-multiples, shared scales present).
pub fn sharedSmatActiveFor(geo: Geometry, rows: c_int, profile: device.Profile, has_shared_scales: bool, overrides: Overrides) bool {
    const min_r = sharedSmatMinRowsFor(geo, profile, overrides.routed_nax_off);
    return !overrides.shared_nax_off and
        rows >= min_r and rows <= ROWS_SMAT_MAX and
        geo.hidden > 0 and geo.inter >= 512 and
        @rem(geo.inter, 128) == 0 and @rem(geo.hidden, 128) == 0 and
        has_shared_scales;
}

pub fn sharedSmatActive(geo: Geometry, rows: c_int, has_shared_scales: bool, overrides: Overrides) bool {
    const min_r = sharedSmatMinRows();
    return !overrides.shared_nax_off and
        rows >= min_r and rows <= ROWS_SMAT_MAX and
        geo.hidden > 0 and geo.inter >= 512 and
        @rem(geo.inter, 128) == 0 and @rem(geo.hidden, 128) == 0 and
        has_shared_scales;
}

pub fn sharedPairNsplit(in_dim: c_int) c_int {
    if (in_dim <= 0) return 1;
    if (@rem(in_dim, 4 * 128) == 0) return 4;
    if (@rem(in_dim, 2 * 128) == 0) return 2;
    return 1;
}

pub fn sharedDownNsplit(in_dim: c_int) c_int {
    if (in_dim <= 0) return 1;
    if (@rem(in_dim, 4 * 16) == 0) return 4;
    if (@rem(in_dim, 2 * 16) == 0) return 2;
    return 1;
}

/// Rows served per threadgroup on the SIMD shared-rows arm: threes fit `3, 5, 6, 9`,
/// fours fit `4, 7, 8` and wider fallback widths (`10..16`), pairs fit `2`.
pub fn sharedRowsSpan(rows: c_int) c_int {
    return switch (rows) {
        3, 5, 6, 9 => 3,
        4, 7, 8, 10, 11, 12, 13, 14, 15, 16 => 4,
        else => 2,
    };
}

/// Whether a ragged MoE decode call (`rows >= 9`, `nslots >= 96`) should redirect onto the
/// sorted NAX prefill chain (BF16 on `9..16`, INT8/BF16 on `17..64` `.none`) instead of SIMD decode.
///
/// Requires matrix-unit hardware (`matrix_g17`), 128-aligned `(hidden, inter)`, GPU counting-sort
/// expert capacity (`1..GPU_WINDOW_MAX_EXPERTS`), valid `topk`, and no exactness/test overrides
/// (`routed_nax_off`, `funnel_off`, `prepared`, `group`, or `shared_nax_off` on `.ungated_fused`).
pub fn routedNaxPrefillOn(
    mode: SharedMode,
    geo: Geometry,
    rows: c_int,
    nslots: c_int,
    profile: device.Profile,
    overrides: Overrides,
) bool {
    if (mode == .gated_rider) return false;
    if (!naxAvailable(profile, overrides)) return false;
    if (overrides.routed_nax_off or overrides.funnel_off or overrides.prepared != null or overrides.group != null) return false;
    if (mode == .ungated_fused and overrides.shared_nax_off) return false;
    if (geo.prefill_only or !tileMajorAdmitted(geo, overrides.funnel_off)) return false;
    const max_rows: c_int = switch (mode) {
        .none => NAX_WIDE_JOINED_MAX,
        .ungated_fused => @intCast(DECODE_ROWS_MAX),
        .gated_rider => unreachable,
    };
    if (rows < ROUTED_NAX_MIN_ROWS or rows > max_rows) return false;
    if (nslots < ROUTED_NAX_MIN_SLOTS) return false;
    // Empirical M5 Ultra (Class.d) crossover: on large sparse expert pools (E >= 384, e.g. DS4.1 top_k=6),
    // decode-width `rows <= 16` with `nslots < 128` has low per-expert reuse (`mean_mult <= 1.8`) so
    // single-dispatch `group = 2` SIMD decode beats multi-group sorted BF16 NAX by 1.21x-1.60x.
    if (profile.class == .d and rows <= @as(c_int, @intCast(DECODE_ROWS_MAX)) and geo.experts >= 384 and nslots < 128) return false;
    if (geo.hidden <= 0 or geo.inter <= 0 or @rem(geo.hidden, 128) != 0 or @rem(geo.inter, 128) != 0) return false;
    if (geo.experts <= 0 or geo.experts > GPU_WINDOW_MAX_EXPERTS) return false;
    if (geo.topk < 1 or geo.topk > maxTopkFor(mode)) return false;
    return true;
}

/// Whether a ragged MoE decode call (`rows >= 5`, strictly above `M = 1..4` FP GEMV) should redirect
/// onto the sorted `BM=16` INT8 NAX prefill chain when INT8 MoE serves the bank and codec.
/// Preserves zero regression at `M = 1..4` and all hardware, alignment, capacity, and exactness guards.
pub fn routedNaxI8PrefillOn(
    mode: SharedMode,
    geo: Geometry,
    rows: c_int,
    nslots: c_int,
    profile: device.Profile,
    overrides: Overrides,
) bool {
    if (mode == .gated_rider) return false;
    if (!naxAvailable(profile, overrides)) return false;
    if (overrides.routed_nax_off or overrides.funnel_off or overrides.prepared != null or overrides.group != null) return false;
    if (mode == .ungated_fused and overrides.shared_nax_off) return false;
    if (geo.prefill_only or !tileMajorAdmitted(geo, overrides.funnel_off)) return false;
    const max_rows: c_int = switch (mode) {
        .none => NAX_WIDE_JOINED_MAX,
        .ungated_fused => @intCast(DECODE_ROWS_MAX),
        .gated_rider => unreachable,
    };
    if (rows < ROUTED_NAX_I8_MIN_ROWS or rows > max_rows) return false;
    // Preserve Class.d (M5 Ultra) sparse-pool guard (`E >= 384`, `rows <= 16`, `nslots < 128`).
    if (profile.class == .d and rows <= @as(c_int, @intCast(DECODE_ROWS_MAX)) and geo.experts >= 384 and nslots < 128) return false;
    if (geo.hidden <= 0 or geo.inter <= 0 or @rem(geo.hidden, 128) != 0 or @rem(geo.inter, 128) != 0) return false;
    if (geo.experts <= 0 or geo.experts > GPU_WINDOW_MAX_EXPERTS) return false;
    if (geo.topk < 1 or geo.topk > maxTopkFor(mode)) return false;
    // At decode widths (`5..16`), redirect onto BM=16 INT8 NAX strictly when per-expert occupancy
    // crosses the FP-GEMV/FP16-NAX -> BM=16 INT8 NAX crossover (`M_expert >= 5`, i.e. `nslots >= 5 * experts`).
    // Sparse `E=256..384` at `rows=5..8` stays on FP GEMV, and sparse `rows=9..16` (`M_expert < 5`,
    // memory-bandwidth bound) stays on `routedNaxPrefillOn` FP16 NAX with zero extra quantize overhead.
    if (rows <= @as(c_int, @intCast(DECODE_ROWS_MAX))) {
        return @as(i64, nslots) >= 5 * @as(i64, geo.experts);
    }
    return nslots >= ROUTED_NAX_MIN_SLOTS;
}

/// Dispatch arm and inverse-indexed epilogue selected for standalone `.none` ragged decode (`moeDecodeClampedWith`).
pub const RaggedDecodeArm = enum {
    /// Sorted NAX prefill chain (`finishSortedInverse`, `shared == null, expand == null`).
    sorted_nax,
    /// Sorted NAX prefill chain with fused shared add (`finishSortedInverseShared`, `rows > DECODE_ROWS_MAX`).
    sorted_nax_shared,
    /// Sorted NAX prefill chain with fused shared add + 4-copy HC stream expand (`finishSortedInverseSharedExpand`, `rows > DECODE_ROWS_MAX`).
    sorted_nax_shared_expand,
    /// SIMD decode chain (prepared grouped/ungrouped or fused) + `downFinishReduce*`.
    simd_decode,
};

/// Resolves whether a standalone `.none` ragged decode call redirects to the sorted NAX prefill chain
/// (and which inverse-indexed epilogue it launches) vs staying on the SIMD decode chain.
///
/// `9..16` rows keep the original `shared == null, expand == null` guard (zero `1..16` regression);
/// `17..NAX_WIDE_JOINED_MAX` rows (`rows > DECODE_ROWS_MAX`) unlock sorted NAX for standalone, `shared != null`, and `shared + expand`.
pub fn raggedDecodeArm(
    dp: DecodePolicy,
    rows: c_int,
    nslots: c_int,
    topk: c_int,
    limit: c_int,
    has_shared: bool,
    has_gate: bool,
    has_expand: bool,
    slots_is_u32: bool,
    x_is_f16_or_bf16: bool,
    shared_dtypes_ok: bool,
) RaggedDecodeArm {
    return raggedDecodeArmFor(dp, rows, nslots, topk, limit, has_shared, has_gate, has_expand, slots_is_u32, x_is_f16_or_bf16, shared_dtypes_ok, false);
}

/// `raggedDecodeArm`, using `dp.routed_nax_i8` (`rows >= 5`, `BM=16` INT8 NAX crossover) when `use_i8` is true,
/// or `dp.routed_nax_prefill` (`rows >= 9`, BF16 NAX crossover) when `use_i8` is false.
pub fn raggedDecodeArmFor(
    dp: DecodePolicy,
    rows: c_int,
    nslots: c_int,
    topk: c_int,
    limit: c_int,
    has_shared: bool,
    has_gate: bool,
    has_expand: bool,
    slots_is_u32: bool,
    x_is_f16_or_bf16: bool,
    shared_dtypes_ok: bool,
    use_i8: bool,
) RaggedDecodeArm {
    const routed_on = if (use_i8) dp.routed_nax_i8 else dp.routed_nax_prefill;
    if (!routed_on or has_gate or limit < 0 or nslots != rows * topk or !slots_is_u32 or !x_is_f16_or_bf16 or !shared_dtypes_ok) {
        return .simd_decode;
    }
    if (rows <= @as(c_int, @intCast(DECODE_ROWS_MAX))) {
        if (has_shared or has_expand) return .simd_decode;
        return .sorted_nax;
    }
    if (has_expand) return if (has_shared) .sorted_nax_shared_expand else .simd_decode;
    if (has_shared) return .sorted_nax_shared;
    return .sorted_nax;
}

/// Fast, zero-FFI bank/geometry pre-check before querying tensor shapes/dtypes on hot decode paths.
pub fn modeAdmitsBank(mode: SharedMode, geo: Geometry, overrides: Overrides) bool {
    if (geo.prefill_only or !tileMajorAdmitted(geo, overrides.funnel_off)) return false;
    if (geo.topk != 0 and (geo.topk < 0 or geo.topk > maxTopkFor(mode))) return false;
    return switch (mode) {
        .none => true,
        .ungated_fused => ungatedFusedPrepared(geo, overrides),
        .gated_rider => !ungatedFusedPrepared(geo, overrides),
    };
}

/// Resolves the complete ragged decode/verify policy for `(mode, geo, rows, nslots, profile, has_shared_scales, overrides)`.
pub fn decodePolicy(
    mode: SharedMode,
    geo: Geometry,
    rows: c_int,
    nslots: c_int,
    profile: device.Profile,
    has_shared_scales: bool,
    overrides: Overrides,
) DecodePolicy {
    const pair_out_tiles: c_int = if (geo.inter > 0 and @rem(geo.inter, 16) == 0) @divExact(geo.inter, 16) else 1;
    const down_out_tiles: c_int = if (geo.hidden > 0 and @rem(geo.hidden, 16) == 0) @divExact(geo.hidden, 16) else 1;
    const pair_base = gemvLayout(pair_out_tiles, overrides.funnel_off);
    const down_base = gemvLayout(down_out_tiles, overrides.funnel_off);
    const bank_admitted = modeAdmitsBank(mode, geo, overrides);
    const gated_mode = gatedFoldMode(geo, rows, overrides);

    var eligible: bool = false;
    var prepared: bool = false;
    var pair_kind: PairKind = .fused;
    var down_kind: DownKind = .fused;
    var group: c_int = 0;
    var shared_nax: bool = false;
    var shared_smat: bool = false;
    var shared_first: bool = false;
    var routed_nax_prefill: bool = false;
    var routed_nax_i8: bool = false;

    switch (mode) {
        .none => {
            eligible = bank_admitted and rows >= 1;
            prepared = if (eligible) standalonePrepared(geo, rows, overrides) else false;
            pair_kind = if (prepared) .prepared else .fused;
            down_kind = if (prepared) .prepared else .fused;
            group = if (eligible) raggedGroup(geo, rows, nslots, prepared, overrides) else 0;
            routed_nax_prefill = eligible and routedNaxPrefillOn(.none, geo, rows, nslots, profile, overrides);
            routed_nax_i8 = eligible and routedNaxI8PrefillOn(.none, geo, rows, nslots, profile, overrides);
        },
        .ungated_fused => {
            eligible = bank_admitted and rows >= 1 and rows <= @as(c_int, @intCast(DECODE_ROWS_MAX));
            prepared = eligible;
            pair_kind = .prepared;
            down_kind = .prepared;
            group = if (eligible) raggedGroup(geo, rows, nslots, true, overrides) else 0;
            shared_nax = eligible and sharedNaxActive(geo, rows, profile, has_shared_scales, overrides);
            shared_smat = eligible and !shared_nax and sharedSmatActiveFor(geo, rows, profile, has_shared_scales, overrides);
            shared_first = overrides.shared_first orelse true;
            routed_nax_prefill = eligible and routedNaxPrefillOn(.ungated_fused, geo, rows, nslots, profile, overrides);
            routed_nax_i8 = eligible and routedNaxI8PrefillOn(.ungated_fused, geo, rows, nslots, profile, overrides);
        },
        .gated_rider => {
            eligible = bank_admitted and rows >= 1 and rows <= GATED_FOLD_MAX_ROWS;
            pair_kind = switch (gated_mode) {
                .fused, .down_prep => .fused,
                .both_prep => .prepared,
                .split_down_prep => .split,
            };
            down_kind = switch (gated_mode) {
                .fused => .fused,
                .down_prep, .both_prep, .split_down_prep => .prepared,
            };
            prepared = down_kind == .prepared;
            shared_first = overrides.shared_first orelse false;
        },
    }

    // The wide SNAX ladder keeps both output tiles even for a lone leader.
    const wide_snax = shared_nax and profile.class == .d and geo.tile_major and geo.experts >= 384 and
        geo.topk == 6 and rows >= ROUTED_NAX_MIN_ROWS and nslots < 128 and group == 2 and overrides.group == null;
    const final_group: c_int = if (wide_snax) 4 else group;
    const shared_linear = shared_nax or shared_smat;
    const none_pair_nsg = mode == .none and (final_group == 0 or (final_group == 2 and !lowRegPairG2(profile)));
    const none_down_nsg = mode == .none and final_group <= 2;
    const nsg_pair_ok = eligible and pair_kind == .prepared and ((shared_nax and final_group <= 4) or (shared_smat and final_group <= 2) or none_pair_nsg);
    const nsg_down_ok = eligible and down_kind == .prepared and ((shared_nax and final_group <= 4) or (shared_smat and final_group <= 2) or none_down_nsg);
    const wide_sgs_pair_default = shared_nax and profile.class == .d and geo.tile_major and final_group <= 2 and isWideSgsGeometry(geo);
    const wide_sgs_down_default = shared_nax and profile.class == .d and geo.tile_major and final_group <= 4 and isWideSgsGeometry(geo);
    const wide_non_nax_ds41 = isWideNonNaxDs41(geo, profile);
    const m4_smat_pair_default = wide_non_nax_ds41 and shared_smat and final_group <= 2;
    const m4_srows_split1_default = wide_non_nax_ds41 and mode == .ungated_fused and !shared_linear and !overrides.shared_nax_off and !overrides.routed_nax_off and final_group == 2;
    const square_1536_pair_default = none_pair_nsg and isSquare1536Geometry(geo);
    const square_1536_down_default = none_down_nsg and isSquare1536Geometry(geo);
    const allow_split1 = eligible and pair_kind == .prepared and ((((shared_nax and final_group <= 4) or (shared_smat and final_group <= 2) or m4_srows_split1_default) and isWideSgsGeometry(geo)) or square_1536_pair_default);
    const pair_nsplit = pairSplitCountForPrepared(geo, profile, allow_split1, wide_sgs_pair_default or m4_smat_pair_default or m4_srows_split1_default or square_1536_pair_default, overrides.pair_splits);
    const pair_k_tiles: c_int = if (geo.hidden > 0 and pair_nsplit > 0 and @rem(geo.hidden, @as(c_int, @intCast(pair_nsplit)) * 16) == 0)
        @divExact(geo.hidden, @as(c_int, @intCast(pair_nsplit)) * 16)
    else
        0;
    const down_k_tiles: c_int = if (geo.inter > 0 and @rem(geo.inter, 16) == 0) @divExact(geo.inter, 16) else 0;
    const pair_sgs_default: u32 = if (wide_sgs_pair_default) 16 else if (m4_smat_pair_default or square_1536_pair_default) 8 else 4;
    const down_sgs_default: u32 = if (wide_sgs_down_default) 6 else if (square_1536_down_default) 8 else 4;
    const pair_sgs_ask: u32 = if (nsg_pair_ok) (overrides.pair_sgs orelse pair_sgs_default) else 4;
    const down_sgs_ask: u32 = if (nsg_down_ok) (overrides.down_sgs orelse down_sgs_default) else 4;
    const pair_sgs: u32 = if (nsg_pair_ok and validDecodeSgs(pair_sgs_ask, pair_k_tiles)) pair_sgs_ask else 4;
    const down_sgs: u32 = if (nsg_down_ok and validDecodeSgs(down_sgs_ask, down_k_tiles)) down_sgs_ask else 4;
    return .{
        .eligible = eligible,
        .prepared = prepared,
        .pair_kind = pair_kind,
        .down_kind = down_kind,
        .gated_mode = gated_mode,
        .group = final_group,
        .pair_base_layout = pair_base,
        .down_base_layout = down_base,
        .pair_layout = groupedLayout(pair_base, group),
        .down_layout = groupedLayout(down_base, group),
        .pair_nsplit = pair_nsplit,
        .pair_sgs = pair_sgs,
        .down_sgs = down_sgs,
        .shared_nax = shared_nax,
        .shared_smat = shared_smat,
        .shared_pair_nsplit = if (shared_nax or shared_smat) sharedPairNsplit(geo.hidden) else 1,
        .shared_down_nsplit = if (shared_nax or shared_smat) sharedDownNsplit(geo.inter) else 1,
        .shared_rows_span = sharedRowsSpan(rows),
        .shared_first = shared_first,
        .routed_nax_prefill = routed_nax_prefill,
        .routed_nax_i8 = routed_nax_i8,
    };
}

/// Convenience wrapper reading the active `device.current()` profile.
pub fn decodePolicyCurrent(
    mode: SharedMode,
    geo: Geometry,
    rows: c_int,
    nslots: c_int,
    has_shared_scales: bool,
    overrides: Overrides,
) DecodePolicy {
    return decodePolicy(mode, geo, rows, nslots, device.current(), has_shared_scales, overrides);
}

// ---- Uniform-rate MoE decode & prefill policy ----

/// Whether uniform-rate decode prepares the SwiGLU mid once per slot (`4096x2048` rows 1..8,
/// `2560x640` rows 2..9, `2048x512` rows 2..32 in the widened prepared grouped window, bf16).
pub fn uniformPreparedMid(geo: Geometry, rows: c_int, is_bf16: bool, overrides: Overrides) bool {
    if (overrides.prepared_mid) |v| return v;
    if (!is_bf16) return false;
    const wide_4096 = geo.hidden == 4096 and geo.inter == 2048 and geo.experts > 0 and geo.experts <= 256 and geo.topk == 8 and rows >= 1 and rows <= 8;
    const narrow_2560 = geo.hidden == 2560 and geo.inter == 640 and geo.experts > 0 and geo.experts <= 512 and geo.topk == 10 and rows >= 2 and rows <= 9;
    const narrow_2048 = isNarrow2048Geometry(geo.hidden, geo.inter) and geo.experts > 0 and geo.experts <= 256 and geo.topk == 8 and rows >= 2 and rows <= PREPARED_GROUPED_ROWS_MAX;
    return wide_4096 or narrow_2560 or narrow_2048;
}

/// A 1-row uniform pair keeps preparing its own K span; multi-row prepared chains run `pairPrepare`.
pub fn uniformPairPrepared(prepared_mid: bool, rows: c_int, overrides: Overrides) bool {
    return prepared_mid and rows >= 2 and !overrides.pair_selfprep;
}

/// Expert-grouping bucket requested on uniform-rate decode (before funnel gating in the kernel launcher).
pub fn uniformDecodeGroup(geo: Geometry, rows: c_int, nslots: c_int, prepared: bool, overrides: Overrides) c_int {
    if (rows < 2 or nslots < 0 or nslots > DECODE_GROUP_MAX_SLOTS or overrides.grouped_off) return 0;
    if (overrides.group) |g| return g;
    if (rows < groupedMinRows(geo)) return 0;
    return if (prepared) DECODE_GROUP_MEMBERS else 0;
}

/// Whether GPU window metadata + inverse-indexed finish engages on uniform-rate prefill.
pub fn gpuWindowPrefillOn(geo: Geometry) bool {
    if (geo.experts < 1) return false;
    return (geo.hidden == 4096 and geo.inter == 2048 and geo.experts <= 256 and geo.topk == 8) or
        (geo.hidden == 2560 and geo.inter == 640 and geo.experts <= GPU_WINDOW_MAX_EXPERTS and geo.topk == 10);
}

/// Resolves the complete uniform-rate MoE decode/verify/prefill policy.
pub fn uniformDecodePolicy(
    geo: Geometry,
    rows: c_int,
    nslots: c_int,
    x_is_bf16: bool,
    out_is_bf16: bool,
    overrides: Overrides,
) UniformDecodePolicy {
    const prepared_mid = uniformPreparedMid(geo, rows, out_is_bf16, overrides) and x_is_bf16;
    const pair_prepared = uniformPairPrepared(prepared_mid, rows, overrides);
    const group_ask = uniformDecodeGroup(geo, rows, nslots, prepared_mid, overrides);
    const group: c_int = if (!overrides.funnel_off) group_ask else 0;
    const pair_out_tiles: c_int = if (geo.inter > 0 and @rem(geo.inter, 16) == 0) @divExact(geo.inter, 16) else 1;
    const down_out_tiles: c_int = if (geo.hidden > 0 and @rem(geo.hidden, 16) == 0) @divExact(geo.hidden, 16) else 1;
    return .{
        .prepared_mid = prepared_mid,
        .pair_prepared = pair_prepared,
        .group_ask = group_ask,
        .group = group,
        .pair_layout = groupedLayout(gemvLayout(pair_out_tiles, overrides.funnel_off), group),
        .down_layout = groupedLayout(gemvLayout(down_out_tiles, overrides.funnel_off), group),
        .pair_nsplit = pairSplitCount(geo.hidden, overrides.pair_splits),
        .uses_prefill_arm = if (rows > 0) usesPrefillArm(@intCast(rows)) else false,
        .gpu_window_prefill = gpuWindowPrefillOn(geo),
    };
}

// ---- Dense multi-row projection policy (`project_rows`) ----

pub fn isVocabHeadGeometry(in_dim: c_int, out_dim: c_int, groups: c_int) bool {
    return groups == 1 and ((in_dim == 5120 and out_dim == 129280) or (in_dim == 3072 and out_dim == 120832));
}

/// Qwen4 shared-expert trellis projections (`qwen4_exp` 2560/640 and `qwen4_moe` 2048/512): off-NAX these
/// stay on `ROWS_SMAT` (`tgrp=4, kph=1`, 128t TG) across `1..16` rows so standalone fallback matches
/// `shared_trellis` Part-B bit-for-bit.
pub fn isSharedExpertTrellisGeometry(in_dim: c_int, out_dim: c_int, groups: c_int) bool {
    return groups == 1 and
        ((in_dim == 2560 and out_dim == 1280) or
            (in_dim == 640 and out_dim == 2560) or
            (in_dim == 2048 and out_dim == 1024) or
            (in_dim == 512 and out_dim == 2048));
}

pub fn rowsFolds(g: RowsGeom) bool {
    return g.tgrp == 4 and g.nsplit == 1;
}

pub fn rowsChunk(in_dim: c_int, rows: c_int, nsplit: c_int) c_int {
    return @min(@divExact(in_dim, nsplit), @max(128, @divFloor(@divFloor(ROWS_TG_BYTES / 2, rows), 128) * 128));
}

/// Maximum rows whose dense trellis arithmetic stays bit-identical to a 1-row decode step:
/// `16` on matrix-unit GPUs (`ROWS_NAX` BF16), and on non-NAX SIMD either `ROWS_SMAT_MAX` (`16`) when
/// `ROWS_SMAT` already runs at row 1 (`smat_force = true` or `smatMinRows() <= 1`), or
/// `min(PROJECT_ROWS_MAX, smatMinRows() - 1)` (`8` by default, capped below any lowered SMAT crossover).
pub fn exactRowsMax(profile: device.Profile, overrides: Overrides) c_int {
    if (naxAvailable(profile, overrides)) return ROWS_NAX_BF16_MAX;
    if (overrides.smat_force) |forced| return if (forced) ROWS_SMAT_MAX else PROJECT_ROWS_MAX;
    const smat_min = smatMinRows();
    if (smat_min <= 1) return ROWS_SMAT_MAX;
    return @min(PROJECT_ROWS_MAX, smat_min - 1);
}

pub fn rowsMax(mode: RowsMode, profile: device.Profile, overrides: Overrides) c_int {
    if (!mode.wide or !mode.exact) return PROJECT_ROWS_MAX;
    return if (naxAvailable(profile, overrides)) NAX_ROWS_MAX else ROWS_SMAT_MAX;
}

fn rowsLaunch(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: c_int,
    nax: bool,
    smat: bool,
    profile: device.Profile,
    geom_force: ?NaxSplit,
) RowsGeom {
    if (nax) if (geom_force) |f| return .{ .tgrp = 4, .kph = f.kph, .nsplit = f.nsplit, .chunk = rowsChunk(in_dim, rows, f.nsplit), .nax = true };
    if (nax and n == 96 and profile.class == .d and m5uK6TrunkOn()) for (NAX_ULTRA_K6_WIDE) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit), .nax = true };
        }
    };
    if (nax) for (NAX_TUNED) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            if (t.skip_ultra and profile.class == .d) break;
            const base: NaxSplit = .{ .kph = t.kph, .nsplit = t.nsplit };
            const g = if (profile.class == .d)
                (if (n == 80) t.ultra_k5 else if (n == 96) t.ultra_k6 else null) orelse t.ultra_all orelse base
            else
                base;
            return .{ .tgrp = 4, .kph = g.kph, .nsplit = g.nsplit, .chunk = rowsChunk(in_dim, rows, g.nsplit), .nax = true };
        }
    };
    if (nax and n == 64 and profile.class == .d) for (NAX_ULTRA_K4) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit), .nax = true };
        }
    };
    if (nax and n == 80 and profile.class == .d) for (NAX_ULTRA_K5) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit), .nax = true };
        }
    };
    if (nax and n == 96 and profile.class == .d) for (NAX_ULTRA_K6) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit), .nax = true };
        }
    };
    if (smat) if (geom_force) |f| return .{ .tgrp = 4, .kph = f.kph, .nsplit = f.nsplit, .chunk = rowsChunk(in_dim, rows, f.nsplit), .smat = true };
    if (smat) for (SIMD_TUNED) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit), .smat = true };
        }
    };
    if (!nax and !smat) for (SIMD_SCALAR_TUNED) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim and t.groups == groups) {
            return .{ .tgrp = 4, .kph = t.kph, .nsplit = t.nsplit, .chunk = rowsChunk(in_dim, rows, t.nsplit) };
        }
    };
    if (@divExact(out_dim, 128) * groups >= 1024) return .{ .tgrp = 4, .kph = if (nax or smat) 1 else 2, .nsplit = 1, .chunk = rowsChunk(in_dim, rows, 1), .nax = nax, .smat = smat };
    const blocks = @divExact(in_dim, 128);
    const tgs = groups * @divExact(out_dim, @as(c_int, if (nax or smat) 128 else 32));
    var nsplit: c_int = 1;
    while (nsplit < blocks and (@rem(blocks, nsplit) != 0 or @divExact(in_dim, nsplit) > 512 or tgs * nsplit < 320)) nsplit += 1;
    if (nax) return .{ .tgrp = 4, .kph = 1, .nsplit = nsplit, .chunk = rowsChunk(in_dim, rows, nsplit), .nax = true };
    if (smat) return .{ .tgrp = 4, .kph = 1, .nsplit = nsplit, .chunk = rowsChunk(in_dim, rows, nsplit), .smat = true };
    return .{ .tgrp = if (rows >= 2) 2 else 1, .kph = 4, .nsplit = nsplit, .chunk = rowsChunk(in_dim, rows, nsplit) };
}

/// Resolves dense multi-row launch geometry when NAX vs SIMD is already chosen.
pub fn rowsGeometryFor(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: c_int,
    nax: bool,
    profile: device.Profile,
    geom_force: ?NaxSplit,
) RowsGeom {
    return rowsGeometryArm(in_dim, out_dim, rows, groups, n, nax, false, profile, geom_force);
}

/// Resolves dense multi-row launch geometry for an explicit `(nax, smat)` arm selection.
pub fn rowsGeometryArm(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: c_int,
    nax: bool,
    smat: bool,
    profile: device.Profile,
    geom_force: ?NaxSplit,
) RowsGeom {
    var g = rowsLaunch(in_dim, out_dim, rows, groups, n, nax, smat and !nax, profile, geom_force);
    if (g.nax) {
        g.r32 = true;
        g.sw = true;
        const k_slice = @divExact(in_dim, g.nsplit);
        if (g.kph == 2 and rows <= PROJECT_ROWS_MAX and k_slice <= 2048) {
            // Stay inside 4 KiB (`ROW_CAP=8` = 2048 halves): collapse single-chunk slices (`rows * k_slice <= 2048`)
            // into one pass (1 barrier, full 8-SG parallel prep), and size multi-chunk slices for `NBUF=2` double buffering.
            const cap_halves: c_int = @divExact(ROWS_TG_BYTES, 4);
            g.chunk = if (@as(i64, rows) * @as(i64, k_slice) <= cap_halves)
                k_slice
            else
                @min(k_slice, @max(128, @divFloor(@divFloor(@divExact(cap_halves, 2), rows), 128) * 128));
        }
        if (@rem(k_slice, g.kph * 32) == 0 and @rem(g.chunk, g.kph * 32) == 0) g.unr = 2;
    }
    return g;
}

/// Wide Hy4.1-Flash dense trunk shapes (`NAX_ULTRA_SCALAR_R1`) routed to the single-row scalar SIMD
/// arm (`rows_thru_counted_1_1_4`) at `rows == 1` only on `Class.d` NAX (`n == 80 or n == 96`,
/// `groups == 1`), avoiding 16-row MMA lane padding at `rows == 1` while keeping `rows >= 2` and
/// narrow shapes (`3072->1536`, `1536->3072`, `3072->1024`) strictly on tuned `rows_nax`.
pub fn preferUltraScalarRow1(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, profile: device.Profile) bool {
    if (profile.class != .d or rows != 1 or groups != 1 or (n != 80 and n != 96)) return false;
    for (NAX_ULTRA_SCALAR_R1) |t| {
        if (t.in_dim == in_dim and t.out_dim == out_dim) return true;
    }
    return false;
}

/// Resolves dense multi-row launch geometry from mode, device profile, and test/bench overrides.
pub fn rowsGeometry(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: c_int,
    mode: RowsMode,
    profile: device.Profile,
    nax_force: ?bool,
    geom_force: ?NaxSplit,
    overrides: Overrides,
) RowsGeom {
    const nax_avail = naxAvailable(profile, overrides);
    const ultra_scalar_r1 = nax_avail and preferUltraScalarRow1(in_dim, out_dim, rows, groups, n, profile);
    const nax_want = nax_force orelse if (ultra_scalar_r1) false else if (mode.exact) (!isVocabHeadGeometry(in_dim, out_dim, groups) or mode.lm_head_nax_all or (mode.lm_head_nax and rows > PROJECT_ROWS_MAX)) else rows >= 2;
    const nax = nax_want and nax_avail;
    // Off-NAX: keep scalar `ROWS_SOURCE` at `1..8` rows on trunk/head (1.2-1.7x faster than `simdgroup_matrix`
    // at `rows=1..4` and bit-identical across `1..8`), switching to `ROWS_SMAT` at `9..16` (1.8-9.2x faster than
    // `gemm_simdmat`) and on Qwen4 shared-expert banks (`1..16`, matching `shared_trellis` Part-B bit-for-bit).
    const smat_min_r = smatMinRows();
    const smat_auto = !ultra_scalar_r1 and
        (!isVocabHeadGeometry(in_dim, out_dim, groups) or !nax_avail) and
        (rows >= smat_min_r or isSharedExpertTrellisGeometry(in_dim, out_dim, groups)) and
        (nax_force orelse true);
    const smat = if (nax) false else (overrides.smat_force orelse smat_auto);
    return rowsGeometryArm(in_dim, out_dim, rows, groups, n, nax, smat, profile, geom_force);
}

// ---- Host-tier unit tests (pure, MLX-free, geometry-keyed) ----

const ok_os: device.Os = .{ .major = 26, .minor = 4 };
const prof_m5_max = device.Profile.from("applegpu_g17s", ok_os, false);
const prof_m5_ultra = device.Profile.from("applegpu_g17d", ok_os, false);
const prof_m4_max = device.Profile.from("applegpu_g16s", ok_os, false);
const prof_m1_max = device.Profile.from("applegpu_g13c", ok_os, false);

test "exl3 policy: ragged decode matrix across all three SharedModes, geometries, TP widths, rows, and profiles" {
    const t = std.testing;
    const GeoCase = struct {
        geo: Geometry,
        want_uf_prep: bool,
        want_none_prep_1: bool,
        want_none_prep_2: bool,
        want_group_ok: bool,
        want_gated_1: GatedFoldMode,
        want_gated_2: GatedFoldMode,
        want_nax_3: bool,
        want_pair_nsplit: c_int,
        want_down_nsplit: c_int,
    };
    const cases = [_]GeoCase{
        // 5120x2304 TP1
        .{ .geo = .{ .hidden = 5120, .inter = 2304, .experts = 256, .topk = 8 }, .want_uf_prep = true, .want_none_prep_1 = true, .want_none_prep_2 = true, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = true, .want_pair_nsplit = 4, .want_down_nsplit = 4 },
        // 5120x1152 TP2
        .{ .geo = .{ .hidden = 5120, .inter = 1152, .experts = 256, .topk = 8 }, .want_uf_prep = true, .want_none_prep_1 = true, .want_none_prep_2 = true, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = true, .want_pair_nsplit = 4, .want_down_nsplit = 4 },
        // 5120x576 TP4: 576 % 128 == 64 != 0 -> prepared off, shared NAX off, gated fold stays fused
        .{ .geo = .{ .hidden = 5120, .inter = 576, .experts = 256, .topk = 8 }, .want_uf_prep = false, .want_none_prep_1 = false, .want_none_prep_2 = false, .want_group_ok = true, .want_gated_1 = .fused, .want_gated_2 = .fused, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 5120x512 minimum wide prepared width
        .{ .geo = .{ .hidden = 5120, .inter = 512, .experts = 256, .topk = 8 }, .want_uf_prep = true, .want_none_prep_1 = true, .want_none_prep_2 = true, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = true, .want_pair_nsplit = 4, .want_down_nsplit = 4 },
        // 5120x384 below 512 guard -> prepared off, shared NAX off
        .{ .geo = .{ .hidden = 5120, .inter = 384, .experts = 256, .topk = 8 }, .want_uf_prep = false, .want_none_prep_1 = false, .want_none_prep_2 = false, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 2560x640 narrow gated geometry
        .{ .geo = .{ .hidden = 2560, .inter = 640, .experts = 512, .topk = 10 }, .want_uf_prep = false, .want_none_prep_1 = true, .want_none_prep_2 = true, .want_group_ok = false, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 4096x2048 large square-scale geometry
        .{ .geo = .{ .hidden = 4096, .inter = 2048, .experts = 256, .topk = 8 }, .want_uf_prep = false, .want_none_prep_1 = false, .want_none_prep_2 = true, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 1536x1536 large square-scale threshold (prepared from rows=1 up)
        .{ .geo = .{ .hidden = 1536, .inter = 1536, .experts = 64, .topk = 8 }, .want_uf_prep = false, .want_none_prep_1 = true, .want_none_prep_2 = true, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 256x128 small 128-multiple test geometry
        .{ .geo = .{ .hidden = 256, .inter = 128, .experts = 8, .topk = 2 }, .want_uf_prep = false, .want_none_prep_1 = false, .want_none_prep_2 = false, .want_group_ok = true, .want_gated_1 = .split_down_prep, .want_gated_2 = .both_prep, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
        // 192x128 non-128-multiple hidden dim
        .{ .geo = .{ .hidden = 192, .inter = 128, .experts = 8, .topk = 2 }, .want_uf_prep = false, .want_none_prep_1 = false, .want_none_prep_2 = false, .want_group_ok = true, .want_gated_1 = .fused, .want_gated_2 = .fused, .want_nax_3 = false, .want_pair_nsplit = 1, .want_down_nsplit = 1 },
    };

    const profiles = [_]device.Profile{ prof_m5_max, prof_m5_ultra, prof_m4_max, prof_m1_max };
    for (profiles) |prof| {
        const scope = device.withProfile(prof);
        defer scope.end();
        const is_nax = prof.has(.matrix_g17);
        for (cases) |c| {
            for ([_]c_int{ 1, 2, 3, 4, 8, 9, 16, 17 }) |rows| {
                const nslots = rows * c.geo.topk;
                const in_decode = rows <= 16;

                // Mode 1: .none
                const p_none = decodePolicyCurrent(.none, c.geo, rows, nslots, true, .{});
                try t.expect(p_none.eligible);
                const want_none_prep = if (rows == 1) c.want_none_prep_1 else c.want_none_prep_2;
                try t.expectEqual(want_none_prep, p_none.prepared);
                try t.expectEqual(if (want_none_prep) PairKind.prepared else PairKind.fused, p_none.pair_kind);
                try t.expectEqual(if (want_none_prep) DownKind.prepared else DownKind.fused, p_none.down_kind);
                const group_min: c_int = if (c.want_group_ok) 2 else ROUTED_NAX_MIN_ROWS;
                // Widened prepared-grouped window: the narrow `2560x640` `.none` chain keeps
                // `group = 2` through `17..32` rows (detail below); every other `17..32` wide
                // fallback widens to `group = 4`, and `rows > PREPARED_GROUPED_ROWS_MAX` stays 4.
                const wide = preparedGroupedWindowOn(c.geo, rows);
                const want_none_group: c_int = if (want_none_prep and rows >= group_min and nslots <= DECODE_GROUP_MAX_SLOTS)
                    (if (rows > 16 and !wide) 4 else 2)
                else
                    0;
                try t.expectEqual(want_none_group, p_none.group);
                try t.expect(!p_none.shared_nax);
                try t.expect(!p_none.shared_first);

                // Mode 2: .ungated_fused
                const p_uf = decodePolicyCurrent(.ungated_fused, c.geo, rows, nslots, true, .{});
                const want_uf_elig = c.want_uf_prep and in_decode;
                try t.expectEqual(want_uf_elig, p_uf.eligible);
                try t.expectEqual(want_uf_elig, p_uf.prepared);
                try t.expect(p_uf.shared_first);
                const want_uf_group: c_int = if (want_uf_elig and rows >= group_min and nslots <= DECODE_GROUP_MAX_SLOTS) 2 else 0;
                try t.expectEqual(want_uf_group, p_uf.group);
                const want_snax = want_uf_elig and is_nax and rows >= 1 and c.want_nax_3;
                const want_ssmat = want_uf_elig and !is_nax and rows > PROJECT_ROWS_MAX and rows <= ROWS_SMAT_MAX and c.want_nax_3;
                try t.expectEqual(want_snax, p_uf.shared_nax);
                try t.expectEqual(want_ssmat, p_uf.shared_smat);
                try t.expectEqual(if (want_snax or want_ssmat) c.want_pair_nsplit else 1, p_uf.shared_pair_nsplit);
                try t.expectEqual(if (want_snax or want_ssmat) c.want_down_nsplit else 1, p_uf.shared_down_nsplit);

                // Mode 3: .gated_rider (1..16 eligible on non-wide geometries; 17 ineligible)
                const p_gr = decodePolicyCurrent(.gated_rider, c.geo, rows, nslots, false, .{});
                try t.expectEqual(!c.want_uf_prep and in_decode, p_gr.eligible);
                try t.expectEqual(if (rows == 1) c.want_gated_1 else c.want_gated_2, p_gr.gated_mode);
                try t.expectEqual(@as(c_int, 0), p_gr.group);
                try t.expect(!p_gr.shared_nax);
                try t.expect(!p_gr.shared_first);
                if (c.want_gated_1 == .fused) {
                    try t.expectEqual(PairKind.fused, p_gr.pair_kind);
                    try t.expectEqual(DownKind.fused, p_gr.down_kind);
                    try t.expect(!p_gr.prepared);
                } else {
                    try t.expectEqual(if (rows == 1) PairKind.split else PairKind.prepared, p_gr.pair_kind);
                    try t.expectEqual(DownKind.prepared, p_gr.down_kind);
                    try t.expect(p_gr.prepared);
                }
            }
        }
    }
}

test "exl3 policy: shared NAX guards, splits, row spans, OS floor, QA withhold, and failure latch" {
    const t = std.testing;
    const g_tp1: Geometry = .{ .hidden = 5120, .inter = 2304, .topk = 8 };
    const g_tp2: Geometry = .{ .hidden = 5120, .inter = 1152, .topk = 8 };
    const g_tp4: Geometry = .{ .hidden = 5120, .inter = 576, .topk = 8 };
    const g_512: Geometry = .{ .hidden = 5120, .inter = 512, .topk = 8 };
    const g_384: Geometry = .{ .hidden = 5120, .inter = 384, .topk = 8 };

    // Rows boundary: 1..16 active on M5 NAX for TP1/TP2/512; 17 off; TP4 (576%128!=0) and 384 (<512) always off.
    for ([_]c_int{ 1, 2, 3, 4, 8, 9, 16, 17 }) |rows| {
        const in_band = rows >= 1 and rows <= 16;
        try t.expectEqual(in_band, sharedNaxActive(g_tp1, rows, prof_m5_max, true, .{}));
        try t.expectEqual(in_band, sharedNaxActive(g_tp2, rows, prof_m5_ultra, true, .{}));
        try t.expectEqual(in_band, sharedNaxActive(g_512, rows, prof_m5_max, true, .{}));
        try t.expect(!sharedNaxActive(g_tp4, rows, prof_m5_max, true, .{}));
        try t.expect(!sharedNaxActive(g_384, rows, prof_m5_max, true, .{}));
        // Non-NAX hardware (M1..M4), missing scales, OS below 26.2, QA withhold, shared_nax_off, failure latch.
        try t.expect(!sharedNaxActive(g_tp1, rows, prof_m4_max, true, .{}));
        try t.expect(!sharedNaxActive(g_tp1, rows, prof_m1_max, true, .{}));
        try t.expect(!sharedNaxActive(g_tp1, rows, prof_m5_max, false, .{}));
        try t.expect(!sharedNaxActive(g_tp1, rows, device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 1 }, false), true, .{}));
        try t.expect(!sharedNaxActive(g_tp1, rows, device.Profile.from("applegpu_g17s", ok_os, true), true, .{}));
        try t.expect(!sharedNaxActive(g_tp1, rows, prof_m5_max, true, .{ .shared_nax_off = true }));
        try t.expect(!sharedNaxActive(g_tp1, rows, prof_m5_max, true, .{ .gemm_nax_failed = true }));
    }
    try t.expect(!sharedNaxActive(.{ .hidden = 0, .inter = 1024 }, 4, prof_m5_max, true, .{}));

    // Shared NAX split counts across release, TP, small, and non-positive dims.
    try t.expectEqual(@as(c_int, 4), sharedPairNsplit(5120));
    try t.expectEqual(@as(c_int, 4), sharedPairNsplit(2560));
    try t.expectEqual(@as(c_int, 4), sharedPairNsplit(1536));
    try t.expectEqual(@as(c_int, 2), sharedPairNsplit(256));
    try t.expectEqual(@as(c_int, 1), sharedPairNsplit(128));
    try t.expectEqual(@as(c_int, 1), sharedPairNsplit(0));
    try t.expectEqual(@as(c_int, 1), sharedPairNsplit(-512));

    try t.expectEqual(@as(c_int, 4), sharedDownNsplit(2304));
    try t.expectEqual(@as(c_int, 4), sharedDownNsplit(1152));
    try t.expectEqual(@as(c_int, 4), sharedDownNsplit(576));
    try t.expectEqual(@as(c_int, 4), sharedDownNsplit(512));
    try t.expectEqual(@as(c_int, 2), sharedDownNsplit(32));
    try t.expectEqual(@as(c_int, 1), sharedDownNsplit(16));
    try t.expectEqual(@as(c_int, 1), sharedDownNsplit(0));
    try t.expectEqual(@as(c_int, 1), sharedDownNsplit(-64));

    // SIMD shared-rows span: 3 for 3/5/6/9, 4 for 4/7/8/10..16, 2 otherwise.
    for ([_]struct { r: c_int, span: c_int }{
        .{ .r = 1, .span = 2 }, .{ .r = 2, .span = 2 },  .{ .r = 3, .span = 3 }, .{ .r = 4, .span = 4 },
        .{ .r = 5, .span = 3 }, .{ .r = 6, .span = 3 },  .{ .r = 7, .span = 4 }, .{ .r = 8, .span = 4 },
        .{ .r = 9, .span = 3 }, .{ .r = 16, .span = 4 },
    }) |c| try t.expectEqual(c.span, sharedRowsSpan(c.r));
}

test "exl3 policy: 2560x640 grouping agrees across none, ungated_fused, gated_rider, and uniform decode" {
    const t = std.testing;
    const g_2560: Geometry = .{ .hidden = 2560, .inter = 640, .experts = 512, .topk = 10 };
    const g_5120: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 256, .topk = 8 };

    // On 2560x640 with prepared forced true, ALL modes skip default group=2 at rows=4.
    const force_prep: Overrides = .{ .prepared = true };
    const p_none = decodePolicy(.none, g_2560, 4, 40, prof_m5_max, false, force_prep);
    const p_uf = decodePolicy(.ungated_fused, g_2560, 4, 40, prof_m5_max, true, force_prep);
    const p_gr = decodePolicy(.gated_rider, g_2560, 4, 40, prof_m5_max, false, .{});
    const p_uni = uniformDecodePolicy(g_2560, 4, 40, true, true, .{});
    try t.expect(p_none.prepared and p_uf.eligible and p_gr.eligible and p_uni.prepared_mid);
    try t.expectEqual(@as(c_int, 0), p_none.group);
    try t.expectEqual(@as(c_int, 0), p_uf.group);
    try t.expectEqual(@as(c_int, 0), p_gr.group);
    try t.expectEqual(@as(c_int, 0), p_uni.group);

    // Explicit group override still engages on .none, .ungated_fused, and uniform decode; >2 drops tiles to 1.
    const force_g4: Overrides = .{ .prepared = true, .group = 4 };
    const p_uf_g4 = decodePolicy(.ungated_fused, g_2560, 4, 40, prof_m5_max, true, force_g4);
    try t.expectEqual(@as(c_int, 4), p_uf_g4.group);
    try t.expectEqual(@as(c_int, 2), p_uf_g4.pair_base_layout.tiles);
    try t.expectEqual(@as(c_int, 1), p_uf_g4.pair_layout.tiles);
    try t.expectEqual(@as(c_int, 1), p_uf_g4.down_layout.tiles);

    // On 5120x2304, group=2 engages for rows>=2 while nslots<=512, and turns off past 512 or under funnel_off / group=0.
    try t.expectEqual(@as(c_int, 2), decodePolicy(.ungated_fused, g_5120, 4, 32, prof_m5_max, true, .{}).group);
    try t.expectEqual(@as(c_int, 2), decodePolicy(.ungated_fused, g_5120, 4, 32, prof_m5_max, true, .{}).pair_layout.tiles);
    try t.expectEqual(@as(c_int, 0), decodePolicy(.ungated_fused, g_5120, 4, 513, prof_m5_max, true, .{}).group);
    try t.expectEqual(@as(c_int, 0), decodePolicy(.ungated_fused, g_5120, 4, 32, prof_m5_max, true, .{ .funnel_off = true }).group);
    try t.expectEqual(@as(c_int, 0), decodePolicy(.ungated_fused, g_5120, 4, 32, prof_m5_max, true, .{ .group = 0 }).group);
}

test "exl3 policy: overrides, tile-major funnel gate, prefill-only gate, topk caps, and gatedFoldMode" {
    const t = std.testing;
    const g_wide: Geometry = .{ .hidden = 5120, .inter = 2304, .topk = 8, .tile_major = true };
    const g_narrow: Geometry = .{ .hidden = 2560, .inter = 640, .topk = 10, .tile_major = true };

    // tile_major requires funnel on across all three modes.
    for ([_]SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        const geo = if (mode == .gated_rider) g_narrow else g_wide;
        try t.expect(decodePolicy(mode, geo, 2, 16, prof_m5_max, true, .{}).eligible);
        try t.expect(!decodePolicy(mode, geo, 2, 16, prof_m5_max, true, .{ .funnel_off = true }).eligible);
    }

    // prefill_only disables decode across all three modes.
    var pf = g_wide;
    pf.prefill_only = true;
    for ([_]SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expect(!decodePolicy(mode, pf, 2, 16, prof_m5_max, true, .{ .prepared = mode != .gated_rider }).eligible);
    }

    // topk=32 fits .none and .gated_rider, but .ungated_fused reserves 1 simdgroup for the shared expert (max 31).
    const g_k32: Geometry = .{ .hidden = 5120, .inter = 2304, .topk = 32 };
    try t.expect(decodePolicy(.none, g_k32, 1, 32, prof_m5_max, false, .{}).eligible);
    try t.expect(!decodePolicy(.ungated_fused, g_k32, 1, 32, prof_m5_max, true, .{}).eligible);
    try t.expect(decodePolicy(.ungated_fused, .{ .hidden = 5120, .inter = 2304, .topk = 31 }, 1, 31, prof_m5_max, true, .{}).eligible);
    try t.expect(decodePolicy(.gated_rider, .{ .hidden = 2560, .inter = 640, .topk = 32 }, 1, 32, prof_m5_max, false, .{}).eligible);
    try t.expect(!decodePolicy(.none, .{ .hidden = 5120, .inter = 2304, .topk = 33 }, 1, 33, prof_m5_max, false, .{}).eligible);

    // prepared override swaps .ungated_fused vs .gated_rider eligibility; shared_first override flips default per mode.
    try t.expect(modeAdmitsBank(.ungated_fused, g_wide, .{}));
    try t.expect(!modeAdmitsBank(.ungated_fused, g_wide, .{ .prepared = false }));
    try t.expect(modeAdmitsBank(.gated_rider, g_wide, .{ .prepared = false }));
    try t.expect(!decodePolicy(.ungated_fused, g_wide, 2, 16, prof_m5_max, true, .{ .prepared = false }).eligible);
    try t.expect(decodePolicy(.gated_rider, g_wide, 2, 16, prof_m5_max, false, .{ .prepared = false }).eligible);
    try t.expect(!decodePolicy(.ungated_fused, g_wide, 2, 16, prof_m5_max, true, .{ .shared_first = false }).shared_first);
    try t.expect(decodePolicy(.gated_rider, g_narrow, 2, 20, prof_m5_max, false, .{ .shared_first = true }).shared_first);

    // gated_fold override applies on 128-multiple dims, but non-128-multiple dims always stay .fused.
    for ([_]GatedFoldMode{ .fused, .down_prep, .both_prep, .split_down_prep }) |m| {
        try t.expectEqual(m, gatedFoldMode(g_narrow, 1, .{ .gated_fold = m }));
        try t.expectEqual(GatedFoldMode.fused, gatedFoldMode(.{ .hidden = 5120, .inter = 576 }, 1, .{ .gated_fold = m }));
    }

    // pair_splits override supersedes the Class.d 5120 -> <=640 default (4) across all ragged modes
    // (while still clamping to PAIR_PREPARED_CAP when forced below the TG buffer cap).
    const g_tp4: Geometry = .{ .hidden = 5120, .inter = 640, .experts = 384, .topk = 6, .tile_major = true };
    for ([_]SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expectEqual(@as(u32, 4), decodePolicy(mode, g_tp4, 2, 12, prof_m5_ultra, true, .{}).pair_nsplit);
        try t.expectEqual(@as(u32, 2), decodePolicy(mode, g_tp4, 2, 12, prof_m5_ultra, true, .{ .pair_splits = 2 }).pair_nsplit);
        try t.expectEqual(@as(u32, 8), decodePolicy(mode, g_tp4, 2, 12, prof_m5_ultra, true, .{ .pair_splits = 8 }).pair_nsplit);
        try t.expectEqual(@as(u32, 2), decodePolicy(mode, g_tp4, 2, 12, prof_m5_ultra, true, .{ .pair_splits = 1 }).pair_nsplit);
    }
}

test "exl3 policy: uniform decode, prepared-mid, prefill routing, splits, layout, and one-row coop" {
    const t = std.testing;
    const g_4096: Geometry = .{ .hidden = 4096, .inter = 2048, .experts = 256, .topk = 8 };
    const g_2560: Geometry = .{ .hidden = 2560, .inter = 640, .experts = 512, .topk = 10 };
    const g_5120: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 256, .topk = 8 };

    // 4096x2048: prepared_mid rows 1..8 (bf16), pair_prepared rows 2..8, group=2 rows 2..8, gpuWindowPrefillOn true.
    for ([_]c_int{ 1, 2, 4, 8, 9, 16, 17 }) |rows| {
        const p = uniformDecodePolicy(g_4096, rows, rows * 8, true, true, .{});
        const want_mid = rows <= 8;
        try t.expectEqual(want_mid, p.prepared_mid);
        try t.expectEqual(want_mid and rows >= 2, p.pair_prepared);
        try t.expectEqual(if (want_mid and rows >= 2) @as(c_int, 2) else 0, p.group);
        try t.expectEqual(rows > 16, p.uses_prefill_arm);
        try t.expect(p.gpu_window_prefill);
    }
    // Non-bf16 disables uniform prepared_mid unless overridden; pair_selfprep and grouped_off overrides apply.
    try t.expect(!uniformDecodePolicy(g_4096, 4, 32, false, true, .{}).prepared_mid);
    try t.expect(!uniformDecodePolicy(g_4096, 4, 32, true, false, .{}).prepared_mid);
    try t.expect(uniformDecodePolicy(g_4096, 4, 32, true, false, .{ .prepared_mid = true }).prepared_mid);
    try t.expect(!uniformDecodePolicy(g_4096, 4, 32, true, true, .{ .pair_selfprep = true }).pair_prepared);
    try t.expectEqual(@as(c_int, 0), uniformDecodePolicy(g_4096, 4, 32, true, true, .{ .grouped_off = true }).group);
    try t.expectEqual(@as(c_int, 0), uniformDecodePolicy(g_4096, 4, 32, true, true, .{ .funnel_off = true }).group);
    try t.expectEqual(@as(c_int, 2), uniformDecodePolicy(g_4096, 4, 32, true, true, .{ .funnel_off = true }).group_ask);

    // 2560x640: prepared_mid rows 2..9 (bf16), never row 1 or row 10; group=0 for rows<=8, group=2 at row 9; gpuWindowPrefillOn true up to 512 experts.
    for ([_]c_int{ 1, 2, 4, 8, 9, 10, 16 }) |rows| {
        const p = uniformDecodePolicy(g_2560, rows, rows * 10, true, true, .{});
        const want_mid = rows >= 2 and rows <= 9;
        try t.expectEqual(want_mid, p.prepared_mid);
        try t.expectEqual(want_mid, p.pair_prepared);
        try t.expectEqual(if (want_mid and rows >= ROUTED_NAX_MIN_ROWS) @as(c_int, 2) else 0, p.group);
        try t.expect(p.gpu_window_prefill);
    }
    // 2048x512 (Qwen4-35B): prepared_mid rows 2..32 in the widened prepared-grouped window (bf16),
    // group=0 for rows 2..8, group=2 (OTPT=2) for rows 9..32; uses_prefill_arm matches root.zig:238
    // (non-verify `rows > DECODE_ROWS_MAX`); gpuWindowPrefillOn false.
    const g_2048: Geometry = .{ .hidden = 2048, .inter = 512, .experts = 256, .topk = 8 };
    for ([_]c_int{ 1, 2, 4, 8, 9, 12, 16, 17, 20, 24, 32, 33 }) |rows| {
        const p = uniformDecodePolicy(g_2048, rows, rows * 8, true, true, .{});
        const want_mid = rows >= 2 and rows <= PREPARED_GROUPED_ROWS_MAX;
        try t.expectEqual(want_mid, p.prepared_mid);
        try t.expectEqual(want_mid, p.pair_prepared);
        const want_g: c_int = if (want_mid and rows >= ROUTED_NAX_MIN_ROWS) 2 else 0;
        try t.expectEqual(want_g, p.group);
        if (want_g == 2) {
            try t.expectEqual(@as(c_int, 2), p.pair_layout.tiles);
            try t.expectEqual(@as(c_int, 2), p.down_layout.tiles);
        }
        try t.expectEqual(rows > @as(c_int, @intCast(DECODE_ROWS_MAX)), p.uses_prefill_arm);
        try t.expect(!p.gpu_window_prefill);
    }
    // Prepared-grouped window predicates: uniform `2048x512` joins at 2..32, ragged `2560x640`
    // joins at 9..32, and the wide `5120x*` fallback never joins (keeps `group = 4` at 17..32);
    // non-bf16, `experts > 256`, and `topk != 8` stay outside the uniform `2048x512` window.
    try t.expect(preparedGroupedWindowOn(g_2048, 2));
    try t.expect(preparedGroupedWindowOn(g_2048, 17));
    try t.expect(preparedGroupedWindowOn(g_2048, 32));
    try t.expect(!preparedGroupedWindowOn(g_2048, 1));
    try t.expect(!preparedGroupedWindowOn(g_2048, 33));
    try t.expect(preparedGroupedWindowOn(g_2560, 9));
    try t.expect(preparedGroupedWindowOn(g_2560, 20));
    try t.expect(preparedGroupedWindowOn(g_2560, 32));
    try t.expect(!preparedGroupedWindowOn(g_2560, 8));
    try t.expect(!preparedGroupedWindowOn(g_2560, 33));
    try t.expect(!preparedGroupedWindowOn(g_5120, 20));
    try t.expect(!uniformPreparedMid(g_2048, 20, false, .{}));
    try t.expect(!uniformDecodePolicy(.{ .hidden = 2048, .inter = 512, .experts = 300, .topk = 8 }, 20, 160, true, true, .{}).prepared_mid);
    try t.expect(!uniformDecodePolicy(.{ .hidden = 2048, .inter = 512, .experts = 256, .topk = 4 }, 20, 80, true, true, .{}).prepared_mid);
    // Ragged `2560x640` `.none`: `group = 2` (OTPT=2) through the widened window on both NAX
    // (explicit `routed_nax_off`) and non-NAX SIMD, `group = 4` (OTPT=1) past 32;
    // `.ungated_fused` and `.gated_rider` stay capped at `DECODE_ROWS_MAX` (never widened).
    const dp20 = decodePolicy(.none, g_2560, 20, 200, prof_m5_max, false, .{ .routed_nax_off = true });
    try t.expectEqual(@as(c_int, 2), dp20.group);
    try t.expectEqual(@as(c_int, 2), dp20.pair_layout.tiles);
    try t.expectEqual(@as(c_int, 2), dp20.down_layout.tiles);
    try t.expect(!dp20.routed_nax_prefill);
    try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp20, 20, 200, 10, 0, false, false, false, true, true, true));
    const dp32 = decodePolicy(.none, g_2560, 32, 320, prof_m4_max, false, .{});
    try t.expectEqual(@as(c_int, 2), dp32.group);
    try t.expectEqual(@as(c_int, 2), dp32.pair_layout.tiles);
    try t.expectEqual(@as(c_int, 2), dp32.down_layout.tiles);
    const dp33 = decodePolicy(.none, g_2560, 33, 330, prof_m5_max, false, .{ .routed_nax_off = true });
    try t.expectEqual(@as(c_int, 4), dp33.group);
    try t.expectEqual(@as(c_int, 1), dp33.pair_layout.tiles);
    try t.expectEqual(@as(c_int, 1), dp33.down_layout.tiles);
    try t.expectEqual(@as(c_int, 4), decodePolicy(.none, g_5120, 20, 160, prof_m5_max, false, .{}).group);
    try t.expectEqual(@as(c_int, 0), decodePolicy(.none, g_2560, 20, DECODE_GROUP_MAX_SLOTS + 1, prof_m5_max, false, .{ .routed_nax_off = true }).group);
    try t.expect(!decodePolicy(.gated_rider, g_2560, 20, 200, prof_m5_max, false, .{}).eligible);
    try t.expect(!decodePolicy(.ungated_fused, g_2560, 20, 200, prof_m5_max, true, .{ .prepared = true }).eligible);
    try t.expect(!decodePolicy(.ungated_fused, g_5120, 20, 160, prof_m5_max, true, .{}).eligible);
    try t.expect(!uniformDecodePolicy(g_2048, 9, 72, false, true, .{}).prepared_mid);
    try t.expect(!uniformDecodePolicy(g_2048, 9, 72, true, false, .{}).prepared_mid);
    try t.expectEqual(@as(c_int, 0), uniformDecodePolicy(g_2048, 9, 72, true, true, .{ .grouped_off = true }).group);
    try t.expectEqual(@as(c_int, 0), uniformDecodePolicy(g_2048, 9, 72, true, true, .{ .funnel_off = true }).group);
    try t.expect(!gpuWindowPrefillOn(.{ .hidden = 2560, .inter = 640, .experts = 513, .topk = 10 }));
    try t.expect(!gpuWindowPrefillOn(g_5120));
    try t.expect(!uniformDecodePolicy(g_5120, 4, 32, true, true, .{}).prepared_mid);

    // Pair K-split counts and PAIR_PREPARED_CAP overflow escalation.
    try t.expectEqual(@as(u32, 2), pairSplitCount(5120, null));
    try t.expectEqual(@as(u32, 2), pairSplitCount(2560, null));
    try t.expectEqual(@as(u32, 2), pairSplitCount(7680, null));
    try t.expectEqual(@as(u32, 4), pairSplitCount(8192, null));
    try t.expectEqual(@as(u32, 8), pairSplitCount(16384, null));
    try t.expectEqual(@as(u32, 31), pairSplitCount(3968, null));
    try t.expectEqual(@as(u32, 1), pairSplitCount(3840, 1));
    try t.expectEqual(@as(u32, 2), pairSplitCount(4096, 1));
    try t.expectEqual(@as(u32, 1), pairSplitCount(0, null));
    try t.expectEqual(@as(u32, 1), pairSplitCount(192, null));
    try t.expectEqual(@as(u32, 4), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 640 }, prof_m5_ultra, null));
    try t.expectEqual(@as(u32, 4), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 576 }, prof_m5_ultra, null));
    try t.expectEqual(@as(u32, 2), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 1152 }, prof_m5_ultra, null));
    try t.expectEqual(@as(u32, 2), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 2304 }, prof_m5_ultra, null));
    try t.expectEqual(@as(u32, 2), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 640 }, prof_m5_max, null));
    try t.expectEqual(@as(u32, 2), pairSplitCountForGeo(.{ .hidden = 5120, .inter = 640 }, prof_m5_ultra, 2));

    // gemvLayout and oneRowCoopServes.
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 2 }, gemvLayout(40, false));
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 1 }, gemvLayout(41, false));
    try t.expectEqual(GemvLayout{ .funnel = false, .tiles = 1 }, gemvLayout(40, true));
    try t.expect(oneRowCoopServes(160, 40, false));
    try t.expect(!oneRowCoopServes(160, 40, true));
    try t.expect(!oneRowCoopServes(164, 40, false));
    try t.expect(!oneRowCoopServes(160, 41, false));
    try t.expect(!oneRowCoopServes(0, 40, false));
}

test "exl3 policy: NAX_TUNED and NAX_ULTRA_K6 dense-rows geometry across GPU classes, vocab heads, and shared shapes" {
    const t = std.testing;
    const exact_wide: RowsMode = .{ .exact = true, .wide = true };

    // M5 Max (g17s): tuned entries engage with UNR=2; shared-expert shapes stay kph=1, nsplit>=2; vocab head stays SIMD.
    {
        const scope = device.withProfile(prof_m5_max);
        defer scope.end();
        const p = device.current();
        try t.expectEqual(@as(c_int, 64), rowsMax(exact_wide, p, .{}));
        try t.expectEqual(@as(c_int, 16), rowsMax(exact_wide, p, .{ .gemm_nax_failed = true }));

        const g_5120 = rowsGeometry(5120, 1792, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(g_5120.nax and g_5120.kph == 4 and g_5120.nsplit == 5 and g_5120.unr == 2);

        const g_2560 = rowsGeometry(2560, 16384, 16, 1, 64, exact_wide, p, null, null, .{});
        try t.expect(g_2560.nax and g_2560.kph == 4 and g_2560.nsplit == 5 and g_2560.unr == 2 and g_2560.chunk == 256);

        for ([_][2]c_int{ .{ 2560, 1280 }, .{ 640, 2560 } }) |sh| {
            const g_sh = rowsGeometry(sh[0], sh[1], 4, 1, 64, exact_wide, p, null, null, .{});
            try t.expect(g_sh.nax and g_sh.kph == 1 and g_sh.nsplit >= 2 and !rowsFolds(g_sh));
        }

        // Vocab heads stay SIMD under exact without lm_head_nax, and switch to NAX only past PROJECT_ROWS_MAX when opted in.
        const lm_mode: RowsMode = .{ .exact = true, .wide = true, .lm_head_nax = true };
        const lm_no_nax = rowsGeometry(5120, 129280, 9, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(!lm_no_nax.nax and !lm_no_nax.smat and lm_no_nax.nsplit == 1);
        try t.expect(!rowsGeometry(5120, 129280, 8, 1, 96, lm_mode, p, null, null, .{}).nax);
        const lm_nax = rowsGeometry(5120, 129280, 9, 1, 96, lm_mode, p, null, null, .{});
        try t.expect(lm_nax.nax and lm_nax.kph == 1 and lm_nax.nsplit == 2);
        try t.expect(rowsGeometry(3072, 120832, 9, 1, 96, lm_mode, p, null, null, .{}).nax);

        // `lm_head_nax_all` keeps vocab heads on one bit-identical NAX launch across all 1..16 rows.
        const lm_all: RowsMode = .{ .exact = true, .wide = true, .lm_head_nax_all = true };
        for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
            const g_all = rowsGeometry(5120, 129280, rows, 1, 96, lm_all, p, null, null, .{});
            try t.expect(g_all.nax and g_all.kph == 1 and g_all.nsplit == 2);
        }
    }

    // M5 Ultra (g17d): ultra_k5, ultra_k6, skip_ultra, and NAX_ULTRA_K6 apply.
    {
        const scope = device.withProfile(prof_m5_ultra);
        defer scope.end();
        const p = device.current();
        for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
            const lm_u_all = rowsGeometry(5120, 129280, rows, 1, 96, .{ .exact = true, .wide = true, .lm_head_nax_all = true }, p, null, null, .{});
            try t.expect(lm_u_all.nax and lm_u_all.kph == 2 and lm_u_all.nsplit == 1 and rowsFolds(lm_u_all));
        }
        // Every NAX table must keep `(in_dim, out_dim, groups)` keys strictly unique, and no NAX_ULTRA_K4/K5/K6
        // row may be shadowed by a non-skip_ultra NAX_TUNED entry or by NAX_ULTRA_K6_WIDE.
        for ([_][]const NaxTuned{ &NAX_TUNED, &NAX_ULTRA_K4, &NAX_ULTRA_K5, &NAX_ULTRA_K6, &NAX_ULTRA_K6_WIDE }) |tbl| {
            for (tbl, 0..) |a, i| {
                for (tbl[i + 1 ..]) |b| {
                    try t.expect(!(a.in_dim == b.in_dim and a.out_dim == b.out_dim and a.groups == b.groups));
                }
            }
        }
        for (NAX_ULTRA_SCALAR_R1, 0..) |a, i| {
            for (NAX_ULTRA_SCALAR_R1[i + 1 ..]) |b| {
                try t.expect(!(a.in_dim == b.in_dim and a.out_dim == b.out_dim));
            }
        }
        for ([_][]const NaxTuned{ &NAX_ULTRA_K4, &NAX_ULTRA_K5, &NAX_ULTRA_K6 }) |tbl| {
            for (tbl) |u| {
                for (NAX_TUNED) |nt| {
                    if (nt.in_dim == u.in_dim and nt.out_dim == u.out_dim and nt.groups == u.groups) {
                        try t.expect(nt.skip_ultra);
                    }
                }
            }
        }
        for (NAX_ULTRA_K6) |u| {
            for (NAX_ULTRA_K6_WIDE) |w| {
                try t.expect(!(w.in_dim == u.in_dim and w.out_dim == u.out_dim and w.groups == u.groups));
            }
        }
        const k4_in = rowsGeometry(5120, 1792, 4, 1, 64, exact_wide, p, null, null, .{});
        try t.expect(k4_in.nax and k4_in.kph == 4 and k4_in.nsplit == 10 and k4_in.unr == 2);
        const k5 = rowsGeometry(5120, 1792, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(k5.nax and k5.kph == 4 and k5.nsplit == 10 and k5.unr == 2);
        const k4_qb = rowsGeometry(1280, 32768, 4, 1, 64, exact_wide, p, null, null, .{});
        try t.expect(k4_qb.nax and k4_qb.kph == 2 and k4_qb.nsplit == 2 and k4_qb.unr == 2 and !rowsFolds(k4_qb));
        const k5_qb = rowsGeometry(1280, 32768, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(k5_qb.nax and k5_qb.kph == 2 and k5_qb.nsplit == 2 and k5_qb.unr == 2 and !rowsFolds(k5_qb));
        const engram_u = rowsGeometry(6144, 25600, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(engram_u.nax and engram_u.kph == 2 and engram_u.nsplit == 4);
        // 8192 -> 5120 (`wo_b`) uses 4/8 on K4/K6 (`ultra_all`) and keeps 1/8 on K5 (`ultra_k5`) on Class.d (320 TGs).
        for ([_]struct { n: c_int, kph: c_int }{
            .{ .n = 64, .kph = 4 },
            .{ .n = 80, .kph = 1 },
            .{ .n = 96, .kph = 4 },
        }) |wc| {
            const wob = rowsGeometry(8192, 5120, 4, 1, wc.n, exact_wide, p, null, null, .{});
            try t.expect(wob.nax and wob.kph == wc.kph and wob.nsplit == 8 and wob.unr == 2);
        }
        const lm_u = rowsGeometry(5120, 129280, 9, 1, 96, .{ .exact = true, .wide = true, .lm_head_nax = true }, p, null, null, .{});
        try t.expect(lm_u.nax and lm_u.kph == 2 and lm_u.nsplit == 1 and rowsFolds(lm_u));
        // Qwen3.8 shapes stay `.skip_ultra = true` on Class.d across K4/K5/K6.
        for ([_]struct { in: c_int, out: c_int, nsplit: c_int }{
            .{ .in = 6144, .out = 2560, .nsplit = 16 },
            .{ .in = 2560, .out = 16384, .nsplit = 5 },
            .{ .in = 2560, .out = 13312, .nsplit = 5 },
            .{ .in = 2560, .out = 248320, .nsplit = 1 },
        }) |qw| {
            for ([_]c_int{ 64, 80, 96 }) |rn| {
                const skip_u = rowsGeometry(qw.in, qw.out, 4, 1, rn, exact_wide, p, null, null, .{});
                try t.expect(skip_u.nax and skip_u.kph == 1 and skip_u.nsplit == qw.nsplit);
            }
        }
        const uk6 = rowsGeometry(1024, 16384, 2, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(uk6.nax and uk6.kph == 4 and uk6.nsplit == 1 and rowsFolds(uk6));
        const uk6_r1 = rowsGeometry(1024, 16384, 1, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(uk6_r1.nax and !uk6_r1.smat and uk6_r1.kph == 4 and uk6_r1.nsplit == 1 and rowsFolds(uk6_r1));
        const wide_r1 = rowsGeometry(16384, 3072, 1, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(!wide_r1.nax and !wide_r1.smat and wide_r1.tgrp == 1 and wide_r1.kph == 4);
        try t.expect(rowsGeometry(1024, 16384, 1, 1, 64, exact_wide, p, null, null, .{}).nsplit > 1);
        // NAX_ULTRA_K5: DS4.1 TP4, TP2, and Aux/MTP K5 dense trunk shapes (unr == 2 across rows 1..16).
        const tp4_qb = rowsGeometry(1280, 8192, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(tp4_qb.nax and tp4_qb.kph == 4 and tp4_qb.nsplit == 5 and !rowsFolds(tp4_qb));
        const tp4_oa = rowsGeometry(4096, 1024, 4, 2, 80, exact_wide, p, null, null, .{});
        try t.expect(tp4_oa.nax and tp4_oa.kph == 4 and tp4_oa.nsplit == 4);
        const tp4_ob = rowsGeometry(2048, 5120, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(tp4_ob.nax and tp4_ob.kph == 4 and tp4_ob.nsplit == 4);
        const tp2_qb = rowsGeometry(1280, 16384, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(tp2_qb.nax and tp2_qb.kph == 4 and tp2_qb.nsplit == 1 and rowsFolds(tp2_qb));
        const tp2_oa = rowsGeometry(4096, 1024, 4, 4, 80, exact_wide, p, null, null, .{});
        try t.expect(tp2_oa.nax and tp2_oa.kph == 4 and tp2_oa.nsplit == 4);
        const tp2_ob = rowsGeometry(4096, 5120, 4, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(tp2_ob.nax and tp2_ob.kph == 2 and tp2_ob.nsplit == 4);
        for (NAX_ULTRA_K5) |entry| {
            for (1..17) |r| {
                const rows_c: c_int = @intCast(r);
                const g = rowsGeometry(entry.in_dim, entry.out_dim, rows_c, entry.groups, 80, exact_wide, p, null, null, .{});
                if (preferUltraScalarRow1(entry.in_dim, entry.out_dim, rows_c, entry.groups, 80, p)) {
                    try t.expect(!g.nax and !g.smat and g.tgrp == 1 and g.kph == 4);
                } else {
                    try t.expect(g.nax and g.kph == entry.kph and g.nsplit == entry.nsplit and g.unr == 2);
                    try t.expectEqual(entry.nsplit == 1, rowsFolds(g));
                }
            }
        }
        // NAX_ULTRA_K4: Hy4.1-Flash K4 trunk, DFly2.1, and DS4.1 TP2/TP4/Aux/MTP shapes resolve across rows 1..16 on M5 Ultra (n=64),
        // keeping K3 (n=48) and non-Ultra M5 Max (Class.s) unchanged.
        for (NAX_ULTRA_K4) |entry| {
            for (1..17) |r| {
                const rows_c: c_int = @intCast(r);
                const g = rowsGeometry(entry.in_dim, entry.out_dim, rows_c, entry.groups, 64, exact_wide, p, null, null, .{});
                try t.expect(g.nax and g.kph == entry.kph and g.nsplit == entry.nsplit and g.unr == 2);
                try t.expectEqual(entry.nsplit == 1, rowsFolds(g));
            }
        }
        // Hy4.1-Flash K4/K5/K6 dense trunk shapes match exact M5 Ultra splits per rate, keep K3 (n=48)
        // on heuristic fallback (`skip_ultra = true`), and keep M5 Max (Class.s) 100% invariant across all rates.
        const hy4_ultra_cases = [_]struct {
            in: c_int,
            out: c_int,
            k4_kph: c_int,
            k4_nsplit: c_int,
            k5_kph: c_int,
            k5_nsplit: c_int,
            k6_kph: c_int,
            k6_nsplit: c_int,
            ultra_k3_nsplit: c_int,
            max_kph: c_int,
            max_nsplit: c_int,
        }{
            .{ .in = 16384, .out = 3072, .k4_kph = 4, .k4_nsplit = 16, .k5_kph = 1, .k5_nsplit = 16, .k6_kph = 4, .k6_nsplit = 16, .ultra_k3_nsplit = 32, .max_kph = 2, .max_nsplit = 8 },
            .{ .in = 8192, .out = 3072, .k4_kph = 2, .k4_nsplit = 8, .k5_kph = 2, .k5_nsplit = 8, .k6_kph = 4, .k6_nsplit = 16, .ultra_k3_nsplit = 16, .max_kph = 1, .max_nsplit = 16 },
            .{ .in = 1024, .out = 16384, .k4_kph = 1, .k4_nsplit = 4, .k5_kph = 4, .k5_nsplit = 1, .k6_kph = 4, .k6_nsplit = 1, .ultra_k3_nsplit = 4, .max_kph = 1, .max_nsplit = 4 },
            .{ .in = 3072, .out = 16384, .k4_kph = 1, .k4_nsplit = 6, .k5_kph = 1, .k5_nsplit = 3, .k6_kph = 2, .k6_nsplit = 3, .ultra_k3_nsplit = 6, .max_kph = 1, .max_nsplit = 3 },
            .{ .in = 3072, .out = 8192, .k4_kph = 1, .k4_nsplit = 6, .k5_kph = 4, .k5_nsplit = 2, .k6_kph = 4, .k6_nsplit = 2, .ultra_k3_nsplit = 6, .max_kph = 1, .max_nsplit = 6 },
            .{ .in = 3072, .out = 13824, .k4_kph = 1, .k4_nsplit = 6, .k5_kph = 1, .k5_nsplit = 3, .k6_kph = 4, .k6_nsplit = 2, .ultra_k3_nsplit = 6, .max_kph = 1, .max_nsplit = 3 },
            .{ .in = 13824, .out = 3072, .k4_kph = 1, .k4_nsplit = 27, .k5_kph = 2, .k5_nsplit = 9, .k6_kph = 4, .k6_nsplit = 9, .ultra_k3_nsplit = 27, .max_kph = 2, .max_nsplit = 9 },
            .{ .in = 3072, .out = 1536, .k4_kph = 1, .k4_nsplit = 24, .k5_kph = 2, .k5_nsplit = 12, .k6_kph = 2, .k6_nsplit = 12, .ultra_k3_nsplit = 24, .max_kph = 1, .max_nsplit = 24 },
            .{ .in = 1536, .out = 3072, .k4_kph = 1, .k4_nsplit = 12, .k5_kph = 2, .k5_nsplit = 6, .k6_kph = 2, .k6_nsplit = 6, .ultra_k3_nsplit = 12, .max_kph = 1, .max_nsplit = 12 },
            .{ .in = 3072, .out = 1024, .k4_kph = 4, .k4_nsplit = 12, .k5_kph = 4, .k5_nsplit = 12, .k6_kph = 4, .k6_nsplit = 6, .ultra_k3_nsplit = 24, .max_kph = 1, .max_nsplit = 24 },
            .{ .in = 1024, .out = 8192, .k4_kph = 4, .k4_nsplit = 2, .k5_kph = 4, .k5_nsplit = 2, .k6_kph = 4, .k6_nsplit = 2, .ultra_k3_nsplit = 8, .max_kph = 1, .max_nsplit = 8 },
            .{ .in = 3072, .out = 18432, .k4_kph = 2, .k4_nsplit = 6, .k5_kph = 1, .k5_nsplit = 6, .k6_kph = 1, .k6_nsplit = 6, .ultra_k3_nsplit = 6, .max_kph = 1, .max_nsplit = 6 },
            .{ .in = 9216, .out = 3072, .k4_kph = 2, .k4_nsplit = 9, .k5_kph = 1, .k5_nsplit = 18, .k6_kph = 1, .k6_nsplit = 18, .ultra_k3_nsplit = 18, .max_kph = 1, .max_nsplit = 18 },
            .{ .in = 6144, .out = 3072, .k4_kph = 4, .k4_nsplit = 12, .k5_kph = 1, .k5_nsplit = 16, .k6_kph = 1, .k6_nsplit = 16, .ultra_k3_nsplit = 16, .max_kph = 1, .max_nsplit = 16 },
        };
        for (hy4_ultra_cases) |c| {
            const g4 = rowsGeometry(c.in, c.out, 4, 1, 64, exact_wide, p, null, null, .{});
            try t.expect(g4.nax and g4.kph == c.k4_kph and g4.nsplit == c.k4_nsplit and g4.unr == 2);
            const g5 = rowsGeometry(c.in, c.out, 4, 1, 80, exact_wide, p, null, null, .{});
            try t.expect(g5.nax and g5.kph == c.k5_kph and g5.nsplit == c.k5_nsplit and g5.unr == 2);
            try t.expectEqual(c.k5_nsplit == 1, rowsFolds(g5));
            const g6 = rowsGeometry(c.in, c.out, 4, 1, 96, exact_wide, p, null, null, .{});
            try t.expect(g6.nax and g6.kph == c.k6_kph and g6.nsplit == c.k6_nsplit and g6.unr == 2);
            try t.expectEqual(c.k6_nsplit == 1, rowsFolds(g6));
            for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
                const g3 = rowsGeometry(c.in, c.out, rows, 1, 48, exact_wide, p, null, null, .{});
                try t.expect(g3.nax and g3.kph == 1 and g3.nsplit == c.ultra_k3_nsplit);
            }
            for ([_]c_int{ 48, 64, 80, 96 }) |max_n| {
                for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
                    const g_max = rowsGeometry(c.in, c.out, rows, 1, max_n, exact_wide, prof_m5_max, null, null, .{});
                    try t.expect(g_max.nax and g_max.tgrp == 4 and g_max.kph == c.max_kph and g_max.nsplit == c.max_nsplit and g_max.unr == 2);
                }
            }
        }
        // DS4.1 K4/K5/K6 TP1/TP2/TP4 & Aux/MTP shapes match exact M5 Ultra splits per rate while keeping
        // M5 Max (Class.s) 100% invariant across all rates.
        const ds41_ultra_cases = [_]struct {
            in: c_int,
            out: c_int,
            groups: c_int,
            k4_kph: c_int,
            k4_nsplit: c_int,
            k5_kph: c_int,
            k5_nsplit: c_int,
            k6_kph: c_int,
            k6_nsplit: c_int,
            max_kph: c_int,
            max_nsplit: c_int,
        }{
            .{ .in = 5120, .out = 1792, .groups = 1, .k4_kph = 4, .k4_nsplit = 10, .k5_kph = 4, .k5_nsplit = 10, .k6_kph = 4, .k6_nsplit = 10, .max_kph = 4, .max_nsplit = 5 },
            .{ .in = 1280, .out = 32768, .groups = 1, .k4_kph = 2, .k4_nsplit = 2, .k5_kph = 2, .k5_nsplit = 2, .k6_kph = 4, .k6_nsplit = 2, .max_kph = 2, .max_nsplit = 1 },
            .{ .in = 8192, .out = 5120, .groups = 1, .k4_kph = 4, .k4_nsplit = 8, .k5_kph = 1, .k5_nsplit = 8, .k6_kph = 4, .k6_nsplit = 8, .max_kph = 2, .max_nsplit = 4 },
            .{ .in = 4096, .out = 1024, .groups = 8, .k4_kph = 2, .k4_nsplit = 8, .k5_kph = 4, .k5_nsplit = 2, .k6_kph = 4, .k6_nsplit = 2, .max_kph = 2, .max_nsplit = 8 },
            .{ .in = 1280, .out = 16384, .groups = 1, .k4_kph = 2, .k4_nsplit = 5, .k5_kph = 4, .k5_nsplit = 1, .k6_kph = 4, .k6_nsplit = 1, .max_kph = 1, .max_nsplit = 5 },
            .{ .in = 1280, .out = 8192, .groups = 1, .k4_kph = 4, .k4_nsplit = 5, .k5_kph = 4, .k5_nsplit = 5, .k6_kph = 4, .k6_nsplit = 5, .max_kph = 1, .max_nsplit = 5 },
            .{ .in = 4096, .out = 1024, .groups = 4, .k4_kph = 4, .k4_nsplit = 4, .k5_kph = 4, .k5_nsplit = 4, .k6_kph = 4, .k6_nsplit = 4, .max_kph = 1, .max_nsplit = 16 },
            .{ .in = 4096, .out = 1024, .groups = 2, .k4_kph = 4, .k4_nsplit = 4, .k5_kph = 4, .k5_nsplit = 4, .k6_kph = 4, .k6_nsplit = 4, .max_kph = 1, .max_nsplit = 32 },
            .{ .in = 4096, .out = 5120, .groups = 1, .k4_kph = 4, .k4_nsplit = 8, .k5_kph = 2, .k5_nsplit = 4, .k6_kph = 4, .k6_nsplit = 8, .max_kph = 1, .max_nsplit = 8 },
            .{ .in = 2048, .out = 5120, .groups = 1, .k4_kph = 4, .k4_nsplit = 8, .k5_kph = 4, .k5_nsplit = 4, .k6_kph = 4, .k6_nsplit = 8, .max_kph = 1, .max_nsplit = 8 },
            .{ .in = 5120, .out = 2304, .groups = 1, .k4_kph = 4, .k4_nsplit = 8, .k5_kph = 4, .k5_nsplit = 8, .k6_kph = 4, .k6_nsplit = 8, .max_kph = 1, .max_nsplit = 20 },
            .{ .in = 5120, .out = 1024, .groups = 1, .k4_kph = 4, .k4_nsplit = 10, .k5_kph = 4, .k5_nsplit = 10, .k6_kph = 4, .k6_nsplit = 10, .max_kph = 1, .max_nsplit = 40 },
            .{ .in = 1280, .out = 4096, .groups = 1, .k4_kph = 4, .k4_nsplit = 5, .k5_kph = 4, .k5_nsplit = 5, .k6_kph = 4, .k6_nsplit = 5, .max_kph = 1, .max_nsplit = 10 },
            .{ .in = 512, .out = 128, .groups = 1, .k4_kph = 4, .k4_nsplit = 4, .k5_kph = 4, .k5_nsplit = 4, .k6_kph = 4, .k6_nsplit = 4, .max_kph = 1, .max_nsplit = 4 },
            .{ .in = 15360, .out = 5120, .groups = 1, .k4_kph = 4, .k4_nsplit = 10, .k5_kph = 2, .k5_nsplit = 5, .k6_kph = 4, .k6_nsplit = 10, .max_kph = 1, .max_nsplit = 30 },
            .{ .in = 2304, .out = 5120, .groups = 1, .k4_kph = 4, .k4_nsplit = 6, .k5_kph = 4, .k5_nsplit = 6, .k6_kph = 4, .k6_nsplit = 6, .max_kph = 1, .max_nsplit = 9 },
            .{ .in = 5120, .out = 4608, .groups = 1, .k4_kph = 1, .k4_nsplit = 10, .k5_kph = 1, .k5_nsplit = 10, .k6_kph = 4, .k6_nsplit = 10, .max_kph = 1, .max_nsplit = 10 },
        };
        for (ds41_ultra_cases) |c| {
            for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
                const g4 = rowsGeometry(c.in, c.out, rows, c.groups, 64, exact_wide, p, null, null, .{});
                try t.expect(g4.nax and g4.kph == c.k4_kph and g4.nsplit == c.k4_nsplit and g4.unr == 2);
                const g5 = rowsGeometry(c.in, c.out, rows, c.groups, 80, exact_wide, p, null, null, .{});
                try t.expect(g5.nax and g5.kph == c.k5_kph and g5.nsplit == c.k5_nsplit and g5.unr == 2);
                const g6 = rowsGeometry(c.in, c.out, rows, c.groups, 96, exact_wide, p, null, null, .{});
                try t.expect(g6.nax and g6.kph == c.k6_kph and g6.nsplit == c.k6_nsplit and g6.unr == 2);
                for ([_]c_int{ 48, 64, 80, 96 }) |max_n| {
                    const g_max = rowsGeometry(c.in, c.out, rows, c.groups, max_n, exact_wide, prof_m5_max, null, null, .{});
                    try t.expect(g_max.nax and g_max.tgrp == 4 and g_max.kph == c.max_kph and g_max.nsplit == c.max_nsplit and g_max.unr == 2);
                }
            }
        }
        for (NAX_ULTRA_K6) |entry| {
            const g6 = rowsGeometry(entry.in_dim, entry.out_dim, 4, entry.groups, 96, exact_wide, p, null, null, .{});
            try t.expect(g6.nax and g6.kph == entry.kph and g6.nsplit == entry.nsplit and g6.unr == 2);
            try t.expectEqual(entry.nsplit == 1, rowsFolds(g6));
        }
        // K3 (n=48) stays off NAX_ULTRA_K4/K5/K6 TP2/TP4 shapes.
        try t.expectEqual(@as(c_int, 1), rowsGeometry(1280, 8192, 4, 1, 48, exact_wide, p, null, null, .{}).kph);
        try t.expectEqual(@as(c_int, 1), rowsGeometry(1280, 16384, 4, 1, 48, exact_wide, p, null, null, .{}).kph);
        try t.expectEqual(@as(c_int, 1), rowsGeometry(4096, 1024, 4, 2, 48, exact_wide, p, null, null, .{}).kph);
        const tp2_k6_qb = rowsGeometry(1280, 16384, 4, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(tp2_k6_qb.nax and tp2_k6_qb.kph == 4 and tp2_k6_qb.nsplit == 1 and rowsFolds(tp2_k6_qb));
        // Non-Ultra NAX (M5 Max g17s) and non-NAX Class.d (M2 Ultra g15d) stay off NAX_ULTRA_K4/K5/K6.
        const max_qb = rowsGeometry(1280, 8192, 4, 1, 80, exact_wide, prof_m5_max, null, null, .{});
        try t.expect(max_qb.nax and max_qb.kph == 1 and max_qb.nsplit > 1);
        const max_oa = rowsGeometry(4096, 1024, 4, 2, 80, exact_wide, prof_m5_max, null, null, .{});
        try t.expect(max_oa.nax and max_oa.kph == 1);
        const prof_m2_ultra = device.Profile.from("applegpu_g15d", ok_os, false);
        try t.expect(!rowsGeometry(1280, 8192, 4, 1, 80, exact_wide, prof_m2_ultra, null, null, .{}).nax);
        try t.expect(!rowsGeometry(4096, 1024, 4, 2, 80, exact_wide, prof_m2_ultra, null, null, .{}).nax);
        try t.expect(!rowsGeometry(16384, 3072, 4, 1, 64, exact_wide, prof_m2_ultra, null, null, .{}).nax);
    }

    // M1..M4 SIMD: NAX stays off even under nax_force = true, rowsMax lifts to ROWS_SMAT_MAX (16) while
    // exactRowsMax stays 8; trunk shapes stay scalar SIMD at 1..8 rows and engage ROWS_SMAT at 9..16 rows,
    // shared-expert shapes engage ROWS_SMAT across 1..16 (`kph = 1, nsplit >= 2`), and off-NAX DSv41 vocab heads engage ROWS_SMAT at 9..16 rows.
    for ([_]device.Profile{ prof_m4_max, prof_m1_max }) |prof| {
        const scope = device.withProfile(prof);
        defer scope.end();
        const p = device.current();
        try t.expectEqual(@as(c_int, 16), rowsMax(exact_wide, p, .{}));
        try t.expectEqual(@as(c_int, 8), exactRowsMax(p, .{}));
        try t.expectEqual(@as(c_int, 8), rowsMax(.{ .exact = true }, p, .{}));
        // Tuned 5120-hidden trunk shapes at rows <= 8 use SIMD_SCALAR_TUNED; untuned shapes stay on generic fallback.
        const g4 = rowsGeometry(5120, 1792, 4, 1, 80, exact_wide, p, true, null, .{});
        try t.expect(!g4.nax and !g4.smat and g4.tgrp == 4 and g4.kph == 2 and g4.nsplit == 10);
        const g4_u = rowsGeometry(5120, 1536, 4, 1, 80, exact_wide, p, true, null, .{});
        try t.expect(!g4_u.nax and !g4_u.smat and g4_u.tgrp == 2 and g4_u.kph == 4);
        const g_lm8 = rowsGeometry(2560, 248320, 8, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(!g_lm8.nax and !g_lm8.smat and g_lm8.tgrp == 4 and g_lm8.kph == 2 and g_lm8.nsplit == 1 and rowsFolds(g_lm8));
        // Trunk & lm_head shapes at rows 9..16 engage ROWS_SMAT (`tgrp = 4, kph = 1`).
        const g_q4 = rowsGeometry(2560, 16384, 16, 1, 80, exact_wide, p, null, null, .{});
        try t.expect(!g_q4.nax and g_q4.smat and g_q4.tgrp == 4 and g_q4.kph == 1 and g_q4.nsplit == 5 and g_q4.chunk == 256);
        const g_lm16 = rowsGeometry(2560, 248320, 16, 1, 96, exact_wide, p, null, null, .{});
        try t.expect(!g_lm16.nax and g_lm16.smat and g_lm16.tgrp == 4 and g_lm16.kph == 1 and g_lm16.nsplit == 1 and rowsFolds(g_lm16));
        for ([_][2]c_int{ .{ 2560, 1280 }, .{ 640, 2560 }, .{ 2048, 1024 }, .{ 512, 2048 } }) |sh| {
            const g_sh = rowsGeometry(sh[0], sh[1], 1, 1, 80, exact_wide, p, null, null, .{});
            try t.expect(!g_sh.nax and g_sh.smat and g_sh.tgrp == 4 and g_sh.kph == 1 and g_sh.nsplit >= 2 and !rowsFolds(g_sh));
        }
        // Off-NAX DSv4.1 vocab heads engage folded ROWS_SMAT at 9..16; tuned 1..8 heads fold in scalar SIMD.
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |vh| {
            const g_vh9 = rowsGeometry(vh[0], vh[1], 9, 1, 96, exact_wide, p, null, null, .{});
            try t.expect(!g_vh9.nax and g_vh9.smat and g_vh9.tgrp == 4 and g_vh9.kph == 1 and g_vh9.nsplit == 1 and rowsFolds(g_vh9));
        }
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 5120, 64640 } }) |vh| {
            const g_vh8 = rowsGeometry(vh[0], vh[1], 8, 1, 96, exact_wide, p, null, null, .{});
            try t.expect(!g_vh8.nax and !g_vh8.smat and g_vh8.tgrp == 4 and g_vh8.kph == 2 and g_vh8.nsplit == 1 and rowsFolds(g_vh8));
        }
        // Explicit smat_force overrides default routing.
        const g_sc = rowsGeometry(2560, 16384, 16, 1, 80, exact_wide, p, null, null, .{ .smat_force = false });
        try t.expect(!g_sc.nax and !g_sc.smat and g_sc.tgrp == 4 and g_sc.kph == 2 and g_sc.nsplit == 5);
        const g_sm = rowsGeometry(2560, 16384, 1, 1, 80, exact_wide, p, null, null, .{ .smat_force = true });
        try t.expect(!g_sm.nax and g_sm.smat and g_sm.tgrp == 4 and g_sm.kph == 1 and g_sm.nsplit == 5);
        // Scalar SIMD tuned trunk shapes hold row-invariant (tgrp=4, kph=2, nsplit) across 1..8 rows,
        // and SMAT tuned trunk shapes hold (tgrp=4, kph=1, nsplit) across 9..16 rows.
        for (SIMD_SCALAR_TUNED) |st| {
            for (1..@as(usize, @intCast(PROJECT_ROWS_MAX)) + 1) |r| {
                const gs = rowsGeometry(st.in_dim, st.out_dim, @intCast(r), st.groups, 96, exact_wide, p, null, null, .{});
                try t.expect(!gs.nax and !gs.smat);
                try t.expectEqual(@as(c_int, 4), gs.tgrp);
                try t.expectEqual(st.kph, gs.kph);
                try t.expectEqual(st.nsplit, gs.nsplit);
                try t.expectEqual(st.nsplit == 1, rowsFolds(gs));
                try t.expectEqual(@as(c_int, 0), @rem(gs.chunk, 128));
            }
            const alt_groups = st.groups + 1;
            const gg = rowsGeometry(st.in_dim, st.out_dim, 1, alt_groups, 96, exact_wide, p, null, null, .{});
            try t.expect(!gg.nax and !gg.smat);
            if (@divExact(st.out_dim, 128) * alt_groups >= 1024) {
                try t.expect(gg.tgrp == 4 and gg.kph == 2 and gg.nsplit == 1 and rowsFolds(gg));
            } else {
                try t.expect(gg.tgrp == 1 and gg.kph == 4);
            }
        }
        for (SIMD_TUNED) |st| {
            for (@as(usize, @intCast(PROJECT_ROWS_MAX)) + 1..@as(usize, @intCast(ROWS_SMAT_MAX)) + 1) |r| {
                const gs = rowsGeometry(st.in_dim, st.out_dim, @intCast(r), st.groups, 96, exact_wide, p, null, null, .{});
                try t.expect(!gs.nax and gs.smat);
                try t.expectEqual(@as(c_int, 4), gs.tgrp);
                try t.expectEqual(st.kph, gs.kph);
                try t.expectEqual(st.nsplit, gs.nsplit);
                try t.expectEqual(st.nsplit == 1, rowsFolds(gs));
                try t.expectEqual(@as(c_int, 0), @rem(gs.chunk, 128));
            }
        }
    }
}

test "exl3 policy: routed NAX prefill gate enforces rows>=9, slots>=96, hardware NAX, alignment, capacity, and exactness overrides" {
    const t = std.testing;
    const g_lat: Geometry = .{ .hidden = 1536, .inter = 1536, .experts = 512, .topk = 16, .tile_major = true };
    const g_mid: Geometry = .{ .hidden = 3072, .inter = 1536, .experts = 256, .topk = 8, .tile_major = true };
    const g_wide8: Geometry = .{ .hidden = 5120, .inter = 1536, .experts = 256, .topk = 8, .tile_major = true };
    const g_wide6: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = true };

    // Row and slot crossover thresholds on matrix-unit GPUs (.none up to NAX_WIDE_JOINED_MAX=192, .ungated_fused up to 16).
    for ([_]c_int{ 1, 4, 8, 9, 12, 16, 17, 24, 32, 33, 64, 65, 192, 193 }) |rows| {
        try t.expectEqual(rows >= 9 and rows <= NAX_WIDE_JOINED_MAX, decodePolicy(.none, g_lat, rows, rows * 16, prof_m5_ultra, false, .{}).routed_nax_prefill);
        try t.expectEqual(rows >= 12 and rows <= NAX_WIDE_JOINED_MAX, decodePolicy(.none, g_mid, rows, rows * 8, prof_m5_max, false, .{}).routed_nax_prefill);
        try t.expectEqual(rows >= 12 and rows <= 16, decodePolicy(.ungated_fused, g_wide8, rows, rows * 8, prof_m5_ultra, true, .{}).routed_nax_prefill);
        try t.expectEqual(rows == 16, decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_max, true, .{}).routed_nax_prefill);
        // On Class.d (64-core Ultra), sparse E=384 topk=6 stays on SIMD decode at rows=16 (96 < 128 slots).
        try t.expect(!decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_ultra, true, .{}).routed_nax_prefill);
        // .gated_rider never redirects to routed NAX prefill.
        try t.expect(!routedNaxPrefillOn(.gated_rider, g_lat, rows, rows * 16, prof_m5_ultra, .{}));
    }

    // Non-NAX GPUs (M1..M4), OS floor, QA withhold, failure latch, and explicit overrides keep SIMD decode.
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m4_max, .{}));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m1_max, .{}));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 1 }, false), .{}));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, device.Profile.from("applegpu_g17d", ok_os, true), .{}));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .gemm_nax_failed = true }));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .routed_nax_off = true }));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .funnel_off = true }));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .prepared = true }));
    try t.expect(!routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .group = 2 }));
    try t.expect(!routedNaxPrefillOn(.ungated_fused, g_wide8, 12, 96, prof_m5_ultra, .{ .shared_nax_off = true }));
    // shared_nax_off on .none does not block standalone routed NAX; routed_nax_off does.
    try t.expect(routedNaxPrefillOn(.none, g_lat, 12, 192, prof_m5_ultra, .{ .shared_nax_off = true }));

    // Geometry guards: 128-alignment, expert capacity 1..512, topk bounds, prefill_only.
    try t.expect(!routedNaxPrefillOn(.none, .{ .hidden = 5120, .inter = 576, .experts = 256, .topk = 8 }, 16, 128, prof_m5_ultra, .{}));
    try t.expect(!routedNaxPrefillOn(.none, .{ .hidden = 1536, .inter = 1536, .experts = 0, .topk = 16 }, 16, 256, prof_m5_ultra, .{}));
    try t.expect(!routedNaxPrefillOn(.none, .{ .hidden = 1536, .inter = 1536, .experts = 513, .topk = 16 }, 16, 256, prof_m5_ultra, .{}));
    try t.expect(!routedNaxPrefillOn(.none, .{ .hidden = 1536, .inter = 1536, .experts = 512, .topk = 16, .prefill_only = true }, 16, 256, prof_m5_ultra, .{}));
    try t.expect(!routedNaxPrefillOn(.ungated_fused, .{ .hidden = 5120, .inter = 2304, .experts = 256, .topk = 32 }, 16, 512, prof_m5_ultra, .{}));
    try t.expect(routedNaxPrefillOn(.none, .{ .hidden = 1536, .inter = 1536, .experts = 512, .topk = 32 }, 16, 512, prof_m5_ultra, .{}));
}

test "exl3 policy: narrow M5 Ultra standalone and shared arms at 16 and 17 rows" {
    for ([_]Geometry{
        .{ .hidden = 2048, .inter = 512, .experts = 256, .topk = 8 },
        .{ .hidden = 2560, .inter = 640, .experts = 512, .topk = 10 },
    }) |geo| {
        for ([_]c_int{ 16, 17 }) |rows| {
            const slots = rows * geo.topk;
            const dp = decodePolicy(.none, geo, rows, slots, prof_m5_ultra, false, .{});
            try std.testing.expectEqual(RaggedDecodeArm.sorted_nax, raggedDecodeArm(dp, rows, slots, geo.topk, 0, false, false, false, true, true, true));
            const shared: RaggedDecodeArm = if (rows == 16) .simd_decode else .sorted_nax_shared;
            try std.testing.expectEqual(shared, raggedDecodeArm(dp, rows, slots, geo.topk, 0, true, false, false, true, true, true));
        }
    }
}

test "exl3 policy: 17..32 joined rows unlock sorted NAX (with shared+expand) on NAX and group=4 fallback on SIMD" {
    const t = std.testing;
    const g_wide6: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = true };
    const g_tp2: Geometry = .{ .hidden = 5120, .inter = 1152, .experts = 384, .topk = 6, .tile_major = true };
    const g_tp4: Geometry = .{ .hidden = 5120, .inter = 576, .experts = 384, .topk = 6, .tile_major = true };

    // 17, 20, 24, 32 rows on M5 NAX: routed_nax_prefill unlocks on TP1 & TP2, dispatching sorted NAX
    // across standalone, shared-only, and shared+expand epilogues; group=4 fallback layout keeps OTPT=1.
    for ([_]c_int{ 17, 20, 24, 32 }) |rows| {
        const nslots = rows * 6;
        for ([_]Geometry{ g_wide6, g_tp2 }) |geo| {
            const dp_nax = decodePolicy(.none, geo, rows, nslots, prof_m5_ultra, false, .{});
            try t.expect(dp_nax.eligible);
            try t.expect(dp_nax.prepared);
            try t.expect(dp_nax.routed_nax_prefill);
            try t.expectEqual(@as(c_int, 4), dp_nax.group);
            try t.expectEqual(@as(c_int, 1), dp_nax.pair_layout.tiles);
            try t.expectEqual(@as(c_int, 1), dp_nax.down_layout.tiles);
            try t.expectEqual(RaggedDecodeArm.sorted_nax_shared_expand, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, false, true, true, true, true));
            try t.expectEqual(RaggedDecodeArm.sorted_nax_shared, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, false, false, true, true, true));
            try t.expectEqual(RaggedDecodeArm.sorted_nax, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, false, false, false, true, true, true));
            // Gate, post-SiLU negative clamp, non-u32 slots, f32 x, or incompatible shared dtypes stay on SIMD decode.
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, true, false, true, true, true));
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_nax, rows, nslots, 6, -7, true, false, true, true, true, true));
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, false, true, false, true, true));
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, false, true, true, false, true));
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_nax, rows, nslots, 6, 7, true, false, true, true, true, false));
        }

        // Non-NAX SIMD GPUs (M4 Max, M1 Max) and explicit routed_nax_off fall back to group=4 (OTPT=1) SIMD decode.
        for ([_]struct { prof: device.Profile, ov: Overrides }{
            .{ .prof = prof_m4_max, .ov = .{} },
            .{ .prof = prof_m1_max, .ov = .{} },
            .{ .prof = prof_m5_ultra, .ov = .{ .routed_nax_off = true } },
            .{ .prof = prof_m5_ultra, .ov = .{ .gemm_nax_failed = true } },
        }) |fb| {
            const dp_simd = decodePolicy(.none, g_wide6, rows, nslots, fb.prof, false, fb.ov);
            try t.expect(dp_simd.eligible and dp_simd.prepared);
            try t.expect(!dp_simd.routed_nax_prefill);
            try t.expectEqual(@as(c_int, 4), dp_simd.group);
            try t.expectEqual(@as(c_int, 1), dp_simd.pair_layout.tiles);
            try t.expectEqual(@as(c_int, 1), dp_simd.down_layout.tiles);
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_simd, rows, nslots, 6, 7, true, false, true, true, true, true));
        }

        // TP4 (inter=576, non-128-multiple): stays off sorted NAX and prepared grouping.
        const dp_tp4 = decodePolicy(.none, g_tp4, rows, nslots, prof_m5_ultra, false, .{});
        try t.expect(dp_tp4.eligible and !dp_tp4.prepared and !dp_tp4.routed_nax_prefill);
        try t.expectEqual(@as(c_int, 0), dp_tp4.group);
        try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_tp4, rows, nslots, 6, 7, true, false, false, true, true, true));
    }

    // Strict 1..16 guardrail: group stays 2 (OTPT=2) and shared/expand on .none stay on SIMD decode.
    for ([_]c_int{ 1, 2, 4, 8, 9, 12, 16 }) |rows| {
        const nslots = rows * 6;
        const dp_lo = decodePolicy(.none, g_wide6, rows, nslots, prof_m5_ultra, false, .{});
        const want_g: c_int = if (rows >= 2) 2 else 0;
        try t.expectEqual(want_g, dp_lo.group);
        try t.expectEqual(@as(c_int, 2), dp_lo.pair_layout.tiles);
        try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_lo, rows, nslots, 6, 7, true, false, true, true, true, true));
        try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_lo, rows, nslots, 6, 7, true, false, false, true, true, true));
        try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_lo, rows, nslots, 6, 7, false, false, false, true, true, true));
        const dp_max = decodePolicy(.none, g_wide6, rows, nslots, prof_m5_max, false, .{});
        try t.expectEqual(if (rows == 16) RaggedDecodeArm.sorted_nax else RaggedDecodeArm.simd_decode, raggedDecodeArm(dp_max, rows, nslots, 6, 7, false, false, false, true, true, true));
    }

    for ([_]c_int{ 1, 4, 8 }) |rows| {
        const short = decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_ultra, true, .{});
        try t.expectEqual(@as(c_int, if (rows == 1) 0 else 2), short.group);
    }
    // 9..16 rows on .ungated_fused unlock shared_nax when shared_nax_off is false (stochastic joined serving),
    // and lock it back off when shared_nax_off is true (exact/greedy serving).
    for ([_]c_int{ 9, 12, 16 }) |rows| {
        const dp_nax = decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_ultra, true, .{ .shared_nax_off = false });
        try t.expect(dp_nax.eligible);
        try t.expect(dp_nax.shared_nax);
        try t.expectEqual(@as(c_int, 4), dp_nax.group);
        try t.expectEqual(@as(c_int, 2), dp_nax.pair_layout.tiles);
        try t.expectEqual(@as(c_int, 2), dp_nax.down_layout.tiles);
        try t.expect(!dp_nax.routed_nax_prefill);
        const dp_max = decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_max, true, .{ .shared_nax_off = false });
        try t.expectEqual(rows == 16, dp_max.routed_nax_prefill);
        try t.expectEqual(@as(c_int, 2), dp_max.group);
        try t.expectEqual(@as(c_int, 2), decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_ultra, true, .{ .group = 2 }).group);
        const dp_exact = decodePolicy(.ungated_fused, g_wide6, rows, rows * 6, prof_m5_ultra, true, .{ .shared_nax_off = true });
        try t.expect(dp_exact.eligible);
        try t.expect(!dp_exact.shared_nax);
        try t.expectEqual(@as(c_int, 2), dp_exact.group);
        try t.expect(!dp_exact.routed_nax_prefill);
    }
}

test "exl3 policy: NAX_TUNED hidden=2048 trunk splits engage on M5 Max, guard M5 Ultra and shared experts" {
    const t = std.testing;
    const exact_wide: RowsMode = .{ .exact = true, .wide = true };
    const tuned_2048 = [_]struct { in: c_int, out: c_int, kph: c_int, nsplit: c_int }{
        .{ .in = 4096, .out = 2048, .kph = 4, .nsplit = 8 },
        .{ .in = 2048, .out = 12288, .kph = 4, .nsplit = 4 },
        .{ .in = 2048, .out = 9216, .kph = 4, .nsplit = 4 },
        .{ .in = 2048, .out = 248320, .kph = 2, .nsplit = 1 },
    };
    for ([_]c_int{ 64, 96 }) |n| {
        for (tuned_2048) |c| {
            for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
                const g = rowsGeometry(c.in, c.out, rows, 1, n, exact_wide, prof_m5_max, null, null, .{});
                try t.expect(g.nax);
                try t.expectEqual(@as(c_int, 4), g.tgrp);
                try t.expectEqual(c.kph, g.kph);
                try t.expectEqual(c.nsplit, g.nsplit);
                try t.expectEqual(@as(c_int, 2), g.unr);
                try t.expectEqual(c.nsplit == 1, rowsFolds(g));
            }
            // skip_ultra keeps M5 Ultra on its heuristic kph == 1 fallback until measured on Class.d.
            const g_ultra = rowsGeometry(c.in, c.out, 8, 1, n, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(g_ultra.nax);
            try t.expectEqual(@as(c_int, 1), g_ultra.kph);
        }
        // Shared-expert shapes stay off NAX_TUNED (kph == 1, nsplit >= 2).
        for ([_][2]c_int{ .{ 2048, 1024 }, .{ 512, 2048 } }) |sh| {
            const g_sh = rowsGeometry(sh[0], sh[1], 8, 1, n, exact_wide, prof_m5_max, null, null, .{});
            try t.expect(g_sh.nax);
            try t.expectEqual(@as(c_int, 1), g_sh.kph);
            try t.expect(g_sh.nsplit >= 2);
        }
    }
}

test "exl3 policy: joined verify admits both routed geometries through 64 rows" {
    const t = std.testing;
    for ([_]Geometry{
        .{ .hidden = 2560, .inter = 640, .experts = 512, .topk = 10 },
        .{ .hidden = 2048, .inter = 512, .experts = 256, .topk = 8 },
    }) |geo| {
        for (17..65) |width| {
            const rows: c_int = @intCast(width);
            const slots = rows * geo.topk;
            for ([_]device.Profile{ prof_m5_max, prof_m5_ultra }) |prof| {
                try t.expect(routedNaxPrefillOn(.none, geo, rows, slots, prof, .{}));
                try t.expect(!routedNaxPrefillOn(.none, geo, rows, slots, prof, .{ .routed_nax_off = true }));
                const dp = decodePolicy(.none, geo, rows, slots, prof, false, .{});
                try t.expectEqual(RaggedDecodeArm.sorted_nax, raggedDecodeArm(dp, rows, slots, geo.topk, 0, false, false, false, true, true, true));
            }
            try t.expect(!routedNaxPrefillOn(.none, geo, rows, slots, prof_m4_max, .{}));
        }
        try t.expect(routedNaxPrefillOn(.none, geo, NAX_WIDE_JOINED_MAX, NAX_WIDE_JOINED_MAX * geo.topk, prof_m5_ultra, .{}));
        try t.expect(!routedNaxPrefillOn(.none, geo, NAX_WIDE_JOINED_MAX + 1, (NAX_WIDE_JOINED_MAX + 1) * geo.topk, prof_m5_max, .{}));
        try t.expect(!routedNaxPrefillOn(.none, geo, NAX_WIDE_JOINED_MAX + 1, (NAX_WIDE_JOINED_MAX + 1) * geo.topk, prof_m5_ultra, .{}));
    }
}

test "exl3 policy: square routed GEMM reuses activations across columns on wide Ultra prefill" {
    const t = std.testing;
    try t.expect(!gemmWindowsFirst(1536, 1536, 512, 64, 32768, .d));
    try t.expect(gemmWindowsFirst(1536, 1536, 511, 64, 32768, .d));
    try t.expect(gemmWindowsFirst(1536, 1536, 512, 64, 32768, .s));
    try t.expect(gemmWindowsFirst(1536, 1536, 1024, 32, 32768, .d));
    try t.expect(gemmWindowsFirst(3072, 3072, 512, 64, 32768, .d));
    try t.expect(gemmWindowsFirst(1536, 3072, 512, 64, 32768, .d));
    try t.expect(!gemmWindowsFirst(3072, 1536, 512, 64, 32768, .s));
}

test "exl3 policy: moeI8Schedule 3-tier M crossovers (BM=16, BM=32, 8-SG 64x64) are strictly monotonic and moeI8Bm32WarmRows covers sealed prefill" {
    const t = std.testing;
    // Low-M (1..16): always BM=16 BN=128 regardless of pool size or layout.
    for ([_]c_int{ 1, 4, 5, 7, 8, 16 }) |rows| {
        for ([_]bool{ false, true }) |pm| {
            try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(rows, 256, 8, pm));
            try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(rows, 384, 6, pm));
            try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(rows, 8, 8, pm));
        }
    }
    // Exact monotonic tier boundaries across DSv4.1 (256x8, 384x6), checkWideVerify (16x8), and dense (8x8):
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(512, 256, 8, true)); // M_expert=16
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(513, 256, 8, true)); // M_expert>16
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(768, 256, 8, true)); // M_expert=24
    try t.expectEqual(MoeI8Schedule.bm64_bn64_8sg, moeI8Schedule(769, 256, 8, true)); // M_expert>24
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(17, 16, 8, true)); // M_expert=8.5
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8Schedule(32, 16, 8, true)); // M_expert=16
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(33, 16, 8, true)); // M_expert=16.5
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(48, 16, 8, false)); // M_expert=24
    try t.expectEqual(MoeI8Schedule.bm64_bn64_8sg, moeI8Schedule(49, 16, 8, false)); // M_expert=24.5
    try t.expectEqual(MoeI8Schedule.bm64_bn64_8sg, moeI8Schedule(64, 16, 8, false)); // M_expert=32
    try t.expectEqual(MoeI8Schedule.bm64_bn64_8sg, moeI8Schedule(128, 8, 8, false)); // M_expert=128

    // Strict monotonicity across rows = 1..5000 (no rows=64 -> 65 drop-back cliff for any E/k!).
    for ([_]struct { e: u32, k: c_int }{
        .{ .e = 8, .k = 8 },
        .{ .e = 16, .k = 8 },
        .{ .e = 64, .k = 8 },
        .{ .e = 256, .k = 8 },
        .{ .e = 384, .k = 6 },
        .{ .e = 512, .k = 10 },
    }) |cfg| {
        var prev = moeI8Schedule(1, cfg.e, cfg.k, true);
        var r: c_int = 2;
        while (r <= 4500) : (r += 1) {
            const cur = moeI8Schedule(r, cfg.e, cfg.k, true);
            try t.expect(@backingInt(prev) <= @backingInt(cur));
            prev = cur;
        }
    }

    // moeI8Bm32WarmRows picks a valid .bm32_bn64 width whenever max_rows enters .bm64_bn64_8sg.
    try t.expectEqual(@as(usize, 0), moeI8Bm32WarmRows(768, 256, 8)); // stays in .bm32_bn64
    const w_dsv8 = moeI8Bm32WarmRows(4096, 256, 8);
    try t.expect(w_dsv8 > 16 and w_dsv8 < 4096);
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(@intCast(w_dsv8), 256, 8, true));
    const w_dsv6 = moeI8Bm32WarmRows(8192, 384, 6);
    try t.expect(w_dsv6 > 16 and w_dsv6 < 8192);
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(@intCast(w_dsv6), 384, 6, true));
    const w_qwen = moeI8Bm32WarmRows(8192, 512, 10);
    try t.expect(w_qwen > 16 and w_qwen < 8192);
    try t.expectEqual(MoeI8Schedule.bm32_bn64, moeI8Schedule(@intCast(w_qwen), 512, 10, true));

    // Class.d (M5 Ultra) routes nslots <= 16*experts (including rows <= 16) to .bm16_bn128 (+11..14% on M5U)
    // and heavy prefill (> 16*experts) directly to .bm64_bn64_4sg (.tile_major) or .bm64_bn32 (.pack),
    // skipping .bm32_bn64 with zero bm32 warm rows.
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8ScheduleFor(16, 384, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8ScheduleFor(128, 384, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8ScheduleFor(768, 384, 8, true, .d)); // 16*384/8 = 768
    try t.expectEqual(MoeI8Schedule.bm64_bn64_4sg, moeI8ScheduleFor(769, 384, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn32, moeI8ScheduleFor(769, 384, 8, false, .d));
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8ScheduleFor(512, 256, 8, true, .d)); // 16*256/8 = 512
    try t.expectEqual(MoeI8Schedule.bm64_bn64_4sg, moeI8ScheduleFor(513, 256, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn64_4sg, moeI8ScheduleFor(8192, 384, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn32, moeI8ScheduleFor(8192, 384, 8, false, .d));
    try t.expectEqual(MoeI8Schedule.bm16_bn128, moeI8ScheduleFor(128, 384, 8, false, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn32, moeI8ScheduleFor(0, 384, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn32, moeI8ScheduleFor(128, 0, 8, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn32, moeI8ScheduleFor(128, 384, 0, true, .d));
    try t.expectEqual(MoeI8Schedule.bm64_bn64_4sg, moeI8ScheduleFor(std.math.maxInt(c_int), std.math.maxInt(u32), std.math.maxInt(c_int), true, .d));
    try t.expectEqual(@as(usize, 0), moeI8Bm32WarmRowsFor(8192, 384, 8, .d));
    try t.expectEqual(w_dsv6, moeI8Bm32WarmRowsFor(8192, 384, 6, .c));

    // Class.d pre-seal cutover warmup covers both sides of 16*experts (WIN=64 on bm16_bn128, WIN=65600 on bm64_bn64_4sg).
    try t.expectEqual([2]usize{ 0, 0 }, moeI8CutoverWarmRowsFor(4096, 384, 6, .c));
    try t.expectEqual([2]usize{ 0, 0 }, moeI8CutoverWarmRowsFor(1024, 384, 6, .d));
    try t.expectEqual([2]usize{ 1024, 0 }, moeI8CutoverWarmRowsFor(1025, 384, 6, .d));
    try t.expectEqual([2]usize{ 1024, 1025 }, moeI8CutoverWarmRowsFor(4096, 384, 6, .d));
    try t.expectEqual([2]usize{ 768, 769 }, moeI8CutoverWarmRowsFor(4096, 384, 8, .d));
    try t.expectEqual([2]usize{ 512, 513 }, moeI8CutoverWarmRowsFor(4096, 256, 8, .d));
    try t.expectEqual([2]usize{ 819, 820 }, moeI8CutoverWarmRowsFor(4096, 512, 10, .d));
    try t.expectEqual([2]usize{ 0, 17 }, moeI8CutoverWarmRowsFor(64, 8, 8, .d));
}

test "exl3 policy: routedNaxI8PrefillOn engages BM=16 INT8 NAX at M_expert>=5 or rows=9..16 with zero M=1..4 or sparse M=5..8 regression" {
    const t = std.testing;
    const g_dsv8: Geometry = .{ .hidden = 5120, .inter = 1536, .experts = 256, .topk = 8 };
    const g_dsv6: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6 };
    const g_small: Geometry = .{ .hidden = 5120, .inter = 1536, .experts = 8, .topk = 8 };
    const g_mid12: Geometry = .{ .hidden = 5120, .inter = 512, .experts = 12, .topk = 8 };

    // M = 1..4 NEVER engages routed INT8 NAX (preserves FP GEMV 0-regression invariant).
    for ([_]c_int{ 1, 2, 3, 4 }) |rows| {
        for ([_]Geometry{ g_dsv8, g_dsv6, g_small, g_mid12 }) |g| {
            try t.expect(!routedNaxI8PrefillOn(.none, g, rows, rows * g.topk, prof_m5_max, .{}));
            try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g, rows, rows * g.topk, prof_m5_max, .{}));
            const dp = decodePolicy(.none, g, rows, rows * g.topk, prof_m5_max, false, .{});
            try t.expect(!dp.routed_nax_i8);
            try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArmFor(dp, rows, rows * g.topk, g.topk, 10, false, false, false, true, true, true, true));
        }
    }

    // Sparse E=256..384 at M=5..8 (`M_expert ~ 1.1..2`): stays on fast FP GEMV (zero sparse regression!).
    for ([_]c_int{ 5, 6, 7, 8 }) |rows| {
        try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_dsv8, rows, rows * 8, prof_m5_max, .{}));
        try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_dsv6, rows, rows * 6, prof_m5_max, .{}));
    }
    // Sparse 9..16 routed-NAX widths (`M_expert < 5`) stay on fast FP16 NAX (`routedNaxPrefillOn`),
    // NOT INT8 (zero extra quantize overhead at 1 token/expert!), while preserving Class.d's guard!
    try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_dsv8, 12, 96, prof_m5_max, .{}));
    try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_dsv6, 16, 96, prof_m5_max, .{}));
    try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_dsv6, 16, 96, prof_m5_ultra, .{}));
    try t.expect(routedNaxPrefillOn(.ungated_fused, g_dsv6, 16, 96, prof_m5_max, .{}));

    // Dense / high-reuse M_expert >= 5 (`nslots >= 5 * E`) at M=5..8 engages BM=16 INT8 NAX!
    try t.expect(routedNaxI8PrefillOn(.none, g_small, 5, 40, prof_m5_max, .{}));
    try t.expect(routedNaxI8PrefillOn(.ungated_fused, g_small, 8, 64, prof_m5_max, .{}));
    try t.expect(routedNaxI8PrefillOn(.ungated_fused, g_small, 5, 40, prof_m5_ultra, .{}));
    try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_mid12, 5, 40, prof_m5_max, .{})); // 40 < 60 (M_exp=3.33)
    try t.expect(routedNaxI8PrefillOn(.ungated_fused, g_mid12, 8, 64, prof_m5_max, .{})); // 64 >= 60 (M_exp=5.33)

    // raggedDecodeArmFor distinguishes use_i8=true (M=8 dense -> sorted_nax) vs use_i8=false (M=8 -> simd_decode).
    const dp8 = decodePolicy(.none, g_small, 8, 64, prof_m5_max, false, .{});
    try t.expect(dp8.routed_nax_i8);
    try t.expect(!dp8.routed_nax_prefill);
    try t.expectEqual(RaggedDecodeArm.sorted_nax, raggedDecodeArmFor(dp8, 8, 64, 8, 10, false, false, false, true, true, true, true));
    try t.expectEqual(RaggedDecodeArm.simd_decode, raggedDecodeArmFor(dp8, 8, 64, 8, 10, false, false, false, true, true, true, false));

    // Hardware (Apple7/8/9 M1..M4), OS (< 26.2), and exactness/mode guards reject cleanly.
    try t.expect(!routedNaxI8PrefillOn(.none, g_small, 8, 64, prof_m4_max, .{}));
    try t.expect(!routedNaxI8PrefillOn(.none, g_small, 8, 64, prof_m1_max, .{}));
    try t.expect(!routedNaxI8PrefillOn(.none, g_small, 8, 64, device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 1 }, false), .{}));
    try t.expect(!routedNaxI8PrefillOn(.none, g_small, 8, 64, prof_m5_max, .{ .routed_nax_off = true }));
    try t.expect(!routedNaxI8PrefillOn(.ungated_fused, g_small, 8, 64, prof_m5_max, .{ .shared_nax_off = true }));
    try t.expect(!routedNaxI8PrefillOn(.gated_rider, g_small, 8, 64, prof_m5_max, .{}));
}

test "exl3 policy: routed INT8 prefill occupancy gate holds the 32*experts floor on Class.s and honors overrides" {
    const t = std.testing;
    // Class.s pack order keeps F16/bf16 below 32*E (E=384, k=6: 12288 slots -> rows 2047 F16, rows 2048 INT8).
    try t.expect(!routedInt8PrefillOn(.s, false, 17, 384, 6, null));
    // 16*E (rows 1024) and the row above it stay F16: measured INT8 is slower through 1792 rows.
    try t.expect(!routedInt8PrefillOn(.s, false, 1024, 384, 6, null));
    try t.expect(!routedInt8PrefillOn(.s, false, 1025, 384, 6, null));
    try t.expect(!routedInt8PrefillOn(.s, false, 1536, 384, 6, null));
    try t.expect(!routedInt8PrefillOn(.s, false, 2047, 384, 6, null));
    try t.expect(routedInt8PrefillOn(.s, false, 2048, 384, 6, null));
    try t.expect(routedInt8PrefillOn(.s, false, 3072, 384, 6, null));
    // Exact floor boundaries across geometries: nslots == 32*E engages INT8, one row below stays F16.
    for ([_]struct { e: u32, k: c_int, floor_rows: c_int }{
        .{ .e = 8, .k = 8, .floor_rows = 32 },
        .{ .e = 12, .k = 8, .floor_rows = 48 },
        .{ .e = 384, .k = 6, .floor_rows = 2048 },
    }) |c| {
        try t.expect(!routedInt8PrefillOn(.s, false, c.floor_rows - 1, c.e, c.k, null));
        try t.expect(routedInt8PrefillOn(.s, false, c.floor_rows, c.e, c.k, null));
    }
    // Non-divisible floor: E=512, k=10 -> 32*E = 16384 slots -> rows 1638 (16380) F16, rows 1639 (16390) INT8.
    try t.expect(!routedInt8PrefillOn(.s, false, 1638, 512, 10, null));
    try t.expect(routedInt8PrefillOn(.s, false, 1639, 512, 10, null));
    // Pair-major Class.s banks keep F16/bf16 at every width; only an explicit force selects INT8.
    try t.expect(!routedInt8PrefillOn(.s, true, 17, 384, 6, null));
    try t.expect(!routedInt8PrefillOn(.s, true, 2048, 384, 6, null));
    try t.expect(!routedInt8PrefillOn(.s, true, 8192, 384, 6, null));
    try t.expect(routedInt8PrefillOn(.s, true, 17, 384, 6, true));
    try t.expect(routedInt8PrefillOn(.s, true, 4096, 384, 6, true));
    // Other classes keep their pre-gate selection (INT8) at any positive geometry and layout.
    for ([_]device.Class{ .g, .c, .d, .p, .other }) |class| {
        for ([_]bool{ false, true }) |tile_major| {
            try t.expect(routedInt8PrefillOn(class, tile_major, 17, 384, 6, null));
            try t.expect(routedInt8PrefillOn(class, tile_major, 2048, 384, 6, null));
            try t.expect(!routedInt8PrefillOn(class, tile_major, 2048, 384, 6, false));
        }
    }
    // Explicit force bypasses the floor (and explicit false disables above it).
    try t.expect(routedInt8PrefillOn(.s, false, 17, 384, 6, true));
    try t.expect(!routedInt8PrefillOn(.s, false, 4096, 384, 6, false));
    // Invalid geometry refuses even under force.
    try t.expect(!routedInt8PrefillOn(.s, false, 0, 384, 6, true));
    try t.expect(!routedInt8PrefillOn(.s, false, 2049, 0, 6, true));
    try t.expect(!routedInt8PrefillOn(.s, false, 2049, 384, 0, true));
    try t.expect(routedInt8PrefillOn(.d, true, 2049, 384, 6, true));
    try t.expect(!routedInt8PrefillOn(.d, true, 2049, 0, 6, true));
}

test "exl3 policy: routedInt8GateWarmRowsFor covers both sides of Class.s pack-order 32*E boundary" {
    const t = std.testing;
    // DSv4.1 (E=384, k=6): floor = 2048.
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(2047, 384, 6, .s, false, null));
    try t.expectEqual([2]usize{ 2047, 0 }, routedInt8GateWarmRowsFor(2048, 384, 6, .s, false, null));
    try t.expectEqual([2]usize{ 2047, 2048 }, routedInt8GateWarmRowsFor(4096, 384, 6, .s, false, null));
    // Qwen4-35B (E=256, k=8): floor = 1024; Flash-Next (E=512, k=10): floor = 1639 (ceil(1638.4)).
    try t.expectEqual([2]usize{ 1023, 1024 }, routedInt8GateWarmRowsFor(2048, 256, 8, .s, false, null));
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(1638, 512, 10, .s, false, null));
    try t.expectEqual([2]usize{ 1638, 0 }, routedInt8GateWarmRowsFor(1639, 512, 10, .s, false, null));
    try t.expectEqual([2]usize{ 1638, 1639 }, routedInt8GateWarmRowsFor(2048, 512, 10, .s, false, null));
    // Tiny DSv4.1 (E=8, k=3): floor = 86 (ceil(85.33)).
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(85, 8, 3, .s, false, null));
    try t.expectEqual([2]usize{ 85, 0 }, routedInt8GateWarmRowsFor(86, 8, 3, .s, false, null));
    try t.expectEqual([2]usize{ 85, 86 }, routedInt8GateWarmRowsFor(128, 8, 3, .s, false, null));
    // Pair-major, non-Class.s, and explicit overrides never emit gate boundaries.
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(4096, 384, 6, .s, true, null));
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(4096, 384, 6, .d, false, null));
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(4096, 384, 6, .c, false, null));
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(4096, 384, 6, .s, false, true));
    try t.expectEqual([2]usize{ 0, 0 }, routedInt8GateWarmRowsFor(4096, 384, 6, .s, false, false));
}

test "exl3 policy: PAIR1 Ultra 5120x1536 prepared decode grid" {
    const t = std.testing;
    const geo: Geometry = .{ .hidden = 5120, .inter = 1536, .experts = 256, .topk = 8, .tile_major = true };
    for ([_]SharedMode{ .none, .ungated_fused }) |mode| {
        for (1..9) |m| {
            const rows: c_int = @intCast(m);
            const p = decodePolicy(mode, geo, rows, rows * geo.topk, prof_m5_ultra, true, .{});
            try t.expect(p.eligible and p.prepared and !p.routed_nax_prefill);
            try t.expectEqual(PairKind.prepared, p.pair_kind);
            try t.expectEqual(DownKind.prepared, p.down_kind);
            try t.expectEqual(@as(c_int, if (m == 1) 0 else 2), p.group);
            try t.expectEqual(@as(u32, 2), p.pair_nsplit);
            // Per row before leader filtering. Only pair splits K and projects gate/up separately.
            const pair_x = @divExact(geo.inter, 16 * p.pair_layout.tiles);
            const down_x = @divExact(geo.hidden, 16 * p.down_layout.tiles);
            try t.expectEqual(1536, pair_x * geo.topk * 2 * @as(c_int, @intCast(p.pair_nsplit)));
            try t.expectEqual(1280, down_x * geo.topk);
        }
    }
}

test "exl3 policy: dense routed decode preserves floating point through 16 rows" {
    const t = std.testing;
    const Case = struct { geo: Geometry, rows: c_int, mode: SharedMode = .none };
    for ([_]Case{
        .{ .geo = .{ .hidden = 5120, .inter = 2304, .experts = 3, .topk = 3 }, .rows = 5 },
        .{ .geo = .{ .hidden = 1536, .inter = 1536, .experts = 24, .topk = 16, .tile_major = true }, .rows = 8 },
        .{ .geo = .{ .hidden = 5120, .inter = 512, .experts = 12, .topk = 8, .tile_major = true }, .rows = 16, .mode = .ungated_fused },
    }) |c| {
        const dp = decodePolicy(c.mode, c.geo, c.rows, c.rows * c.geo.topk, prof_m5_ultra, true, .{});
        try t.expect(dp.wantsRoutedI8(c.rows, true));
        try t.expect(!dp.wantsRoutedI8(c.rows, null));
        try t.expectEqual(c.rows == 16, dp.routed_nax_prefill);
        if (c.rows == 8) try t.expect(dp.prepared and dp.group == 2);
    }
    const wide = decodePolicy(.none, .{ .hidden = 5120, .inter = 512, .experts = 12, .topk = 8 }, 17, 136, prof_m5_ultra, false, .{});
    try t.expect(wide.wantsRoutedI8(17, null));
    try t.expect(!wide.wantsRoutedI8(17, false));
}

test "exl3 policy: NAX_K32 KPH=2 trunk shapes pin 4KB CHUNK=128 on k_slice<=2048 and keep Ultra wo_a at 4:2" {
    const t = std.testing;
    const mode: RowsMode = .{ .exact = true, .wide = true };
    // Non-Ultra M5 Max: wq_b (1280->32768) and wo_a (4096->1024 x 8) use KPH=2 with CHUNK=128 at rows 1..8.
    const wqb_max = rowsGeometry(1280, 32768, 8, 1, 80, mode, prof_m5_max, null, null, .{});
    try t.expect(wqb_max.nax and wqb_max.kph == 2 and wqb_max.nsplit == 1 and wqb_max.chunk == 128 and wqb_max.unr == 2);
    const woa_max = rowsGeometry(4096, 1024, 8, 8, 80, mode, prof_m5_max, null, null, .{});
    try t.expect(woa_max.nax and woa_max.kph == 2 and woa_max.nsplit == 8 and woa_max.chunk == 128 and woa_max.unr == 2);
    // M5 Ultra: wq_b_k5 (1280->32768) uses 2:2 with CHUNK=128, while wo_a_k5 stays 4:2 (not 2:4) with CHUNK=512.
    const wqb_ult = rowsGeometry(1280, 32768, 8, 1, 80, mode, prof_m5_ultra, null, null, .{});
    try t.expect(wqb_ult.nax and wqb_ult.kph == 2 and wqb_ult.nsplit == 2 and wqb_ult.chunk == 128);
    const woa_ult = rowsGeometry(4096, 1024, 8, 8, 80, mode, prof_m5_ultra, null, null, .{});
    try t.expect(woa_ult.nax and woa_ult.kph == 4 and woa_ult.nsplit == 2 and woa_ult.chunk == 512);
    // Above 8 rows (ROW_CAP=16) or when k_slice > 2048 (lm_head 5120->129280), CHUNK stays at rowsChunk (> 128).
    const wqb_r9 = rowsGeometry(1280, 32768, 9, 1, 80, mode, prof_m5_max, null, null, .{});
    try t.expect(wqb_r9.nax and wqb_r9.kph == 2 and wqb_r9.chunk == 384);
    const head_k2 = rowsGeometry(5120, 129280, 8, 1, 96, .{ .exact = true, .wide = true, .lm_head_nax_all = true }, prof_m5_max, null, .{ .kph = 2, .nsplit = 1 }, .{});
    try t.expect(head_k2.nax and head_k2.kph == 2 and head_k2.chunk == 512);
}

test "exl3 policy: DS4.1 wide-SG NSG and NSPLIT=1 dispatch, overrides, and guards" {
    const t = std.testing;
    const g_ds41: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = true };
    const g_tp2: Geometry = .{ .hidden = 5120, .inter = 1152, .experts = 384, .topk = 6, .tile_major = true };
    const g_notm: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = false };

    // M5 Ultra (.d) .ungated_fused with shared_nax on 5120x2304 and TP2 5120x1152:
    // rows 1..8 (group 0 and 2) use pair_sgs=16, pair_nsplit=1, down_sgs=6 consistently.
    for ([_]Geometry{ g_ds41, g_tp2 }) |geo| {
        for ([_]c_int{ 1, 2, 4, 5, 8 }) |rows| {
            const p = decodePolicy(.ungated_fused, geo, rows, rows * 6, prof_m5_ultra, true, .{});
            try t.expect(p.eligible and p.shared_nax);
            try t.expectEqual(@as(c_int, if (rows == 1) 0 else 2), p.group);
            try t.expectEqual(@as(u32, 1), p.pair_nsplit);
            try t.expectEqual(@as(u32, 16), p.pair_sgs);
            try t.expectEqual(@as(u32, 6), p.down_sgs);
        }
    }

    // rows 9..16 engage wide_snax (group=4): pair stays NSG=4, NSPLIT=2 (avoids 8 KiB / ~68-reg cliff), down uses NSG=6.
    for ([_]c_int{ 9, 12, 16 }) |rows| {
        const p = decodePolicy(.ungated_fused, g_ds41, rows, rows * 6, prof_m5_ultra, true, .{});
        try t.expectEqual(@as(c_int, 4), p.group);
        try t.expectEqual(@as(u32, 2), p.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p.pair_sgs);
        try t.expectEqual(@as(u32, 6), p.down_sgs);
    }

    // Track C prefill dispatch helper (Class.d PAIR1 tile_major):
    try t.expect(preferM16F16Kpar(.d, true, true, 1024, 384, 6, null));
    try t.expect(!preferM16F16Kpar(.d, true, true, 1025, 384, 6, null));
    try t.expect(!preferM16F16Kpar(.c, true, true, 1024, 384, 6, null));
    try t.expect(!preferM16F16Kpar(.d, false, true, 1024, 384, 6, null));
    try t.expect(!preferM16F16Kpar(.d, true, true, 1024, 384, 6, false));

    // Non-Ultra NAX (M5 Max), non-NAX rows=1 (M4 Max ONE_ROW 128t), shared_nax_off, tile_major=false, and standalone .none stay at legacy NSG=4, NSPLIT=2.
    for ([_]DecodePolicy{
        decodePolicy(.ungated_fused, g_ds41, 1, 6, prof_m5_max, true, .{}),
        decodePolicy(.ungated_fused, g_ds41, 1, 6, prof_m4_max, true, .{}),
        decodePolicy(.ungated_fused, g_ds41, 1, 6, prof_m5_ultra, true, .{ .shared_nax_off = true }),
        decodePolicy(.ungated_fused, g_notm, 1, 6, prof_m5_ultra, true, .{}),
        decodePolicy(.none, g_ds41, 1, 6, prof_m5_ultra, false, .{}),
        decodePolicy(.none, g_ds41, 4, 24, prof_m5_ultra, false, .{}),
    }) |p| {
        try t.expectEqual(@as(u32, 2), p.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p.pair_sgs);
        try t.expectEqual(@as(u32, 4), p.down_sgs);
    }
    // Non-NAX Pro/Max/Ultra wide tile-major DS4.1:
    // - exact routed (routed_nax_off=true): 1..8 stays bit-exact (NSPLIT=2, !shared_smat, 4/4); 9..16 runs shared_smat (NSPLIT=1, 8/4).
    // - non-exact (routed_nax_off=false): 2..3 SHARED_ROWS (NSPLIT=1, 4/4), 4..16 shared_smat (NSPLIT=1, 8/4).
    // Explicit override wins and base .g stays legacy.
    {
        const prev_sm = sharedSmatMinRowsOverridePtr().*;
        sharedSmatMinRowsOverridePtr().* = null;
        defer sharedSmatMinRowsOverridePtr().* = prev_sm;

        for ([_]c_int{ 2, 3, 4, 8 }) |r| {
            const p_ex = decodePolicy(.ungated_fused, g_ds41, r, r * 6, prof_m4_max, true, .{ .routed_nax_off = true });
            try t.expect(!p_ex.shared_smat);
            try t.expectEqual(@as(u32, 2), p_ex.pair_nsplit);
            try t.expectEqual(@as(u32, 4), p_ex.pair_sgs);
            try t.expectEqual(@as(u32, 4), p_ex.down_sgs);
        }
        const p_ex_r9 = decodePolicy(.ungated_fused, g_ds41, 9, 54, prof_m4_max, true, .{ .routed_nax_off = true });
        try t.expect(p_ex_r9.shared_smat);
        try t.expectEqual(@as(u32, 1), p_ex_r9.pair_nsplit);
        try t.expectEqual(@as(u32, 8), p_ex_r9.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_ex_r9.down_sgs);

        const p_m4_r2 = decodePolicy(.ungated_fused, g_ds41, 2, 12, prof_m4_max, true, .{});
        try t.expect(!p_m4_r2.shared_smat);
        try t.expectEqual(@as(u32, 1), p_m4_r2.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p_m4_r2.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_m4_r2.down_sgs);

        const p_m4_r3 = decodePolicy(.ungated_fused, g_ds41, 3, 18, prof_m4_max, true, .{});
        try t.expect(!p_m4_r3.shared_smat);
        try t.expectEqual(@as(u32, 1), p_m4_r3.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p_m4_r3.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_m4_r3.down_sgs);

        const p_m4_r4 = decodePolicy(.ungated_fused, g_ds41, 4, 24, prof_m4_max, true, .{});
        try t.expect(p_m4_r4.shared_smat);
        try t.expectEqual(@as(u32, 1), p_m4_r4.pair_nsplit);
        try t.expectEqual(@as(u32, 8), p_m4_r4.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_m4_r4.down_sgs);

        sharedSmatMinRowsOverridePtr().* = 4;
        const p_ex_ov = decodePolicy(.ungated_fused, g_ds41, 4, 24, prof_m4_max, true, .{ .routed_nax_off = true });
        try t.expect(p_ex_ov.shared_smat);
        try t.expectEqual(@as(u32, 1), p_ex_ov.pair_nsplit);
        try t.expectEqual(@as(u32, 8), p_ex_ov.pair_sgs);
        sharedSmatMinRowsOverridePtr().* = 9;
        const p_m4_optout = decodePolicy(.ungated_fused, g_ds41, 4, 24, prof_m4_max, true, .{});
        try t.expect(!p_m4_optout.shared_smat);
        sharedSmatMinRowsOverridePtr().* = null;

        const prof_m4_base = device.Profile.from("applegpu_g16g", ok_os, false);
        const p_m4_base = decodePolicy(.ungated_fused, g_ds41, 4, 24, prof_m4_base, true, .{});
        try t.expect(!p_m4_base.shared_smat);
        try t.expectEqual(@as(u32, 2), p_m4_base.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p_m4_base.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_m4_base.down_sgs);
    }

    // Overrides allow zero-rebuild A/B sweeps across {4, 6, 8, 16} and {1, 2}, rejecting indivisible k_tiles cleanly.
    const p_base = decodePolicy(.ungated_fused, g_ds41, 1, 6, prof_m5_ultra, true, .{ .pair_splits = 2, .pair_sgs = 4, .down_sgs = 4 });
    try t.expectEqual(@as(u32, 2), p_base.pair_nsplit);
    try t.expectEqual(@as(u32, 4), p_base.pair_sgs);
    try t.expectEqual(@as(u32, 4), p_base.down_sgs);

    const p_s8 = decodePolicy(.ungated_fused, g_ds41, 4, 24, prof_m5_ultra, true, .{ .pair_splits = 1, .pair_sgs = 8, .down_sgs = 8 });
    try t.expectEqual(@as(u32, 1), p_s8.pair_nsplit);
    try t.expectEqual(@as(u32, 8), p_s8.pair_sgs);
    try t.expectEqual(@as(u32, 8), p_s8.down_sgs);

    // Indivisible k_tiles fall back safely to NSG=4: 320 % 12 != 0 (pair NSG=6), 144 % 32 != 0 (down NSG=16), 72 % 16 != 0 (TP2 down NSG=8).
    const p_bad = decodePolicy(.ungated_fused, g_ds41, 1, 6, prof_m5_ultra, true, .{ .pair_sgs = 6, .down_sgs = 16 });
    try t.expectEqual(@as(u32, 4), p_bad.pair_sgs);
    try t.expectEqual(@as(u32, 4), p_bad.down_sgs);
    const p_tp2_bad = decodePolicy(.ungated_fused, g_tp2, 1, 6, prof_m5_ultra, true, .{ .down_sgs = 8 });
    try t.expectEqual(@as(u32, 4), p_tp2_bad.down_sgs);
}

test "exl3 policy: non-NAX 1536x1536 wide-SGS NSG=8, rows=1 prepared, and g2 window" {
    const t = std.testing;
    const g_hy4: Geometry = .{ .hidden = 1536, .inter = 1536, .experts = 512, .topk = 16, .tile_major = true };
    const g_hy4_e64: Geometry = .{ .hidden = 1536, .inter = 1536, .experts = 64, .topk = 8, .tile_major = true };

    // Non-NAX (M4 Max, M1 Max): rows=1..32 run prepared, group=0 (r=1) or group=2 (r=2..32, OTPT=2),
    // NSG=8 on both pair and down, and NSPLIT=1 on pair; rows=33 exceeds DECODE_GROUP_MAX_SLOTS (512 -> group=0).
    for ([_]device.Profile{ prof_m4_max, prof_m1_max }) |prof| {
        for ([_]c_int{ 1, 2, 4, 8, 16, 24, 32 }) |rows| {
            const p = decodePolicy(.none, g_hy4, rows, rows * 16, prof, false, .{});
            try t.expect(p.eligible and p.prepared);
            try t.expectEqual(PairKind.prepared, p.pair_kind);
            try t.expectEqual(DownKind.prepared, p.down_kind);
            try t.expectEqual(@as(c_int, if (rows == 1) 0 else 2), p.group);
            try t.expectEqual(@as(c_int, 2), p.pair_layout.tiles);
            try t.expectEqual(@as(c_int, 2), p.down_layout.tiles);
            try t.expectEqual(@as(u32, 1), p.pair_nsplit);
            try t.expectEqual(@as(u32, 8), p.pair_sgs);
            try t.expectEqual(@as(u32, 8), p.down_sgs);
        }
        // Overrides allow A/B sweeps on non-NAX (NSG=6/8, NSPLIT=1/2); group=4 disables wide-SGS cleanly.
        const p_ov = decodePolicy(.none, g_hy4, 4, 64, prof, false, .{ .pair_splits = 2, .pair_sgs = 6, .down_sgs = 6 });
        try t.expectEqual(@as(u32, 2), p_ov.pair_nsplit);
        try t.expectEqual(@as(u32, 6), p_ov.pair_sgs);
        try t.expectEqual(@as(u32, 6), p_ov.down_sgs);
        const p_g4 = decodePolicy(.none, g_hy4, 4, 64, prof, false, .{ .group = 4 });
        try t.expectEqual(@as(c_int, 4), p_g4.group);
        try t.expectEqual(@as(c_int, 1), p_g4.pair_layout.tiles);
        try t.expectEqual(@as(u32, 2), p_g4.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p_g4.pair_sgs);
        try t.expectEqual(@as(u32, 4), p_g4.down_sgs);
    }

    // preparedGroupedWindowOn admits 1536x1536 strictly when experts >= 512 and rows in 2..32.
    try t.expect(!preparedGroupedWindowOn(g_hy4, 1));
    try t.expect(preparedGroupedWindowOn(g_hy4, 2));
    try t.expect(preparedGroupedWindowOn(g_hy4, 24));
    try t.expect(preparedGroupedWindowOn(g_hy4, 32));
    try t.expect(!preparedGroupedWindowOn(g_hy4, 33));
    try t.expect(!preparedGroupedWindowOn(g_hy4_e64, 24));

    // NAX (M5 Max, M5 Ultra): group=0 (rows=1) uses NSG=8, NSPLIT=1 on pair and NSG=8 on down;
    // group=2 (rows>=2, lowRegPairG2) keeps NSG=4, NSPLIT=2 on pair (rejecting pair_sgs overrides)
    // and uses NSG=8 on down; group=4 disables wide-SGS cleanly.
    for ([_]device.Profile{ prof_m5_max, prof_m5_ultra }) |prof| {
        const p1 = decodePolicy(.none, g_hy4, 1, 16, prof, false, .{});
        try t.expect(p1.prepared and p1.group == 0 and p1.pair_nsplit == 1 and p1.pair_sgs == 8 and p1.down_sgs == 8);
        const p4_def = decodePolicy(.none, g_hy4, 4, 64, prof, false, .{});
        try t.expect(p4_def.prepared and p4_def.group == 2 and p4_def.pair_nsplit == 2 and p4_def.pair_sgs == 4 and p4_def.down_sgs == 8);
        const p4_ov = decodePolicy(.none, g_hy4, 4, 64, prof, false, .{ .pair_sgs = 8, .down_sgs = 6 });
        try t.expectEqual(@as(u32, 2), p4_ov.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p4_ov.pair_sgs);
        try t.expectEqual(@as(u32, 6), p4_ov.down_sgs);
        const p4_g4 = decodePolicy(.none, g_hy4, 4, 64, prof, false, .{ .group = 4 });
        try t.expectEqual(@as(c_int, 4), p4_g4.group);
        try t.expectEqual(@as(u32, 2), p4_g4.pair_nsplit);
        try t.expectEqual(@as(u32, 4), p4_g4.pair_sgs);
        try t.expectEqual(@as(u32, 4), p4_g4.down_sgs);
    }
}

test "exl3 policy: Class.d NAX routes wide 3072-hidden dense trunk rows==1 to scalar SIMD while keeping rows>=2 and narrow shapes on tuned NAX" {
    const t = std.testing;
    const exact_wide: RowsMode = .{ .exact = true, .wide = true };

    for ([_]c_int{ 80, 96 }) |rate_n| {
        const table: []const NaxTuned = if (rate_n == 80) &NAX_ULTRA_K5 else &NAX_ULTRA_K6;
        for (NAX_ULTRA_SCALAR_R1) |sh| {
            const want = for (table) |e| {
                if (e.in_dim == sh.in_dim and e.out_dim == sh.out_dim and e.groups == 1) break e;
            } else unreachable;
            // Class.d NAX at rows == 1: routes wide Hy4 trunk shapes to scalar SIMD (`rows_thru_counted_1_1_4`).
            const g1 = rowsGeometry(sh.in_dim, sh.out_dim, 1, 1, rate_n, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(!g1.nax and !g1.smat and g1.tgrp == 1 and g1.kph == 4);
            // Explicit nax_force = true still overrides policy.
            const g1_force = rowsGeometry(sh.in_dim, sh.out_dim, 1, 1, rate_n, exact_wide, prof_m5_ultra, true, null, .{});
            try t.expect(g1_force.nax and !g1_force.smat and g1_force.kph == want.kph and g1_force.nsplit == want.nsplit);
            // rows >= 2 stays on rows_nax (`NAX_ULTRA_K5`/`NAX_ULTRA_K6`).
            for ([_]c_int{ 2, 3, 4, 8, 16 }) |r| {
                const gr = rowsGeometry(sh.in_dim, sh.out_dim, r, 1, rate_n, exact_wide, prof_m5_ultra, null, null, .{});
                try t.expect(gr.nax and !gr.smat and gr.kph == want.kph and gr.nsplit == want.nsplit);
            }
            // Non-Ultra NAX (M5 Max) stays on rows_nax at rows == 1.
            const g1_max = rowsGeometry(sh.in_dim, sh.out_dim, 1, 1, rate_n, exact_wide, prof_m5_max, null, null, .{});
            try t.expect(g1_max.nax and !g1_max.smat);
            // groups > 1 stays on rows_nax at rows == 1.
            const g1_grp2 = rowsGeometry(sh.in_dim, sh.out_dim, 1, 2, rate_n, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(g1_grp2.nax and !g1_grp2.smat);
        }
    }

    // K3/K4 (n == 48, 64) stay on rows_nax even on Class.d at rows == 1.
    for ([_]c_int{ 48, 64 }) |other_n| {
        const g1 = rowsGeometry(16384, 3072, 1, 1, other_n, exact_wide, prof_m5_ultra, null, null, .{});
        try t.expect(g1.nax and !g1.smat);
    }

    // Narrow Hy4 trunk shapes and non-scalar wide shapes (`8192->3072`, `1024->16384`) stay on tuned
    // `rows_nax` at `rows == 1` (and `rows >= 2`) on Class.d NAX across K5 and K6.
    const hy4_nax_r1 = [_]struct { in: c_int, out: c_int, k5_kph: c_int, k5_nsplit: c_int, k6_kph: c_int, k6_nsplit: c_int }{
        .{ .in = 8192, .out = 3072, .k5_kph = 2, .k5_nsplit = 8, .k6_kph = 4, .k6_nsplit = 16 },
        .{ .in = 1024, .out = 16384, .k5_kph = 4, .k5_nsplit = 1, .k6_kph = 4, .k6_nsplit = 1 },
        .{ .in = 3072, .out = 1536, .k5_kph = 2, .k5_nsplit = 12, .k6_kph = 2, .k6_nsplit = 12 },
        .{ .in = 1536, .out = 3072, .k5_kph = 2, .k5_nsplit = 6, .k6_kph = 2, .k6_nsplit = 6 },
        .{ .in = 3072, .out = 1024, .k5_kph = 4, .k5_nsplit = 12, .k6_kph = 4, .k6_nsplit = 6 },
        .{ .in = 1024, .out = 8192, .k5_kph = 4, .k5_nsplit = 2, .k6_kph = 4, .k6_nsplit = 2 },
    };
    for (hy4_nax_r1) |sh| {
        for ([_]c_int{ 1, 2, 4, 8, 16 }) |r| {
            const g5 = rowsGeometry(sh.in, sh.out, r, 1, 80, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(g5.nax and !g5.smat and g5.kph == sh.k5_kph and g5.nsplit == sh.k5_nsplit and g5.unr == 2);
            const g6 = rowsGeometry(sh.in, sh.out, r, 1, 96, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(g6.nax and !g6.smat and g6.kph == sh.k6_kph and g6.nsplit == sh.k6_nsplit and g6.unr == 2);
        }
        const g1_max = rowsGeometry(sh.in, sh.out, 1, 1, 80, exact_wide, prof_m5_max, null, null, .{});
        try t.expect(g1_max.nax and !g1_max.smat and g1_max.kph == 1);
    }

    // All other hidden-dim families (including every DS4.1 TP1/TP2/TP4 & Aux/MTP shape) stay untouched on NAX at rows == 1.
    const untouched_r1 = [_]struct { in: c_int, out: c_int, groups: c_int }{
        // 5120-hidden family (TP1/TP2/TP4 + Aux/MTP)
        .{ .in = 5120, .out = 1792, .groups = 1 },
        .{ .in = 1280, .out = 32768, .groups = 1 },
        .{ .in = 1280, .out = 8192, .groups = 1 },
        .{ .in = 1280, .out = 16384, .groups = 1 },
        .{ .in = 4096, .out = 1024, .groups = 8 },
        .{ .in = 4096, .out = 1024, .groups = 4 },
        .{ .in = 4096, .out = 1024, .groups = 2 },
        .{ .in = 4096, .out = 5120, .groups = 1 },
        .{ .in = 2048, .out = 5120, .groups = 1 },
        .{ .in = 8192, .out = 5120, .groups = 1 },
        .{ .in = 6144, .out = 25600, .groups = 1 },
        .{ .in = 5120, .out = 2304, .groups = 1 },
        .{ .in = 5120, .out = 1024, .groups = 1 },
        .{ .in = 1280, .out = 4096, .groups = 1 },
        .{ .in = 512, .out = 128, .groups = 1 },
        .{ .in = 15360, .out = 5120, .groups = 1 },
        .{ .in = 2304, .out = 5120, .groups = 1 },
        .{ .in = 5120, .out = 4608, .groups = 1 },
        // 2048/2560-hidden families
        .{ .in = 2048, .out = 12288, .groups = 1 },
        .{ .in = 2048, .out = 640, .groups = 1 },
        .{ .in = 2560, .out = 16384, .groups = 1 },
        .{ .in = 2560, .out = 640, .groups = 1 },
    };
    for ([_]c_int{ 64, 80, 96 }) |rate_n| {
        for (untouched_r1) |sh| {
            const g1 = rowsGeometry(sh.in, sh.out, 1, sh.groups, rate_n, exact_wide, prof_m5_ultra, null, null, .{});
            try t.expect(g1.nax and !g1.smat);
        }
    }
}

test "exl3 policy: smatMinRows and sharedSmatMinRows defaults, overrides, clamping, and arm selection" {
    const t = std.testing;
    const prev_smat = smatMinRowsOverridePtr().*;
    const prev_shared = sharedSmatMinRowsOverridePtr().*;
    defer {
        smatMinRowsOverridePtr().* = prev_smat;
        sharedSmatMinRowsOverridePtr().* = prev_shared;
    }

    smatMinRowsOverridePtr().* = null;
    sharedSmatMinRowsOverridePtr().* = null;
    try t.expectEqual(PROJECT_ROWS_MAX + 1, smatMinRows());
    try t.expectEqual(PROJECT_ROWS_MAX + 1, sharedSmatMinRows());

    // Valid override values lower the non-NAX scalar -> ROWS_SMAT threshold.
    smatMinRowsOverridePtr().* = 5;
    sharedSmatMinRowsOverridePtr().* = 4;
    try t.expectEqual(@as(c_int, 5), smatMinRows());
    try t.expectEqual(@as(c_int, 4), sharedSmatMinRows());

    const g_dense_4 = rowsGeometry(2560, 16384, 4, 1, 64, .{}, prof_m4_max, null, null, .{});
    const g_dense_5 = rowsGeometry(2560, 16384, 5, 1, 64, .{}, prof_m4_max, null, null, .{});
    try t.expect(!g_dense_4.smat and !g_dense_4.nax);
    try t.expect(g_dense_5.smat and !g_dense_5.nax);

    const g_shared: Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 256, .topk = 8 };
    try t.expect(!sharedSmatActive(g_shared, 3, true, .{}));
    try t.expect(sharedSmatActive(g_shared, 4, true, .{}));
    try t.expect(sharedSmatActive(g_shared, ROWS_SMAT_MAX, true, .{}));
    try t.expect(!sharedSmatActive(g_shared, ROWS_SMAT_MAX + 1, true, .{}));

    // Out-of-range overrides clamp safely back to default `PROJECT_ROWS_MAX + 1`.
    smatMinRowsOverridePtr().* = 0;
    sharedSmatMinRowsOverridePtr().* = ROWS_SMAT_MAX + 2;
    try t.expectEqual(PROJECT_ROWS_MAX + 1, smatMinRows());
    try t.expectEqual(PROJECT_ROWS_MAX + 1, sharedSmatMinRows());
}

test "exl3 policy: exactRowsMax respects lowered SMAT crossover and smat_force overrides" {
    const t = std.testing;
    const prev_smat = smatMinRowsOverridePtr().*;
    defer smatMinRowsOverridePtr().* = prev_smat;

    // Lowered threshold (5): row 1..4 stay scalar SIMD, row 5 switches to ROWS_SMAT -> exact cap is 4.
    smatMinRowsOverridePtr().* = 5;
    const cap_5 = exactRowsMax(prof_m4_max, .{});
    try t.expectEqual(@as(c_int, 4), cap_5);
    const g1 = rowsGeometry(2560, 16384, 1, 1, 64, .{ .exact = true }, prof_m4_max, null, null, .{});
    var r: c_int = 1;
    while (r <= cap_5) : (r += 1) {
        const gr = rowsGeometry(2560, 16384, r, 1, 64, .{ .exact = true }, prof_m4_max, null, null, .{});
        try t.expectEqual(g1.smat, gr.smat);
    }
    const g5 = rowsGeometry(2560, 16384, 5, 1, 64, .{ .exact = true }, prof_m4_max, null, null, .{});
    try t.expect(!g1.smat and g5.smat);

    // Threshold 1: row 1 itself runs ROWS_SMAT, so 1..16 share identical SMAT arithmetic.
    smatMinRowsOverridePtr().* = 1;
    try t.expectEqual(ROWS_SMAT_MAX, exactRowsMax(prof_m4_max, .{}));
    try t.expect(rowsGeometry(2560, 16384, 1, 1, 64, .{ .exact = true }, prof_m4_max, null, null, .{}).smat);

    // Default threshold (9): exact cap stays PROJECT_ROWS_MAX (8).
    smatMinRowsOverridePtr().* = PROJECT_ROWS_MAX + 1;
    try t.expectEqual(PROJECT_ROWS_MAX, exactRowsMax(prof_m4_max, .{}));

    // Explicit smat_force overrides threshold on non-NAX; NAX always stays ROWS_NAX_BF16_MAX (16).
    smatMinRowsOverridePtr().* = 5;
    try t.expectEqual(PROJECT_ROWS_MAX, exactRowsMax(prof_m4_max, .{ .smat_force = false }));
    try t.expectEqual(ROWS_SMAT_MAX, exactRowsMax(prof_m4_max, .{ .smat_force = true }));
    try t.expectEqual(ROWS_NAX_BF16_MAX, exactRowsMax(prof_m5_max, .{}));
    try t.expectEqual(ROWS_NAX_BF16_MAX, exactRowsMax(prof_m5_max, .{ .smat_force = false }));
}

test "trellisEnv reads SUSHI_TRELLIS_* with SUSHI_EXL3_* fallback and canonical precedence" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const canon = "SUSHI_TRELLIS_SMAT_MIN_ROWS";
    const legacy = "SUSHI_EXL3_SMAT_MIN_ROWS";
    const saved_c = if (std.c.getenv(canon)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_c) |v| {
        _ = env.setenv(canon, v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv(canon);
    };
    const saved_l = if (std.c.getenv(legacy)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_l) |v| {
        _ = env.setenv(legacy, v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv(legacy);
    };

    _ = env.unsetenv(canon);
    _ = env.unsetenv(legacy);
    try t.expectEqual(@as(?[]const u8, null), trellisEnvSlice("SMAT_MIN_ROWS"));

    // Legacy-only fallback.
    _ = env.setenv(legacy, "6", 1);
    try t.expectEqualStrings("6", trellisEnvSlice("SMAT_MIN_ROWS").?);

    // Canonical beats legacy.
    _ = env.setenv(canon, "4", 1);
    try t.expectEqualStrings("4", trellisEnvSlice("SMAT_MIN_ROWS").?);

    // Canonical-only.
    _ = env.unsetenv(legacy);
    try t.expectEqualStrings("4", trellisEnvSlice("SMAT_MIN_ROWS").?);

    // Verify envMinRows honors canonical-beats-legacy on a fresh cache cell.
    var cell = std.atomic.Value(i32).init(-1);
    _ = env.setenv(legacy, "7", 1);
    _ = env.setenv(canon, "5", 1);
    try t.expectEqual(@as(c_int, 5), envMinRows(&cell, "SMAT_MIN_ROWS", PROJECT_ROWS_MAX + 1));

    var cell_legacy = std.atomic.Value(i32).init(-1);
    _ = env.unsetenv(canon);
    try t.expectEqual(@as(c_int, 7), envMinRows(&cell_legacy, "SMAT_MIN_ROWS", PROJECT_ROWS_MAX + 1));
}

test "exl3 policy: default-ON M5 Ultra K6 5120-hidden TP2 trunk and lm_head overrides with =0 opt-out" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const k6_env: [*:0]const u8 = "SUSHI_TRELLIS_M5U_K6_TRUNK";
    const opt_env: [*:0]const u8 = "SUSHI_M5U_KERNEL_OPT";
    const saved_k6 = if (std.c.getenv(k6_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_k6) |v| {
        _ = env.setenv(k6_env, v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv(k6_env);
    };
    const saved_opt = if (std.c.getenv(opt_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_opt) |v| {
        _ = env.setenv(opt_env, v, 1);
        t.allocator.free(v);
    } else {
        _ = env.unsetenv(opt_env);
    };

    const mode: RowsMode = .{ .exact = true, .wide = true, .lm_head_nax_all = true };
    _ = env.unsetenv(k6_env);
    _ = env.unsetenv(opt_env);

    // Default-ON on matrix_g17 Class.d (M5 Ultra): every NAX_ULTRA_K6_WIDE shape resolves across L=1..16.
    try t.expect(m5uK6TrunkOn());
    for (NAX_ULTRA_K6_WIDE) |entry| {
        for (1..17) |r| {
            const g = rowsGeometry(entry.in_dim, entry.out_dim, @intCast(r), entry.groups, 96, mode, prof_m5_ultra, null, null, .{});
            try t.expect(g.nax);
            try t.expectEqual(entry.kph, g.kph);
            try t.expectEqual(entry.nsplit, g.nsplit);
            try t.expectEqual(@as(c_int, 2), g.unr);
            try t.expectEqual(entry.nsplit == 1, rowsFolds(g));
        }
    }
    const lm_def = rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 2), lm_def.kph);
    try t.expectEqual(@as(c_int, 2), lm_def.nsplit);
    try t.expect(!rowsFolds(lm_def));
    const qb_def = rowsGeometry(1280, 16384, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), qb_def.kph);
    try t.expectEqual(@as(c_int, 1), qb_def.nsplit);
    try t.expect(rowsFolds(qb_def));
    const qb1_def = rowsGeometry(1280, 32768, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), qb1_def.kph);
    try t.expectEqual(@as(c_int, 2), qb1_def.nsplit);
    const in_def = rowsGeometry(5120, 1792, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), in_def.kph);
    try t.expectEqual(@as(c_int, 10), in_def.nsplit);
    try t.expectEqual(@as(c_int, 512), in_def.chunk);
    const woa_def = rowsGeometry(4096, 1024, 5, 4, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), woa_def.kph);
    try t.expectEqual(@as(c_int, 4), woa_def.nsplit);
    const wob_def = rowsGeometry(4096, 5120, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), wob_def.kph);
    try t.expectEqual(@as(c_int, 8), wob_def.nsplit);
    try t.expectEqual(@as(c_int, 512), wob_def.chunk);
    const qb4_def = rowsGeometry(1280, 8192, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), qb4_def.kph);
    try t.expectEqual(@as(c_int, 5), qb4_def.nsplit);
    const woa4_def = rowsGeometry(4096, 1024, 5, 2, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), woa4_def.kph);
    try t.expectEqual(@as(c_int, 4), woa4_def.nsplit);
    const wob4_def = rowsGeometry(2048, 5120, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
    try t.expectEqual(@as(c_int, 4), wob4_def.kph);
    try t.expectEqual(@as(c_int, 8), wob4_def.nsplit);
    // Single-chunk staging (`k_slice = 512`) holds across rows=1..8 for kph=4 wo_b and in_shared.
    for ([_]c_int{ 1, 2, 4, 8 }) |r| {
        const g_wb = rowsGeometry(4096, 5120, r, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 512), g_wb.chunk);
        try t.expectEqual(@as(c_int, 2), g_wb.unr);
        const g_in = rowsGeometry(5120, 1792, r, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 512), g_in.chunk);
        try t.expectEqual(@as(c_int, 2), g_in.unr);
    }

    // Non-Ultra (Class.s / M5 Max) and non-matrix_g17 Class.d (M2 Ultra g15d) stay unchanged.
    const lm_max = rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_max, null, null, .{});
    try t.expect(lm_max.nax);
    try t.expectEqual(@as(c_int, 1), lm_max.kph);
    try t.expectEqual(@as(c_int, 10), lm_max.nsplit);
    const woa_max = rowsGeometry(4096, 1024, 5, 4, 96, mode, prof_m5_max, null, null, .{});
    try t.expectEqual(@as(c_int, 16), woa_max.nsplit);
    const prof_m2_ultra = device.Profile.from("applegpu_g15d", ok_os, false);
    try t.expect(!rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m2_ultra, null, null, .{}).nax);

    // Explicit opt-out via SUSHI_TRELLIS_M5U_K6_TRUNK=0/false/off restores fallback / NAX_TUNED schedules.
    for ([_][*:0]const u8{ "0", "false", "off" }) |off_val| {
        _ = env.setenv(k6_env, off_val, 1);
        try t.expect(!m5uK6TrunkOn());
        const lm_off = rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 1), lm_off.kph);
        try t.expectEqual(@as(c_int, 10), lm_off.nsplit);
        const qb_off = rowsGeometry(1280, 16384, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 1), qb_off.kph);
        try t.expectEqual(@as(c_int, 5), qb_off.nsplit);
        const qb1_off = rowsGeometry(1280, 32768, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 2), qb1_off.kph);
        try t.expectEqual(@as(c_int, 2), qb1_off.nsplit);
        const in_off = rowsGeometry(5120, 1792, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 4), in_off.kph);
        try t.expectEqual(@as(c_int, 10), in_off.nsplit);
        const woa_off = rowsGeometry(4096, 1024, 5, 4, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 1), woa_off.kph);
        try t.expectEqual(@as(c_int, 16), woa_off.nsplit);
        const wob_off = rowsGeometry(4096, 5120, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 1), wob_off.kph);
        try t.expectEqual(@as(c_int, 8), wob_off.nsplit);
        const qb4_off = rowsGeometry(1280, 8192, 5, 1, 96, mode, prof_m5_ultra, null, null, .{});
        try t.expectEqual(@as(c_int, 1), qb4_off.kph);
        try t.expectEqual(@as(c_int, 5), qb4_off.nsplit);
    }

    // Umbrella opt-out SUSHI_M5U_KERNEL_OPT=0 disables K6 trunk, and explicit K6_TRUNK=1 overrides it.
    _ = env.unsetenv(k6_env);
    _ = env.setenv(opt_env, "0", 1);
    try t.expect(!m5uK6TrunkOn());
    try t.expectEqual(@as(c_int, 10), rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_ultra, null, null, .{}).nsplit);
    _ = env.setenv(k6_env, "1", 1);
    try t.expect(m5uK6TrunkOn());
    try t.expectEqual(@as(c_int, 2), rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_ultra, null, null, .{}).nsplit);

    // Explicit K6_TRUNK=0 still overrides umbrella SUSHI_M5U_KERNEL_OPT=1.
    _ = env.setenv(opt_env, "1", 1);
    _ = env.setenv(k6_env, "0", 1);
    try t.expect(!m5uK6TrunkOn());
    try t.expectEqual(@as(c_int, 10), rowsGeometry(5120, 64640, 5, 1, 96, mode, prof_m5_ultra, null, null, .{}).nsplit);
}
