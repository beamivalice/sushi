//! EXL3 multi-row projection facade: public policy, types, constants, and re-exports over
//! `project_rows_source.zig`, `project_rows_finish.zig`, `project_rows_i8.zig`, and `project_rows_dispatch.zig`.
const std = @import("std");
const build_options = @import("build_options");
const device = @import("sushi_device");
const mlx = @import("tensor_host").tensor;
const types = @import("types.zig");
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const policy = sources.policy;
const kernels = @import("expert_trellis_kernels.zig");

pub const source = sources.project_rows_source;
pub const finish = @import("project_rows_finish.zig");
pub const row32_i8 = @import("project_rows_i8.zig");
pub const dispatch = @import("project_rows_dispatch.zig");

// ── Policy constants, types, and test/bench seam flags ────────────────────────────────────────────────────────
pub const PROJECT_ROWS_MAX: c_int = policy.PROJECT_ROWS_MAX;
pub const ROWS_NAX_BF16_MAX: c_int = policy.ROWS_NAX_BF16_MAX;
pub const ROWS_SMAT_MAX: c_int = policy.ROWS_SMAT_MAX;
pub const NAX_ROWS_MAX: c_int = policy.NAX_ROWS_MAX;
pub const Mode = policy.RowsMode;
pub const RowsGeom = policy.RowsGeom;
const NaxSplit = policy.NaxSplit;

/// What a launch reads in place of finished input rows: the partials of the launch before it, `xsplit` k-split parts a
/// row of `xodim` columns a bank, finished to `xdt`. `xsplit` 0: plain rows.
pub const Pending = types.Pending;

/// What one multi-row launch reads off its operands: their shapes, the rate and `x`'s dtype.
/// `in_dt`: explicit input dtype when different from `out_dt` (e.g. `.bfloat16` input with `.float32` output); null means `out_dt`.
/// `thru`: f32 rows read through bf16 and outputs stored f32 as their bf16 rounding (`Mode.thru_bf16`; `out_dt` f32).
pub const RowsLaunch = types.RowsLaunch;

/// Joined rows of a batch (`trunk.joinedRows`): a NAX or SMAT launch of any row total runs one of two pipelines.
pub var dyn_rows: bool = false;
pub fn setNaxForce(v: ?bool) void {
    naxForcePtr().* = v;
}
pub fn setNaxGeomForce(v: ?NaxSplit) void {
    naxGeomForcePtr().* = v;
}
pub fn isDynRows() bool {
    return dyn_rows;
}
/// A bench arm: null follows the mode, a value forces the NAX arm on or off at every width.
var nax_force_local: ?bool = null;
pub inline fn naxForcePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().nax_force else &nax_force_local;
}
/// A bench/test arm: null follows policy, false forces scalar SIMD (`ROWS_SOURCE`), true forces `ROWS_SMAT` when off-NAX.
pub var smat_force: ?bool = null;
/// A bench arm: forces the NAX (or SMAT) arm's `kph` and `nsplit` at every shape.
var nax_geom_force_local: ?NaxSplit = null;
pub inline fn naxGeomForcePtr() *?NaxSplit {
    return if (comptime build_options.test_seams) &types.testFlags().nax_geom_force else &nax_geom_force_local;
}

pub fn geomRowsMax(g: RowsGeom) c_int {
    return policy.geomRowsMax(g);
}

pub fn exactRowsMax() c_int {
    return policy.exactRowsMax(device.current(), .{ .gemm_nax_failed = kernels.gemmNaxFailedPtr().* });
}

pub fn rowsMax(mode: Mode) c_int {
    return policy.rowsMax(mode, device.current(), .{ .gemm_nax_failed = kernels.gemmNaxFailedPtr().* });
}

pub fn rowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, mode: Mode) RowsGeom {
    return policy.rowsGeometry(in_dim, out_dim, rows, groups, n, mode, device.current(), naxForcePtr().*, naxGeomForcePtr().*, .{ .gemm_nax_failed = kernels.gemmNaxFailedPtr().*, .smat_force = smat_force });
}

pub fn rowsGeometryArm(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool, smat: bool) RowsGeom {
    return policy.rowsGeometryArm(in_dim, out_dim, rows, groups, n, nax, smat, device.current(), naxGeomForcePtr().*);
}

pub fn rowsGeometryFor(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool) RowsGeom {
    return policy.rowsGeometryFor(in_dim, out_dim, rows, groups, n, nax, device.current(), naxGeomForcePtr().*);
}

// ── Re-exported MSL source constants (`project_rows_source.zig`) ─────────────────────────────────────────────
pub const ROWS_HELPERS = source.ROWS_HELPERS;
pub const ROWS_SOURCE = source.ROWS_SOURCE;
pub const COLUMN_ADDRESS = source.COLUMN_ADDRESS;
pub const FOLD_COLUMN_ADDRESS = source.FOLD_COLUMN_ADDRESS;
pub const ROWS_K_LOOP = source.ROWS_K_LOOP;
pub const ROWS_BODY = source.ROWS_BODY;
pub const ROWS_SMAT_SOURCE = source.ROWS_SMAT_SOURCE;
pub const ROWS_SMAT_PREPPED_SOURCE = source.ROWS_SMAT_PREPPED_SOURCE;
pub const ROWS_NAX_SOURCE = source.ROWS_NAX_SOURCE;
pub const ROWS_NAX_PREPPED_SOURCE = source.ROWS_NAX_PREPPED_SOURCE;
pub const ROWS_FINISH_SOURCE = source.ROWS_FINISH_SOURCE;
pub const ROWS_FINISH_THRU_SOURCE = source.ROWS_FINISH_THRU_SOURCE;
pub const ROWS_FINISH_ROW_MAJOR_SOURCE = source.ROWS_FINISH_ROW_MAJOR_SOURCE;
pub const ROWS_FINISH_ROPE_SOURCE = source.ROWS_FINISH_ROPE_SOURCE;
pub const ROWS_FINISH_EXPAND_SOURCE = source.ROWS_FINISH_EXPAND_SOURCE;
pub const ROWS_FINISH_RMS_SOURCE = source.ROWS_FINISH_RMS_SOURCE;
pub const ROWS_RING_HELPERS = source.ROWS_RING_HELPERS;
pub const ROWS_FINISH_RMS_RING_SOURCE = source.ROWS_FINISH_RMS_RING_SOURCE;
pub const ROWS_FINISH_RMS_RING_IP_SOURCE = source.ROWS_FINISH_RMS_RING_IP_SOURCE;
pub const ROWS_NAX_ROPE_SOURCE = source.ROWS_NAX_ROPE_SOURCE;
pub const ROWS_FINISH_RMS_THRU_SOURCE = source.ROWS_FINISH_RMS_THRU_SOURCE;
pub const ROWS_NAX_DYN_SOURCE = source.ROWS_NAX_DYN_SOURCE;
pub const ROWS_SMAT_DYN_SOURCE = source.ROWS_SMAT_DYN_SOURCE;
pub const ROWS_FINISH_DYN_SOURCE = source.ROWS_FINISH_DYN_SOURCE;
pub const ROWS_INS = source.ROWS_INS;
pub const ROWS_NAX_FRAGS = source.ROWS_NAX_FRAGS;
pub const ROWS_SMAT_FRAGS = source.ROWS_SMAT_FRAGS;
pub const ROWS_PEND_SOURCE = source.ROWS_PEND_SOURCE;
pub const ROWS_SMAT_PEND_SOURCE = source.ROWS_SMAT_PEND_SOURCE;
pub const ROWS_NAX_PEND_SOURCE = source.ROWS_NAX_PEND_SOURCE;
pub const ROWS_THRU_SOURCE = source.ROWS_THRU_SOURCE;
pub const ROWS_SMAT_THRU_SOURCE = source.ROWS_SMAT_THRU_SOURCE;
pub const ROWS_NAX_THRU_SOURCE = source.ROWS_NAX_THRU_SOURCE;
pub const COUNTED_STORE = source.COUNTED_STORE;
pub const ROWS_THRU_COUNTED_SOURCE = source.ROWS_THRU_COUNTED_SOURCE;
pub const ROWS_SMAT_THRU_COUNTED_SOURCE = source.ROWS_SMAT_THRU_COUNTED_SOURCE;
pub const ROWS_NAX_THRU_COUNTED_SOURCE = source.ROWS_NAX_THRU_COUNTED_SOURCE;
pub const ROWS_THRU_COUNTED_RMS_SOURCE = source.ROWS_THRU_COUNTED_RMS_SOURCE;
pub const ROWS_SMAT_THRU_COUNTED_RMS_SOURCE = source.ROWS_SMAT_THRU_COUNTED_RMS_SOURCE;
pub const ROWS_NAX_THRU_COUNTED_RMS_SOURCE = source.ROWS_NAX_THRU_COUNTED_RMS_SOURCE;
pub const ROWS_THRU_COUNTED_PAIR_SOURCE = source.ROWS_THRU_COUNTED_PAIR_SOURCE;
pub const ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE = source.ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE;
pub const ROWS_NAX_THRU_COUNTED_PAIR_SOURCE = source.ROWS_NAX_THRU_COUNTED_PAIR_SOURCE;
pub const ROWS_NAX_32_SOURCE = source.ROWS_NAX_32_SOURCE;
pub const ROWS_NAX_32_PREPARED_SOURCE = source.ROWS_NAX_32_PREPARED_SOURCE;

// ── Re-exported finish-stage types & launchers (`project_rows_finish.zig`) ────────────────────────────────────
pub const Norm = finish.Norm;
pub const normedFits = finish.normedFits;
pub const rowsFinishRms = finish.rowsFinishRms;
pub const Rope = finish.Rope;
pub const KvRing = finish.KvRing;
pub const NormedRingOut = finish.NormedRingOut;
pub const NormedRingPlan = finish.NormedRingPlan;
pub const normedRingDimsFit = finish.normedRingDimsFit;
pub const fitNormedRing = finish.fitNormedRing;
pub const normedRingFits = finish.normedRingFits;
pub const ropeDimsFit = finish.ropeDimsFit;
pub const rowsFinishRope = finish.rowsFinishRope;
pub const Expand = finish.Expand;
pub const EXPAND_MAX_HC = finish.EXPAND_MAX_HC;
pub const rowsFinishRowMajor = finish.rowsFinishRowMajor;
pub const Fitted = finish.Fitted;
pub const fitExpandDims = finish.fitExpandDims;
pub const fitExpand = finish.fitExpand;
pub const rowsFinishExpand = finish.rowsFinishExpand;

// ── Re-exported row-32 INT8 / NAX32 dispatch (`project_rows_i8.zig`) ─────────────────────────────────────────
pub const ROW32_I8_MAX = row32_i8.ROW32_I8_MAX;
pub const tileViewFitsRow32 = row32_i8.tileViewFitsRow32;
pub const Row32Route = row32_i8.Row32Route;
pub const Row32Epilogue = row32_i8.Row32Epilogue;
pub const row32I8Route = row32_i8.row32I8Route;
pub const row32EpilogueFits = row32_i8.row32EpilogueFits;
pub const segmentedRow32I8Fits = row32_i8.segmentedRow32I8Fits;
pub const projectRowsI8Serves = row32_i8.projectRowsI8Serves;
pub const projectRowsI8ServesFor = row32_i8.projectRowsI8ServesFor;
pub const projectRowsSegmentedI8Serves = row32_i8.projectRowsSegmentedI8Serves;
pub const projectRowsSegmentedI8ServesFor = row32_i8.projectRowsSegmentedI8ServesFor;
pub const projectRowsPairI8Serves = row32_i8.projectRowsPairI8Serves;
pub const Row32ScopeList = row32_i8.Row32ScopeList;
pub const beginRow32Scope = row32_i8.beginRow32Scope;
pub const endRow32Scope = row32_i8.endRow32Scope;
pub const suspendRow32Scope = row32_i8.suspendRow32Scope;
pub const resumeRow32Scope = row32_i8.resumeRow32Scope;
pub const row32AutoNsplit = row32_i8.row32AutoNsplit;
pub const projectRowsI8Prepared = row32_i8.projectRowsI8Prepared;
pub const launchRowsI8Parts = row32_i8.launchRowsI8Parts;
pub const freeZeroedArrays = row32_i8.freeZeroedArrays;
pub const projectRowsSegmentedI8Outs = row32_i8.projectRowsSegmentedI8Outs;
pub const projectRowsPairI8 = row32_i8.projectRowsPairI8;
pub const projectRowsI8 = row32_i8.projectRowsI8;
pub const projectRowsI8As = row32_i8.projectRowsI8As;
pub const projectRowsI8SinglePass = row32_i8.projectRowsI8SinglePass;
pub const projectRowsNax32 = row32_i8.projectRowsNax32;
pub const projectRowsNax32Prepared = row32_i8.projectRowsNax32Prepared;

// ── Re-exported SIMD / SMAT / NAX dispatch (`project_rows_dispatch.zig`) ──────────────────────────────────────
pub const columnVariant = dispatch.columnVariant;
pub const columnRowsGeometry = dispatch.columnRowsGeometry;
pub const projectColumns = dispatch.projectColumns;
pub const projectColumnsFor = dispatch.projectColumnsFor;
pub const DynRowsPlan = dispatch.DynRowsPlan;
pub const fitDynRows = dispatch.fitDynRows;
pub const dynRowsFits = dispatch.dynRowsFits;
pub const rowsPendKernel = dispatch.rowsPendKernel;
pub const rowsPendKernelFor = dispatch.rowsPendKernelFor;
pub const rowsThruKernel = dispatch.rowsThruKernel;
pub const rowsThruKernelFor = dispatch.rowsThruKernelFor;
pub const COUNTED_ROWS_MAX = dispatch.COUNTED_ROWS_MAX;
pub const countedRowsMax = dispatch.countedRowsMax;
pub const Counted = dispatch.Counted;
pub const COUNTED_BF16_ROWS_MAX = dispatch.COUNTED_BF16_ROWS_MAX;
pub const CountedKind = dispatch.CountedKind;
pub const CountedPlan = dispatch.CountedPlan;
pub const CountedPairPlan = dispatch.CountedPairPlan;
pub const countedKernelFits = dispatch.countedKernelFits;
pub const fitCounted = dispatch.fitCounted;
pub const fitCountedPair = dispatch.fitCountedPair;
pub const countedFitsFor = dispatch.countedFitsFor;
pub const countedFits = dispatch.countedFits;
pub const pairFitsFor = dispatch.pairFitsFor;
pub const pairFits = dispatch.pairFits;
pub const launchRowsCountedPlanned = dispatch.launchRowsCountedPlanned;
pub const launchRowsCountedBoundedFor = dispatch.launchRowsCountedBoundedFor;
pub const launchRowsCountedBounded = dispatch.launchRowsCountedBounded;
pub const launchRowsCounted = dispatch.launchRowsCounted;
pub const launchRowsPairPlanned = dispatch.launchRowsPairPlanned;
pub const launchRowsPairFor = dispatch.launchRowsPairFor;
pub const launchRowsPair = dispatch.launchRowsPair;
pub const rowsKernel = dispatch.rowsKernel;
pub const rowsKernelFor = dispatch.rowsKernelFor;
pub const SegPlan = dispatch.SegPlan;
pub const parseSegBounds = dispatch.parseSegBounds;
pub const tryCountedBf16 = dispatch.tryCountedBf16;
pub const tryCountedBf16For = dispatch.tryCountedBf16For;
pub const projectRows = dispatch.projectRows;
pub const projectRowsFor = dispatch.projectRowsFor;
pub const projectRowsSegmented = dispatch.projectRowsSegmented;
pub const projectRowsSegmentedFor = dispatch.projectRowsSegmentedFor;
pub const projectRowsWith = dispatch.projectRowsWith;
pub const PinnedCfg = dispatch.PinnedCfg;
pub const pinCfg = dispatch.pinCfg;
pub const launchRows = dispatch.launchRows;
pub const launchRowsFor = dispatch.launchRowsFor;
pub const launchRowsNormed = dispatch.launchRowsNormed;
pub const launchRowsNormedRingPlanned = dispatch.launchRowsNormedRingPlanned;
pub const launchRowsNormedRing = dispatch.launchRowsNormedRing;
pub const ropeKernelFits = dispatch.ropeKernelFits;
pub const ropeFitsFor = dispatch.ropeFitsFor;
pub const ropeFits = dispatch.ropeFits;
pub const launchRowsRope = dispatch.launchRowsRope;
pub const launchRowsRopeFor = dispatch.launchRowsRopeFor;
pub const NAX_WIDE_CHUNK = dispatch.NAX_WIDE_CHUNK;
pub const widenedNaxGeometry = dispatch.widenedNaxGeometry;
pub const widenedNaxGeometryFor = dispatch.widenedNaxGeometryFor;
pub const launchRowsParts = dispatch.launchRowsParts;
pub const launchRowsPartsFor = dispatch.launchRowsPartsFor;
pub const launchRowsFrom = dispatch.launchRowsFrom;
pub const launchRowsFromFor = dispatch.launchRowsFromFor;
pub const hasFinish = dispatch.hasFinish;

// ── Re-exported parity helpers (`project_rows_test.zig`) ─────────────────────────────────────────────────────
pub const RowsCase = @import("project_rows_test.zig").RowsCase;
pub const rowsParityStats = @import("project_rows_test.zig").rowsParityStats;

test "exl3 multi-row projection matches projectIndexed per row against the f64 projection" {
    try @import("project_rows_test.zig").testCase00();
}
test "exl3 multi-row projection holds the bar on every launch geometry and at eight rows" {
    try @import("project_rows_test.zig").testCase01();
}
test "exl3 multi-row projection holds the bar at every admitted rate on both kernels" {
    try @import("project_rows_test.zig").testCase02();
}
test "exl3 the multi-row parity bar convicts a wrong row and a wrong window" {
    try @import("project_rows_test.zig").testCase03();
}
test "exl3 SIMD multi-row: every row equals the one-row launch bit for bit" {
    try @import("project_rows_test.zig").testCase04();
}
test "exl3 multi-row mode: at the lm_head's shape a wide exact verify of 9 to 16 rows gives each row its one-row launch's bits, on MLX's stream and on the engine's" {
    try @import("project_rows_test.zig").testCase05();
}
test "exl3 NAX multi-row: at 9 to 16 rows every row equals the one-row launch bit for bit" {
    try @import("project_rows_test.zig").testCase06();
}
test "exl3 NAX joined rows: one launch at every row total gives each row its one-row launch's bits, folded and k-split" {
    try @import("project_rows_test.zig").testCase07();
}
test "exl3 multi-row projection is one dispatch on an lm_head-wide output and two on a narrower one" {
    try @import("project_rows_test.zig").testCase08();
}
test "exl3 multi-row mode: exact puts every width but the lm_head's on the NAX arm, and wide lifts the row ceiling only with exact on NAX" {
    try @import("project_rows_test.zig").testCase09();
}
test "exl3 NAX UNR=2 on KPH=2,4 matches UNR=1 bit for bit and NAX_ULTRA_K6 only activates on M5 Ultra K6" {
    try @import("project_rows_test.zig").testCase10();
}
test "exl3 counted spill-free sum, two-pass norm, and scalar-gv pair match separate finish at nsplit=32 and rows 1..8 on engine" {
    try @import("project_rows_test.zig").testCase11();
}
test "exl3 project_rows: countedFits and normedRingFits enforce SRAM caps and pinCfg keys thru" {
    try @import("project_rows_test.zig").testCase12();
}
test "exl3 multi-row mode: lm_head_nax keeps 1..8 rows on SIMD and switches 9..16 rows to one NAX launch" {
    try @import("project_rows_test.zig").testCase13();
}
test "exl3 NAX_TUNED Flash-Next shapes keep UNR=2, guard Ultra and shared-expert shapes, and hold per-row byte identity across rows 1..16" {
    try @import("project_rows_test.zig").testCase14();
}
test "exl3 one-row Q-up: wide NAX uses the measured GPU and shard shapes" {
    try @import("project_rows_test.zig").testCase15();
}
test "exl3 projectRows i8_row32: routes 17..32 rows through projectRowsI8 across groups, dtypes, and Row32Scope" {
    try @import("project_rows_test.zig").testCase16();
}
test "exl3 project_rows: countedFits BF16 + SB1..SB3 eliminates rows_finish and matches launchRows bit-for-bit on NAX and SIMD" {
    try @import("project_rows_test.zig").testCase17();
}
test "exl3 project_rows: SIMD_SCALAR_TUNED 2048 trunk shapes hold folded single-dispatch, 1-vs-N bit identity, and F32 parity" {
    try @import("project_rows_test.zig").testCase18();
}
test "exl3 project_rows: ROWS_SMAT rows=1..16 holds <1e-2 F32 parity and 1-vs-N bit identity across 2560/2048 trunk shapes and N=80" {
    try @import("project_rows_test.zig").testCase19();
}
test "exl3 project_rows: off-NAX SMAT thru/pend/counted, rows 5..8 counted, dyn_rows f32/pair1, and pair1 NAX_TUNED metallib contract" {
    try @import("project_rows_test.zig").testCase20();
}
test "exl3 project_rows: grouped counted BF16 banks match launchRows + rows_finish bit-for-bit on NAX and off-NAX" {
    try @import("project_rows_test.zig").testCase21();
}
test "exl3 project_rows: row-32 segmented dispatch selection and epilogue routing across rows 16, 17, 24, 32" {
    try @import("project_rows_test.zig").testCase22();
}
test "exl3 project_rows: freeZeroedArrays clears freed slots so caller defer free is idempotent" {
    try @import("project_rows_test.zig").testCase23();
}
test "exl3 project_rows: NAX walk double buffers its chunk staging without growing tgm" {
    try @import("project_rows_test.zig").testCase24();
}
test "exl3 project_rows: joined INT8 routes and fallback gates through 64 rows" {
    try @import("project_rows_test.zig").testCase25();
}
test "exl3 project_rows: sealed Cooler joined INT8 dense and stacked parity through 64 rows" {
    try @import("project_rows_test.zig").testCase26();
}
test "exl3 project_rows: ROW_CAP=1 multi-chunk wide NAX (TGRP=8, CHUNK=384,512) matches TGRP=4 bit-for-bit on rows_nax and rows_nax_pend" {
    try @import("project_rows_test.zig").testCase27();
}

test "exl3 project_rows: witnessed CountedPlan, DynRowsPlan, and NormedRingPlan reject out-of-bounds configs and accept legal configs" {
    const t = std.testing;
    const s = mlx.engine.stream();
    const was = mlx.engine.isEnabled();
    _ = mlx.engine.setEnabled(true);
    defer _ = mlx.engine.setEnabled(was);

    const spec_dec = exl3.Decode.tabled(.spec1, .w15);
    const pair1_dec: exl3.Decode = .{ .codebook = .pair1 };

    // 1. CountedPlan / CountedPairPlan: legal configs return witnessed plans; #1490 TG-overflow,
    //    pair1, bad rows/nsplit/chunk/seg-bounds, and missing counter pages are rejected.
    const g_cnt: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 4, .chunk = 256, .nax = true, .unr = 2, .r32 = true, .sw = true };
    const l_thru: RowsLaunch = .{ .in_dim = 1024, .out_dim = 1024, .rows = 8, .groups = 1, .n = 64, .out_dt = .float32, .thru = true };
    const c_plan = fitCounted(s, l_thru, g_cnt, @splat(l_thru.out_dim), .thru, spec_dec) orelse return error.TestUnexpectedResult;
    try t.expectEqual(l_thru, c_plan.l);
    try t.expectEqual(g_cnt, c_plan.g);
    try t.expectEqual(spec_dec.effectiveForRate(.{ .n = l_thru.n }), c_plan.dec);

    const p_plan = fitCountedPair(s, l_thru, g_cnt, spec_dec) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(c_int, 2), p_plan.l.groups);
    try t.expectEqual(g_cnt, p_plan.g);

    // #1490 TG-overflow: rows * chunk > ROWS_TG_BYTES / 2 (8 * 640 = 5120 > 4096).
    var g_tg_ovf = g_cnt;
    g_tg_ovf.chunk = 640;
    try t.expect(fitCounted(s, l_thru, g_tg_ovf, @splat(l_thru.out_dim), .thru, spec_dec) == null);
    try t.expect(fitCountedPair(s, l_thru, g_tg_ovf, spec_dec) == null);

    // pair1, out-of-bounds rows, bad nsplit/chunk, non-multiple-of-128 dims, invalid segment bounds.
    try t.expect(fitCounted(s, l_thru, g_cnt, @splat(l_thru.out_dim), .thru, pair1_dec) == null);
    try t.expect(fitCountedPair(s, l_thru, g_cnt, pair1_dec) == null);
    var l_bad = l_thru;
    l_bad.rows = PROJECT_ROWS_MAX + 1;
    try t.expect(fitCounted(s, l_bad, g_cnt, @splat(l_bad.out_dim), .thru, spec_dec) == null);
    l_bad = l_thru;
    l_bad.rows = 0;
    try t.expect(fitCounted(s, l_bad, g_cnt, @splat(l_bad.out_dim), .thru, spec_dec) == null);
    var g_bad_split = g_cnt;
    g_bad_split.nsplit = 3; // 1024 not divisible by 3 * 128
    try t.expect(fitCounted(s, l_thru, g_bad_split, @splat(l_thru.out_dim), .thru, spec_dec) == null);
    try t.expect(fitCounted(s, l_thru, g_cnt, .{ 192, 1024, 1024 }, .thru, spec_dec) == null); // bound not multiple of 128

    // Direct BF16 counted plan with valid segment bounds vs grouped segmented rejection.
    const l_bf16: RowsLaunch = .{ .in_dim = 1024, .out_dim = 1024, .rows = 2, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    try t.expect(fitCounted(s, l_bf16, g_cnt, .{ 512, 1024, 1024 }, .stored, spec_dec) != null);
    var l_grp_bf16 = l_bf16;
    l_grp_bf16.groups = 2;
    try t.expect(fitCounted(s, l_grp_bf16, g_cnt, @splat(l_grp_bf16.out_dim), .stored, spec_dec) != null);
    try t.expect(fitCounted(s, l_grp_bf16, g_cnt, .{ 512, 1024, 1024 }, .stored, spec_dec) == null);

    // 2. DynRowsPlan: legal NAX/SMAT plans return witnessed cap/chunk/dec; pair1, f32 input,
    //    folded f32 out, ot_stride != 0, bad rows/nsplit/out_dim are rejected.
    const l_dyn: RowsLaunch = .{ .in_dim = 1024, .out_dim = 1024, .rows = 5, .groups = 1, .n = 64, .out_dt = .bfloat16 };
    const d_plan = fitDynRows(l_dyn, g_cnt, @splat(l_dyn.out_dim), spec_dec) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(c_int, 8), d_plan.cap);
    try t.expect(@as(i64, d_plan.cap) * @as(i64, d_plan.d.chunk) <= policy.ROWS_TG_BYTES / 2);
    try t.expectEqual(spec_dec.effectiveForRate(.{ .n = l_dyn.n }), d_plan.dec);

    try t.expect(fitDynRows(l_dyn, g_cnt, @splat(l_dyn.out_dim), pair1_dec) == null);
    var l_dyn_bad = l_dyn;
    l_dyn_bad.rows = ROWS_NAX_BF16_MAX + 1;
    try t.expect(fitDynRows(l_dyn_bad, g_cnt, @splat(l_dyn_bad.out_dim), spec_dec) == null);
    l_dyn_bad = l_dyn;
    l_dyn_bad.ot_stride = 64;
    try t.expect(fitDynRows(l_dyn_bad, g_cnt, @splat(l_dyn_bad.out_dim), spec_dec) == null);
    l_dyn_bad = l_dyn;
    l_dyn_bad.out_dt = .float32; // xDt() == .float32
    try t.expect(fitDynRows(l_dyn_bad, g_cnt, @splat(l_dyn_bad.out_dim), spec_dec) == null);
    try t.expect(fitDynRows(l_dyn, g_bad_split, @splat(l_dyn.out_dim), spec_dec) == null);
    try t.expect(fitDynRows(l_dyn, g_cnt, .{ 192, 1024, 1024 }, spec_dec) == null);
    var l_dyn_grp = l_dyn;
    l_dyn_grp.groups = 2;
    try t.expect(fitDynRows(l_dyn_grp, g_cnt, .{ 512, 1024, 1024 }, spec_dec) == null);

    // 3. NormedRingPlan dimension & TG-memory contract (`normedRingDimsFit`): legal config passes,
    //    kv_dim > 2048, out_dim > 4096, #1490 TG-overflow, SIMD rows > 8, bad tgrp/kph/bounds/rd/cap are rejected.
    const ring_g: RowsGeom = .{ .tgrp = 1, .kph = 4, .nsplit = 2, .chunk = 512, .nax = false };
    const ring_g_nax: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = 512, .nax = true, .unr = 2 };
    const ring_l: RowsLaunch = .{ .in_dim = 1024, .out_dim = 4096, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    try t.expect(normedRingDimsFit(ring_l, ring_g, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));

    // kv_dim > 2048 rejected even when out_dim <= 4096.
    var ring_l_hi = ring_l;
    ring_l_hi.out_dim = 3200;
    try t.expect(!normedRingDimsFit(ring_l_hi, ring_g, .{ 1024, 3200, 3200 }, 1024, 2176, 64, 64));
    // #1490 TG-overflow on NAX (rows=9 <= 16, chunk=512 -> 4608 > 4096).
    var ring_l_tg = ring_l;
    ring_l_tg.rows = 9;
    try t.expect(!normedRingDimsFit(ring_l_tg, ring_g_nax, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    // SIMD geomRowsMax (rows=9 > 8 even when chunk=256 fits TG) and invalid tgrp/kph/3-segment bounds rejected.
    var ring_g_simd_small = ring_g;
    ring_g_simd_small.chunk = 256;
    try t.expect(!normedRingDimsFit(ring_l_tg, ring_g_simd_small, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    var ring_g_bad_tgrp = ring_g;
    ring_g_bad_tgrp.tgrp = 0;
    try t.expect(!normedRingDimsFit(ring_l, ring_g_bad_tgrp, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!normedRingDimsFit(ring_l, ring_g, .{ 2048, 3072, 4096 }, 2048, 2048, 64, 64));
    // Folded geometry, cap < rows, rd == 0 rejected.
    const ring_g_fold: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 1, .chunk = 512, .nax = true, .unr = 2 };
    try t.expect(!normedRingDimsFit(ring_l, ring_g_fold, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!normedRingDimsFit(ring_l, ring_g, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 0));
    try t.expect(!normedRingDimsFit(ring_l, ring_g, .{ 2048, 4096, 4096 }, 2048, 2048, 0, 64));
}

test "exl3 project_rows: witnessed NormedRingPlan and CountedPlan must reject sub-128 chunk, NAX/SMAT tgrp != 4, and non-divisor kph" {
    const t = std.testing;
    const ring_l: RowsLaunch = .{ .in_dim = 1024, .out_dim = 4096, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    // 1. chunk = 64 (< 128) causes nb = (c1 - c0) / 8u == 0 in ROWS_CHUNK_OPEN / ROWS_NAX_CHUNK_OPEN (zero input prep!).
    const g_chunk64_nax: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = 64, .nax = true, .unr = 2 };
    try t.expect(!normedRingDimsFit(ring_l, g_chunk64_nax, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_chunk64_nax, .stored, .spec1));

    // 2. NAX / SMAT hardcode TGT=8 (TGRP=4); tgrp=1 launches 4x too many threadgroups (OOB write past part).
    const g_nax_tgrp1: RowsGeom = .{ .tgrp = 1, .kph = 1, .nsplit = 2, .chunk = 512, .nax = true, .unr = 2 };
    try t.expect(!normedRingDimsFit(ring_l, g_nax_tgrp1, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));

    // 3. kph = 3 does not divide 8 tiles per 128-element block (ROWS_K_LOOP steps by 2*KPH = 6, overrunning prep/trellis).
    const g_chunk160: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 2, .chunk = 160, .nax = false };
    try t.expect(!normedRingDimsFit(ring_l, g_chunk160, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_chunk160, .stored, .spec1));
    const g_smat_tgrp2: RowsGeom = .{ .tgrp = 2, .kph = 1, .nsplit = 2, .chunk = 512, .smat = true };
    try t.expect(!normedRingDimsFit(ring_l, g_smat_tgrp2, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_smat_tgrp2, .stored, .spec1));
    const g_nax_tgrp2: RowsGeom = .{ .tgrp = 2, .kph = 1, .nsplit = 2, .chunk = 512, .nax = true, .unr = 2 };
    try t.expect(!normedRingDimsFit(ring_l, g_nax_tgrp2, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_nax_tgrp2, .stored, .spec1));
    const g_kph3: RowsGeom = .{ .tgrp = 4, .kph = 3, .nsplit = 2, .chunk = 512, .nax = false };
    try t.expect(!normedRingDimsFit(ring_l, g_kph3, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_kph3, .stored, .spec1));
    // 4. kph = 8 steps 16 tiles per K-loop pass, overrunning a 128-element (8-tile) chunk into the next chunk's prep/weights.
    const g_kph8: RowsGeom = .{ .tgrp = 4, .kph = 8, .nsplit = 2, .chunk = 128, .nax = false };
    try t.expect(!normedRingDimsFit(ring_l, g_kph8, .{ 2048, 4096, 4096 }, 2048, 2048, 64, 64));
    try t.expect(!countedKernelFits(ring_l, g_kph8, .stored, .spec1));
}
