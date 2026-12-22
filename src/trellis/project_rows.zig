//! EXL3 multi-row projection facade: public policy, types, constants, and re-exports over
//! `project_rows_source.zig`, `project_rows_finish.zig`, `project_rows_i8.zig`, and `project_rows_dispatch.zig`.
const device = @import("sushi_device");
const trellis_call = @import("call.zig");
const policy = @import("policy.zig");
const mlx = @import("tensor_host").tensor;
const kernels = @import("expert_trellis_kernels.zig");

pub const source = @import("project_rows_source.zig");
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
pub const Pending = struct { xsplit: c_int = 0, xodim: c_int = 0, xdt: mlx.mlx_dtype = .float32 };

/// What one multi-row launch reads off its operands: their shapes, the rate and `x`'s dtype.
/// `in_dt`: explicit input dtype when different from `out_dt` (e.g. `.bfloat16` input with `.float32` output); null means `out_dt`.
/// `thru`: f32 rows read through bf16 and outputs stored f32 as their bf16 rounding (`Mode.thru_bf16`; `out_dt` f32).
pub const RowsLaunch = struct {
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
    in_dt: ?mlx.mlx_dtype = null,
    thru: bool = false,
    ot_stride: c_int = 0,
    ot_lo: c_int = 0,

    pub fn xDt(self: RowsLaunch) mlx.mlx_dtype {
        return self.in_dt orelse self.out_dt;
    }
};

/// Joined rows of a batch (`trunk.joinedRows`): a NAX or SMAT launch of any row total runs one of two pipelines.
pub var dyn_rows: bool = false;
pub fn setNaxForce(v: ?bool) void {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_setNaxForce", .{v});
    nax_force = v;
}
pub fn setNaxGeomForce(v: ?NaxSplit) void {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_setNaxGeomForce", .{v});
    nax_geom_force = v;
}
pub fn isDynRows() bool {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_isDynRows", .{});
    return dyn_rows;
}
/// A bench arm: null follows the mode, a value forces the NAX arm on or off at every width.
pub var nax_force: ?bool = null;
/// A bench/test arm: null follows policy, false forces scalar SIMD (`ROWS_SOURCE`), true forces `ROWS_SMAT` when off-NAX.
pub var smat_force: ?bool = null;
/// A bench arm: forces the NAX (or SMAT) arm's `kph` and `nsplit` at every shape.
pub var nax_geom_force: ?NaxSplit = null;

pub fn geomRowsMax(g: RowsGeom) c_int {
    return policy.geomRowsMax(g);
}

pub fn exactRowsMax() c_int {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_exactRowsMax", .{});
    return policy.exactRowsMax(device.current(), .{ .gemm_nax_failed = kernels.gemm_nax_failed });
}

pub fn rowsMax(mode: Mode) c_int {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_rowsMax", .{mode});
    return policy.rowsMax(mode, device.current(), .{ .gemm_nax_failed = kernels.gemm_nax_failed });
}

pub fn rowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, mode: Mode) RowsGeom {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_rowsGeometry", .{in_dim, out_dim, rows, groups, n, mode});
    return policy.rowsGeometry(in_dim, out_dim, rows, groups, n, mode, device.current(), nax_force, nax_geom_force, .{ .gemm_nax_failed = kernels.gemm_nax_failed, .smat_force = smat_force });
}

pub fn rowsGeometryArm(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool, smat: bool) RowsGeom {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_rowsGeometryArm", .{in_dim, out_dim, rows, groups, n, nax, smat});
    return policy.rowsGeometryArm(in_dim, out_dim, rows, groups, n, nax, smat, device.current(), nax_geom_force);
}

pub fn rowsGeometryFor(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool) RowsGeom {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_rowsGeometryFor", .{in_dim, out_dim, rows, groups, n, nax});
    return policy.rowsGeometryFor(in_dim, out_dim, rows, groups, n, nax, device.current(), nax_geom_force);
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
pub const countedKernelFits = dispatch.countedKernelFits;
pub const countedFits = dispatch.countedFits;
pub const pairFits = dispatch.pairFits;
pub const launchRowsCountedBounded = dispatch.launchRowsCountedBounded;
pub const launchRowsCounted = dispatch.launchRowsCounted;
pub const launchRowsPair = dispatch.launchRowsPair;
pub const rowsKernel = dispatch.rowsKernel;
pub const rowsKernelFor = dispatch.rowsKernelFor;
pub const SegPlan = dispatch.SegPlan;
pub const parseSegBounds = dispatch.parseSegBounds;
pub const tryCountedBf16 = dispatch.tryCountedBf16;
pub const projectRows = dispatch.projectRows;
pub const projectRowsSegmented = dispatch.projectRowsSegmented;
pub const projectRowsWith = dispatch.projectRowsWith;
pub const PinnedCfg = dispatch.PinnedCfg;
pub const pinCfg = dispatch.pinCfg;
pub const launchRows = dispatch.launchRows;
pub const launchRowsNormed = dispatch.launchRowsNormed;
pub const launchRowsNormedRing = dispatch.launchRowsNormedRing;
pub const ropeKernelFits = dispatch.ropeKernelFits;
pub const ropeFits = dispatch.ropeFits;
pub const launchRowsRope = dispatch.launchRowsRope;
pub const NAX_WIDE_CHUNK = dispatch.NAX_WIDE_CHUNK;
pub const launchRowsParts = dispatch.launchRowsParts;
pub const launchRowsFrom = dispatch.launchRowsFrom;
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
