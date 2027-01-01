//! Type-only cross-unit C-ABI client for `trellis.o` (`src/trellis/unit.zig`).
//!
//! Deliberately imports ONLY `std`, `tensor_host`, `sushi_trellis_sources`, `types.zig`, and
//! `sigs.zig` — NEVER any runtime Trellis implementation file (`rate_groups.zig`,
//! `expert_trellis_kernels.zig`, `linear.zig`, `project_rows*.zig`, `trunk*.zig`, `stq_*.zig`,
//! `fold_*.zig`, `root.zig`, or `exports.zig`).
//!
//! Under `-Dunits=true` (`host.unit_split.call_trellis_extern`), caller units (`host.o`,
//! `dsv41.o`, `qwen4.o`, `mistral5.o`, `engine.o`, `bento*.o`, etc.) dispatch every
//! runtime call through `unit_call.callTyped` against `sigs.Sigs` without opening or cache-watching
//! any Trellis implementation file. Inside `trellis.o`, `src/trellis/exports.zig` comptime-checks
//! every signature via `unit_call.verifySigs` and every mirrored struct layout via
//! `types.assertIdenticalLayout`.
const std = @import("std");
const host = @import("tensor_host");
const mlx = host.tensor;
const sources = @import("sushi_trellis_sources");
const format = sources.format;
const policy = sources.policy;
const types = @import("types.zig");
const sigs = @import("sigs.zig");

const Arr = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Dt = mlx.mlx_dtype;
const Kernel = mlx.mlx_fast_metal_kernel;
const Cfg = mlx.mlx_fast_metal_kernel_config;
const VecArr = mlx.mlx_vector_array;

pub const remote: bool = @hasDecl(host, "unit_split") and host.unit_split.call_trellis_extern;

pub inline fn call(
    comptime name: []const u8,
    args: std.meta.ArgsTuple(@field(sigs.Sigs, name)),
) @typeInfo(@field(sigs.Sigs, name)).@"fn".return_type.? {
    comptime std.debug.assert(remote);
    return host.unit_call.callTyped("sushi_trellis_" ++ name, @field(sigs.Sigs, name), args);
}

// ── Remote client namespaces (used by `src/trellis/root.zig` when `remote == true`) ──────────────

pub const fold_gated = struct {
    pub const BankShape = types.BankShape;
    pub const bankShape = types.bankShape;

    pub fn foldedCount() usize {
        return call("fold_gated_foldedCount", .{});
    }
    pub inline fn downPrepOverridePtr() *?bool {
        return &types.testFlags().down_prep_override;
    }
    pub fn launchCount() usize {
        return call("fold_gated_launchCount", .{});
    }
    pub fn moeGatedSharedFolded(s: Stream, x: Arr, bank: types.Bank, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr) anyerror!?Arr {
        return call("fold_gated_moeGatedSharedFolded", .{ s, x, bank, inds, scores, dec, sh, gate });
    }
    pub fn moeGatedSharedFoldedBound(s: Stream, x: Arr, bank: types.Bank, shape: *const types.BankShape, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr, geo: *const types.RidersGeometry) anyerror!?Arr {
        return call("fold_gated_moeGatedSharedFoldedBound", .{ s, x, bank, shape, inds, scores, dec, sh, gate, geo });
    }
    pub fn moeGatedSharedFoldedGeo(s: Stream, x: Arr, bank: types.Bank, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr, geo: *const types.RidersGeometry) anyerror!?Arr {
        return call("fold_gated_moeGatedSharedFoldedGeo", .{ s, x, bank, inds, scores, dec, sh, gate, geo });
    }
};

pub const shared_trellis = struct {
    pub const Banks = types.SharedTrellisBanks;
    pub const Geo = types.SharedTrellisGeo;
    pub const OUT_TYPE = sources.shared_trellis.OUT_TYPE;
    pub const MID_HEADER = sources.shared_trellis.MID_HEADER;
    pub const DOWN_SOURCE = sources.shared_trellis.DOWN_SOURCE;
    pub const DOWN_SIMD_SOURCE = sources.shared_trellis.DOWN_SIMD_SOURCE;
    pub const REDUCE_SOURCE = sources.shared_trellis.REDUCE_SOURCE;
};

pub const riders_gated = struct {
    pub const Affine = types.RidersAffine;
    pub const Shared = types.RidersShared;
    pub const Geometry = types.RidersGeometry;
    pub const HEADER = sources.riders_gated.HEADER;
    pub const GATE_UP = sources.riders_gated.GATE_UP;
    pub const GATE_UP_LOGIT = sources.riders_gated.GATE_UP_LOGIT;
    pub const DOWN = sources.riders_gated.DOWN;
    pub const LOGIT_ROW = sources.riders_gated.LOGIT_ROW;
    pub const max_rows: c_int = policy.GATED_FOLD_MAX_ROWS;

    pub fn geometry(sh: Shared, hidden: c_int, rows: c_int) ?Geometry {
        return call("riders_gated_geometry", .{ sh, hidden, rows });
    }
};

pub const kernels = struct {
    pub const TileOrder = types.TileOrder;
    pub const TileView = types.TileView;
    pub const PreparedI8 = types.PreparedI8;
    pub const WindowTable = types.WindowTable;
    pub const GroupArm = types.GroupArm;
    pub const MoeCase = types.MoeCase;
    pub const MoeFixture = types.MoeFixture;
    pub const CarriedBlock = types.CarriedBlock;
    pub const DECODE_GROUP_MAX_SLOTS = types.DECODE_GROUP_MAX_SLOTS;
    pub const GROUP_BUCKETS = types.GROUP_BUCKETS;
    pub const DECODE_ROWS_MAX = types.DECODE_ROWS_MAX;
    pub const GEMM_WINDOW_ROWS = types.GEMM_WINDOW_ROWS;
    pub const GEMM_I8_WINDOW_MAX_ROWS = types.GEMM_I8_WINDOW_MAX_ROWS;
    pub const DENSE_I8_FAST_MIN_ROWS = types.DENSE_I8_FAST_MIN_ROWS;
    pub const REDUCE_MAX_TOPK = types.REDUCE_MAX_TOPK;
    pub const SERVED_W12_BANKS = types.SERVED_W12_BANKS;
    pub const SPEC1_W15 = types.SPEC1_W15;
    pub const STD1_W15 = types.STD1_W15;
    pub const GROUP_ARMS = types.GROUP_ARMS;
    pub const packedRate = types.packedRate;
    pub const rowsOfShape = types.rowsOfShape;
    pub const laneServesRate = types.laneServesRate;
    pub fn usesPrefillArm(rows: usize) bool {
        return policy.usesPrefillArm(rows);
    }
    pub fn gemmGridYx(in_dim: c_int, out_dim: c_int, nwin: c_int, win: c_int) bool {
        return call("kernels_gemmGridYx", .{ in_dim, out_dim, nwin, win });
    }
    pub inline fn gemmNaxFailedPtr() *bool {
        return &types.testFlags().gemm_nax_failed;
    }
    pub inline fn int8PrefillForcePtr() *?bool {
        return &types.testFlags().int8_prefill_force;
    }
    pub inline fn int8MoeForcePtr() *?bool {
        return &types.testFlags().int8_moe_force;
    }
    pub inline fn routedNaxOffOverridePtr() *?bool {
        return &types.testFlags().routed_nax_off_override;
    }
    pub inline fn prefillCallsPtr() *u64 {
        return &types.testFlags().prefill_calls;
    }
    pub inline fn denseI8FastForcePtr() *?bool {
        return &types.testFlags().dense_i8_fast_force;
    }
    pub inline fn denseI8DecodeCallsPtr() *usize {
        return &types.testFlags().dense_i8_decode_calls;
    }
    pub fn residentGemmVariant(comptime i8_act: bool, comptime pm: bool) struct { slots: *const anyopaque, name: [:0]const u8 } {
        comptime std.debug.assert(@import("build_options").test_seams);
        const name = "sushi_trellis_resident_gemm" ++ (if (i8_act) "_i8" else "") ++ (if (pm) "_pm" else "");
        if (@inComptime()) return .{ .slots = @ptrCast(name.ptr), .name = name };
        const Fn = fn (bool, bool) *const anyopaque;
        return .{ .slots = host.unit_call.callTyped("sushi_trellis_test_residentGemmSlots_" ++ host.unit_call.abiSigHex(Fn), Fn, .{ i8_act, pm }), .name = name };
    }

    pub fn activeDecode() format.Decode {
        return call("kernels_activeDecode", .{});
    }
    pub fn applyOuts(s: Stream, kernel: Kernel, inputs: []const Arr, cfg: Cfg, n_out: usize) anyerror!VecArr {
        return call("kernels_applyOuts", .{ s, kernel, inputs, cfg, n_out });
    }
    pub fn carriedBlock(alloc: std.mem.Allocator, real: MoeCase, carry: f32) anyerror!CarriedBlock {
        return call("kernels_carriedBlock", .{ alloc, real, carry });
    }
    pub fn clearGroupArm() void {
        return call("kernels_clearGroupArm", .{});
    }
    pub fn decodeChain(s: Stream, f: *const MoeFixture, x: Arr) anyerror!Arr {
        return call("kernels_decodeChain", .{ s, f, x });
    }
    pub fn denseI8FastEnabled() bool {
        return call("kernels_denseI8FastEnabled", .{});
    }
    pub fn denseI8FastServes(s: Stream) bool {
        return call("kernels_denseI8FastServes", .{s});
    }
    pub fn denseI8FastServesDims(s: Stream, rows: usize, in_dim: c_int, out_dim: c_int, groups: usize, min_rows: c_int, max_weights: usize) bool {
        return call("kernels_denseI8FastServesDims", .{ s, rows, in_dim, out_dim, groups, min_rows, max_weights });
    }
    pub fn denseNaxI8FastFused(s: Stream, x: PreparedI8, trellis: Arr, svh: Arr, columns: ?TileView, out_dt: Dt, row_major_out: bool) anyerror!Arr {
        return call("kernels_denseNaxI8FastFused", .{ s, x, trellis, svh, columns, out_dt, row_major_out });
    }
    pub fn denseNaxI8FastFusedFor(s: Stream, x: PreparedI8, trellis: Arr, svh: Arr, columns: ?TileView, out_dt: Dt, row_major_out: bool, dec: format.Decode) anyerror!Arr {
        return call("kernels_denseNaxI8FastFusedFor", .{ s, x, trellis, svh, columns, out_dt, row_major_out, dec });
    }
    pub fn downFinishReduceWithShared(s: Stream, inner: Arr, svh: Arr, slots: Arr, scores: Arr, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, shared_leads: bool) anyerror!Arr {
        return call("kernels_downFinishReduceWithShared", .{ s, inner, svh, slots, scores, out_dim, rows, topk, out_dtype, shared, gate, shared_leads });
    }
    pub fn downLaneCoopWith(s: Stream, x: Arr, trellis: Arr, slots: Arr, one_row: bool) anyerror!Arr {
        return call("kernels_downLaneCoopWith", .{ s, x, trellis, slots, one_row });
    }
    pub fn downLanePrepare(s: Stream, ig: Arr, iu: Arr, svhg: Arr, svhu: Arr, suhd: Arr, slots: Arr, dim: c_int, nslots: c_int, limit: c_int) anyerror!Arr {
        return call("kernels_downLanePrepare", .{ s, ig, iu, svhg, svhu, suhd, slots, dim, nslots, limit });
    }
    pub fn finishIndexedAs(s: Stream, inner: Arr, svh: Arr, slots: Arr, out_dt: Dt) anyerror!Arr {
        return call("kernels_finishIndexedAs", .{ s, inner, svh, slots, out_dt });
    }
    pub fn fusedDispatchCount() u32 {
        return call("kernels_fusedDispatchCount", .{});
    }
    pub fn gemmNaxAvailable() bool {
        return call("kernels_gemmNaxAvailable", .{});
    }
    pub fn gemmNaxOn() bool {
        return call("kernels_gemmNaxOn", .{});
    }
    pub fn gemmNaxProven(dec: format.Decode, order: TileOrder) bool {
        return call("kernels_gemmNaxProven", .{ dec, order });
    }
    pub fn gemmWindowAligned() bool {
        return call("kernels_gemmWindowAligned", .{});
    }
    pub fn gemmWindowRows() c_int {
        return call("kernels_gemmWindowRows", .{});
    }
    pub fn gemmWindowTable(s: Stream, eids: Arr, n: c_int, win: c_int, aligned: bool) anyerror!WindowTable {
        return call("kernels_gemmWindowTable", .{ s, eids, n, win, aligned });
    }
    pub fn getNamedKernel(slot: *?Kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) anyerror!Kernel {
        return call("kernels_getNamedKernel", .{ slot, name, ins, outs, source, header });
    }
    pub fn groupArm(rows: usize, i: usize) GroupArm {
        return call("kernels_groupArm", .{ rows, i });
    }
    pub fn groupedWidest() c_int {
        return call("kernels_groupedWidest", .{});
    }
    pub fn innerDenseNaxI8(s: Stream, x: PreparedI8, trellis: Arr) anyerror!Arr {
        return call("kernels_innerDenseNaxI8", .{ s, x, trellis });
    }
    pub fn innerGemmSortedTable(s: Stream, x: Arr, trellis: Arr, eids: Arr, win: c_int, aligned: bool, tab: WindowTable) anyerror!Arr {
        return call("kernels_innerGemmSortedTable", .{ s, x, trellis, eids, win, aligned, tab });
    }
    pub fn innerGemmSortedTableOrderedI8(s: Stream, x: PreparedI8, trellis: Arr, eids: Arr, win: c_int, aligned: bool, tab: WindowTable, order: TileOrder) anyerror!Arr {
        return call("kernels_innerGemmSortedTableOrderedI8", .{ s, x, trellis, eids, win, aligned, tab, order });
    }
    pub fn int8MoeActive() bool {
        return call("kernels_int8MoeActive", .{});
    }
    pub fn int8MoeEnabled() bool {
        return call("kernels_int8MoeEnabled", .{});
    }
    pub fn int8MoeOverride() ?bool {
        return call("kernels_int8MoeOverride", .{});
    }
    pub fn int8NaxServes(dec: format.Decode, rate: format.Rate, out_dim: c_int) bool {
        return call("kernels_int8NaxServes", .{ dec, rate, out_dim });
    }
    pub fn int8PrefillActive() bool {
        return call("kernels_int8PrefillActive", .{});
    }
    pub fn int8PrefillEnabled() bool {
        return call("kernels_int8PrefillEnabled", .{});
    }
    pub fn isOneRowCoopOff() bool {
        return call("kernels_isOneRowCoopOff", .{});
    }
    pub fn lanePairCoopWith(s: Stream, xg: Arr, xu: Arr, tg: Arr, tu: Arr, slots: Arr, one_row: bool) anyerror!?[2]Arr {
        return call("kernels_lanePairCoopWith", .{ s, xg, xu, tg, tu, slots, one_row });
    }
    pub fn lanePairPrepare(s: Stream, x: Arr, suhg: Arr, suhu: Arr, slots: Arr, order: ?Arr, in_dim: c_int, nslots: c_int, topk: c_int) anyerror!struct { Arr, Arr } {
        return call("kernels_lanePairPrepare", .{ s, x, suhg, suhu, slots, order, in_dim, nslots, topk });
    }
    pub fn m16F16KparForce() ?bool {
        return call("kernels_m16F16KparForce", .{});
    }
    pub fn moeFixture(alloc: std.mem.Allocator, c: MoeCase) anyerror!MoeFixture {
        return call("kernels_moeFixture", .{ alloc, c });
    }
    pub fn oneRowCoopServes(in_tiles: c_int, out_tiles: c_int) bool {
        return call("kernels_oneRowCoopServes", .{ in_tiles, out_tiles });
    }
    pub fn prefillFastOn() bool {
        return call("kernels_prefillFastOn", .{});
    }
    pub fn prepareGemmNax(dec: format.Decode, order: TileOrder, s: Stream) anyerror!void {
        return call("kernels_prepareGemmNax", .{ dec, order, s });
    }
    pub fn prepareGemmNaxI8(dec: format.Decode, order: TileOrder, s: Stream) anyerror!void {
        return call("kernels_prepareGemmNaxI8", .{ dec, order, s });
    }
    pub fn prepareIndexed(s: Stream, x_in: Arr, suh: Arr, slots: Arr) anyerror!Arr {
        return call("kernels_prepareIndexed", .{ s, x_in, suh, slots });
    }
    pub fn prepareIndexedI8(s: Stream, x_in: Arr, suh: Arr, slots: Arr) anyerror!PreparedI8 {
        return call("kernels_prepareIndexedI8", .{ s, x_in, suh, slots });
    }
    pub fn resetFusedDispatchCount() void {
        return call("kernels_resetFusedDispatchCount", .{});
    }
    pub fn routedNaxOff() bool {
        return call("kernels_routedNaxOff", .{});
    }
    pub fn routedNaxOffFor(raw: ?[*:0]const u8) bool {
        return call("kernels_routedNaxOffFor", .{raw});
    }
    pub fn setDecodeParams(dec: format.Decode) void {
        return call("kernels_setDecodeParams", .{dec});
    }
    pub fn setGemmNaxFailed(v: bool) void {
        return call("kernels_setGemmNaxFailed", .{v});
    }
    pub fn setGemmSimdmatForce(v: ?bool) void {
        return call("kernels_setGemmSimdmatForce", .{v});
    }
    pub fn setGroupArm(arm: GroupArm) void {
        return call("kernels_setGroupArm", .{arm});
    }
    pub fn setGroupedWidest(v: c_int) void {
        return call("kernels_setGroupedWidest", .{v});
    }
    pub fn setNaxReferenceOverride(v: bool) void {
        return call("kernels_setNaxReferenceOverride", .{v});
    }
    pub fn setOneRowCoopOff(v: bool) void {
        return call("kernels_setOneRowCoopOff", .{v});
    }
    pub fn setPairSplitsForTest(n: ?u32) void {
        return call("kernels_setPairSplitsForTest", .{n});
    }
};

pub const linear = struct {
    pub const SHARED_MAX = types.SHARED_MAX;
    pub const Arm = types.LinearArm;
    pub const Opts = types.LinearOpts;
    pub const Parts = types.LinearParts;
    pub const GemmInputs = types.GemmInputs;
    pub const GemmScope = types.GemmScope;
    pub const Geo = types.Geo;
    pub const Shared = types.LinearShared;

    pub fn decodeDense(alloc: std.mem.Allocator, words: []const u16, suh: []const u16, svh: []const u16, in: usize, out: usize, n: u32, dec: format.Decode, dst: []f32) anyerror!void {
        return call("linear_decodeDense", .{ alloc, words, suh, svh, in, out, n, dec, dst });
    }
    pub fn dropGemmInputs(side: u1) void {
        return call("linear_dropGemmInputs", .{side});
    }
    pub fn gemmInputs(groups: usize, rows: usize, win: c_int) anyerror!GemmInputs {
        return call("linear_gemmInputs", .{ groups, rows, win });
    }
    pub fn isForceArmSet() bool {
        return call("linear_isForceArmSet", .{});
    }
    pub fn linear(s: Stream, x: Arr, p: types.Proj, dec: format.Decode) anyerror!Arr {
        return call("linear_linear", .{ s, x, p, dec });
    }
    pub fn linearCounted(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts, c: types.Counted) anyerror!?Arr {
        return call("linear_linearCounted", .{ s, x, p, dec, opts, c });
    }
    pub fn linearExpanded(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts, expand: types.Expand) anyerror!?Arr {
        return call("linear_linearExpanded", .{ s, x, p, dec, opts, expand });
    }
    pub fn linearGeo(s: Stream, x: Arr, rows: c_int, p: types.Proj, geo: *const Geo, dec: format.Decode, opts: Opts) anyerror!?Arr {
        return call("linear_linearGeo", .{ s, x, rows, p, geo, dec, opts });
    }
    pub fn linearGrouped(s: Stream, x: Arr, p: types.Proj, dec: format.Decode) anyerror!Arr {
        return call("linear_linearGrouped", .{ s, x, p, dec });
    }
    pub fn linearGroupedRows(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts) anyerror!?Arr {
        return call("linear_linearGroupedRows", .{ s, x, p, dec, opts });
    }
    pub fn linearGroupedWith(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts) anyerror!Arr {
        return call("linear_linearGroupedWith", .{ s, x, p, dec, opts });
    }
    pub fn linearPair(s: Stream, x: Arr, a: types.Proj, b: types.Proj, dec_a: format.Decode, dec_b: format.Decode, opts: Opts, expand: ?types.Expand) anyerror!?Arr {
        return call("linear_linearPair", .{ s, x, a, b, dec_a, dec_b, opts, expand });
    }
    pub fn linearPairCounted(s: Stream, x: Arr, gate: types.Proj, up: types.Proj, dec: format.Decode, opts: Opts) anyerror!?Arr {
        return call("linear_linearPairCounted", .{ s, x, gate, up, dec, opts });
    }
    pub fn linearPairSharedI8(s: Stream, x: Arr, a: types.Proj, b: types.Proj, dec_a: format.Decode, dec_b: format.Decode, opts: Opts) anyerror!?[2]Arr {
        return call("linear_linearPairSharedI8", .{ s, x, a, b, dec_a, dec_b, opts });
    }
    pub fn linearParts(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts) anyerror!?Parts {
        return call("linear_linearParts", .{ s, x, p, dec, opts });
    }
    pub fn linearRope(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts, rp: types.Rope) anyerror!?Arr {
        return call("linear_linearRope", .{ s, x, p, dec, opts, rp });
    }
    pub fn linearShared(s: Stream, x: Arr, sh: Shared, dec: format.Decode, outs: []Arr) anyerror!void {
        return call("linear_linearShared", .{ s, x, sh, dec, outs });
    }
    pub fn linearSharedGeo(s: Stream, x: Arr, rows: c_int, sh: Shared, dec: format.Decode, outs: []Arr, opts: Opts) anyerror!bool {
        return call("linear_linearSharedGeo", .{ s, x, rows, sh, dec, outs, opts });
    }
    pub fn linearSharedNormed(s: Stream, x: Arr, sh: Shared, dec: format.Decode, outs: []Arr, opts: Opts, norm: types.Norm) anyerror!bool {
        return call("linear_linearSharedNormed", .{ s, x, sh, dec, outs, opts, norm });
    }
    pub fn linearSharedNormedRing(s: Stream, x: Arr, sh: Shared, dec: format.Decode, opts: Opts, norm: types.Norm, kr: types.KvRing) anyerror!?types.NormedRingOut {
        return call("linear_linearSharedNormedRing", .{ s, x, sh, dec, opts, norm, kr });
    }
    pub fn linearSharedWith(s: Stream, x: Arr, sh: Shared, dec: format.Decode, outs: []Arr, opts: Opts) anyerror!void {
        return call("linear_linearSharedWith", .{ s, x, sh, dec, outs, opts });
    }
    pub fn linearWith(s: Stream, x: Arr, p: types.Proj, dec: format.Decode, opts: Opts) anyerror!Arr {
        return call("linear_linearWith", .{ s, x, p, dec, opts });
    }
    pub fn setForceArm(v: ?Arm) void {
        return call("linear_setForceArm", .{v});
    }
    pub fn windowTable(groups: usize, rows: usize, win: c_int) anyerror!types.WindowTable {
        return call("linear_windowTable", .{ groups, rows, win });
    }
};

pub const project_rows = struct {
    pub const source = sources.project_rows_source;
    pub const ROWS_NAX_SOURCE = sources.project_rows_source.ROWS_NAX_SOURCE;
    pub const NAX_WIDE_CHUNK = sources.NAX_WIDE_CHUNK;
    pub const PROJECT_ROWS_MAX = policy.PROJECT_ROWS_MAX;
    pub const NAX_ROWS_MAX = policy.NAX_ROWS_MAX;
    pub const ROWS_NAX_BF16_MAX = policy.ROWS_NAX_BF16_MAX;
    pub const ROWS_SMAT_MAX = policy.ROWS_SMAT_MAX;
    pub const ROW32_I8_MAX = types.ROW32_I8_MAX;
    pub const RowsGeom = types.RowsGeom;
    pub const Mode = types.Mode;
    pub const NaxSplit = types.NaxSplit;
    pub const Norm = types.Norm;
    pub const Rope = types.Rope;
    pub const KvRing = types.KvRing;
    pub const NormedRingOut = types.NormedRingOut;
    pub const Expand = types.Expand;
    pub const Counted = types.Counted;
    pub const CountedKind = types.CountedKind;
    pub const COUNTED_BF16_ROWS_MAX = types.COUNTED_BF16_ROWS_MAX;
    pub const Pending = types.Pending;
    pub const RowsLaunch = types.RowsLaunch;

    pub inline fn naxForcePtr() *?bool {
        return &types.testFlags().nax_force;
    }
    pub inline fn naxGeomForcePtr() *?NaxSplit {
        return &types.testFlags().nax_geom_force;
    }
    pub fn columnRowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, n: c_int, mode: Mode) RowsGeom {
        return call("project_rows_columnRowsGeometry", .{ in_dim, out_dim, rows, n, mode });
    }
    pub fn countedKernelFits(l: RowsLaunch, g: RowsGeom, kind: CountedKind, cb: format.Codebook) bool {
        return call("project_rows_countedKernelFits", .{ l, g, kind, cb });
    }
    pub fn dynRowsFits(l: RowsLaunch, g: RowsGeom, cb: format.Codebook) bool {
        return call("project_rows_dynRowsFits", .{ l, g, cb });
    }
    pub fn ropeKernelFits(l: RowsLaunch, g: RowsGeom, cb: format.Codebook) bool {
        return call("project_rows_ropeKernelFits", .{ l, g, cb });
    }
    pub fn columnVariant(comptime nax: bool) struct { slots: *const anyopaque, name: [:0]const u8 } {
        comptime std.debug.assert(@import("build_options").test_seams);
        const name = "sushi_trellis_rows" ++ (if (nax) "_nax" else "") ++ "_columns";
        if (@inComptime()) return .{ .slots = @ptrCast(name.ptr), .name = name };
        const Fn = fn (bool) *const anyopaque;
        return .{ .slots = host.unit_call.callTyped("sushi_trellis_test_columnSlots_" ++ host.unit_call.abiSigHex(Fn), Fn, .{nax}), .name = name };
    }

    pub fn projectRows(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, mode: Mode) anyerror!Arr {
        return call("project_rows_dispatch_projectRows", .{ s, x, trellis, suh, svh, mode });
    }
    pub fn projectRowsWith(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, g: RowsGeom, kernel: Kernel, seg_bounds: ?[3]c_int) anyerror!Arr {
        return call("project_rows_dispatch_projectRowsWith", .{ s, x, trellis, suh, svh, g, kernel, seg_bounds });
    }
    pub fn rowsKernel(g: RowsGeom) anyerror!Kernel {
        return call("project_rows_dispatch_rowsKernel", .{g});
    }
    pub fn exactRowsMax() c_int {
        return call("project_rows_exactRowsMax", .{});
    }
    pub fn projectRowsI8(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, nsplit_opt: ?c_int) anyerror!Arr {
        return call("project_rows_i8_projectRowsI8", .{ s, x, trellis, suh, svh, nsplit_opt });
    }
    pub fn projectRowsI8Serves(x: Arr, trellis: Arr, suh: Arr, svh: Arr, mode: Mode) bool {
        return projectRowsI8ServesFor(x, trellis, suh, svh, mode, kernels.activeDecode());
    }
    pub fn projectRowsI8ServesFor(x: Arr, trellis: Arr, suh: Arr, svh: Arr, mode: Mode, dec: format.Decode) bool {
        return call("project_rows_i8_projectRowsI8ServesFor", .{ x, trellis, suh, svh, mode, dec });
    }
    pub fn projectRowsI8SinglePass(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, nsplit_opt: ?c_int) anyerror!Arr {
        return call("project_rows_i8_projectRowsI8SinglePass", .{ s, x, trellis, suh, svh, nsplit_opt });
    }
    pub fn projectRowsNax32(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, nsplit_opt: ?c_int) anyerror!Arr {
        return call("project_rows_i8_projectRowsNax32", .{ s, x, trellis, suh, svh, nsplit_opt });
    }
    pub fn projectRowsNax32Prepared(s: Stream, x: Arr, trellis: Arr, suh: Arr, svh: Arr, nsplit_opt: ?c_int) anyerror!Arr {
        return call("project_rows_i8_projectRowsNax32Prepared", .{ s, x, trellis, suh, svh, nsplit_opt });
    }
    pub fn isDynRows() bool {
        return call("project_rows_isDynRows", .{});
    }
    pub fn rowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, mode: Mode) RowsGeom {
        return call("project_rows_rowsGeometry", .{ in_dim, out_dim, rows, groups, n, mode });
    }
    pub fn rowsGeometryArm(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool, smat: bool) RowsGeom {
        return call("project_rows_rowsGeometryArm", .{ in_dim, out_dim, rows, groups, n, nax, smat });
    }
    pub fn rowsGeometryFor(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool) RowsGeom {
        return call("project_rows_rowsGeometryFor", .{ in_dim, out_dim, rows, groups, n, nax });
    }
    pub fn rowsMax(mode: Mode) c_int {
        return call("project_rows_rowsMax", .{mode});
    }
    pub fn setNaxForce(v: ?bool) void {
        return call("project_rows_setNaxForce", .{v});
    }
    pub fn setNaxGeomForce(v: ?NaxSplit) void {
        return call("project_rows_setNaxGeomForce", .{v});
    }
};

pub const rate_groups = struct {
    pub const META_WORDS = types.META_WORDS;
    pub const DIRECT_PLANES = types.DIRECT_PLANES;
    pub const PREFILL_MAX_EXPERTS = types.PREFILL_MAX_EXPERTS;
    pub const Pool = types.Pool;
    pub const Ragged = types.Ragged;
    pub const EarlyPlanes = types.EarlyPlanes;
    pub const FillStages = types.FillStages;
    pub const Kept = types.Kept;
    pub const SharedExpert = types.SharedExpert;
    pub const SharedLane = types.SharedLane;
    pub const SharedLora = types.SharedLora;
    pub const LoraDownFn = types.LoraDownFn;
    pub const StreamExpand = types.StreamExpand;
    pub const DecodeOpts = types.DecodeOpts;
    pub const SharedFusedOpts = types.SharedFusedOpts;
    pub const CabiResult = types.CabiResult;
    pub const CallbackResult = types.CallbackResult;

    pub inline fn preparedForcePtr() *?bool {
        return &types.testFlags().prepared_force;
    }
    pub inline fn prefillChainsPtr() *u64 {
        return &types.testFlags().prefill_chains;
    }
    pub fn foldLaunchCount() usize {
        return call("rate_groups_foldLaunchCount", .{});
    }
    pub fn foldedCount() usize {
        return call("rate_groups_foldedCount", .{});
    }
    pub fn routedNaxPrecheck(dp: policy.DecodePolicy, rows: c_int, nslots: c_int, topk: c_int, limit: c_int, has_shared: bool, has_gate: bool, has_expand: bool) bool {
        return call("rate_groups_routedNaxPrecheck", .{ dp, rows, nslots, topk, limit, has_shared, has_gate, has_expand });
    }

    pub fn moeDecode(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr) anyerror!Arr {
        return call("rate_groups_moeDecode", .{ s, x, rb, slots, scores, topk, out_dtype, shared, gate });
    }
    pub fn moeDecodeClamped(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int) anyerror!Arr {
        return call("rate_groups_moeDecodeClamped", .{ s, x, rb, slots, scores, topk, out_dtype, shared, gate, limit });
    }
    pub fn moeDecodeClampedPreSharedRedo(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, host_slots: []const u16, scores: Arr, topk: c_int, out_dtype: Dt, limit: c_int, kept: Kept, bad: []const u32) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedPreSharedRedo", .{ s, x, rb, slots, host_slots, scores, topk, out_dtype, limit, kept, bad });
    }
    pub fn moeDecodeClampedSharedFused(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: SharedExpert, limit: c_int) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedSharedFused", .{ s, x, rb, slots, scores, topk, out_dtype, se, limit });
    }
    pub fn moeDecodeClampedSharedFusedExpand(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: SharedExpert, limit: c_int, expand: ?StreamExpand) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedSharedFusedExpand", .{ s, x, rb, slots, scores, topk, out_dtype, se, limit, expand });
    }
    pub fn moeDecodeClampedSharedFusedKeep(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: SharedExpert, limit: c_int, expand: ?StreamExpand, keep: ?*Kept) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedSharedFusedKeep", .{ s, x, rb, slots, scores, topk, out_dtype, se, limit, expand, keep });
    }
    pub fn moeDecodeClampedSharedFusedWith(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: SharedExpert, limit: c_int, opts: SharedFusedOpts) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedSharedFusedWith", .{ s, x, rb, slots, scores, topk, out_dtype, se, limit, opts });
    }
    pub fn moeDecodeClampedSharedRedo(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, host_slots: []const u16, scores: Arr, topk: c_int, out_dtype: Dt, se: SharedExpert, limit: c_int, kept: Kept, bad: []const u32, expand: ?StreamExpand) anyerror!?Arr {
        return call("rate_groups_moeDecodeClampedSharedRedo", .{ s, x, rb, slots, host_slots, scores, topk, out_dtype, se, limit, kept, bad, expand });
    }
    pub fn moeDecodeClampedWith(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int, opts: DecodeOpts) anyerror!Arr {
        return call("rate_groups_moeDecodeClampedWith", .{ s, x, rb, slots, scores, topk, out_dtype, shared, gate, limit, opts });
    }
    pub fn moeDecodePostSiluClamped(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int) anyerror!Arr {
        return call("rate_groups_moeDecodePostSiluClamped", .{ s, x, rb, slots, scores, topk, out_dtype, shared, gate, limit });
    }
    pub fn moeGatedSharedFolded(s: Stream, x: Arr, rb: *const Ragged, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr) anyerror!?Arr {
        return call("rate_groups_moeGatedSharedFolded", .{ s, x, rb, inds, scores, dec, sh, gate });
    }
    pub fn moeGatedSharedFoldedGeo(s: Stream, x: Arr, rb: *const Ragged, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr, geo: *const types.RidersGeometry) anyerror!?Arr {
        return call("rate_groups_moeGatedSharedFoldedGeo", .{ s, x, rb, inds, scores, dec, sh, gate, geo });
    }
    pub fn moePrefill(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int) anyerror!Arr {
        return call("rate_groups_moePrefill", .{ s, x, rb, slots, scores, topk });
    }
    pub fn moePrefillClamped(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int) anyerror!Arr {
        return call("rate_groups_moePrefillClamped", .{ s, x, rb, slots, scores, topk, limit });
    }
    pub fn moePrefillClampedSharedFused(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: SharedExpert) anyerror!?Arr {
        return call("rate_groups_moePrefillClampedSharedFused", .{ s, x, rb, slots, scores, topk, limit, se });
    }
    pub fn moePrefillClampedSharedSeparate(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: SharedExpert) anyerror!Arr {
        return call("rate_groups_moePrefillClampedSharedSeparate", .{ s, x, rb, slots, scores, topk, limit, se });
    }
    pub fn moePrefillEarly(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, early: ?*EarlyPlanes) anyerror!Arr {
        return call("rate_groups_moePrefillEarly", .{ s, x, rb, slots, scores, topk, limit, early });
    }
    pub fn moePrefillEarlyTo(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, early: ?*EarlyPlanes, out_dtype: Dt) anyerror!Arr {
        return call("rate_groups_moePrefillEarlyTo", .{ s, x, rb, slots, scores, topk, limit, early, out_dtype });
    }
    pub fn moePrefillPostSiluClamped(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int) anyerror!Arr {
        return call("rate_groups_moePrefillPostSiluClamped", .{ s, x, rb, slots, scores, topk, limit });
    }
    pub fn moePrefillSharedFusedEarly(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: SharedExpert, early: ?*EarlyPlanes) anyerror!?Arr {
        return call("rate_groups_moePrefillSharedFusedEarly", .{ s, x, rb, slots, scores, topk, limit, se, early });
    }
    pub fn moePrefillSharedFusedEarlyTo(s: Stream, x: Arr, rb: *const Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: SharedExpert, early: ?*EarlyPlanes, out_dtype: Dt) anyerror!?Arr {
        return call("rate_groups_moePrefillSharedFusedEarlyTo", .{ s, x, rb, slots, scores, topk, limit, se, early, out_dtype });
    }
    pub fn moePrefillSharedFusedStagedTo(s: Stream, x: Arr, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: SharedExpert, stages: FillStages, out_dtype: Dt) anyerror!?Arr {
        return call("rate_groups_moePrefillSharedFusedStagedTo", .{ s, x, slots, scores, topk, limit, se, stages, out_dtype });
    }
    pub fn moePrefillStaged(s: Stream, x: Arr, slots: Arr, scores: Arr, topk: c_int, limit: c_int, stages: FillStages) anyerror!Arr {
        return call("rate_groups_moePrefillStaged", .{ s, x, slots, scores, topk, limit, stages });
    }
    pub fn prepareSharedCaches(s: Stream) anyerror!void {
        return call("rate_groups_prepareSharedCaches", .{s});
    }
    pub fn reshaped(s: Stream, a: Arr, shape: []const c_int) anyerror!Arr {
        return call("rate_groups_reshaped", .{ s, a, shape });
    }
    pub fn setGroupForce(v: ?c_int) void {
        return call("rate_groups_setGroupForce", .{v});
    }
    pub fn setPreparedForce(v: ?bool) void {
        return call("rate_groups_setPreparedForce", .{v});
    }
    pub fn sharedDownNsplit(in_dim: c_int) c_int {
        return call("rate_groups_sharedDownNsplit", .{in_dim});
    }
    pub fn tileMajorCopy(s: Stream, src: *const Ragged) anyerror!Ragged {
        return call("rate_groups_tileMajorCopy", .{ s, src });
    }
    pub fn warmCombine(s: Stream, dim: c_int) anyerror!void {
        return call("rate_groups_warmCombine", .{ s, dim });
    }
};

pub const stq_bank = struct {
    pub const Quant = types.StqQuant;
    pub const Bank = types.StqBank;
    pub const Lin = types.StqLin;
    pub const ApplyOpts = types.ApplyOpts;
    pub const EmbedGather = types.EmbedGather;
    pub const decoded_max_weights = types.STQ_DECODED_MAX_WEIGHTS;
    pub const stqDecode = types.stqDecode;
    pub const parseQuant = types.parseQuant;
    pub const parseQuantText = types.parseQuantText;
    pub const readQuant = types.readQuant;

    pub fn apply(s: Stream, x: Arr, b: Bank, opts: ApplyOpts) anyerror!Arr {
        return call("stq_bank_apply", .{ s, x, b, opts });
    }
    pub fn applyFinished(s: Stream, x: Arr, b: Bank) anyerror!?Arr {
        return call("stq_bank_applyFinished", .{ s, x, b });
    }
    pub fn applyInner(s: Stream, x: Arr, b: Bank) anyerror!Arr {
        return call("stq_bank_applyInner", .{ s, x, b });
    }
    pub fn applyInnerI8(s: Stream, x: Arr, b: Bank) anyerror!Arr {
        return call("stq_bank_applyInnerI8", .{ s, x, b });
    }
    pub fn applyNormed(s: Stream, x: Arr, b: Bank, w: Arr, eps: f32) anyerror!?Arr {
        return call("stq_bank_applyNormed", .{ s, x, b, w, eps });
    }
    pub fn applyParts(s: Stream, x: Arr, b: Bank) anyerror!?types.LinearParts {
        return call("stq_bank_applyParts", .{ s, x, b });
    }
    pub fn applyPreparedInner(s: Stream, prepared: Arr, b: Bank) anyerror!Arr {
        return call("stq_bank_applyPreparedInner", .{ s, prepared, b });
    }
    pub fn applyPreparedInnerI8(s: Stream, prepared: types.PreparedI8, b: Bank) anyerror!Arr {
        return call("stq_bank_applyPreparedInnerI8", .{ s, prepared, b });
    }
    pub fn applyPreparedStored(s: Stream, prepared: Arr, b: Bank) anyerror!Arr {
        return call("stq_bank_applyPreparedStored", .{ s, prepared, b });
    }
    pub fn applyPreparedStoredI8(s: Stream, prepared: types.PreparedI8, b: Bank) anyerror!Arr {
        return call("stq_bank_applyPreparedStoredI8", .{ s, prepared, b });
    }
    pub fn applyStored(s: Stream, x: Arr, b: Bank, opts: ApplyOpts) anyerror!Arr {
        return call("stq_bank_applyStored", .{ s, x, b, opts });
    }
    pub fn applySwiglu(s: Stream, x: Arr, gate: Bank, up: Bank) anyerror!?Arr {
        return call("stq_bank_applySwiglu", .{ s, x, gate, up });
    }
    pub fn applyWideDecoded(s: Stream, x: Arr, b: Bank, skip_if_int8: bool) anyerror!?Arr {
        return call("stq_bank_applyWideDecoded", .{ s, x, b, skip_if_int8 });
    }
    pub fn bankInt8Serves(b: Bank) bool {
        return call("stq_bank_bankInt8Serves", .{b});
    }
    pub fn decodeDense(gpa: std.mem.Allocator, s: Stream, b: Bank) anyerror!Arr {
        return call("stq_bank_decodeDense", .{ gpa, s, b });
    }
    pub fn decodeDenseWithEye(s: Stream, b: Bank, eye_bf16: Arr) anyerror!Arr {
        return call("stq_bank_decodeDenseWithEye", .{ s, b, eye_bf16 });
    }
    pub fn joinedRow32(x: Arr, joined_rows_max: c_int) bool {
        return call("stq_bank_joinedRow32", .{ x, joined_rows_max });
    }
    pub fn routedClamped(s: Stream, dec: format.Decode, clamp_mode: types.ClampMode, lim: c_int, rb: *const types.Ragged, x: Arr, picks: Arr, weights: Arr, out_dt: Dt, routed_nax: bool) anyerror!Arr {
        return call("stq_bank_routedClamped", .{ s, dec, clamp_mode, lim, rb, x, picks, weights, out_dt, routed_nax });
    }
    pub fn wideInnerApplies(x: Arr, b: Bank, joined_rows_max: c_int) bool {
        return call("stq_bank_wideInnerApplies", .{ x, b, joined_rows_max });
    }
};

pub const stq_embed = struct {
    pub const Gather = types.StqGather;
    pub const group_blocks = types.STQ_EMBED_GROUP_BLOCKS;
    pub const launchBlocks = types.stqEmbedLaunchBlocks;
    pub const COLS_KERNEL_NAME = sources.stq_embed.COLS_KERNEL_NAME;
    pub const ROWS_KERNEL_NAME = sources.stq_embed.ROWS_KERNEL_NAME;
    pub const ROW_FROM_ID_KERNEL_NAME = sources.stq_embed.ROW_FROM_ID_KERNEL_NAME;
    pub const COLS_SOURCE = sources.stq_embed.COLS_SOURCE;
    pub const ROWS_SOURCE = sources.stq_embed.ROWS_SOURCE;
    pub const ROW_FROM_ID_SOURCE = sources.stq_embed.ROW_FROM_ID_SOURCE;
};

pub const trunk_gemm = struct {
    pub const DECODED_MIN_ROWS = types.DECODED_MIN_ROWS;
    pub const DECODED_MAX_WEIGHTS = types.DECODED_MAX_WEIGHTS;
    pub const DECODED_SCRATCH_BYTES = types.DECODED_SCRATCH_BYTES;
    pub const DENSE_SOURCE = sources.trunk_gemm.DENSE_SOURCE;
    pub const DENSE_COLUMNS_SOURCE = sources.trunk_gemm.DENSE_COLUMNS_SOURCE;
    pub const DENSE_FOLD_COLUMNS_SOURCE = sources.trunk_gemm.DENSE_FOLD_COLUMNS_SOURCE;

    pub fn decodeDense(s: Stream, trellis: Arr) anyerror!Arr {
        return call("trunk_gemm_decodeDense", .{ s, trellis });
    }
    pub fn decodeDenseFor(s: Stream, trellis: Arr, dec: format.Decode) anyerror!Arr {
        return call("trunk_gemm_decodeDenseFor", .{ s, trellis, dec });
    }
    pub fn decodedCanServe() bool {
        return call("trunk_gemm_decodedCanServe", .{});
    }
    pub fn decodedServes(billed: bool, rows: c_int, in: c_int, out: c_int) bool {
        return call("trunk_gemm_decodedServes", .{ billed, rows, in, out });
    }
    pub fn decodedServesWith(billed: bool, rows: c_int, in: c_int, out: c_int, groups: usize, min_rows: c_int, max_weights: usize) bool {
        return call("trunk_gemm_decodedServesWith", .{ billed, rows, in, out, groups, min_rows, max_weights });
    }
    pub fn denseOrderMatches(rows: c_int, in: c_int, out: c_int) bool {
        return call("trunk_gemm_denseOrderMatches", .{ rows, in, out });
    }
    pub fn innerDense(s: Stream, x: Arr, trellis: Arr) anyerror!Arr {
        return call("trunk_gemm_innerDense", .{ s, x, trellis });
    }
    pub fn innerDenseColumns(s: Stream, x: Arr, trellis: Arr, ot_lo: c_int, ot: c_int) anyerror!Arr {
        return call("trunk_gemm_innerDenseColumns", .{ s, x, trellis, ot_lo, ot });
    }
    pub fn innerDenseGrouped(s: Stream, x: Arr, trellis: Arr, groups: c_int) anyerror!Arr {
        return call("trunk_gemm_innerDenseGrouped", .{ s, x, trellis, groups });
    }
    pub fn setEnabled(v: bool) void {
        return call("trunk_gemm_setEnabled", .{v});
    }
};

pub const trunk = struct {
    pub const SHARED_ROWS_MAX = types.SHARED_ROWS_MAX;
    pub const Triple = types.Triple;
    pub const Shared = types.LinearShared;
    pub const TestBank = types.TestBank;
    pub const isStq = types.isStq;
    pub const outDim = types.outDim;

    pub fn fuse(parts: []const *Triple, owned: *std.ArrayList(Arr), allocator: std.mem.Allocator, s: Stream) anyerror!?Shared {
        return call("trunk_fuse", .{ parts, owned, allocator, s });
    }
    pub fn gemmRows(rows: u64, wide: bool) bool {
        return call("trunk_gemmRows", .{ rows, wide });
    }
    pub fn joinedRows(on: bool) bool {
        return call("trunk_joinedRows", .{on});
    }
    pub fn matmul(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode, wide: bool) anyerror!Arr {
        return call("trunk_matmul", .{ s, x, w, suh, svh, dec, wide });
    }
    pub fn matmulGeo(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, geo: *const types.Geo, dec: format.Decode, wide: bool) anyerror!Arr {
        return call("trunk_matmulGeo", .{ s, x, w, suh, svh, geo, dec, wide });
    }
    pub fn matmulThruBf16(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode, wide: bool) anyerror!Arr {
        return call("trunk_matmulThruBf16", .{ s, x, w, suh, svh, dec, wide });
    }
    pub fn matmulThruBf16Counted(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode) anyerror!?Arr {
        return call("trunk_matmulThruBf16Counted", .{ s, x, w, suh, svh, dec });
    }
    pub fn matmulThruBf16Normed(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode, norm_w: Arr, eps: Arr) anyerror!?Arr {
        return call("trunk_matmulThruBf16Normed", .{ s, x, w, suh, svh, dec, norm_w, eps });
    }
    pub fn matmulThruBf16Parts(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode) anyerror!?types.LinearParts {
        return call("trunk_matmulThruBf16Parts", .{ s, x, w, suh, svh, dec });
    }
    pub fn matmulThruBf16Stored(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode) anyerror!Arr {
        return call("trunk_matmulThruBf16Stored", .{ s, x, w, suh, svh, dec });
    }
    pub fn matmulThruBf16Swiglu(s: Stream, x: Arr, gate: Triple, up: Triple, dec: format.Decode) anyerror!?Arr {
        return call("trunk_matmulThruBf16Swiglu", .{ s, x, gate, up, dec });
    }
    pub fn matmulThruBf16With(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, dec: format.Decode, wide: bool, lm_head_nax: bool) anyerror!Arr {
        return call("trunk_matmulThruBf16With", .{ s, x, w, suh, svh, dec, wide, lm_head_nax });
    }
    pub fn sharedProject(s: Stream, x: Arr, sh: Shared, dec: format.Decode, outs: []Arr, wide: bool) anyerror!bool {
        return call("trunk_sharedProject", .{ s, x, sh, dec, outs, wide });
    }
};
