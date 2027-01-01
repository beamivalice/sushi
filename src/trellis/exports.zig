//! Callee-side C-ABI exports (`sushi_trellis_*`) compiled exclusively inside `trellis.o`
//! (`src/trellis/unit.zig`) under `-Dunits=true`.
//!
//! Every exported signature is comptime-checked against `sigs.Sigs` via `unit_call.verifySigs`,
//! and every mirrored struct layout is comptime-checked field-for-field via
//! `types.assertIdenticalLayout`. Never imported by `call.zig` or any caller unit.
const std = @import("std");
const host = @import("tensor_host");
const mlx = host.tensor;
const sources = @import("sushi_trellis_sources");
const format = sources.format;
const types = @import("types.zig");
const sigs = @import("sigs.zig");

const root = @import("root.zig");
const fold_gated = @import("fold_gated.zig");
const riders_gated = @import("riders_gated.zig");
const kernels = @import("expert_trellis_kernels.zig");
const linear = @import("linear.zig");
const project_rows = @import("project_rows.zig");
const project_rows_dispatch = @import("project_rows_dispatch.zig");
const project_rows_i8 = @import("project_rows_i8.zig");
const rate_groups = @import("rate_groups.zig");
const stq_bank = @import("stq_bank.zig");
const stq_embed = @import("stq_embed.zig");
const trunk = @import("trunk.zig");
const trunk_gemm = @import("trunk_gemm.zig");

const Arr = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Dt = mlx.mlx_dtype;

comptime {
    types.verifyCompatibilityPredicates();

    types.assertIdenticalLayout(types.Ragged, rate_groups.Ragged);
    types.assertIdenticalLayout(types.EarlyPlanes, rate_groups.EarlyPlanes);
    types.assertIdenticalLayout(types.FillStages, rate_groups.FillStages);
    types.assertIdenticalLayout(types.SharedLane, rate_groups.SharedLane);
    types.assertIdenticalLayout(types.SharedExpert, rate_groups.SharedExpert);
    types.assertIdenticalLayout(types.Geo, linear.Geo);
    types.assertIdenticalLayout(types.LinearShared, linear.Shared);
    types.assertIdenticalLayout(types.GemmScope, linear.GemmScope);
    types.assertIdenticalLayout(types.StqGather, stq_embed.Gather);

    host.unit_call.err_name.assertNoRawErrors(types.FillStages);
    host.unit_call.err_name.assertNoRawErrors(types.SharedLora);

    std.debug.assert(types.DIRECT_PLANES == rate_groups.DIRECT_PLANES);
    std.debug.assert(types.META_WORDS == rate_groups.META_WORDS);
    std.debug.assert(types.PREFILL_MAX_EXPERTS == rate_groups.PREFILL_MAX_EXPERTS);
    std.debug.assert(@TypeOf(types.PREFILL_MAX_EXPERTS) == @TypeOf(rate_groups.PREFILL_MAX_EXPERTS));
    std.debug.assert(types.SHARED_MAX == linear.SHARED_MAX);
    std.debug.assert(types.DECODED_MIN_ROWS == trunk_gemm.DECODED_MIN_ROWS);
    std.debug.assert(types.DECODED_MAX_WEIGHTS == trunk_gemm.DECODED_MAX_WEIGHTS);
    std.debug.assert(types.DECODED_SCRATCH_BYTES == trunk_gemm.DECODED_SCRATCH_BYTES);
    std.debug.assert(types.STQ_DECODED_MAX_WEIGHTS == stq_bank.decoded_max_weights);
    std.debug.assert(types.GEMM_WINDOW_ROWS == kernels.GEMM_WINDOW_ROWS);
    std.debug.assert(types.GEMM_I8_WINDOW_MAX_ROWS == kernels.GEMM_I8_WINDOW_MAX_ROWS);
    std.debug.assert(types.DENSE_I8_FAST_MIN_ROWS == kernels.DENSE_I8_FAST_MIN_ROWS);
    std.debug.assert(types.STQ_EMBED_GROUP_BLOCKS == stq_embed.group_blocks);
    std.debug.assert(types.NAX_WIDE_CHUNK == project_rows.NAX_WIDE_CHUNK);
    std.debug.assert(types.ROW32_I8_MAX == project_rows.ROW32_I8_MAX);
    std.debug.assert(types.SHARED_ROWS_MAX == trunk.SHARED_ROWS_MAX);
    std.debug.assert(types.DECODE_GROUP_MAX_SLOTS == kernels.DECODE_GROUP_MAX_SLOTS);
    std.debug.assert(std.mem.eql(c_int, &types.GROUP_BUCKETS, &kernels.GROUP_BUCKETS));
    std.debug.assert(types.DECODE_ROWS_MAX == kernels.DECODE_ROWS_MAX);
    std.debug.assert(types.REDUCE_MAX_TOPK == kernels.REDUCE_MAX_TOPK);
    std.debug.assert(std.mem.eql(f32, &types.SERVED_W12_BANKS, &kernels.SERVED_W12_BANKS));
    std.debug.assert(std.meta.eql(types.SPEC1_W15, kernels.SPEC1_W15));
    std.debug.assert(std.meta.eql(types.STD1_W15, kernels.STD1_W15));
    std.debug.assert(types.GROUP_ARMS.len == kernels.GROUP_ARMS.len);
    for (types.GROUP_ARMS, kernels.GROUP_ARMS) |a, b| std.debug.assert(std.mem.eql(u8, a, b));

    // Verify every remote method signature in `types.method_sigs` is mirrored in `sigs.Sigs`,
    // and every exported function in `fns` has a matching entry in `sigs.Sigs` (bidirectional parity).
    for (std.meta.declarations(types.method_sigs)) |decl_name| {
        if (!@hasDecl(sigs.Sigs, decl_name)) {
            @compileError("trellis/exports: types.method_sigs." ++ decl_name ++ " missing from sigs.Sigs");
        }
        if (@field(types.method_sigs, decl_name) != @field(sigs.Sigs, decl_name)) {
            @compileError("trellis/exports: types.method_sigs." ++ decl_name ++ " diverges from sigs.Sigs");
        }
    }
    for (std.meta.declarations(fns)) |decl_name| {
        if (!@hasDecl(sigs.Sigs, decl_name)) {
            @compileError("trellis/exports: exported fn '" ++ decl_name ++ "' missing from sigs.Sigs");
        }
    }
}

inline fn asImpl(comptime T: type, p: anytype) T {
    return @ptrCast(@alignCast(p));
}

pub const fns = struct {
    // fold_gated
    pub const fold_gated_foldedCount = fold_gated.foldedCount;
    pub const fold_gated_launchCount = fold_gated.launchCount;
    pub const fold_gated_moeGatedSharedFolded = fold_gated.moeGatedSharedFolded;
    pub const fold_gated_moeGatedSharedFoldedBound = fold_gated.moeGatedSharedFoldedBound;
    pub const fold_gated_moeGatedSharedFoldedGeo = fold_gated.moeGatedSharedFoldedGeo;

    // riders_gated
    pub const riders_gated_geometry = riders_gated.geometry;

    // kernels
    pub const kernels_activeDecode = kernels.activeDecode;
    pub const kernels_applyOuts = kernels.applyOuts;
    pub const kernels_carriedBlock = kernels.carriedBlock;
    pub const kernels_clearGroupArm = kernels.clearGroupArm;
    pub const kernels_decodeChain = kernels.decodeChain;
    pub const kernels_denseI8FastEnabled = kernels.denseI8FastEnabled;
    pub const kernels_denseI8FastServes = kernels.denseI8FastServes;
    pub const kernels_denseI8FastServesDims = kernels.denseI8FastServesDims;
    pub const kernels_denseNaxI8FastFused = kernels.denseNaxI8FastFused;
    pub const kernels_denseNaxI8FastFusedFor = kernels.denseNaxI8FastFusedFor;
    pub const kernels_downFinishReduceWithShared = kernels.downFinishReduceWithShared;
    pub const kernels_downLaneCoopWith = kernels.downLaneCoopWith;
    pub const kernels_downLanePrepare = kernels.downLanePrepare;
    pub const kernels_finishIndexedAs = kernels.finishIndexedAs;
    pub const kernels_fusedDispatchCount = kernels.fusedDispatchCount;
    pub const kernels_gemmNaxAvailable = kernels.gemmNaxAvailable;
    pub const kernels_gemmNaxOn = kernels.gemmNaxOn;
    pub const kernels_gemmNaxProven = kernels.gemmNaxProven;
    pub const kernels_gemmWindowAligned = kernels.gemmWindowAligned;
    pub const kernels_gemmWindowRows = kernels.gemmWindowRows;
    pub const kernels_gemmWindowTable = kernels.gemmWindowTable;
    pub const kernels_getNamedKernel = kernels.getNamedKernel;
    pub const kernels_groupArm = kernels.groupArm;
    pub const kernels_groupedWidest = kernels.groupedWidest;
    pub const kernels_innerDenseNaxI8 = kernels.innerDenseNaxI8;
    pub const kernels_innerGemmSortedTable = kernels.innerGemmSortedTable;
    pub const kernels_innerGemmSortedTableOrderedI8 = kernels.innerGemmSortedTableOrderedI8;
    pub const kernels_int8MoeActive = kernels.int8MoeActive;
    pub const kernels_int8MoeEnabled = kernels.int8MoeEnabled;
    pub const kernels_int8MoeOverride = kernels.int8MoeOverride;
    pub const kernels_int8NaxServes = kernels.int8NaxServes;
    pub const kernels_int8PrefillActive = kernels.int8PrefillActive;
    pub const kernels_int8PrefillEnabled = kernels.int8PrefillEnabled;
    pub const kernels_isOneRowCoopOff = kernels.isOneRowCoopOff;
    pub const kernels_lanePairCoopWith = kernels.lanePairCoopWith;
    pub const kernels_lanePairPrepare = kernels.lanePairPrepare;
    pub const kernels_m16F16KparForce = kernels.m16F16KparForce;
    pub const kernels_moeFixture = kernels.moeFixture;
    pub const kernels_oneRowCoopServes = kernels.oneRowCoopServes;
    pub const kernels_prefillFastOn = kernels.prefillFastOn;
    pub const kernels_prepareGemmNax = kernels.prepareGemmNax;
    pub const kernels_prepareGemmNaxI8 = kernels.prepareGemmNaxI8;
    pub const kernels_prepareIndexed = kernels.prepareIndexed;
    pub const kernels_prepareIndexedI8 = kernels.prepareIndexedI8;
    pub const kernels_resetFusedDispatchCount = kernels.resetFusedDispatchCount;
    pub const kernels_routedNaxOff = kernels.routedNaxOff;
    pub const kernels_routedNaxOffFor = kernels.routedNaxOffFor;
    pub const kernels_setDecodeParams = kernels.setDecodeParams;
    pub const kernels_setGemmNaxFailed = kernels.setGemmNaxFailed;
    pub const kernels_setGemmSimdmatForce = kernels.setGemmSimdmatForce;
    pub const kernels_setGroupArm = kernels.setGroupArm;
    pub const kernels_setGroupedWidest = kernels.setGroupedWidest;
    pub const kernels_setNaxReferenceOverride = kernels.setNaxReferenceOverride;
    pub const kernels_setOneRowCoopOff = kernels.setOneRowCoopOff;
    pub const kernels_setPairSplitsForTest = kernels.setPairSplitsForTest;

    // linear (wrappers bridge mirrored `GemmScope`, `Geo`, `LinearShared`)
    pub fn linear_GemmScope_begin() error{GemmScopeOpen}!types.GemmScope {
        _ = try linear.GemmScope.begin();
        return .{};
    }
    pub fn linear_GemmScope_end(_: types.GemmScope) void {
        linear.GemmScope.end(.{});
    }
    pub const linear_GemmScope_resumeScope = linear.GemmScope.resumeScope;
    pub const linear_GemmScope_suspendScope = linear.GemmScope.suspendScope;
    pub fn linear_Geo_get(trellis: Arr, bounds: ?[3]c_int, mode: types.Mode) anyerror!*const types.Geo {
        return asImpl(*const types.Geo, try linear.Geo.get(trellis, bounds, mode));
    }
    pub fn linear_Geo_init(trellis: Arr, bounds: ?[3]c_int, mode: types.Mode) anyerror!types.Geo {
        return types.bitReinterpret(types.Geo, try linear.Geo.init(trellis, bounds, mode));
    }
    pub const linear_decodeDense = linear.decodeDense;
    pub const linear_dropGemmInputs = linear.dropGemmInputs;
    pub const linear_gemmInputs = linear.gemmInputs;
    pub const linear_isForceArmSet = linear.isForceArmSet;
    pub const linear_linear = linear.linear;
    pub const linear_linearCounted = linear.linearCounted;
    pub const linear_linearExpanded = linear.linearExpanded;
    pub fn linear_linearGeo(s: Stream, x: Arr, rows: c_int, p: types.Proj, geo: *const types.Geo, dec: format.Decode, opts: types.LinearOpts) anyerror!?Arr {
        return linear.linearGeo(s, x, rows, p, asImpl(*const linear.Geo, geo), dec, opts);
    }
    pub const linear_linearGrouped = linear.linearGrouped;
    pub const linear_linearGroupedRows = linear.linearGroupedRows;
    pub const linear_linearGroupedWith = linear.linearGroupedWith;
    pub const linear_linearPair = linear.linearPair;
    pub const linear_linearPairCounted = linear.linearPairCounted;
    pub const linear_linearPairSharedI8 = linear.linearPairSharedI8;
    pub const linear_linearParts = linear.linearParts;
    pub const linear_linearRope = linear.linearRope;
    pub fn linear_linearShared(s: Stream, x: Arr, sh: types.LinearShared, dec: format.Decode, outs: []Arr) anyerror!void {
        return linear.linearShared(s, x, types.bitReinterpret(linear.Shared, sh), dec, outs);
    }
    pub fn linear_linearSharedGeo(s: Stream, x: Arr, rows: c_int, sh: types.LinearShared, dec: format.Decode, outs: []Arr, opts: types.LinearOpts) anyerror!bool {
        return linear.linearSharedGeo(s, x, rows, types.bitReinterpret(linear.Shared, sh), dec, outs, opts);
    }
    pub fn linear_linearSharedNormed(s: Stream, x: Arr, sh: types.LinearShared, dec: format.Decode, outs: []Arr, opts: types.LinearOpts, norm: types.Norm) anyerror!bool {
        return linear.linearSharedNormed(s, x, types.bitReinterpret(linear.Shared, sh), dec, outs, opts, norm);
    }
    pub fn linear_linearSharedNormedRing(s: Stream, x: Arr, sh: types.LinearShared, dec: format.Decode, opts: types.LinearOpts, norm: types.Norm, kr: types.KvRing) anyerror!?types.NormedRingOut {
        return linear.linearSharedNormedRing(s, x, types.bitReinterpret(linear.Shared, sh), dec, opts, norm, kr);
    }
    pub fn linear_linearSharedWith(s: Stream, x: Arr, sh: types.LinearShared, dec: format.Decode, outs: []Arr, opts: types.LinearOpts) anyerror!void {
        return linear.linearSharedWith(s, x, types.bitReinterpret(linear.Shared, sh), dec, outs, opts);
    }
    pub const linear_linearWith = linear.linearWith;
    pub const linear_setForceArm = linear.setForceArm;
    pub const linear_windowTable = linear.windowTable;

    // project_rows
    pub const project_rows_dispatch_projectRows = project_rows_dispatch.projectRows;
    pub const project_rows_dispatch_projectRowsWith = project_rows_dispatch.projectRowsWith;
    pub const project_rows_dispatch_rowsKernel = project_rows_dispatch.rowsKernel;
    pub const project_rows_exactRowsMax = project_rows.exactRowsMax;
    pub const project_rows_i8_projectRowsI8 = project_rows_i8.projectRowsI8;
    pub const project_rows_i8_projectRowsI8ServesFor = project_rows_i8.projectRowsI8ServesFor;
    pub const project_rows_i8_projectRowsI8SinglePass = project_rows_i8.projectRowsI8SinglePass;
    pub const project_rows_i8_projectRowsNax32 = project_rows_i8.projectRowsNax32;
    pub const project_rows_i8_projectRowsNax32Prepared = project_rows_i8.projectRowsNax32Prepared;
    pub const project_rows_isDynRows = project_rows.isDynRows;
    pub const project_rows_rowsGeometry = project_rows.rowsGeometry;
    pub const project_rows_rowsGeometryArm = project_rows.rowsGeometryArm;
    pub const project_rows_rowsGeometryFor = project_rows.rowsGeometryFor;
    pub const project_rows_rowsMax = project_rows.rowsMax;
    pub const project_rows_setNaxForce = project_rows.setNaxForce;
    pub const project_rows_setNaxGeomForce = project_rows.setNaxGeomForce;

    // rate_groups (wrappers bridge mirrored `Ragged`, `EarlyPlanes`, `SharedExpert`, `FillStages`)
    pub fn rate_groups_EarlyPlanes_deinit(self: *types.EarlyPlanes) void {
        asImpl(*rate_groups.EarlyPlanes, self).deinit();
    }
    pub fn rate_groups_EarlyPlanes_start(self: *const types.EarlyPlanes, rb: *const types.Ragged, group: usize) anyerror!void {
        return asImpl(*const rate_groups.EarlyPlanes, self).start(asImpl(*const rate_groups.Ragged, rb), group);
    }
    pub fn rate_groups_Ragged_deinit(self: *types.Ragged) void {
        asImpl(*rate_groups.Ragged, self).deinit();
    }
    pub fn rate_groups_Ragged_handOff(self: *const types.Ragged, alloc: std.mem.Allocator, list: *std.ArrayList(Arr)) anyerror!void {
        return asImpl(*const rate_groups.Ragged, self).handOff(alloc, list);
    }
    pub fn rate_groups_Ragged_init(s: Stream, banks: []const types.Bank) anyerror!types.Ragged {
        return types.bitReinterpret(types.Ragged, try rate_groups.Ragged.init(s, banks));
    }
    pub fn rate_groups_Ragged_initPools(s: Stream, hidden: u32, inter: u32, pools: []const types.Pool, trellis: [3]Arr, suh: [3]Arr, svh: [3]Arr) anyerror!types.Ragged {
        return types.bitReinterpret(types.Ragged, try rate_groups.Ragged.initPools(s, hidden, inter, pools, trellis, suh, svh));
    }
    pub fn rate_groups_Ragged_initPoolsAligned(s: Stream, hidden: u32, inter: u32, pools: []const types.Pool, align_words: u64, trellis: [3]Arr, suh: [3]Arr, svh: [3]Arr) anyerror!types.Ragged {
        return types.bitReinterpret(types.Ragged, try rate_groups.Ragged.initPoolsAligned(s, hidden, inter, pools, align_words, trellis, suh, svh));
    }
    pub fn rate_groups_Ragged_initSplit(s: Stream, cache: *const types.Ragged, spill: *const types.Ragged, overflow: []const u32) anyerror!types.Ragged {
        return types.bitReinterpret(types.Ragged, try rate_groups.Ragged.initSplit(s, asImpl(*const rate_groups.Ragged, cache), asImpl(*const rate_groups.Ragged, spill), overflow));
    }
    pub fn rate_groups_Ragged_shardMeta(self: *const types.Ragged, s: Stream, inter_lo: u32) anyerror!Arr {
        return asImpl(*const rate_groups.Ragged, self).shardMeta(s, inter_lo);
    }
    pub fn rate_groups_moeDecode(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr) anyerror!Arr {
        return rate_groups.moeDecode(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, shared, gate);
    }
    pub fn rate_groups_moeDecodeClamped(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int) anyerror!Arr {
        return rate_groups.moeDecodeClamped(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, shared, gate, limit);
    }
    pub fn rate_groups_moeDecodeClampedPreSharedRedo(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, host_slots: []const u16, scores: Arr, topk: c_int, out_dtype: Dt, limit: c_int, kept: types.Kept, bad: []const u32) anyerror!?Arr {
        return rate_groups.moeDecodeClampedPreSharedRedo(s, x, asImpl(*const rate_groups.Ragged, rb), slots, host_slots, scores, topk, out_dtype, limit, kept, bad);
    }
    pub fn rate_groups_moeDecodeClampedSharedFused(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: types.SharedExpert, limit: c_int) anyerror!?Arr {
        return rate_groups.moeDecodeClampedSharedFused(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, types.bitReinterpret(rate_groups.SharedExpert, se), limit);
    }
    pub fn rate_groups_moeDecodeClampedSharedFusedExpand(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: types.SharedExpert, limit: c_int, expand: ?types.StreamExpand) anyerror!?Arr {
        return rate_groups.moeDecodeClampedSharedFusedExpand(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, types.bitReinterpret(rate_groups.SharedExpert, se), limit, expand);
    }
    pub fn rate_groups_moeDecodeClampedSharedFusedKeep(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: types.SharedExpert, limit: c_int, expand: ?types.StreamExpand, keep: ?*types.Kept) anyerror!?Arr {
        return rate_groups.moeDecodeClampedSharedFusedKeep(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, types.bitReinterpret(rate_groups.SharedExpert, se), limit, expand, keep);
    }
    pub fn rate_groups_moeDecodeClampedSharedFusedWith(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, se: types.SharedExpert, limit: c_int, opts: types.SharedFusedOpts) anyerror!?Arr {
        return rate_groups.moeDecodeClampedSharedFusedWith(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, types.bitReinterpret(rate_groups.SharedExpert, se), limit, opts);
    }
    pub fn rate_groups_moeDecodeClampedSharedRedo(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, host_slots: []const u16, scores: Arr, topk: c_int, out_dtype: Dt, se: types.SharedExpert, limit: c_int, kept: types.Kept, bad: []const u32, expand: ?types.StreamExpand) anyerror!?Arr {
        return rate_groups.moeDecodeClampedSharedRedo(s, x, asImpl(*const rate_groups.Ragged, rb), slots, host_slots, scores, topk, out_dtype, types.bitReinterpret(rate_groups.SharedExpert, se), limit, kept, bad, expand);
    }
    pub fn rate_groups_moeDecodeClampedWith(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int, opts: types.DecodeOpts) anyerror!Arr {
        return rate_groups.moeDecodeClampedWith(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, shared, gate, limit, opts);
    }
    pub fn rate_groups_moeDecodePostSiluClamped(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, out_dtype: Dt, shared: ?Arr, gate: ?Arr, limit: c_int) anyerror!Arr {
        return rate_groups.moeDecodePostSiluClamped(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, out_dtype, shared, gate, limit);
    }
    pub fn rate_groups_moeGatedSharedFolded(s: Stream, x: Arr, rb: *const types.Ragged, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr) anyerror!?Arr {
        return rate_groups.moeGatedSharedFolded(s, x, asImpl(*const rate_groups.Ragged, rb), inds, scores, dec, sh, gate);
    }
    pub fn rate_groups_moeGatedSharedFoldedGeo(s: Stream, x: Arr, rb: *const types.Ragged, inds: Arr, scores: Arr, dec: format.Decode, sh: types.RidersShared, gate: ?Arr, geo: *const types.RidersGeometry) anyerror!?Arr {
        return rate_groups.moeGatedSharedFoldedGeo(s, x, asImpl(*const rate_groups.Ragged, rb), inds, scores, dec, sh, gate, geo);
    }
    pub fn rate_groups_moePrefill(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int) anyerror!Arr {
        return rate_groups.moePrefill(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk);
    }
    pub fn rate_groups_moePrefillClamped(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int) anyerror!Arr {
        return rate_groups.moePrefillClamped(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit);
    }
    pub fn rate_groups_moePrefillClampedSharedFused(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: types.SharedExpert) anyerror!?Arr {
        return rate_groups.moePrefillClampedSharedFused(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, types.bitReinterpret(rate_groups.SharedExpert, se));
    }
    pub fn rate_groups_moePrefillClampedSharedSeparate(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: types.SharedExpert) anyerror!Arr {
        return rate_groups.moePrefillClampedSharedSeparate(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, types.bitReinterpret(rate_groups.SharedExpert, se));
    }
    pub fn rate_groups_moePrefillEarly(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, early: ?*types.EarlyPlanes) anyerror!Arr {
        return rate_groups.moePrefillEarly(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, if (early) |e| asImpl(*rate_groups.EarlyPlanes, e) else null);
    }
    pub fn rate_groups_moePrefillEarlyTo(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, early: ?*types.EarlyPlanes, out_dtype: Dt) anyerror!Arr {
        return rate_groups.moePrefillEarlyTo(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, if (early) |e| asImpl(*rate_groups.EarlyPlanes, e) else null, out_dtype);
    }
    pub fn rate_groups_moePrefillPostSiluClamped(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int) anyerror!Arr {
        return rate_groups.moePrefillPostSiluClamped(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit);
    }
    pub fn rate_groups_moePrefillSharedFusedEarly(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: types.SharedExpert, early: ?*types.EarlyPlanes) anyerror!?Arr {
        return rate_groups.moePrefillSharedFusedEarly(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, types.bitReinterpret(rate_groups.SharedExpert, se), if (early) |e| asImpl(*rate_groups.EarlyPlanes, e) else null);
    }
    pub fn rate_groups_moePrefillSharedFusedEarlyTo(s: Stream, x: Arr, rb: *const types.Ragged, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: types.SharedExpert, early: ?*types.EarlyPlanes, out_dtype: Dt) anyerror!?Arr {
        return rate_groups.moePrefillSharedFusedEarlyTo(s, x, asImpl(*const rate_groups.Ragged, rb), slots, scores, topk, limit, types.bitReinterpret(rate_groups.SharedExpert, se), if (early) |e| asImpl(*rate_groups.EarlyPlanes, e) else null, out_dtype);
    }
    pub fn rate_groups_moePrefillSharedFusedStagedTo(s: Stream, x: Arr, slots: Arr, scores: Arr, topk: c_int, limit: c_int, se: types.SharedExpert, stages: types.FillStages, out_dtype: Dt) anyerror!?Arr {
        return rate_groups.moePrefillSharedFusedStagedTo(s, x, slots, scores, topk, limit, types.bitReinterpret(rate_groups.SharedExpert, se), types.bitReinterpret(rate_groups.FillStages, stages), out_dtype);
    }
    pub fn rate_groups_moePrefillStaged(s: Stream, x: Arr, slots: Arr, scores: Arr, topk: c_int, limit: c_int, stages: types.FillStages) anyerror!Arr {
        return rate_groups.moePrefillStaged(s, x, slots, scores, topk, limit, types.bitReinterpret(rate_groups.FillStages, stages));
    }
    pub const rate_groups_prepareSharedCaches = rate_groups.prepareSharedCaches;
    pub const rate_groups_reshaped = rate_groups.reshaped;
    pub const rate_groups_setGroupForce = rate_groups.setGroupForce;
    pub const rate_groups_setPreparedForce = rate_groups.setPreparedForce;
    pub const rate_groups_sharedDownNsplit = rate_groups.sharedDownNsplit;
    pub fn rate_groups_tileMajorCopy(s: Stream, src: *const types.Ragged) anyerror!types.Ragged {
        return types.bitReinterpret(types.Ragged, try rate_groups.tileMajorCopy(s, asImpl(*const rate_groups.Ragged, src)));
    }
    pub const rate_groups_warmCombine = rate_groups.warmCombine;

    // root
    pub const root_dropHostArrays = root.dropHostArrays;
    pub const root_moe = root.moe;
    pub const root_moeClamped = root.moeClamped;
    pub const root_moeClampedWithShared = root.moeClampedWithShared;
    pub const root_moeGroups = root.moeGroups;
    pub const root_moePostSiluClamped = root.moePostSiluClamped;
    pub const root_moePostSiluClampedWithShared = root.moePostSiluClampedWithShared;
    pub fn root_moeRagged(s: Stream, x: Arr, rb: *const types.Ragged, inds: Arr, scores: Arr, dec: format.Decode, verify_rows: bool, shared: ?Arr, shared_gate: ?Arr) anyerror!Arr {
        return root.moeRagged(s, x, asImpl(*const rate_groups.Ragged, rb), inds, scores, dec, verify_rows, shared, shared_gate);
    }
    pub const root_moeWithGatedShared = root.moeWithGatedShared;
    pub const root_moeWithShared = root.moeWithShared;

    // stq_bank
    pub const stq_bank_apply = stq_bank.apply;
    pub const stq_bank_applyFinished = stq_bank.applyFinished;
    pub const stq_bank_applyInner = stq_bank.applyInner;
    pub const stq_bank_applyInnerI8 = stq_bank.applyInnerI8;
    pub const stq_bank_applyNormed = stq_bank.applyNormed;
    pub const stq_bank_applyParts = stq_bank.applyParts;
    pub const stq_bank_applyPreparedInner = stq_bank.applyPreparedInner;
    pub const stq_bank_applyPreparedInnerI8 = stq_bank.applyPreparedInnerI8;
    pub const stq_bank_applyPreparedStored = stq_bank.applyPreparedStored;
    pub const stq_bank_applyPreparedStoredI8 = stq_bank.applyPreparedStoredI8;
    pub const stq_bank_applyStored = stq_bank.applyStored;
    pub const stq_bank_applySwiglu = stq_bank.applySwiglu;
    pub const stq_bank_applyWideDecoded = stq_bank.applyWideDecoded;
    pub const stq_bank_bankInt8Serves = stq_bank.bankInt8Serves;
    pub const stq_bank_decodeDense = stq_bank.decodeDense;
    pub const stq_bank_decodeDenseWithEye = stq_bank.decodeDenseWithEye;
    pub const stq_bank_joinedRow32 = stq_bank.joinedRow32;
    pub fn stq_bank_routedClamped(s: Stream, dec: format.Decode, clamp_mode: types.ClampMode, lim: c_int, rb: *const types.Ragged, x: Arr, picks: Arr, weights: Arr, out_dt: Dt, routed_nax: bool) anyerror!Arr {
        return stq_bank.routedClamped(s, dec, clamp_mode, lim, asImpl(*const rate_groups.Ragged, rb), x, picks, weights, out_dt, routed_nax);
    }
    pub const stq_bank_wideInnerApplies = stq_bank.wideInnerApplies;

    // stq_embed
    pub fn stq_embed_Gather_rowFromId(self: types.StqGather, s: Stream, id: Arr) anyerror!Arr {
        return types.bitReinterpret(stq_embed.Gather, self).rowFromId(s, id);
    }
    pub fn stq_embed_Gather_rows(self: types.StqGather, gpa: std.mem.Allocator, s: Stream, ids: []const u32) anyerror!Arr {
        return types.bitReinterpret(stq_embed.Gather, self).rows(gpa, s, ids);
    }

    // trunk & trunk_gemm
    pub fn trunk_fuse(parts: []const *types.Triple, owned: *std.ArrayList(Arr), allocator: std.mem.Allocator, s: Stream) anyerror!?types.LinearShared {
        const res = try trunk.fuse(parts, owned, allocator, s);
        return if (res) |sh| types.bitReinterpret(types.LinearShared, sh) else null;
    }
    pub const trunk_gemmRows = trunk.gemmRows;
    pub const trunk_gemm_decodeDense = trunk_gemm.decodeDense;
    pub const trunk_gemm_decodeDenseFor = trunk_gemm.decodeDenseFor;
    pub const trunk_gemm_decodedCanServe = trunk_gemm.decodedCanServe;
    pub const trunk_gemm_decodedServes = trunk_gemm.decodedServes;
    pub const trunk_gemm_decodedServesWith = trunk_gemm.decodedServesWith;
    pub const trunk_gemm_denseOrderMatches = trunk_gemm.denseOrderMatches;
    pub const trunk_gemm_innerDense = trunk_gemm.innerDense;
    pub const trunk_gemm_innerDenseColumns = trunk_gemm.innerDenseColumns;
    pub const trunk_gemm_innerDenseGrouped = trunk_gemm.innerDenseGrouped;
    pub const trunk_gemm_setEnabled = trunk_gemm.setEnabled;
    pub const trunk_joinedRows = trunk.joinedRows;
    pub const trunk_matmul = trunk.matmul;
    pub fn trunk_matmulGeo(s: Stream, x: Arr, w: Arr, suh: Arr, svh: Arr, geo: *const types.Geo, dec: format.Decode, wide: bool) anyerror!Arr {
        return trunk.matmulGeo(s, x, w, suh, svh, asImpl(*const linear.Geo, geo), dec, wide);
    }
    pub const trunk_matmulThruBf16 = trunk.matmulThruBf16;
    pub const trunk_matmulThruBf16Counted = trunk.matmulThruBf16Counted;
    pub const trunk_matmulThruBf16Normed = trunk.matmulThruBf16Normed;
    pub const trunk_matmulThruBf16Parts = trunk.matmulThruBf16Parts;
    pub const trunk_matmulThruBf16Stored = trunk.matmulThruBf16Stored;
    pub const trunk_matmulThruBf16Swiglu = trunk.matmulThruBf16Swiglu;
    pub const trunk_matmulThruBf16With = trunk.matmulThruBf16With;
    pub const trunk_sharedProject = blk: {
        break :blk struct {
            fn call(s: Stream, x: Arr, sh: types.LinearShared, dec: format.Decode, outs: []Arr, wide: bool) anyerror!bool {
                return trunk.sharedProject(s, x, types.bitReinterpret(linear.Shared, sh), dec, outs, wide);
            }
        }.call;
    };

    pub const kernels_gemmGridYx = kernels.gemmGridYx;
    pub const project_rows_columnRowsGeometry = project_rows_dispatch.columnRowsGeometry;
    pub const project_rows_countedKernelFits = project_rows_dispatch.countedKernelFits;
    pub const project_rows_dynRowsFits = project_rows_dispatch.dynRowsFits;
    pub const project_rows_ropeKernelFits = project_rows_dispatch.ropeKernelFits;
    pub const rate_groups_foldLaunchCount = rate_groups.foldLaunchCount;
    pub const rate_groups_foldedCount = rate_groups.foldedCount;
    pub const rate_groups_routedNaxPrecheck = rate_groups.routedNaxPrecheck;
};

pub fn exportAll() void {
    host.unit_call.verifySigs(sigs.Sigs, fns);
    host.unit_call.exportAll("sushi_trellis_", fns);
}
