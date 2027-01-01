//! Pure type-only C-ABI function signatures for `trellis.o` (`sushi_trellis_*`).
//!
//! Imported by both `trellis/call.zig` (caller side, using `unit_call.callTyped`) and
//! `trellis/exports.zig` (callee side, verified via `unit_call.verifySigs`).
//! Imports ONLY `std`, `tensor_host`, `sushi_trellis_sources`, and `types.zig` — ZERO
//! runtime Trellis implementation files.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const sources = @import("sushi_trellis_sources");
const format = sources.format;
const policy = sources.policy;
const types = @import("types.zig");

const Arr = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Dt = mlx.mlx_dtype;
const Kernel = mlx.mlx_fast_metal_kernel;
const Cfg = mlx.mlx_fast_metal_kernel_config;
const VecArr = mlx.mlx_vector_array;

pub const Sigs = struct {
    // fold_gated
    pub const fold_gated_foldedCount = fn () usize;
    pub const fold_gated_launchCount = fn () usize;
    pub const fold_gated_moeGatedSharedFolded = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, types.RidersShared, ?Arr) anyerror!?Arr;
    pub const fold_gated_moeGatedSharedFoldedBound = fn (Stream, Arr, types.Bank, *const types.BankShape, Arr, Arr, format.Decode, types.RidersShared, ?Arr, *const types.RidersGeometry) anyerror!?Arr;
    pub const fold_gated_moeGatedSharedFoldedGeo = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, types.RidersShared, ?Arr, *const types.RidersGeometry) anyerror!?Arr;

    // riders_gated
    pub const riders_gated_geometry = fn (types.RidersShared, c_int, c_int) ?types.RidersGeometry;

    // kernels
    pub const kernels_activeDecode = fn () format.Decode;
    pub const kernels_applyOuts = fn (Stream, Kernel, []const Arr, Cfg, usize) anyerror!VecArr;
    pub const kernels_carriedBlock = fn (std.mem.Allocator, types.MoeCase, f32) anyerror!types.CarriedBlock;
    pub const kernels_clearGroupArm = fn () void;
    pub const kernels_decodeChain = fn (Stream, *const types.MoeFixture, Arr) anyerror!Arr;
    pub const kernels_denseI8FastEnabled = fn () bool;
    pub const kernels_denseI8FastServes = fn (Stream) bool;
    pub const kernels_denseI8FastServesDims = fn (Stream, usize, c_int, c_int, usize, c_int, usize) bool;
    pub const kernels_denseNaxI8FastFused = fn (Stream, types.PreparedI8, Arr, Arr, ?types.TileView, Dt, bool) anyerror!Arr;
    pub const kernels_denseNaxI8FastFusedFor = fn (Stream, types.PreparedI8, Arr, Arr, ?types.TileView, Dt, bool, format.Decode) anyerror!Arr;
    pub const kernels_downFinishReduceWithShared = fn (Stream, Arr, Arr, Arr, Arr, c_int, c_int, c_int, Dt, ?Arr, ?Arr, bool) anyerror!Arr;
    pub const kernels_downLaneCoopWith = fn (Stream, Arr, Arr, Arr, bool) anyerror!Arr;
    pub const kernels_downLanePrepare = fn (Stream, Arr, Arr, Arr, Arr, Arr, Arr, c_int, c_int, c_int) anyerror!Arr;
    pub const kernels_finishIndexedAs = fn (Stream, Arr, Arr, Arr, Dt) anyerror!Arr;
    pub const kernels_gemmGridYx = fn (c_int, c_int, c_int, c_int) bool;
    pub const kernels_fusedDispatchCount = fn () u32;
    pub const kernels_gemmNaxAvailable = fn () bool;
    pub const kernels_gemmNaxOn = fn () bool;
    pub const kernels_gemmNaxProven = fn (format.Decode, types.TileOrder) bool;
    pub const kernels_gemmWindowAligned = fn () bool;
    pub const kernels_gemmWindowRows = fn () c_int;
    pub const kernels_gemmWindowTable = fn (Stream, Arr, c_int, c_int, bool) anyerror!types.WindowTable;
    pub const kernels_getNamedKernel = fn (*?Kernel, [*:0]const u8, []const [*:0]const u8, []const [*:0]const u8, [:0]const u8, [:0]const u8) anyerror!Kernel;
    pub const kernels_groupArm = fn (usize, usize) types.GroupArm;
    pub const kernels_groupedWidest = fn () c_int;
    pub const kernels_innerDenseNaxI8 = fn (Stream, types.PreparedI8, Arr) anyerror!Arr;
    pub const kernels_innerGemmSortedTable = fn (Stream, Arr, Arr, Arr, c_int, bool, types.WindowTable) anyerror!Arr;
    pub const kernels_innerGemmSortedTableOrderedI8 = fn (Stream, types.PreparedI8, Arr, Arr, c_int, bool, types.WindowTable, types.TileOrder) anyerror!Arr;
    pub const kernels_int8MoeActive = fn () bool;
    pub const kernels_int8MoeEnabled = fn () bool;
    pub const kernels_int8MoeOverride = fn () ?bool;
    pub const kernels_int8NaxServes = fn (format.Decode, format.Rate, c_int) bool;
    pub const kernels_int8PrefillActive = fn () bool;
    pub const kernels_int8PrefillEnabled = fn () bool;
    pub const kernels_isOneRowCoopOff = fn () bool;
    pub const kernels_lanePairCoopWith = fn (Stream, Arr, Arr, Arr, Arr, Arr, bool) anyerror!?[2]Arr;
    pub const kernels_lanePairPrepare = fn (Stream, Arr, Arr, Arr, Arr, ?Arr, c_int, c_int, c_int) anyerror!struct { Arr, Arr };
    pub const kernels_m16F16KparForce = fn () ?bool;
    pub const kernels_moeFixture = fn (std.mem.Allocator, types.MoeCase) anyerror!types.MoeFixture;
    pub const kernels_oneRowCoopServes = types.method_sigs.kernels_oneRowCoopServes;
    pub const kernels_prefillFastOn = fn () bool;
    pub const kernels_prepareGemmNax = fn (format.Decode, types.TileOrder, Stream) anyerror!void;
    pub const kernels_prepareGemmNaxI8 = fn (format.Decode, types.TileOrder, Stream) anyerror!void;
    pub const kernels_prepareIndexed = fn (Stream, Arr, Arr, Arr) anyerror!Arr;
    pub const kernels_prepareIndexedI8 = fn (Stream, Arr, Arr, Arr) anyerror!types.PreparedI8;
    pub const kernels_resetFusedDispatchCount = fn () void;
    pub const kernels_routedNaxOff = fn () bool;
    pub const kernels_routedNaxOffFor = fn (?[*:0]const u8) bool;
    pub const kernels_setDecodeParams = fn (format.Decode) void;
    pub const kernels_setGemmNaxFailed = fn (bool) void;
    pub const kernels_setGemmSimdmatForce = fn (?bool) void;
    pub const kernels_setGroupArm = fn (types.GroupArm) void;
    pub const kernels_setGroupedWidest = fn (c_int) void;
    pub const kernels_setNaxReferenceOverride = fn (bool) void;
    pub const kernels_setOneRowCoopOff = fn (bool) void;
    pub const kernels_setPairSplitsForTest = fn (?u32) void;

    // linear
    pub const linear_GemmScope_begin = types.method_sigs.linear_GemmScope_begin;
    pub const linear_GemmScope_end = types.method_sigs.linear_GemmScope_end;
    pub const linear_GemmScope_resumeScope = types.method_sigs.linear_GemmScope_resumeScope;
    pub const linear_GemmScope_suspendScope = types.method_sigs.linear_GemmScope_suspendScope;
    pub const linear_Geo_get = types.method_sigs.linear_Geo_get;
    pub const linear_Geo_init = types.method_sigs.linear_Geo_init;
    pub const linear_decodeDense = types.method_sigs.linear_decodeDense;
    pub const linear_dropGemmInputs = fn (u1) void;
    pub const linear_gemmInputs = fn (usize, usize, c_int) anyerror!types.GemmInputs;
    pub const linear_isForceArmSet = fn () bool;
    pub const linear_linear = fn (Stream, Arr, types.Proj, format.Decode) anyerror!Arr;
    pub const linear_linearCounted = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts, types.Counted) anyerror!?Arr;
    pub const linear_linearExpanded = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts, types.Expand) anyerror!?Arr;
    pub const linear_linearGeo = fn (Stream, Arr, c_int, types.Proj, *const types.Geo, format.Decode, types.LinearOpts) anyerror!?Arr;
    pub const linear_linearGrouped = fn (Stream, Arr, types.Proj, format.Decode) anyerror!Arr;
    pub const linear_linearGroupedRows = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts) anyerror!?Arr;
    pub const linear_linearGroupedWith = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts) anyerror!Arr;
    pub const linear_linearPair = fn (Stream, Arr, types.Proj, types.Proj, format.Decode, format.Decode, types.LinearOpts, ?types.Expand) anyerror!?Arr;
    pub const linear_linearPairCounted = fn (Stream, Arr, types.Proj, types.Proj, format.Decode, types.LinearOpts) anyerror!?Arr;
    pub const linear_linearPairSharedI8 = fn (Stream, Arr, types.Proj, types.Proj, format.Decode, format.Decode, types.LinearOpts) anyerror!?[2]Arr;
    pub const linear_linearParts = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts) anyerror!?types.LinearParts;
    pub const linear_linearRope = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts, types.Rope) anyerror!?Arr;
    pub const linear_linearShared = fn (Stream, Arr, types.LinearShared, format.Decode, []Arr) anyerror!void;
    pub const linear_linearSharedGeo = fn (Stream, Arr, c_int, types.LinearShared, format.Decode, []Arr, types.LinearOpts) anyerror!bool;
    pub const linear_linearSharedNormed = fn (Stream, Arr, types.LinearShared, format.Decode, []Arr, types.LinearOpts, types.Norm) anyerror!bool;
    pub const linear_linearSharedNormedRing = fn (Stream, Arr, types.LinearShared, format.Decode, types.LinearOpts, types.Norm, types.KvRing) anyerror!?types.NormedRingOut;
    pub const linear_linearSharedWith = fn (Stream, Arr, types.LinearShared, format.Decode, []Arr, types.LinearOpts) anyerror!void;
    pub const linear_linearWith = fn (Stream, Arr, types.Proj, format.Decode, types.LinearOpts) anyerror!Arr;
    pub const linear_setForceArm = fn (?types.LinearArm) void;
    pub const linear_windowTable = fn (usize, usize, c_int) anyerror!types.WindowTable;

    // project_rows
    pub const project_rows_dispatch_projectRows = fn (Stream, Arr, Arr, Arr, Arr, types.Mode) anyerror!Arr;
    pub const project_rows_dispatch_projectRowsWith = fn (Stream, Arr, Arr, Arr, Arr, types.RowsGeom, Kernel, ?[3]c_int) anyerror!Arr;
    pub const project_rows_dispatch_rowsKernel = fn (types.RowsGeom) anyerror!Kernel;
    pub const project_rows_exactRowsMax = fn () c_int;
    pub const project_rows_i8_projectRowsI8 = fn (Stream, Arr, Arr, Arr, Arr, ?c_int) anyerror!Arr;
    pub const project_rows_i8_projectRowsI8ServesFor = fn (Arr, Arr, Arr, Arr, types.Mode, format.Decode) bool;
    pub const project_rows_i8_projectRowsI8SinglePass = fn (Stream, Arr, Arr, Arr, Arr, ?c_int) anyerror!Arr;
    pub const project_rows_i8_projectRowsNax32 = fn (Stream, Arr, Arr, Arr, Arr, ?c_int) anyerror!Arr;
    pub const project_rows_i8_projectRowsNax32Prepared = fn (Stream, Arr, Arr, Arr, Arr, ?c_int) anyerror!Arr;
    pub const project_rows_isDynRows = fn () bool;
    pub const project_rows_rowsGeometry = fn (c_int, c_int, c_int, c_int, c_int, types.Mode) types.RowsGeom;
    pub const project_rows_rowsGeometryArm = fn (c_int, c_int, c_int, c_int, c_int, bool, bool) types.RowsGeom;
    pub const project_rows_rowsGeometryFor = fn (c_int, c_int, c_int, c_int, c_int, bool) types.RowsGeom;
    pub const project_rows_rowsMax = fn (types.Mode) c_int;
    pub const project_rows_setNaxForce = fn (?bool) void;
    pub const project_rows_setNaxGeomForce = fn (?types.NaxSplit) void;

    // rate_groups
    pub const rate_groups_EarlyPlanes_deinit = types.method_sigs.rate_groups_EarlyPlanes_deinit;
    pub const rate_groups_EarlyPlanes_start = types.method_sigs.rate_groups_EarlyPlanes_start;
    pub const rate_groups_Ragged_deinit = types.method_sigs.rate_groups_Ragged_deinit;
    pub const rate_groups_Ragged_handOff = types.method_sigs.rate_groups_Ragged_handOff;
    pub const rate_groups_Ragged_init = types.method_sigs.rate_groups_Ragged_init;
    pub const rate_groups_Ragged_initPools = types.method_sigs.rate_groups_Ragged_initPools;
    pub const rate_groups_Ragged_initPoolsAligned = types.method_sigs.rate_groups_Ragged_initPoolsAligned;
    pub const rate_groups_Ragged_initSplit = types.method_sigs.rate_groups_Ragged_initSplit;
    pub const rate_groups_Ragged_shardMeta = types.method_sigs.rate_groups_Ragged_shardMeta;
    pub const rate_groups_moeDecode = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, ?Arr, ?Arr) anyerror!Arr;
    pub const rate_groups_moeDecodeClamped = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, ?Arr, ?Arr, c_int) anyerror!Arr;
    pub const rate_groups_moeDecodeClampedPreSharedRedo = fn (Stream, Arr, *const types.Ragged, Arr, []const u16, Arr, c_int, Dt, c_int, types.Kept, []const u32) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedSharedFused = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, types.SharedExpert, c_int) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedSharedFusedExpand = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, types.SharedExpert, c_int, ?types.StreamExpand) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedSharedFusedKeep = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, types.SharedExpert, c_int, ?types.StreamExpand, ?*types.Kept) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedSharedFusedWith = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, types.SharedExpert, c_int, types.SharedFusedOpts) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedSharedRedo = fn (Stream, Arr, *const types.Ragged, Arr, []const u16, Arr, c_int, Dt, types.SharedExpert, c_int, types.Kept, []const u32, ?types.StreamExpand) anyerror!?Arr;
    pub const rate_groups_moeDecodeClampedWith = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, ?Arr, ?Arr, c_int, types.DecodeOpts) anyerror!Arr;
    pub const rate_groups_moeDecodePostSiluClamped = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, Dt, ?Arr, ?Arr, c_int) anyerror!Arr;
    pub const rate_groups_moeGatedSharedFolded = fn (Stream, Arr, *const types.Ragged, Arr, Arr, format.Decode, types.RidersShared, ?Arr) anyerror!?Arr;
    pub const rate_groups_moeGatedSharedFoldedGeo = fn (Stream, Arr, *const types.Ragged, Arr, Arr, format.Decode, types.RidersShared, ?Arr, *const types.RidersGeometry) anyerror!?Arr;
    pub const rate_groups_moePrefill = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int) anyerror!Arr;
    pub const rate_groups_moePrefillClamped = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int) anyerror!Arr;
    pub const rate_groups_moePrefillClampedSharedFused = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, types.SharedExpert) anyerror!?Arr;
    pub const rate_groups_moePrefillClampedSharedSeparate = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, types.SharedExpert) anyerror!Arr;
    pub const rate_groups_moePrefillEarly = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, ?*types.EarlyPlanes) anyerror!Arr;
    pub const rate_groups_moePrefillEarlyTo = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, ?*types.EarlyPlanes, Dt) anyerror!Arr;
    pub const rate_groups_moePrefillPostSiluClamped = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int) anyerror!Arr;
    pub const rate_groups_moePrefillSharedFusedEarly = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, types.SharedExpert, ?*types.EarlyPlanes) anyerror!?Arr;
    pub const rate_groups_moePrefillSharedFusedEarlyTo = fn (Stream, Arr, *const types.Ragged, Arr, Arr, c_int, c_int, types.SharedExpert, ?*types.EarlyPlanes, Dt) anyerror!?Arr;
    pub const rate_groups_moePrefillSharedFusedStagedTo = fn (Stream, Arr, Arr, Arr, c_int, c_int, types.SharedExpert, types.FillStages, Dt) anyerror!?Arr;
    pub const rate_groups_moePrefillStaged = fn (Stream, Arr, Arr, Arr, c_int, c_int, types.FillStages) anyerror!Arr;
    pub const rate_groups_prepareSharedCaches = fn (Stream) anyerror!void;
    pub const rate_groups_reshaped = fn (Stream, Arr, []const c_int) anyerror!Arr;
    pub const rate_groups_setGroupForce = fn (?c_int) void;
    pub const rate_groups_setPreparedForce = fn (?bool) void;
    pub const rate_groups_sharedDownNsplit = fn (c_int) c_int;
    pub const rate_groups_tileMajorCopy = fn (Stream, *const types.Ragged) anyerror!types.Ragged;
    pub const rate_groups_warmCombine = fn (Stream, c_int) anyerror!void;

    // root
    pub const root_dropHostArrays = fn (u1) void;
    pub const root_moe = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, bool) anyerror!Arr;
    pub const root_moeClamped = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, c_int) anyerror!Arr;
    pub const root_moeClampedWithShared = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, c_int, ?Arr) anyerror!Arr;
    pub const root_moeGroups = fn (Stream, Arr, []const types.Bank, Arr, Arr, format.Decode, bool) anyerror!Arr;
    pub const root_moePostSiluClamped = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, c_int) anyerror!Arr;
    pub const root_moePostSiluClampedWithShared = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, c_int, ?Arr) anyerror!Arr;
    pub const root_moeRagged = fn (Stream, Arr, *const types.Ragged, Arr, Arr, format.Decode, bool, ?Arr, ?Arr) anyerror!Arr;
    pub const root_moeWithGatedShared = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, bool, Arr, Arr) anyerror!Arr;
    pub const root_moeWithShared = fn (Stream, Arr, types.Bank, Arr, Arr, format.Decode, bool, Arr) anyerror!Arr;

    // stq_bank
    pub const stq_bank_apply = fn (Stream, Arr, types.StqBank, types.ApplyOpts) anyerror!Arr;
    pub const stq_bank_applyFinished = fn (Stream, Arr, types.StqBank) anyerror!?Arr;
    pub const stq_bank_applyInner = fn (Stream, Arr, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyInnerI8 = fn (Stream, Arr, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyNormed = fn (Stream, Arr, types.StqBank, Arr, f32) anyerror!?Arr;
    pub const stq_bank_applyParts = fn (Stream, Arr, types.StqBank) anyerror!?types.LinearParts;
    pub const stq_bank_applyPreparedInner = fn (Stream, Arr, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyPreparedInnerI8 = fn (Stream, types.PreparedI8, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyPreparedStored = fn (Stream, Arr, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyPreparedStoredI8 = fn (Stream, types.PreparedI8, types.StqBank) anyerror!Arr;
    pub const stq_bank_applyStored = fn (Stream, Arr, types.StqBank, types.ApplyOpts) anyerror!Arr;
    pub const stq_bank_applySwiglu = fn (Stream, Arr, types.StqBank, types.StqBank) anyerror!?Arr;
    pub const stq_bank_applyWideDecoded = fn (Stream, Arr, types.StqBank, bool) anyerror!?Arr;
    pub const stq_bank_bankInt8Serves = fn (types.StqBank) bool;
    pub const stq_bank_decodeDense = fn (std.mem.Allocator, Stream, types.StqBank) anyerror!Arr;
    pub const stq_bank_decodeDenseWithEye = fn (Stream, types.StqBank, Arr) anyerror!Arr;
    pub const stq_bank_joinedRow32 = fn (Arr, c_int) bool;
    pub const stq_bank_routedClamped = fn (Stream, format.Decode, types.ClampMode, c_int, *const types.Ragged, Arr, Arr, Arr, Dt, bool) anyerror!Arr;
    pub const stq_bank_wideInnerApplies = fn (Arr, types.StqBank, c_int) bool;

    // stq_embed
    pub const stq_embed_Gather_rowFromId = types.method_sigs.stq_embed_Gather_rowFromId;
    pub const stq_embed_Gather_rows = types.method_sigs.stq_embed_Gather_rows;

    // trunk & trunk_gemm
    pub const trunk_fuse = fn ([]const *types.Triple, *std.ArrayList(Arr), std.mem.Allocator, Stream) anyerror!?types.LinearShared;
    pub const trunk_gemmRows = fn (u64, bool) bool;
    pub const trunk_gemm_decodeDense = fn (Stream, Arr) anyerror!Arr;
    pub const trunk_gemm_decodeDenseFor = fn (Stream, Arr, format.Decode) anyerror!Arr;
    pub const trunk_gemm_decodedCanServe = fn () bool;
    pub const trunk_gemm_decodedServes = fn (bool, c_int, c_int, c_int) bool;
    pub const trunk_gemm_decodedServesWith = fn (bool, c_int, c_int, c_int, usize, c_int, usize) bool;
    pub const trunk_gemm_denseOrderMatches = fn (c_int, c_int, c_int) bool;
    pub const trunk_gemm_innerDense = fn (Stream, Arr, Arr) anyerror!Arr;
    pub const trunk_gemm_innerDenseColumns = fn (Stream, Arr, Arr, c_int, c_int) anyerror!Arr;
    pub const trunk_gemm_innerDenseGrouped = fn (Stream, Arr, Arr, c_int) anyerror!Arr;
    pub const trunk_gemm_setEnabled = fn (bool) void;
    pub const trunk_joinedRows = fn (bool) bool;
    pub const trunk_matmul = fn (Stream, Arr, Arr, Arr, Arr, format.Decode, bool) anyerror!Arr;
    pub const trunk_matmulGeo = fn (Stream, Arr, Arr, Arr, Arr, *const types.Geo, format.Decode, bool) anyerror!Arr;
    pub const trunk_matmulThruBf16 = fn (Stream, Arr, Arr, Arr, Arr, format.Decode, bool) anyerror!Arr;
    pub const trunk_matmulThruBf16Counted = fn (Stream, Arr, Arr, Arr, Arr, format.Decode) anyerror!?Arr;
    pub const trunk_matmulThruBf16Normed = fn (Stream, Arr, Arr, Arr, Arr, format.Decode, Arr, Arr) anyerror!?Arr;
    pub const trunk_matmulThruBf16Parts = fn (Stream, Arr, Arr, Arr, Arr, format.Decode) anyerror!?types.LinearParts;
    pub const trunk_matmulThruBf16Stored = fn (Stream, Arr, Arr, Arr, Arr, format.Decode) anyerror!Arr;
    pub const trunk_matmulThruBf16Swiglu = fn (Stream, Arr, types.Triple, types.Triple, format.Decode) anyerror!?Arr;
    pub const trunk_matmulThruBf16With = fn (Stream, Arr, Arr, Arr, Arr, format.Decode, bool, bool) anyerror!Arr;
    pub const trunk_sharedProject = fn (Stream, Arr, types.LinearShared, format.Decode, []Arr, bool) anyerror!bool;

    // project_rows / rate_groups geometry predicates
    pub const project_rows_columnRowsGeometry = fn (c_int, c_int, c_int, c_int, types.Mode) types.RowsGeom;
    pub const project_rows_countedKernelFits = fn (types.RowsLaunch, types.RowsGeom, types.CountedKind, format.Codebook) bool;
    pub const project_rows_dynRowsFits = fn (types.RowsLaunch, types.RowsGeom, format.Codebook) bool;
    pub const project_rows_ropeKernelFits = fn (types.RowsLaunch, types.RowsGeom, format.Codebook) bool;
    pub const rate_groups_foldLaunchCount = fn () usize;
    pub const rate_groups_foldedCount = fn () usize;
    pub const rate_groups_routedNaxPrecheck = fn (policy.DecodePolicy, c_int, c_int, c_int, c_int, bool, bool, bool) bool;
};
