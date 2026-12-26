//! C-ABI dispatch table (`Sigs` + `call`) for the `expert_io_tp` compile unit (`expert_io_tp.o`).
//! Strict DAG leaf: imports ONLY pure leaf types (`tensor_types`, `err_name`, `tp/slice_plan`,
//! `tp/rpc_types`, `expert_geometry`, `expert_usage`, `checkpoint_catalog`, `arch/meta`,
//! `sushi_trellis`, `kv_quant_config`), NEVER any `expert_io_tp` implementation file or `*_types.zig` facade.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const tensor_types = @import("tensor/types.zig");
const err_name = @import("err_name.zig");
const slice_plan = @import("tp/slice_plan.zig");
const rpc_types = @import("tp/rpc_types.zig");
const expert_geometry = @import("expert_geometry.zig");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const arch_meta = @import("arch/meta.zig");
const sushi_trellis = @import("sushi_trellis");

const Arr = tensor_types.Array;
const Stream = tensor_types.Stream;
const DType = tensor_types.Dtype;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

pub const StagedReadyAbiFn = *const fn (ctx: *anyopaque, group: usize) callconv(.c) err_name.CResult;

pub const Sigs = struct {
    // ── TP runtime (`tp.zig`) ──────────────────────────────────────────────
    pub const tp_logOverlapStats = fn (usize) void;
    pub const tp_setConfig = fn (std.mem.Allocator, ?u32, ?u32, ?[]const u8, ?[]const u8, [16]u8) anyerror!void;
    pub const tp_clearConfig = fn () void;
    pub const tp_validateConfig = fn (?u32, ?u32, ?[]const u8, ?[]const u8, [16]u8) anyerror!slice_plan.RankSize;
    pub const tp_firstLostErrorName = fn () ?[]const u8;
    pub const tp_markLostWithName = fn (?[]const u8, []const u8) void;
    pub const tp_init = fn (std.mem.Allocator) anyerror!void;
    pub const tp_form = fn (std.mem.Allocator, u32, u32, []const u8, []const u8, [16]u8, i64, ?*anyopaque, ?*const fn (*anyopaque) callconv(.c) void) anyerror!void;
    pub const tp_release = fn () anyerror!void;
    pub const tp_cancelLink = fn () void;
    pub const tp_cancelForShutdown = fn () void;
    pub const tp_deinit = fn () void;
    pub const tp_checkIdleLinkHealth = fn () bool;
    pub const tp_reconnect = fn (std.mem.Allocator, u64, bool) anyerror!void;
    pub const tp_setCollectiveTimeoutNs = fn (u64, bool) u64;
    pub const tp_waitWorkerIdle = fn () anyerror!void;
    pub const tp_execCollective = fn (u8, Arr, bool, u32, *anyopaque) anyerror!void;
    pub const tp_waitAsyncSum = fn (*anyopaque) anyerror!void;
    pub const tp_asyncSumDeinit = fn (*anyopaque) void;
    pub const tp_allGatherBytes = fn (std.mem.Allocator, []const u8, usize, *anyopaque) anyerror!void;
    pub const tp_bcastBytes = fn ([]u8) anyerror!void;
    pub const tp_barrier = fn () anyerror!void;
    pub const tp_minU32 = fn (u32) anyerror!u32;
    pub const tp_minUsize = fn (usize) anyerror!usize;
    pub const tp_queue = fn (rpc_types.Book, [4]u32) anyerror!void;
    pub const tp_lead = fn (rpc_types.Op, rpc_types.Header, []const u32) anyerror!void;
    pub const tp_abortWarm = fn () void;
    pub const tp_follow = fn (std.mem.Allocator, *std.ArrayList(u32)) anyerror!rpc_types.Header;
    pub const tp_runFollower = fn (std.mem.Allocator, *const rpc_types.FollowerContract, bool) anyerror!void;

    // ── Expert I/O (`expert_io.zig`) ───────────────────────────────────────
    pub const eio_applyReadHints = fn (std.c.fd_t, bool, bool) void;
    pub const eio_openHinted = fn ([:0]const u8, bool, bool) anyerror!std.c.fd_t;
    pub const eio_openFailureLine = fn ([]u8, [:0]const u8, std.posix.E) []const u8;
    pub const eio_retryUnpinned = fn () void;
    pub const eio_processDiskBytesRead = fn () u64;
    pub const eio_pageSlabCreate = fn (std.mem.Allocator, usize) anyerror!*anyopaque;
    pub const eio_pageSlabDestroy = fn (*anyopaque) void;
    pub const eio_ioPoolInit = fn (std.mem.Allocator, usize, usize, *anyopaque) void;
    pub const eio_ioPoolDeinit = fn (*anyopaque) void;
    pub const eio_ioPoolReadBatch = fn (*anyopaque, *const anyopaque, usize) anyerror!void;
    pub const eio_ioPoolReadOne = fn (*anyopaque, std.c.fd_t, []u8, u64) anyerror!void;
    pub const eio_safetensorsHeaderRead = fn (std.mem.Allocator, std.c.fd_t, *anyopaque) anyerror!void;

    // ── Expert Store (`expert_store.zig` + `expert_stream/store.zig`) ──────
    pub const estore_isExpertStreamingArch = fn ([]const u8) bool;
    pub const estore_rateGroupMetaBytes = fn ([]const u8, u64) u64;
    pub const estore_tensorKey = fn ([]u8, u16, sushi_trellis.pack.Component) anyerror![]const u8;
    pub const estore_fusedTensorKey = fn ([]u8, u16, bool) anyerror![]const u8;
    pub const estore_bf16IndividualTensorKey = fn ([]u8, u16, u16, sushi_trellis.pack.Projection) anyerror![]const u8;
    pub const estore_streamingLayoutOfCatalogRange = fn (*const CheckpointCatalog, []const u8, u16, u16, ?u16) anyerror!expert_geometry.Layout;
    pub const estore_streamingLayoutOfDir = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u16, u16) anyerror!expert_geometry.Layout;
    pub const estore_streamingLayoutOfDirRange = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u16, u16, ?u16) anyerror!expert_geometry.Layout;
    pub const estore_loadDrop = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, expert_geometry.Layout, expert_usage.Request) anyerror!expert_usage.Drop;
    pub const estore_loadDropFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, expert_geometry.Geometry, expert_geometry.Layout, expert_usage.Request) anyerror!expert_usage.Drop;
    pub const estore_layoutOfWeightMapForSource = fn (arch_meta.ExpertSource, *const anyopaque, u16, u16, ?u16) ?expert_geometry.Layout;
    pub const estore_layoutFromIndexJsonWithFirstMoe = fn (std.mem.Allocator, []const u8, []const u8, u16, u16) ?expert_geometry.Layout;
    pub const estore_layoutFromIndexJsonRange = fn (std.mem.Allocator, []const u8, []const u8, u16, u16, ?u16) ?expert_geometry.Layout;
    pub const estore_layoutOfCatalogRange = fn (*const CheckpointCatalog, []const u8, u16, u16, ?u16) ?expert_geometry.Layout;
    pub const estore_layoutOfDirWithFirstMoe = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u16, u16) ?expert_geometry.Layout;
    pub const estore_layoutOfDirRange = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u16, u16, ?u16) ?expert_geometry.Layout;
    pub const estore_layoutOfDir = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u16) ?expert_geometry.Layout;
    pub const estore_hasGroupedTrellisIndex = fn (std.mem.Allocator, std.Io, []const u8) bool;
    pub const estore_isRoutedExpertKey = fn (expert_geometry.Layout, []const u8) bool;
    pub const estore_mxfp4RaggedResidentBytes = fn (*const CheckpointCatalog, *const catalog_mod.TensorEntry) u64;
    pub const estore_mxfp4RaggedResidentBytesRange = fn (*const CheckpointCatalog, *const catalog_mod.TensorEntry, ?expert_geometry.TpExpertRange) u64;
    pub const estore_mxfp4W12BillFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, expert_geometry.Geometry, expert_geometry.Layout, *anyopaque) anyerror!void;
    pub const estore_pair1Layer = fn (*const CheckpointCatalog, *const catalog_mod.TensorEntry, u32, *anyopaque) anyerror!void;
    pub const estore_pair1LayerRange = fn (*const CheckpointCatalog, *const catalog_mod.TensorEntry, u32, ?expert_geometry.TpExpertRange, *anyopaque) anyerror!void;
    pub const estore_writeTinyMxfp4IndividualCheckpoint = fn (std.mem.Allocator, std.Io.Dir, u16, u32, u32) anyerror![]u8;
    pub const estore_expertStoreOpen = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, *anyopaque) anyerror!void;
    pub const estore_expertStoreDeinit = fn (*anyopaque) void;
    pub const estore_quantStoreOpenForLayout = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, expert_geometry.Layout, *anyopaque) anyerror!void;
    pub const estore_quantStoreDeinit = fn (*anyopaque) void;

    // ── Expert Plan (`expert_plan.zig`) ────────────────────────────────────
    pub const eplan_expertBillFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, expert_geometry.Geometry, expert_geometry.Layout, *anyopaque) anyerror!void;
    pub const eplan_expertBillFor = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, expert_geometry.Layout, *anyopaque) anyerror!void;
    pub const eplan_expertBytesFor = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, expert_geometry.Layout) anyerror!u64;
    pub const eplan_readWarmUsage = fn (std.mem.Allocator, []const u8, usize, usize, *anyopaque) bool;
    pub const eplan_substituteMisses = fn ([]u16, []const f32, []const bool, f32, usize, []bool, []bool, []u8) u32;

    // ── Expert Stream Cache / BiasAuto / Prefetch / Slabs / Prepared ───────
    pub const es_gcInit = fn (std.mem.Allocator, u16, u16, *anyopaque) anyerror!void;
    pub const es_gcInitWithPolicy = fn (std.mem.Allocator, u16, u16, u8, *anyopaque) anyerror!void;
    pub const es_gcDeinit = fn (*anyopaque) void;
    pub const es_gcReset = fn (*anyopaque) void;
    pub const es_gcResolveInto = fn (*anyopaque, *anyopaque, []const u16, bool, *anyopaque) anyerror!void;
    pub const es_gcMarkReady = fn (*anyopaque, u16) void;
    pub const es_gcInvalidateUnready = fn (*anyopaque) void;
    pub const es_gcTouchHit = fn (*anyopaque, u16) void;
    pub const es_gcCachedMask = fn (*const anyopaque, []bool) void;
    pub const es_gcCollectReady = fn (*const anyopaque, []u16) usize;
    pub const es_rsBegin = fn (*anyopaque, std.mem.Allocator, usize, usize) anyerror!void;
    pub const es_rsEnd = fn (*anyopaque) void;
    pub const es_rsDeinit = fn (*anyopaque, std.mem.Allocator) void;
    pub const es_calInit = fn (std.mem.Allocator, usize, usize) anyerror!*anyopaque;
    pub const es_calDeinit = fn (*anyopaque) void;
    pub const es_calShouldSample = fn (*anyopaque, usize) bool;
    pub const es_calAddGaps = fn (*anyopaque, usize, []const f32, usize) void;
    pub const es_calComplete = fn (*const anyopaque) bool;
    pub const es_calBuildRatios = fn (*anyopaque) anyerror!?[]f32;
    pub const es_biasLoadProfile = fn (std.mem.Allocator, u64, usize, usize) ?[]f32;
    pub const es_biasSaveProfile = fn ([]const f32, usize, usize, u64) void;
    pub const es_biasScaleProfile = fn (std.mem.Allocator, []const f32, f32) anyerror![]f32;
    pub const es_biasScaleProfileInto = fn ([]f32, []const f32, f32) void;
    pub const es_rankPicks = fn (u8, []const f32, []const f32, ?[]const f32, []u16, []f32) void;
    pub const es_initPrefetchBiases = fn (std.mem.Allocator, Stream, *const anyopaque, usize, []?[]f32) anyerror!void;
    pub const es_freePrefetchBiases = fn (std.mem.Allocator, []?[]f32) void;
    pub const es_logPrefetchOn = fn ([]const u8, u8, bool, *const anyopaque, ?u8) void;
    pub const es_layerRefreshSpec = fn (*anyopaque, std.mem.Allocator, Stream, f32) anyerror!void;
    pub const es_preparedDeinit = fn (*anyopaque) void;
    pub const es_preparedDeinitImmediate = fn (*anyopaque) void;
    pub const es_preparedFreeRemapped = fn (*anyopaque) void;
    pub const es_decodeOverlapDeinit = fn (*anyopaque) void;

    // ── Expert Stream Engine (`expert_stream.Engine`) ──────────────────────
    pub const es_initWithOptions = fn (std.mem.Allocator, []const u8, expert_geometry.Geometry, u64, Stream, *const anyopaque, *anyopaque) anyerror!void;
    pub const es_deinit = fn (*anyopaque) void;
    pub const es_acquireAliasLease = fn (*anyopaque) anyerror!void;
    pub const es_aliasPlan = fn (*const anyopaque, u16, ?u64, *anyopaque) void;
    pub const es_allResident = fn (*const anyopaque) bool;
    pub const es_applyBiasAuto = fn (*anyopaque) void;
    pub const es_awaitAsyncResidentLoad = fn (*anyopaque) anyerror!void;
    pub const es_awaitAsyncWarmCache = fn (*anyopaque) anyerror!void;
    pub const es_beginDecodeOverlap = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!bool;
    pub const es_beginForward = fn (*anyopaque) void;
    pub const es_biasAutoActive = fn (*anyopaque, usize) bool;
    pub const es_biasAutoSample = fn (*anyopaque, usize, []const f32, usize) void;
    pub const es_borrowLayer = fn (*anyopaque, u16) anyerror!u64;
    pub const es_breakdown = fn (*const anyopaque, *anyopaque) void;
    pub const es_cachePenalty = fn (*anyopaque, u16) anyerror!?Arr;
    pub const es_cachePenaltyHost = fn (*anyopaque, u16, []f32) anyerror!bool;
    pub const es_canBulkFillGrouped = fn (*const anyopaque) bool;
    pub const es_canDecodeOverlap = fn (*const anyopaque, u16) bool;
    pub const es_canPrefetch = fn (*const anyopaque, u16) bool;
    pub const es_cancelPrefillSplit = fn (*anyopaque) void;
    pub const es_drainPendingReaders = fn (*anyopaque) void;
    pub const es_dropMask = fn (*anyopaque, u16, DType) anyerror!?Arr;
    pub const es_fillStaged = fn (*anyopaque, *anyopaque, *anyopaque, StagedReadyAbiFn) anyerror!void;
    pub const es_fillStats = fn (*const anyopaque, *anyopaque) void;
    pub const es_finishDecodeOverlap = fn (*anyopaque, *anyopaque, *anyopaque) anyerror!void;
    pub const es_finishForward = fn (*anyopaque, usize) void;
    pub const es_finishPrefillSplit = fn (*anyopaque, []const u16, *anyopaque) anyerror!void;
    pub const es_finishPrefillSplitOn = fn (*anyopaque, []const u16, Stream, *anyopaque) anyerror!void;
    pub const es_fixSpecMaps = fn (*anyopaque) anyerror!void;
    pub const es_healReleased = fn (*anyopaque) anyerror!void;
    pub const es_installAliasedLayers = fn (*anyopaque, u16, []align(std.heap.page_size_max) u8) anyerror!usize;
    pub const es_isBorrowed = fn (*const anyopaque, u16) bool;
    pub const es_isDropped = fn (*const anyopaque, u16, u16) bool;
    pub const es_issueRankedPrefetch = fn (*anyopaque, u8, Stream, usize, Arr, []const f32, usize, u8, u8) void;
    pub const es_keepScales = fn (*anyopaque) anyerror!void;
    pub const es_layerBias = fn (*const anyopaque, usize) f32;
    pub const es_layerPools = fn (*const anyopaque, u16, *anyopaque) void;
    pub const es_layerResident = fn (*const anyopaque, u16) bool;
    pub const es_lentBytes = fn (*const anyopaque, u16) u64;
    pub const es_noteExpertCompute = fn (*anyopaque, u16, u64) void;
    pub const es_noteRoute = fn (*anyopaque, u16, bool, *const anyopaque) void;
    pub const es_pendingReaders = fn (*const anyopaque) usize;
    pub const es_pickState = fn (*anyopaque, u16, []bool) ?[]u8;
    pub const es_poolBytes = fn (*const anyopaque, u16) u64;
    pub const es_prefetch = fn (*anyopaque, u16, []const u16, []const f32, usize, usize, usize) void;
    pub const es_prefetchDetachForEncode = fn (*anyopaque, u16) void;
    pub const es_prefetchPenalty = fn (*anyopaque, u16, []f32) bool;
    pub const es_prefetchPending = fn (*const anyopaque, u16) bool;
    pub const es_prefetchQuiesce = fn (*anyopaque) void;
    pub const es_prefetchTargets = fn (*const anyopaque, usize) usize;
    pub const es_prefetchVisit = fn (*anyopaque, usize, []const u16, []const f32, usize, usize, usize) void;
    pub const es_prepareDry = fn (*anyopaque, u16, []const u16, bool, *anyopaque) anyerror!void;
    pub const es_prepareDrySplit = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!void;
    pub const es_prepareHost = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!void;
    pub const es_prepareHostStaged = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!void;
    pub const es_prepareHostStagedRanged = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!void;
    pub const es_prepareHostWide = fn (*anyopaque, u16, []const u16, *anyopaque) anyerror!void;
    pub const es_probeReadRate = fn (*anyopaque, *anyopaque) anyerror!void;
    pub const es_publishBorrowable = fn (*anyopaque) void;
    pub const es_releaseAliasLease = fn (*anyopaque) anyerror!void;
    pub const es_releaseAliasedLayers = fn (*anyopaque) void;
    pub const es_resetBiasAdaptive = fn (*anyopaque) void;
    pub const es_residentRoute = fn (*const anyopaque, u16, *anyopaque) bool;
    pub const es_restoreLayer = fn (*anyopaque, u16) anyerror!void;
    pub const es_routeMayOverflow = fn (*const anyopaque, u16, usize) bool;
    pub const es_routeProbeActive = fn (*const anyopaque) bool;
    pub const es_setVisitSchedule = fn (*anyopaque, ?[]const u16) anyerror!void;
    pub const es_setWarmCacheOnly = fn (*anyopaque, bool) void;
    pub const es_setWarming = fn (*anyopaque, bool) void;
    pub const es_slotsPerLayer = fn (*const anyopaque) u16;
    pub const es_specGrouped = fn (*anyopaque, u16, *anyopaque) anyerror!bool;
    pub const es_specRoute = fn (*anyopaque, u16, *anyopaque) anyerror!bool;
    pub const es_stageBank = fn (*anyopaque, *anyopaque) anyerror!*const sushi_trellis.Ragged;
    pub const es_stageEnd = fn (*anyopaque, *anyopaque) anyerror!void;
    pub const es_stageGroup = fn (*anyopaque, *anyopaque, usize) anyerror!void;
    pub const es_stageScales = fn (*anyopaque, *anyopaque) anyerror!void;
    pub const es_startAsyncResidentLoad = fn (*anyopaque) anyerror!void;
    pub const es_startAsyncWarmCache = fn (*anyopaque) anyerror!void;
    pub const es_startPrefetch = fn (*anyopaque, prefetch_plan.PrefetchCredit) anyerror!void;
    pub const es_startPrefetchWithProbe = fn (*anyopaque, []const u8, u8, bool, u8, bool, *anyopaque) bool;
    pub const es_startPrefillSplit = fn (*anyopaque, u16) anyerror!void;
    pub const es_swapGroupedMisses = fn (*anyopaque, u16, []u16, []const f32, f32, usize) anyerror!u32;
    pub const es_tryConfirmSpecHit = fn (*anyopaque, u16, []const u16, []const i32) bool;
    pub const es_unaliasToOwnedPools = fn (*anyopaque) anyerror!void;
    pub const es_unionBytes = fn (*const anyopaque) u64;
    pub const es_unionPending = fn (*const anyopaque) u64;
    pub const es_visitCount = fn (*const anyopaque) usize;
    pub const es_visitLayer = fn (*const anyopaque, usize) ?u16;
    pub const es_warmCache = fn (*anyopaque) anyerror!void;
    pub const es_logPrefetchStats = fn (*const anyopaque) void;
    pub const es_stopPrefetcher = fn (*anyopaque) void;
    pub const es_setPrefetchCredit = fn (*anyopaque, prefetch_plan.PrefetchCredit) bool;
    pub const es_prefetchCredit = fn (*const anyopaque, *anyopaque) bool;
};

pub inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    if (comptime split.call_expert_io_tp_extern) {
        return unit_call.callTyped("sushi_expert_io_tp_" ++ name, @field(Sigs, name), args);
    }
    const root = @import("module_root");
    return @call(.auto, @field(root.expert_io_tp_backend, name), args);
}
