//! Cross-unit C-ABI client for `kv_cache_io.o` (`src/kv_cache_io_unit.zig`).
//!
//! Deliberately imports ONLY lightweight leaf modules — NEVER any of the 21 `kv_cache_io.o`
//! implementation files or any `*_client.zig` facade (strict DAG, zero SCC cycles).
//! Every signature in `Sigs` is comptime-checked against `kv_cache_io_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const build_options = @import("build_options");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const safetensors = @import("safetensors.zig");
const write_stats = @import("disk_write_stats.zig");
const prefix_policy = @import("prefix_policy.zig");
const prefix_aux_types = @import("arch/prefix_aux_types.zig");
const kv_disk_types = @import("kv_disk_types.zig");
const prefix_cache_types = @import("prefix_cache_types.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const governor_mod = @import("ssd_io_governor.zig");
const timeline = @import("timeline_trace.zig");
const tape = @import("restore_tape.zig");
const err_name = @import("err_name.zig");
const unit_call = @import("unit_call.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

// ── Shared ABI parameter structs (strictly layout-checked in kv_cache_io_exports.zig) ──

pub const RestoreDumpMeta = struct {
    kind: []const u8,
    pos: usize,
    cp: usize = 0,
    bank_from: usize = 0,
    source: []const u8 = "own",
    entry_idx: usize = 0,
    entry_count: usize = 0,
    mtp_base: ?usize = null,
};

pub const PrefixStoreOptions = struct {
    pack_limit: u64 = 1 << 30,
    read_only: bool = false,
    compact_min_bytes: u64 = 4 << 20,
    sync_journal: bool = !build_options.test_seams,
};

pub const PrefixStoreDirEntry = struct { name: []u8, is_dir: bool };
pub const PrefixStoreStat = struct { size: u64, nlink: u32, ino: u64, mtime_ns: i128, is_dir: bool };

pub const KvoOptions = struct {
    geometry: kv_offload_types.PageGeometry,
    n_slabs: u32,
    max_slots: u8 = 4,
    max_pages: u32,
    dir: ?[]const u8,
    w_max: usize = kv_offload_types.default_workers,
    lru_headroom_slabs: u32 = 4,
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    max_fetch: u32 = 0,
    gov: ?*governor_mod.Governor = null,
    backing: ?[]align(4096) u8 = null,
    alloc_wait_ms: u32 = 2000,
    fill_wait_ms: u32 = 5000,
    offloaded_layers: u16 = 0,
};

pub const KvoStoreOptions = struct {
    page_bytes: u32 = 16384,
    layers: u32,
    max_pages: u32,
    gov: ?*governor_mod.Governor = null,
    verify_reads: bool = false,
    live_instance_id: u64 = 0,
};

pub const NamedTensor = struct { key: []u8, arr: mlx.mlx_array, rows: ?kv_disk_types.RowMap = null };

pub const RingCommit = struct {
    window: u32,
    cps: []const kv_cache.KVCacheSnapshot = &.{},
};

pub const SpecCommit = struct {
    entries: []const kv_cache.KVCacheEntry,
    step: usize,
    config: kv_quant.KVQuantConfig,
    base_pos: usize,
    head_aux: ?*const ssm_cache.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    head_marks: []const prefix_aux_types.QsaHeadMark = &.{},
};

pub const CommitParams = struct {
    kv_entries: []const kv_cache.KVCacheEntry,
    step: usize,
    config: kv_quant.KVQuantConfig,
    tokens: []const u32,
    has_tools: bool,
    ssm_checkpoints: ?[]const ssm_cache.SSMCheckpoint = null,
    mtp_snap: ?SpecCommit = null,
    ring: ?RingCommit = null,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    media_chain: []const prefix_policy.MediaSpan = &.{},
    restored: ?kv_disk_types.RestoredRows = null,
};

pub const CommitOpts = struct { whole: bool = false, flush_bound: ?u64 = null };

pub const PointSink = struct {
    ctx: *anyopaque,
    dest: *const fn (ctx: *anyopaque, li: usize, field: u8, row: usize, t: *const safetensors.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) err_name.CResult,
    aux_dest: ?*const fn (ctx: *anyopaque, li: usize, t: *const safetensors.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) err_name.CResult = null,
    alt_n_layers: ?usize = null,
    on_meta: ?*const fn (ctx: *anyopaque, file_layers: usize) callconv(.c) err_name.CResult = null,

    pub fn callDest(self: PointSink, li: usize, field: u1, row: usize, t: safetensors.Named) anyerror!?[]u8 {
        var out_ptr: ?[*]u8 = null;
        var out_len: usize = 0;
        try self.dest(self.ctx, li, field, row, &t, &out_ptr, &out_len).unwrap();
        return if (out_ptr) |p| p[0..out_len] else null;
    }

    pub fn callAuxDest(self: PointSink, li: usize, t: safetensors.Named) anyerror!?[]u8 {
        const cb = self.aux_dest orelse return error.DiskCacheCorruptSsm;
        var out_ptr: ?[*]u8 = null;
        var out_len: usize = 0;
        try cb(self.ctx, li, &t, &out_ptr, &out_len).unwrap();
        return if (out_ptr) |p| p[0..out_len] else null;
    }

    pub fn callOnMeta(self: PointSink, file_layers: usize) anyerror!void {
        if (self.on_meta) |cb| try cb(self.ctx, file_layers).unwrap();
    }
};

/// Cross-unit C-ABI `Speller` bridge (`hc_respelledPromptWithMedia`): marshals `decode` errors
/// via `err_name.CResult` so `error.OutOfMemory` vs `error.TokenWithoutText` survive the
/// `engine.o` -> `kv_cache_io.o` boundary.
pub const AbiSpeller = struct {
    ctx: *const anyopaque,
    is_special: *const fn (ctx: *const anyopaque, id: u32) callconv(.c) bool,
    decode: *const fn (ctx: *const anyopaque, a: *const std.mem.Allocator, ids_ptr: [*]const u32, ids_len: usize, out: *std.ArrayList(u8)) callconv(.c) err_name.CResult,
    extra_specials: [16]u32 = @splat(0),
};

comptime {
    err_name.assertNoRawErrors(PointSink);
    err_name.assertNoRawErrors(AbiSpeller);
}

pub const KvpError = error{ KvpEntryNotFound, KvpSizeMismatch, KvpBaseMissing, TooManyKvpReaders } || kv_offload_types.StoreError;

pub const Sigs = struct {
    // ── disk_placement ──
    pub const dp_volumeSpace = fn ([]const u8) ?prefix_policy.VolumeSpace;
    pub const dp_volumeSpaceNear = fn ([]const u8) ?prefix_policy.VolumeSpace;
    pub const dp_kvOffloadDir = fn (?[]const u8, *[std.fs.max_path_bytes]u8) []const u8;
    pub const dp_cacheVolume = fn (std.mem.Allocator) anyerror!prefix_policy.CacheVolume;
    pub const dp_cacheVolumeAt = fn (std.mem.Allocator, []const u8, bool) anyerror!prefix_policy.CacheVolume;
    pub const dp_lockRoot = fn (std.Io, []const u8) anyerror!?std.Io.File;
    pub const dp_lockNamespaceGate = fn (std.Io, []const u8, []const u8) anyerror!std.Io.File;
    pub const dp_rootIsLive = fn (std.Io, []const u8) bool;
    pub const dp_namespaceIsLive = fn (std.Io, []const u8) bool;
    pub const dp_privateRootIsLive = fn (std.Io, []const u8) bool;
    pub const dp_tierBytes = fn (std.Io, []const u8, []const u8) u64;
    pub const dp_dirBytes = fn (std.Io, []const u8, *prefix_policy.InodeSet) u64;
    pub const dp_deleteTreeAbsolute = fn (std.Io, []const u8) void;
    pub const dp_indexShardSet = fn (std.Io, std.Io.Dir) ?std.StringHashMapUnmanaged(void);
    pub const dp_freeShardSet = fn (*std.StringHashMapUnmanaged(void)) void;
    pub const dp_modelFingerprint = fn (std.mem.Allocator, std.Io, []const u8) anyerror![]u8;
    pub const dp_modelFingerprintWithLayout = fn (std.mem.Allocator, std.Io, []const u8, ?[]const u8) anyerror![]u8;
    pub const dp_modelFingerprintFor = fn (std.mem.Allocator, std.Io, []const u8, ?[]const u8, ?u8) anyerror![]u8;
    pub const dp_defaultBaseDir = fn (std.mem.Allocator) anyerror![]u8;
    pub const dp_kvOffloadInitError = fn ([]const u8, []const u8) anyerror!void;
    pub const dp_sweepBase = fn (std.mem.Allocator, std.Io, []const u8, []const u8, u64) void;

    // ── restore_dump ──
    pub const rd_dumpRestoreIfEnabled = fn (*kv_cache.KVCache, ?[]ssm_cache.SSMCacheEntry, mlx.mlx_stream, RestoreDumpMeta) ?u64;
    pub const rd_feedArray = fn (*Sha256, mlx.mlx_array, mlx.mlx_stream) anyerror!void;
    pub const rd_feedRows = fn (*Sha256, mlx.mlx_array, usize, usize, mlx.mlx_stream) anyerror!void;
    pub const rd_kvLayerHex = fn (*const kv_cache.KVCache, usize, usize, mlx.mlx_stream) anyerror!tape.Hex;
    pub const rd_kvWholeHex = fn (*const kv_cache.KVCache, usize, mlx.mlx_stream) anyerror!tape.Hex;
    pub const rd_feedSsmEntry = fn (*Sha256, *const ssm_cache.SSMCacheEntry, mlx.mlx_stream) anyerror!void;
    pub const rd_ssmLayerHex = fn (*const ssm_cache.SSMCacheEntry, mlx.mlx_stream) anyerror!tape.Hex;

    // ── prefix/store ──
    pub const ps_open = fn (std.mem.Allocator, std.Io, []const u8, PrefixStoreOptions) anyerror!*anyopaque;
    pub const ps_close = fn (*anyopaque) void;
    pub const ps_list = fn (*anyopaque, std.mem.Allocator, []const u8) anyerror![]PrefixStoreDirEntry;
    pub const ps_freeEntries = fn (std.mem.Allocator, []PrefixStoreDirEntry) void;
    pub const ps_physicalBytes = fn (*anyopaque) u64;
    pub const ps_bytesBeyondEmpty = fn (*anyopaque) u64;
    pub const ps_stat = fn (*anyopaque, []const u8) ?PrefixStoreStat;

    // ── kv_offload ──
    pub const kvo_ringAcquire = fn (*anyopaque, ?u64) kv_offload_types.WindowError!*kv_offload_types.WindowSlot;
    pub const kvo_ringCommit = fn (*anyopaque, *kv_offload_types.WindowSlot, u64, u64) kv_offload_types.WindowError!void;
    pub const kvo_ringObserveGpuStep = fn (*anyopaque, u64) void;
    pub const kvo_ringHeldPins = fn (*anyopaque) u32;
    pub const kvo_ringReset = fn (*anyopaque, u64) void;
    pub const kvo_ringCommitDeferredSlots = fn (*anyopaque, []const *kv_offload_types.WindowSlot, u64) void;
    pub const kvo_ringPrepareNonDeferredSlot = fn (*anyopaque) kv_offload_types.WindowError!bool;
    pub const kvo_ringReselectFreeSlot = fn (*anyopaque) void;

    pub const kvo_poolSlabBytes = fn (*anyopaque, kv_offload_types.SlabId) []u8;
    pub const kvo_poolLookupPin = fn (*anyopaque, kv_offload_types.PageKey) ?kv_offload_types.SlabId;
    pub const kvo_poolUnpinSlab = fn (*anyopaque, kv_offload_types.SlabId) void;
    pub const kvo_poolOccupiedCount = fn (*anyopaque) u32;
    pub const kvo_poolNSlabs = fn (*anyopaque) u32;
    pub const kvo_poolCensus = fn (*anyopaque) kv_offload_types.PoolCensus;
    pub const kvo_poolTraceSnap = fn (*anyopaque) timeline.KvPoolTraceSnap;
    pub const kvo_poolResidentBatch = fn (*anyopaque, u8, u32, u8, []const u32, []bool) u32;
    pub const kvo_poolInvalidateFromPageLayer = fn (*anyopaque, u8, u32, u8, u32) u32;
    pub const kvo_poolStateOf = fn (*anyopaque, kv_offload_types.SlabId) kv_offload_types.PoolState;
    pub const kvo_poolIsResident = fn (*anyopaque, kv_offload_types.PageKey) bool;
    pub const kvo_poolVerify = fn (*anyopaque) anyerror!void;

    pub const kvo_storeOpenKvpDirFd = fn ([]const u8, bool) kv_offload_types.StoreError!c_int;
    pub const kvo_storeOpen = fn (std.mem.Allocator, []const u8, KvoStoreOptions) kv_offload_types.StoreError!*anyopaque;
    pub const kvo_storeOpenAtDir = fn (std.mem.Allocator, []const u8, KvoStoreOptions) kv_offload_types.StoreError!*anyopaque;
    pub const kvo_storeClose = fn (*anyopaque, std.mem.Allocator) void;
    pub const kvo_storeCreateDelta = fn (*anyopaque, u8, u32, ?*anyopaque, u32) kv_offload_types.StoreError!*anyopaque;
    pub const kvo_storeOpenBaseAtDir = fn (std.mem.Allocator, []const u8, u64) kv_offload_types.StoreError!*anyopaque;
    pub const kvo_baseClose = fn (*anyopaque) void;
    pub const kvo_baseLocate = fn (*const anyopaque, u32, u32) ?kv_offload_types.StoreLoc;
    pub const kvo_basePageBytes = fn (*const anyopaque) u32;
    pub const kvo_baseLayers = fn (*const anyopaque) u32;
    pub const kvo_deltaAbandon = fn (*anyopaque) void;
    pub const kvo_deltaDestroy = fn (*anyopaque) void;
    pub const kvo_deltaAppendPages = fn (*anyopaque, []const []const u8, []u32, bool) kv_offload_types.StoreError!kv_offload_types.StoreWriteResult;
    pub const kvo_deltaCommit = fn (*anyopaque, u32, u32, u32, u32) void;
    pub const kvo_deltaSeal = fn (*anyopaque, u64) kv_offload_types.StoreError!u64;

    pub const kvo_mgrCreate = fn (std.mem.Allocator, KvoOptions) kv_offload_types.ManagerError!*anyopaque;
    pub const kvo_mgrDestroy = fn (*anyopaque) void;
    pub const kvo_mgrPoolPtr = fn (*anyopaque) *anyopaque;
    pub const kvo_mgrRingPtr = fn (*anyopaque) *anyopaque;
    pub const kvo_mgrGovernor = fn (*const anyopaque) *governor_mod.Governor;
    pub const kvo_mgrDir = fn (*const anyopaque) ?[]const u8;
    pub const kvo_mgrPageBytes = fn (*const anyopaque) u32;
    pub const kvo_mgrMaxPages = fn (*const anyopaque) u32;
    pub const kvo_mgrVerifyReads = fn (*const anyopaque) bool;
    pub const kvo_mgrDevLabel = fn (*const anyopaque) []const u8;
    pub const kvo_mgrEngineReads = fn (*const anyopaque) u64;
    pub const kvo_mgrPreadBatch = fn (*anyopaque, []kv_offload_types.ReadReq, kv_offload_types.Prio) kv_offload_types.BatchResult;
    pub const kvo_mgrBeginRequest = fn (*anyopaque, u8, u32, ?kv_offload_types.ManagerBase) kv_offload_types.ManagerError!void;
    pub const kvo_mgrAttachExternalBase = fn (*anyopaque, u8, *anyopaque, []const u32) kv_offload_types.ManagerError!void;
    pub const kvo_mgrEndRequest = fn (*anyopaque, u8, ?u64) kv_offload_types.ManagerError!u64;
    pub const kvo_mgrAllocTail = fn (*anyopaque, u8, u8, u32) kv_offload_types.ManagerError!kv_offload_types.SlabId;
    pub const kvo_mgrSealTail = fn (*anyopaque, kv_offload_types.SlabId) void;
    pub const kvo_mgrReleaseTail = fn (*anyopaque, kv_offload_types.SlabId) void;
    pub const kvo_mgrRetagTail = fn (*anyopaque, kv_offload_types.SlabId, u32) void;
    pub const kvo_mgrFetch = fn (*anyopaque, u8, u8, []const u32, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrFetchSpeculative = fn (*anyopaque, u8, u8, []const u32, usize, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrFetchPrefill = fn (*anyopaque, u8, u8, []const u32, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrPrefetch = fn (*anyopaque, u8, u8, []const u32) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrTruncate = fn (*anyopaque, u8, u32) kv_offload_types.ManagerError!u32;
    pub const kvo_mgrTruncateLayer = fn (*anyopaque, u8, u8, u32) kv_offload_types.ManagerError!u32;
    pub const kvo_mgrHydrateFrozenLayerFrom = fn (*anyopaque, u8, u8, u32, u32, []const []const u8) kv_offload_types.ManagerError!u64;
    pub const kvo_mgrHydrateBoundary = fn (*anyopaque, u8, u8, u32, []u8) kv_offload_types.ManagerError!kv_offload_types.Hydrated;
    pub const kvo_mgrReplaceSealedPageWithTail = fn (*anyopaque, u8, u32, u8, u32, kv_offload_types.SlabId) kv_offload_types.ManagerError!void;
    pub const kvo_mgrFlushStep = fn (*anyopaque, bool) kv_offload_types.FlushStatus;
    pub const kvo_mgrFlushAll = fn (*anyopaque, u64) bool;
    pub const kvo_mgrPoison = fn (*anyopaque) void;
    pub const kvo_mgrAbort = fn (*anyopaque) void;
    pub const kvo_mgrStats = fn (*anyopaque) kv_offload_types.OffloadStats;
    pub const kvo_mgrSetSlotClosing = fn (*anyopaque, u8, bool) void;
    pub const kvo_hostPredict = fn ([]const u32, u32, []u32) usize;

    // ── kv_disk_writer / kv_disk_fs / PointJob / DiskTier ──
    pub const kdw_fence = fn (*anyopaque, ?[]const u8) void;
    pub const kdw_drain = fn (*anyopaque) void;
    pub const kdf_size = fn (*const anyopaque, []const u8) ?u64;
    pub const kdf_loadTensors = fn (*anyopaque, []const u8, mlx.mlx_stream) anyerror!safetensors.Loaded;
    pub const kdf_deleteFile = fn (*anyopaque, []const u8) void;
    pub const kdf_hardLink = fn (*anyopaque, []const u8, []const u8) anyerror!void;
    pub const kdf_mkdirExclusive = fn (*const anyopaque, []const u8) anyerror!void;
    pub const kdf_writeAt = fn (*const anyopaque, []const u8, bool, u64, []const u8, u64) anyerror!void;
    pub const kdf_writeInPlace = fn (*const anyopaque, []const u8, []const u8, write_stats.Kind) anyerror!void;

    pub const kdr_pointJobStep = fn (*anyopaque, u64) anyerror!bool;
    pub const kdr_pointJobBytesLeft = fn (*const anyopaque) u64;
    pub const kdr_pointJobBytesTotal = fn (*const anyopaque) u64;
    pub const kdr_pointJobPos = fn (*const anyopaque) u32;
    pub const kdr_pointJobId = fn (*const anyopaque) u64;
    pub const kdr_pointJobDeinit = fn (*anyopaque) void;

    pub const kdc_initWithOut = fn (*anyopaque, std.mem.Allocator, std.Io, []const u8, []const u8, u64, u32, kv_disk_types.InitOptions) anyerror!void;
    pub const kdc_deinit = fn (*anyopaque) void;
    pub const kdc_enableBackgroundWriter = fn (*anyopaque) void;
    pub const kdc_drainWriter = fn (*anyopaque) void;
    pub const kdc_writeErrors = fn (*anyopaque) u64;
    pub const kdc_claimEntryId = fn (*anyopaque) anyerror!u64;
    pub const kdc_settleHeld = fn (*anyopaque, mlx.mlx_stream) void;
    pub const kdc_writeMeta = fn (*anyopaque, kv_disk_types.IndexEntry) anyerror!void;
    pub const kdc_stagedHostBytes = fn (*anyopaque) u64;
    pub const kdc_startBackgroundSiblingSweep = fn (*anyopaque) void;
    pub const kdc_sweepSiblings = fn (*anyopaque) void;
    pub const kdc_setGrownSpec = fn (*anyopaque, u32, []const u32, u64) anyerror!void;
    pub const kdc_diskBytes = fn (*const anyopaque) u64;
    pub const kdc_budgetBytes = fn (*const anyopaque) u64;
    pub const kdc_invalidateAll = fn (*anyopaque) void;
    pub const kdc_enforceBudget = fn (*anyopaque) void;
    pub const kdc_refreshDiskBudget = fn (*anyopaque) void;
    pub const kdc_flushHeld = fn (*anyopaque, []const u8, mlx.mlx_stream) void;
    pub const kdc_holdsPoint = fn (*const anyopaque, u64, usize) bool;
    pub const kdc_pointFileBytes = fn (*const anyopaque, *const ssm_cache.SSMCheckpoint) u64;
    pub const kdc_appendCommitWith = fn (*anyopaque, CommitParams, mlx.mlx_stream, CommitOpts) anyerror!kv_disk_types.PersistOutcome;
    pub const kdc_bestHybridMatch = fn (*const anyopaque, []const u32, bool, kv_quant.KVQuantConfig, u32, kv_disk_types.MediaLimits) ?kv_disk_types.HybridMatch;
    pub const kdc_fullPrefixEntryIdMedia = fn (*const anyopaque, []const kv_cache.KVCacheEntry, usize, []const u32, bool, kv_quant.KVQuantConfig, kv_disk_types.CommitMedia) ?u64;
    pub const kdc_restoreCheckpointInto = fn (*anyopaque, *kv_cache.KVCache, usize, u32, usize, mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint;
    pub const kdc_restoreCheckpointIntoWithAlt = fn (*anyopaque, *kv_cache.KVCache, usize, u32, usize, ?usize, mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint;
    pub const kdc_beginPoint = fn (*anyopaque, usize, u32, usize, PointSink, mlx.mlx_stream) anyerror!*anyopaque;
    pub const kdc_endPoint = fn (*anyopaque, *anyopaque, *kv_cache.KVCache, mlx.mlx_stream) anyerror!void;
    pub const kdc_adoptSealedKvp = fn (*anyopaque, u64, ?[]const u8, u64, u64) KvpError!void;
    pub const kdc_dropUnadoptedKvp = fn (*anyopaque, u64) void;
    pub const kdc_openKvpBase = fn (*anyopaque, u64) KvpError!kv_disk_types.KvpBase;
    pub const kdc_closeKvpBase = fn (*anyopaque, *kv_disk_types.KvpBase) void;
    pub const kdc_pinKvpEntry = fn (*anyopaque, u64) KvpError!void;
    pub const kdc_unpinKvpEntry = fn (*anyopaque, u64) void;
    pub const kdc_writeSegments = fn (*anyopaque, []const u8, u8, *std.ArrayList(NamedTensor), u32, kv_disk_types.GrowthAbiFn, u32, kv_disk_types.SegPrev, write_stats.Kind, mlx.mlx_stream) anyerror!kv_disk_types.SegResult;
    pub const kdc_linkSegFile = fn (*anyopaque, u64, u64, u8, u32) bool;
    pub const kdc_deleteSegFiles = fn (*anyopaque, []const u8, u8, usize, usize) void;
    pub const kdc_saveNamed = fn (*anyopaque, []u8, []NamedTensor, []const safetensors.MetaPair, write_stats.Kind, mlx.mlx_stream) anyerror!u64;
    pub const kdc_joinSegments = fn (*anyopaque, *const safetensors.Loaded, u64, u8, usize, kv_disk_types.GrowthAbiFn, u32, mlx.mlx_stream) ?safetensors.Loaded;
    pub const kdc_chunkLanded = fn (*anyopaque, []const u8, u64) bool;
    pub const kdc_restoreIntoHybrid = fn (*anyopaque, *kv_cache.KVCache, []ssm_cache.SSMCacheEntry, usize, u32, mlx.mlx_stream) anyerror!u32;

    // ── HotPrefixCache ──
    pub const hc_deinit = fn (*anyopaque) void;
    pub const hc_clearRamEntries = fn (*anyopaque, []const u8) void;
    pub const hc_detachDiskOut = fn (*anyopaque, *anyopaque) bool;
    pub const hc_invalidateAll = fn (*anyopaque, []const u8) void;
    pub const hc_clearDisk = fn (*anyopaque) void;
    pub const hc_takeCommitMeta = fn (*anyopaque) prefix_cache_types.CommitMeta;
    pub const hc_poisonUnreadable = fn (*anyopaque, usize, []const u8, u64) void;
    pub const hc_lookupImpl = fn (*anyopaque, *kv_cache.KVCache, *usize, prefix_cache_types.Recurrent, mlx.mlx_stream, []const u32, bool, u64, ?usize, []const prefix_cache_types.MediaSpan, ?prefix_cache_types.SpecTarget, ?usize, bool, []const u64, prefix_cache_types.DiskArm) anyerror!prefix_cache_types.LookupResult;
    pub const hc_restoreEntry = fn (*const anyopaque, []const u32, prefix_cache_types.RestoreKey) prefix_cache_types.RestoreMatch;
    pub const hc_reclaimableBytes = fn (*const anyopaque) u64;
    pub const hc_digestsAlloc = fn (*const anyopaque, std.mem.Allocator) anyerror![]prefix_cache_types.EntryDigest;
    pub const hc_recordsStamp = fn (*const anyopaque) u64;
    pub const hc_respelledPromptWithMedia = fn (*const anyopaque, std.mem.Allocator, []const u32, bool, kv_quant.KVQuantConfig, prefix_cache_types.MediaRule, AbiSpeller) anyerror!?prefix_cache_types.RespelledPrompt;
    pub const hc_checkoutRestored = fn (*anyopaque, usize, bool, []const u64) bool;
    pub const hc_donateCheckout = fn (*anyopaque, usize) void;
    pub const hc_donatedBytes = fn (*const anyopaque, usize) u64;
    pub const hc_releaseCheckout = fn (*anyopaque, usize, []const u8) void;
    pub const hc_releaseCheckoutMoved = fn (*anyopaque, usize, []const u8) bool;
    pub const hc_retainNewEntry = fn (*anyopaque, prefix_cache_types.Entry) anyerror!bool;
    pub const hc_setBudget = fn (*anyopaque, u64) void;
    pub const hc_setMaxEntries = fn (*anyopaque, u32) void;
    pub const hc_releaseSessions = fn (*anyopaque, u64, []const u32, bool, kv_disk_types.MediaLimits, ?kv_quant.KVQuantConfig, []const u64, []const u8) u64;
    pub const hc_dropLastRestored = fn (*anyopaque) bool;
    pub const hc_dropQsaGapEntry = fn (?*anyopaque) bool;
    pub const hc_evictOldestForTokensDeferringSpill = fn (*anyopaque, u64, []const u64) u64;
    pub const hc_evictAtNoSpill = fn (*anyopaque, usize, []const u8) void;
    pub const hc_beginCheckout = fn (*prefix_cache_types.Entry, usize, prefix_cache_types.Checkout.Kind) void;
    pub const hc_sheddableCheckpointBytes = fn (*const prefix_cache_types.Entry) u64;
    pub const hc_flushDeferredEvicts = fn (*anyopaque, mlx.mlx_stream) void;
    pub const hc_evictLruToAdmitProtecting = fn (*anyopaque, u64, ?*anyopaque, *const fn (?*anyopaque) callconv(.c) bool, []const u64) prefix_cache_types.EvictionReport;
    pub const hc_commitWithRing = fn (*anyopaque, *const kv_cache.KVCache, []const u32, bool, u64, u64, ?usize, ?[]ssm_cache.SSMCheckpoint, ?prefix_cache_types.SpecCommit, usize, prefix_cache_types.SlotRingCps) anyerror!prefix_cache_types.CommitStatus;
    pub const hc_spillIdleEntries = fn (*anyopaque, mlx.mlx_stream) void;
    pub const hc_writeThroughHybrid = fn (*anyopaque, []const kv_cache.KVCacheEntry, kv_quant.KVQuantConfig, []const u32, bool, prefix_cache_types.MediaStamp, ?kv_disk_types.RestoredRows, []ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, u64, mlx.mlx_stream) void;
    pub const hc_flushPendingDisk = fn (*anyopaque, mlx.mlx_stream) void;
    pub const hc_flushDirtyEntries = fn (*anyopaque, mlx.mlx_stream, []const u8) void;
};

pub inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_kv_cache_io_" ++ name, @field(Sigs, name), args);
}
