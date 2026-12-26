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

// ── Distinct opaque handles across `kv_cache_io.o` C-ABI ──
pub const PrefixStoreHandle = opaque {};
pub const KvoRingHandle = opaque {};
pub const KvoPoolHandle = opaque {};
pub const KvoStoreHandle = opaque {};
pub const KvoBaseHandle = opaque {};
pub const KvoDeltaHandle = opaque {};
pub const KvoMgrHandle = opaque {};
pub const DiskWriterHandle = opaque {};
pub const DiskFsHandle = opaque {};
pub const PointJobHandle = opaque {};
pub const DiskTierHandle = opaque {};
pub const HotPrefixCacheHandle = opaque {};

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
    pub const ps_open = fn (std.mem.Allocator, std.Io, []const u8, PrefixStoreOptions) anyerror!*PrefixStoreHandle;
    pub const ps_close = fn (*PrefixStoreHandle) void;
    pub const ps_list = fn (*PrefixStoreHandle, std.mem.Allocator, []const u8) anyerror![]PrefixStoreDirEntry;
    pub const ps_freeEntries = fn (std.mem.Allocator, []PrefixStoreDirEntry) void;
    pub const ps_physicalBytes = fn (*PrefixStoreHandle) u64;
    pub const ps_bytesBeyondEmpty = fn (*PrefixStoreHandle) u64;
    pub const ps_stat = fn (*PrefixStoreHandle, []const u8) ?PrefixStoreStat;

    // ── kv_offload ──
    pub const kvo_ringAcquire = fn (*KvoRingHandle, ?u64) kv_offload_types.WindowError!*kv_offload_types.WindowSlot;
    pub const kvo_ringCommit = fn (*KvoRingHandle, *kv_offload_types.WindowSlot, u64, u64) kv_offload_types.WindowError!void;
    pub const kvo_ringObserveGpuStep = fn (*KvoRingHandle, u64) void;
    pub const kvo_ringHeldPins = fn (*KvoRingHandle) u32;
    pub const kvo_ringReset = fn (*KvoRingHandle, u64) void;
    pub const kvo_ringCommitDeferredSlots = fn (*KvoRingHandle, []const *kv_offload_types.WindowSlot, u64) void;
    pub const kvo_ringPrepareNonDeferredSlot = fn (*KvoRingHandle) kv_offload_types.WindowError!bool;
    pub const kvo_ringReselectFreeSlot = fn (*KvoRingHandle) void;

    pub const kvo_poolSlabBytes = fn (*KvoPoolHandle, kv_offload_types.SlabId) []u8;
    pub const kvo_poolLookupPin = fn (*KvoPoolHandle, kv_offload_types.PageKey) ?kv_offload_types.SlabId;
    pub const kvo_poolUnpinSlab = fn (*KvoPoolHandle, kv_offload_types.SlabId) void;
    pub const kvo_poolOccupiedCount = fn (*KvoPoolHandle) u32;
    pub const kvo_poolNSlabs = fn (*KvoPoolHandle) u32;
    pub const kvo_poolCensus = fn (*KvoPoolHandle) kv_offload_types.PoolCensus;
    pub const kvo_poolTraceSnap = fn (*KvoPoolHandle) timeline.KvPoolTraceSnap;
    pub const kvo_poolResidentBatch = fn (*KvoPoolHandle, u8, u32, u8, []const u32, []bool) u32;
    pub const kvo_poolInvalidateFromPageLayer = fn (*KvoPoolHandle, u8, u32, u8, u32) u32;
    pub const kvo_poolStateOf = fn (*KvoPoolHandle, kv_offload_types.SlabId) kv_offload_types.PoolState;
    pub const kvo_poolIsResident = fn (*KvoPoolHandle, kv_offload_types.PageKey) bool;
    pub const kvo_poolVerify = fn (*KvoPoolHandle) anyerror!void;

    pub const kvo_storeOpenKvpDirFd = fn ([]const u8, bool) kv_offload_types.StoreError!c_int;
    pub const kvo_storeOpen = fn (std.mem.Allocator, []const u8, KvoStoreOptions) kv_offload_types.StoreError!*KvoStoreHandle;
    pub const kvo_storeOpenAtDir = fn (std.mem.Allocator, []const u8, KvoStoreOptions) kv_offload_types.StoreError!*KvoStoreHandle;
    pub const kvo_storeClose = fn (*KvoStoreHandle, std.mem.Allocator) void;
    pub const kvo_storeCreateDelta = fn (*KvoStoreHandle, u8, u32, ?*KvoBaseHandle, u32) kv_offload_types.StoreError!*KvoDeltaHandle;
    pub const kvo_storeOpenBaseAtDir = fn (std.mem.Allocator, []const u8, u64) kv_offload_types.StoreError!*KvoBaseHandle;
    pub const kvo_baseClose = fn (*KvoBaseHandle) void;
    pub const kvo_baseLocate = fn (*const KvoBaseHandle, u32, u32) ?kv_offload_types.StoreLoc;
    pub const kvo_basePageBytes = fn (*const KvoBaseHandle) u32;
    pub const kvo_baseLayers = fn (*const KvoBaseHandle) u32;
    pub const kvo_deltaAbandon = fn (*KvoDeltaHandle) void;
    pub const kvo_deltaDestroy = fn (*KvoDeltaHandle) void;
    pub const kvo_deltaAppendPages = fn (*KvoDeltaHandle, []const []const u8, []u32, bool) kv_offload_types.StoreError!kv_offload_types.StoreWriteResult;
    pub const kvo_deltaCommit = fn (*KvoDeltaHandle, u32, u32, u32, u32) void;
    pub const kvo_deltaSeal = fn (*KvoDeltaHandle, u64) kv_offload_types.StoreError!u64;

    pub const kvo_mgrCreate = fn (std.mem.Allocator, KvoOptions) kv_offload_types.ManagerError!*KvoMgrHandle;
    pub const kvo_mgrDestroy = fn (*KvoMgrHandle) void;
    pub const kvo_mgrPoolPtr = fn (*KvoMgrHandle) *KvoPoolHandle;
    pub const kvo_mgrRingPtr = fn (*KvoMgrHandle) *KvoRingHandle;
    pub const kvo_mgrGovernor = fn (*const KvoMgrHandle) *governor_mod.Governor;
    pub const kvo_mgrDir = fn (*const KvoMgrHandle) ?[]const u8;
    pub const kvo_mgrPageBytes = fn (*const KvoMgrHandle) u32;
    pub const kvo_mgrMaxPages = fn (*const KvoMgrHandle) u32;
    pub const kvo_mgrVerifyReads = fn (*const KvoMgrHandle) bool;
    pub const kvo_mgrDevLabel = fn (*const KvoMgrHandle) []const u8;
    pub const kvo_mgrEngineReads = fn (*const KvoMgrHandle) u64;
    pub const kvo_mgrPreadBatch = fn (*KvoMgrHandle, []kv_offload_types.ReadReq, kv_offload_types.Prio) kv_offload_types.BatchResult;
    pub const kvo_mgrBeginRequest = fn (*KvoMgrHandle, u8, u32, ?kv_offload_types.ManagerBase) kv_offload_types.ManagerError!void;
    pub const kvo_mgrAttachExternalBase = fn (*KvoMgrHandle, u8, *KvoBaseHandle, []const u32) kv_offload_types.ManagerError!void;
    pub const kvo_mgrEndRequest = fn (*KvoMgrHandle, u8, ?u64) kv_offload_types.ManagerError!u64;
    pub const kvo_mgrAllocTail = fn (*KvoMgrHandle, u8, u8, u32) kv_offload_types.ManagerError!kv_offload_types.SlabId;
    pub const kvo_mgrSealTail = fn (*KvoMgrHandle, kv_offload_types.SlabId) void;
    pub const kvo_mgrReleaseTail = fn (*KvoMgrHandle, kv_offload_types.SlabId) void;
    pub const kvo_mgrRetagTail = fn (*KvoMgrHandle, kv_offload_types.SlabId, u32) void;
    pub const kvo_mgrFetch = fn (*KvoMgrHandle, u8, u8, []const u32, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrFetchSpeculative = fn (*KvoMgrHandle, u8, u8, []const u32, usize, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrFetchPrefill = fn (*KvoMgrHandle, u8, u8, []const u32, []kv_offload_types.SlabId, ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrPrefetch = fn (*KvoMgrHandle, u8, u8, []const u32) kv_offload_types.ManagerError!kv_offload_types.FetchResult;
    pub const kvo_mgrTruncate = fn (*KvoMgrHandle, u8, u32) kv_offload_types.ManagerError!u32;
    pub const kvo_mgrTruncateLayer = fn (*KvoMgrHandle, u8, u8, u32) kv_offload_types.ManagerError!u32;
    pub const kvo_mgrHydrateFrozenLayerFrom = fn (*KvoMgrHandle, u8, u8, u32, u32, []const []const u8) kv_offload_types.ManagerError!u64;
    pub const kvo_mgrHydrateBoundary = fn (*KvoMgrHandle, u8, u8, u32, []u8) kv_offload_types.ManagerError!kv_offload_types.Hydrated;
    pub const kvo_mgrReplaceSealedPageWithTail = fn (*KvoMgrHandle, u8, u32, u8, u32, kv_offload_types.SlabId) kv_offload_types.ManagerError!void;
    pub const kvo_mgrFlushStep = fn (*KvoMgrHandle, bool) kv_offload_types.FlushStatus;
    pub const kvo_mgrFlushAll = fn (*KvoMgrHandle, u64) bool;
    pub const kvo_mgrPoison = fn (*KvoMgrHandle) void;
    pub const kvo_mgrAbort = fn (*KvoMgrHandle) void;
    pub const kvo_mgrStats = fn (*KvoMgrHandle) kv_offload_types.OffloadStats;
    pub const kvo_mgrSetSlotClosing = fn (*KvoMgrHandle, u8, bool) void;
    pub const kvo_hostPredict = fn ([]const u32, u32, []u32) usize;

    // ── kv_disk_writer / kv_disk_fs / PointJob / DiskTier ──
    pub const kdw_fence = fn (*DiskWriterHandle, ?[]const u8) void;
    pub const kdw_drain = fn (*DiskWriterHandle) void;
    pub const kdf_size = fn (*const DiskFsHandle, []const u8) ?u64;
    pub const kdf_loadTensors = fn (*DiskFsHandle, []const u8, mlx.mlx_stream) anyerror!safetensors.Loaded;
    pub const kdf_deleteFile = fn (*DiskFsHandle, []const u8) void;
    pub const kdf_hardLink = fn (*DiskFsHandle, []const u8, []const u8) anyerror!void;
    pub const kdf_mkdirExclusive = fn (*const DiskFsHandle, []const u8) anyerror!void;
    pub const kdf_writeAt = fn (*const DiskFsHandle, []const u8, bool, u64, []const u8, u64) anyerror!void;
    pub const kdf_writeInPlace = fn (*const DiskFsHandle, []const u8, []const u8, write_stats.Kind) anyerror!void;

    pub const kdr_pointJobStep = fn (*PointJobHandle, u64) anyerror!bool;
    pub const kdr_pointJobBytesLeft = fn (*const PointJobHandle) u64;
    pub const kdr_pointJobBytesTotal = fn (*const PointJobHandle) u64;
    pub const kdr_pointJobPos = fn (*const PointJobHandle) u32;
    pub const kdr_pointJobId = fn (*const PointJobHandle) u64;
    pub const kdr_pointJobDeinit = fn (*PointJobHandle) void;

    pub const kdc_initWithOut = fn (*DiskTierHandle, std.mem.Allocator, std.Io, []const u8, []const u8, u64, u32, kv_disk_types.InitOptions) anyerror!void;
    pub const kdc_deinit = fn (*DiskTierHandle) void;
    pub const kdc_enableBackgroundWriter = fn (*DiskTierHandle) void;
    pub const kdc_drainWriter = fn (*DiskTierHandle) void;
    pub const kdc_writeErrors = fn (*DiskTierHandle) u64;
    pub const kdc_claimEntryId = fn (*DiskTierHandle) anyerror!u64;
    pub const kdc_settleHeld = fn (*DiskTierHandle, mlx.mlx_stream) void;
    pub const kdc_writeMeta = fn (*DiskTierHandle, kv_disk_types.IndexEntry) anyerror!void;
    pub const kdc_stagedHostBytes = fn (*DiskTierHandle) u64;
    pub const kdc_startBackgroundSiblingSweep = fn (*DiskTierHandle) void;
    pub const kdc_sweepSiblings = fn (*DiskTierHandle) void;
    pub const kdc_setGrownSpec = fn (*DiskTierHandle, u32, []const u32, u64) anyerror!void;
    pub const kdc_diskBytes = fn (*const DiskTierHandle) u64;
    pub const kdc_budgetBytes = fn (*const DiskTierHandle) u64;
    pub const kdc_invalidateAll = fn (*DiskTierHandle) void;
    pub const kdc_enforceBudget = fn (*DiskTierHandle) void;
    pub const kdc_refreshDiskBudget = fn (*DiskTierHandle) void;
    pub const kdc_flushHeld = fn (*DiskTierHandle, []const u8, mlx.mlx_stream) void;
    pub const kdc_holdsPoint = fn (*const DiskTierHandle, u64, usize) bool;
    pub const kdc_pointFileBytes = fn (*const DiskTierHandle, *const ssm_cache.SSMCheckpoint) u64;
    pub const kdc_appendCommitWith = fn (*DiskTierHandle, CommitParams, mlx.mlx_stream, CommitOpts) anyerror!kv_disk_types.PersistOutcome;
    pub const kdc_bestHybridMatch = fn (*const DiskTierHandle, []const u32, bool, kv_quant.KVQuantConfig, u32, kv_disk_types.MediaLimits) ?kv_disk_types.HybridMatch;
    pub const kdc_fullPrefixEntryIdMedia = fn (*const DiskTierHandle, []const kv_cache.KVCacheEntry, usize, []const u32, bool, kv_quant.KVQuantConfig, kv_disk_types.CommitMedia) ?u64;
    pub const kdc_restoreCheckpointInto = fn (*DiskTierHandle, *kv_cache.KVCache, usize, u32, usize, mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint;
    pub const kdc_restoreCheckpointIntoWithAlt = fn (*DiskTierHandle, *kv_cache.KVCache, usize, u32, usize, ?usize, mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint;
    pub const kdc_beginPoint = fn (*DiskTierHandle, usize, u32, usize, PointSink, mlx.mlx_stream) anyerror!*PointJobHandle;
    pub const kdc_endPoint = fn (*DiskTierHandle, *PointJobHandle, *kv_cache.KVCache, mlx.mlx_stream) anyerror!void;
    pub const kdc_adoptSealedKvp = fn (*DiskTierHandle, u64, ?[]const u8, u64, u64) KvpError!void;
    pub const kdc_dropUnadoptedKvp = fn (*DiskTierHandle, u64) void;
    pub const kdc_openKvpBase = fn (*DiskTierHandle, u64) KvpError!kv_disk_types.KvpBase;
    pub const kdc_closeKvpBase = fn (*DiskTierHandle, *kv_disk_types.KvpBase) void;
    pub const kdc_pinKvpEntry = fn (*DiskTierHandle, u64) KvpError!void;
    pub const kdc_unpinKvpEntry = fn (*DiskTierHandle, u64) void;
    pub const kdc_writeSegments = fn (*DiskTierHandle, []const u8, u8, *std.ArrayList(NamedTensor), u32, kv_disk_types.GrowthAbiFn, u32, kv_disk_types.SegPrev, write_stats.Kind, mlx.mlx_stream) anyerror!kv_disk_types.SegResult;
    pub const kdc_linkSegFile = fn (*DiskTierHandle, u64, u64, u8, u32) bool;
    pub const kdc_deleteSegFiles = fn (*DiskTierHandle, []const u8, u8, usize, usize) void;
    pub const kdc_saveNamed = fn (*DiskTierHandle, []u8, []NamedTensor, []const safetensors.MetaPair, write_stats.Kind, mlx.mlx_stream) anyerror!u64;
    pub const kdc_joinSegments = fn (*DiskTierHandle, *const safetensors.Loaded, u64, u8, usize, kv_disk_types.GrowthAbiFn, u32, mlx.mlx_stream) ?safetensors.Loaded;
    pub const kdc_chunkLanded = fn (*DiskTierHandle, []const u8, u64) bool;
    pub const kdc_restoreIntoHybrid = fn (*DiskTierHandle, *kv_cache.KVCache, []ssm_cache.SSMCacheEntry, usize, u32, mlx.mlx_stream) anyerror!u32;

    // ── HotPrefixCache ──
    pub const hc_deinit = fn (*HotPrefixCacheHandle) void;
    pub const hc_clearRamEntries = fn (*HotPrefixCacheHandle, []const u8) void;
    pub const hc_detachDiskOut = fn (*HotPrefixCacheHandle, *DiskTierHandle) bool;
    pub const hc_invalidateAll = fn (*HotPrefixCacheHandle, []const u8) void;
    pub const hc_clearDisk = fn (*HotPrefixCacheHandle) void;
    pub const hc_takeCommitMeta = fn (*HotPrefixCacheHandle) prefix_cache_types.CommitMeta;
    pub const hc_poisonUnreadable = fn (*DiskTierHandle, usize, []const u8, u64) void;
    pub const hc_lookupImpl = fn (*HotPrefixCacheHandle, *kv_cache.KVCache, *usize, prefix_cache_types.Recurrent, mlx.mlx_stream, []const u32, bool, u64, ?usize, []const prefix_cache_types.MediaSpan, ?prefix_cache_types.SpecTarget, ?usize, bool, []const u64, prefix_cache_types.DiskArm) anyerror!prefix_cache_types.LookupResult;
    pub const hc_restoreEntry = fn (*const HotPrefixCacheHandle, []const u32, prefix_cache_types.RestoreKey) prefix_cache_types.RestoreMatch;
    pub const hc_reclaimableBytes = fn (*const HotPrefixCacheHandle) u64;
    pub const hc_digestsAlloc = fn (*const HotPrefixCacheHandle, std.mem.Allocator) anyerror![]prefix_cache_types.EntryDigest;
    pub const hc_recordsStamp = fn (*const HotPrefixCacheHandle) u64;
    pub const hc_respelledPromptWithMedia = fn (*const HotPrefixCacheHandle, std.mem.Allocator, []const u32, bool, kv_quant.KVQuantConfig, prefix_cache_types.MediaRule, AbiSpeller) anyerror!?prefix_cache_types.RespelledPrompt;
    pub const hc_checkoutRestored = fn (*HotPrefixCacheHandle, usize, bool, []const u64) bool;
    pub const hc_donateCheckout = fn (*HotPrefixCacheHandle, usize) void;
    pub const hc_donatedBytes = fn (*const HotPrefixCacheHandle, usize) u64;
    pub const hc_releaseCheckout = fn (*HotPrefixCacheHandle, usize, []const u8) void;
    pub const hc_releaseCheckoutMoved = fn (*HotPrefixCacheHandle, usize, []const u8) bool;
    pub const hc_retainNewEntry = fn (*HotPrefixCacheHandle, prefix_cache_types.Entry) anyerror!bool;
    pub const hc_setBudget = fn (*HotPrefixCacheHandle, u64) void;
    pub const hc_setMaxEntries = fn (*HotPrefixCacheHandle, u32) void;
    pub const hc_releaseSessions = fn (*HotPrefixCacheHandle, u64, []const u32, bool, kv_disk_types.MediaLimits, ?kv_quant.KVQuantConfig, []const u64, []const u8) u64;
    pub const hc_dropLastRestored = fn (*HotPrefixCacheHandle) bool;
    pub const hc_dropQsaGapEntry = fn (?*HotPrefixCacheHandle) bool;
    pub const hc_evictOldestForTokensDeferringSpill = fn (*HotPrefixCacheHandle, u64, []const u64) u64;
    pub const hc_evictAtNoSpill = fn (*HotPrefixCacheHandle, usize, []const u8) void;
    pub const hc_beginCheckout = fn (*prefix_cache_types.Entry, usize, prefix_cache_types.Checkout.Kind) void;
    pub const hc_sheddableCheckpointBytes = fn (*const prefix_cache_types.Entry) u64;
    pub const hc_flushDeferredEvicts = fn (*HotPrefixCacheHandle, mlx.mlx_stream) void;
    pub const hc_evictLruToAdmitProtecting = fn (*HotPrefixCacheHandle, u64, ?*anyopaque, *const fn (?*anyopaque) callconv(.c) bool, []const u64) prefix_cache_types.EvictionReport;
    pub const hc_commitWithRing = fn (*HotPrefixCacheHandle, *const kv_cache.KVCache, []const u32, bool, u64, u64, ?usize, ?[]ssm_cache.SSMCheckpoint, ?prefix_cache_types.SpecCommit, usize, prefix_cache_types.SlotRingCps) anyerror!prefix_cache_types.CommitStatus;
    pub const hc_spillIdleEntries = fn (*HotPrefixCacheHandle, mlx.mlx_stream) void;
    pub const hc_writeThroughHybrid = fn (*HotPrefixCacheHandle, []const kv_cache.KVCacheEntry, kv_quant.KVQuantConfig, []const u32, bool, prefix_cache_types.MediaStamp, ?kv_disk_types.RestoredRows, []ssm_cache.SSMCheckpoint, []const ssm_cache.SSMCacheEntry, u64, mlx.mlx_stream) void;
    pub const hc_flushPendingDisk = fn (*HotPrefixCacheHandle, mlx.mlx_stream) void;
    pub const hc_flushDirtyEntries = fn (*HotPrefixCacheHandle, mlx.mlx_stream, []const u8) void;
};

pub inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_kv_cache_io_" ++ name, @field(Sigs, name), args);
}
