//! Lightweight layout-verified client facade for `src/kv_disk_cache.zig` (`kv_cache_io.o`).
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const safetensors = @import("safetensors.zig");
const write_stats = @import("disk_write_stats.zig");
const prefix_policy = @import("prefix_policy.zig");
const prefix_vtable = @import("arch/prefix_vtable.zig");
const kv_disk_types = @import("kv_disk_types.zig");
const kv_cells = @import("kv_cache_io_cells.zig");
const prefix_store_client = @import("prefix_store_client.zig");
const disk_placement_client = @import("disk_placement_client.zig");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");
const SelfMod = @This();

pub const MIN_DISK_ADVANTAGE_TOKENS = kv_disk_types.MIN_DISK_ADVANTAGE_TOKENS;
pub const MIN_PERSIST_TOKENS = kv_disk_types.MIN_PERSIST_TOKENS;
pub const DEFAULT_CHUNK_TOKENS = kv_disk_types.DEFAULT_CHUNK_TOKENS;
pub const DECLINE_SPILL_FLUSH_FLOOR = kv_disk_types.DECLINE_SPILL_FLUSH_FLOOR;
pub const POINT_GRID = kv_disk_types.POINT_GRID;
pub const SSM_DISK_MAX_PER_ENTRY = kv_disk_types.SSM_DISK_MAX_PER_ENTRY;
pub const SIDE_SEG_SPAN = kv_disk_types.SIDE_SEG_SPAN;
pub const SideSeg = kv_disk_types.SideSeg;
pub const SSM_DISK_MAX_PER_ENTRY_LEGACY = kv_disk_types.SSM_DISK_MAX_PER_ENTRY_LEGACY;
pub const RING_DISK_MAX_PER_ENTRY = kv_disk_types.RING_DISK_MAX_PER_ENTRY;
pub const GrownSpec = kv_disk_types.GrownSpec;
pub const IndexEntry = kv_disk_types.IndexEntry;
pub const HELD_POINTS_PER_REQUEST = kv_disk_types.HELD_POINTS_PER_REQUEST;
pub const HeldPoint = kv_disk_types.HeldPoint;
pub const PointKey = kv_disk_types.PointKey;
pub const RingFile = kv_disk_types.RingFile;
pub const RingMatch = kv_disk_types.RingMatch;
pub const SpecMeta = kv_disk_types.SpecMeta;
pub const SpecHeadMeta = kv_disk_types.SpecHeadMeta;
pub const PersistOutcome = kv_disk_types.PersistOutcome;
pub const MediaLimits = kv_disk_types.MediaLimits;
pub const RestoredRows = kv_disk_types.RestoredRows;
pub const Match = kv_disk_types.Match;
pub const HybridMatch = kv_disk_types.HybridMatch;
pub const FILE_OVERHEAD_BYTES = kv_disk_types.FILE_OVERHEAD_BYTES;
pub const TENSOR_OVERHEAD_BYTES = kv_disk_types.TENSOR_OVERHEAD_BYTES;
pub const mib = kv_disk_types.mib;
pub const clampAdd = kv_disk_types.clampAdd;
pub const commonPrefixLen = kv_disk_types.commonPrefixLen;
pub const Growth = kv_disk_types.Growth;
pub const SegPrev = kv_disk_types.SegPrev;
pub const SegResult = kv_disk_types.SegResult;
pub const ChunkDonor = kv_disk_types.ChunkDonor;
pub const QsaHistoryResult = kv_disk_types.QsaHistoryResult;
pub const EntryPath = kv_disk_types.EntryPath;
pub const KvpPins = kv_disk_types.KvpPins;
pub const KvpBase = kv_disk_types.KvpBase;
pub const KvpError = kv_call.KvpError;
pub const RowMap = kv_disk_types.RowMap;
pub const MetaPair = safetensors.MetaPair;
pub const NamedTensor = if (split.call_kv_cache_io_extern) kv_call.NamedTensor else @import("module_root").kv_cache_io_backend.kv_disk_persist.NamedTensor;
pub const RingCommit = if (split.call_kv_cache_io_extern) kv_call.RingCommit else @import("module_root").kv_cache_io_backend.kv_disk_persist.RingCommit;
pub const SpecCommit = if (split.call_kv_cache_io_extern) kv_call.SpecCommit else @import("module_root").kv_cache_io_backend.kv_disk_persist.SpecCommit;
pub const CommitParams = if (split.call_kv_cache_io_extern) kv_call.CommitParams else @import("module_root").kv_cache_io_backend.kv_disk_persist.CommitParams;
pub const CommitOpts = if (split.call_kv_cache_io_extern) kv_call.CommitOpts else @import("module_root").kv_cache_io_backend.kv_disk_persist.CommitOpts;
pub const CommitMedia = kv_disk_types.CommitMedia;
pub const PointSink = if (split.call_kv_cache_io_extern) kv_call.PointSink else @import("module_root").kv_cache_io_backend.kv_disk_restore.PointSink;

pub const Reading = struct {
    s: mlx.mlx_stream,
    owned_stream: bool,
    wide: ?@TypeOf(mlx.engine.widePhase()),
    scope: mlx.engine.Scope,

    pub fn end(r: Reading) void {
        if (r.wide) |w| w.end();
        r.scope.end();
        if (r.owned_stream) _ = mlx.mlx_stream_free(r.s);
    }
};

pub fn reading(arrays_on: ?mlx.mlx_stream) Reading {
    const s = arrays_on orelse mlx.engine.stream();
    const wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    return .{ .s = s, .owned_stream = false, .wide = wide, .scope = mlx.engine.enter(s) };
}

pub const SharedState = kv_cells.KvDiskCacheSharedState;
pub const state_cell = kv_cells.kv_disk_cache_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}
pub fn chunkShareEnabled() bool {
    return shared().chunk_share_override orelse true;
}

inline fn localCache() type {
    return @import("module_root").kv_cache_io_backend.kv_disk_cache;
}
inline fn localFs() type {
    return @import("module_root").kv_cache_io_backend.kv_disk_fs;
}
inline fn localPersist() type {
    return @import("module_root").kv_cache_io_backend.kv_disk_persist;
}

pub const WriterOpaqueClient = opaque {
    pub fn fence(self: *WriterOpaqueClient, path_prefix: ?[]const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdw_fence", .{ @as(*kv_call.DiskWriterHandle, @ptrCast(self)), path_prefix });
        const impl: *@import("module_root").kv_cache_io_backend.kv_disk_writer.Writer = @ptrCast(@alignCast(self));
        impl.fence(path_prefix);
    }
    pub fn drain(self: *WriterOpaqueClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdw_drain", .{@as(*kv_call.DiskWriterHandle, @ptrCast(self))});
        const impl: *@import("module_root").kv_cache_io_backend.kv_disk_writer.Writer = @ptrCast(@alignCast(self));
        impl.drain();
    }
    pub fn permitBytesPtr(self: *WriterOpaqueClient) *u64 {
        comptime std.debug.assert(@import("build_options").test_seams);
        if (comptime split.call_kv_cache_io_extern) {
            const f = @extern(*const fn (*kv_call.DiskWriterHandle) callconv(.c) *u64, .{ .name = "sushi_kv_cache_io_test_kdw_permit_bytes_ptr" });
            return f(@ptrCast(self));
        }
        const impl: *@import("module_root").kv_cache_io_backend.kv_disk_writer.Writer = @ptrCast(@alignCast(self));
        return &impl.permit_bytes;
    }
};
pub const WriterOpaque = if (split.call_kv_cache_io_extern) WriterOpaqueClient else @import("module_root").kv_cache_io_backend.kv_disk_writer.Writer;

pub const FsClient = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    own_root: bool = false,
    borrowed: bool = false,
    vfs: *prefix_store_client.StoreClient,
    stats: ?*write_stats.Stats = null,
    land: ?*std.Io.Mutex = null,

    pub fn size(self: *const FsClient, path: []const u8) ?u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_size", .{ @as(*const kv_call.DiskFsHandle, @ptrCast(self)), path });
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        return impl.size(path);
    }

    pub fn loadTensors(self: *FsClient, path: []const u8, s: mlx.mlx_stream) anyerror!safetensors.Loaded {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_loadTensors", .{ @as(*kv_call.DiskFsHandle, @ptrCast(self)), path, s });
        const impl: *localFs().Fs = @ptrCast(@alignCast(self));
        return impl.loadTensors(path, s);
    }

    pub fn deleteFile(self: *FsClient, path: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_deleteFile", .{ @as(*kv_call.DiskFsHandle, @ptrCast(self)), path });
        const impl: *localFs().Fs = @ptrCast(@alignCast(self));
        impl.deleteFile(path);
    }

    pub fn hardLink(self: *FsClient, old_path: []const u8, new_path: []const u8) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_hardLink", .{ @as(*kv_call.DiskFsHandle, @ptrCast(self)), old_path, new_path });
        const impl: *localFs().Fs = @ptrCast(@alignCast(self));
        return impl.hardLink(old_path, new_path);
    }

    pub fn mkdirExclusive(self: *const FsClient, dir: []const u8) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_mkdirExclusive", .{ @as(*const kv_call.DiskFsHandle, @ptrCast(self)), dir });
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        return impl.mkdirExclusive(dir);
    }

    pub fn writeAt(self: *const FsClient, path: []const u8, truncate: bool, off: u64, bytes: []const u8, len: u64) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_writeAt", .{ @as(*const kv_call.DiskFsHandle, @ptrCast(self)), path, truncate, off, bytes, len });
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        return impl.writeAt(path, truncate, off, bytes, len);
    }

    pub fn writeInPlace(self: *const FsClient, path: []const u8, bytes: []const u8, kind: write_stats.Kind) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdf_writeInPlace", .{ @as(*const kv_call.DiskFsHandle, @ptrCast(self)), path, bytes, kind });
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        return impl.writeInPlace(path, bytes, kind);
    }

    pub fn testClearVerified(self: *const FsClient) void {
        comptime std.debug.assert(@import("build_options").test_seams);
        if (comptime split.call_kv_cache_io_extern) {
            const f = @extern(*const fn (*const kv_call.DiskFsHandle) callconv(.c) void, .{ .name = "sushi_kv_cache_io_test_kdf_clear_verified" });
            f(@ptrCast(self));
            return;
        }
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        localFs().testClearVerified(impl);
    }

    pub fn testFlipLastTensorByte(self: *const FsClient, path: []const u8) !void {
        comptime std.debug.assert(@import("build_options").test_seams);
        if (comptime split.call_kv_cache_io_extern) {
            const f = @extern(*const fn (*const kv_call.DiskFsHandle, [*]const u8, usize) callconv(.c) bool, .{ .name = "sushi_kv_cache_io_test_kdf_flip_last_tensor_byte" });
            if (!f(@ptrCast(self), path.ptr, path.len)) return error.FileNotFound;
            return;
        }
        const impl: *const localFs().Fs = @ptrCast(@alignCast(self));
        return localFs().testFlipLastTensorByte(impl, path);
    }
};
pub const Fs = if (split.call_kv_cache_io_extern) FsClient else @import("module_root").kv_cache_io_backend.kv_disk_fs.Fs;

pub const fs_test = struct {
    pub const Fs = SelfMod.Fs;
    pub fn testRead(io: std.Io, path: []const u8, max_bytes: usize) ?[]u8 {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testRead(io, path, max_bytes);
    }
    pub fn testDelete(io: std.Io, path: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        localFs().testDelete(io, path);
    }
    pub fn testWriteAt(io: std.Io, base: []const u8, sub: []const u8, bytes: []const u8) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testWriteAt(io, base, sub, bytes);
    }
    pub fn testStat(io: std.Io, path: []const u8) ?@import("module_root").kv_cache_io_backend.kv_disk_fs.Stat {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testStat(io, path);
    }
    pub fn testStatAt(io: std.Io, base: []const u8, sub: []const u8) ?@import("module_root").kv_cache_io_backend.kv_disk_fs.Stat {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testStatAt(io, base, sub);
    }
    pub fn testSize(io: std.Io, path: []const u8) ?u64 {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testSize(io, path);
    }
    pub fn testList(io: std.Io, dir_abs: []const u8) anyerror![]@import("module_root").kv_cache_io_backend.kv_disk_fs.DirEntry {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testList(io, dir_abs);
    }
    pub fn testMkdirAt(io: std.Io, base: []const u8, sub: []const u8) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) unreachable;
        return localFs().testMkdirAt(io, base, sub);
    }
};

pub const PointJobClient = opaque {
    pub fn step(self: *PointJobClient, max_bytes: u64) anyerror!bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobStep", .{ @as(*kv_call.PointJobHandle, @ptrCast(self)), max_bytes });
        const impl: *localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        return impl.step(max_bytes);
    }
    pub fn bytesLeft(self: *const PointJobClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobBytesLeft", .{@as(*const kv_call.PointJobHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        return impl.bytesLeft();
    }
    pub fn bytesTotal(self: *const PointJobClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobBytesTotal", .{@as(*const kv_call.PointJobHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        return impl.bytes;
    }
    pub fn pointPos(self: *const PointJobClient) u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobPos", .{@as(*const kv_call.PointJobHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        return impl.pos;
    }
    pub fn entryId(self: *const PointJobClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobId", .{@as(*const kv_call.PointJobHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        return impl.id;
    }
    pub fn deinit(self: *PointJobClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdr_pointJobDeinit", .{@as(*kv_call.PointJobHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier.PointJob = @ptrCast(@alignCast(self));
        impl.deinit();
    }
};
pub const PointJob = if (split.call_kv_cache_io_extern) PointJobClient else @import("module_root").kv_cache_io_backend.kv_disk_cache.DiskTier.PointJob;

pub const DiskTier = if (split.call_kv_cache_io_extern) DiskTierClient else @import("module_root").kv_cache_io_backend.kv_disk_cache.DiskTier;

pub const DiskTierClient = struct {
    pub inline fn toOpaque(self: *DiskTierClient) *kv_disk_types.DiskTierOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *kv_disk_types.DiskTierOpaque) *DiskTierClient {
        return @ptrCast(@alignCast(p));
    }

    allocator: std.mem.Allocator,
    io: std.Io,
    arrays_on: ?mlx.mlx_stream = null,
    qsa_history_required: bool = false,
    root: []u8,
    max_bytes: u64,
    chunk_tokens: u32,
    max_flush_bytes: u64 = 512 * 1024 * 1024,
    ssd_first: bool = false,
    cp_thin: ssm_cache.ThinPolicy = .oldest,
    ssm_max_per_entry: usize = SSM_DISK_MAX_PER_ENTRY_LEGACY,
    grown: ?GrownSpec = null,
    points_hold_state: bool = false,
    kvp_required: bool = false,
    ssm_budget: u64 = 0,
    ssm_budget_drops: usize = 0,
    point_bytes_written: u64 = 0,
    hold_stride: u32 = 0,
    last_point_held: bool = false,
    restoring: ?PointKey = null,
    budget_deferred: bool = false,
    held: std.ArrayList(HeldPoint) = .empty,
    held_bytes: u64 = 0,
    held_cap: u64 = 0,
    held_slack: u64 = 0,
    held_cap_for_test: ?u64 = null,
    fail_held_flush_for_test: bool = false,
    seg_span: u32 = SIDE_SEG_SPAN,
    last_persist_bytes: u64 = 0,
    rows_base: u32 = std.math.maxInt(u32),
    landed: u32 = 0,
    stats: *write_stats.Stats,
    writer: ?*WriterOpaqueClient = null,
    writer_permit_bytes: u64 = prefix_policy.DEFAULT_WRITER_PERMIT_BYTES,
    operator_cap: u64 = 0,
    space_probe: prefix_policy.SpaceProbeFn = disk_placement_client.volumeSpace,
    budget_probe_ms: ?i64 = null,
    budget_probe_cap: u64 = 0,
    budget_probe_fn: ?prefix_policy.SpaceProbeFn = null,
    store_declined: bool = false,
    base_dir: ?[]u8 = null,
    sibling_sweep_thread: ?std.Thread = null,
    entries: std.ArrayList(IndexEntry),
    next_id: u64,
    total_bytes: u64,
    kvp_live_bytes: u64 = 0,
    kvp_pins: KvpPins = .{},
    counter: u64,
    chunks_loaded_last: u32 = 0,
    last_store_id: ?u64 = null,
    root_lock: ?std.Io.File = null,
    private_root: bool = false,
    fs: FsClient,

    pub const InitOptions = kv_disk_types.InitOptions;
    pub const ChunkDonor = kv_disk_types.ChunkDonor;
    pub const MetaPair = safetensors.MetaPair;
    pub const NamedTensor = kv_call.NamedTensor;
    pub const QsaHistoryResult = kv_disk_types.QsaHistoryResult;
    pub const Growth = kv_disk_types.Growth;
    pub const SegPrev = kv_disk_types.SegPrev;
    pub const SegResult = kv_disk_types.SegResult;
    pub const CommitParams = kv_call.CommitParams;
    pub const CommitOpts = kv_call.CommitOpts;
    pub const CommitMedia = kv_disk_types.CommitMedia;
    pub const PointSink = kv_call.PointSink;
    pub const PointJob = SelfMod.PointJobClient;
    pub const Reading = SelfMod.Reading;
    pub const KvpBase = kv_disk_types.KvpBase;
    pub const KvpError = kv_call.KvpError;

    pub const linkInheritedQsa = prefix_vtable.disk.linkInheritedQsa;
    pub const loadQsaHistoryFile = prefix_vtable.disk.loadQsaHistoryFile;
    pub const newestQsaCheckpoint = prefix_vtable.disk.newestQsaCheckpoint;
    pub const persistQsaHistory = prefix_vtable.disk.persistQsaHistory;
    pub const qsaHistoryRowsOf = prefix_vtable.disk.qsaHistoryRowsOf;
    pub const writeQsaHistoryFile = prefix_vtable.disk.writeQsaHistoryFile;

    pub fn init(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, fingerprint: []const u8, max_bytes: u64, chunk_tokens: u32) anyerror!DiskTierClient {
        return initWith(allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, .{});
    }

    pub fn initWith(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, fingerprint: []const u8, max_bytes: u64, chunk_tokens: u32, opts: InitOptions) anyerror!DiskTierClient {
        if (comptime split.call_kv_cache_io_extern) {
            var out: DiskTierClient = undefined;
            try kv_call.call("kdc_initWithOut", .{ @as(*kv_call.DiskTierHandle, @ptrCast(&out)), allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, opts });
            return out;
        }
        const raw = try localCache().DiskTier.initWith(allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, opts);
        return bitReinterpret(DiskTierClient, raw);
    }

    pub fn deinit(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_deinit", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.deinit();
    }

    pub fn enableBackgroundWriter(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_enableBackgroundWriter", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.enableBackgroundWriter();
    }

    pub fn drainWriter(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_drainWriter", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.drainWriter();
    }

    pub fn stagedHostBytes(self: *DiskTierClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_stagedHostBytes", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.stagedHostBytes();
    }

    pub fn startBackgroundSiblingSweep(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_startBackgroundSiblingSweep", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.startBackgroundSiblingSweep();
    }

    pub fn writeErrors(self: *DiskTierClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_writeErrors", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.writeErrors();
    }

    pub fn claimEntryId(self: *DiskTierClient) anyerror!u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_claimEntryId", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.claimEntryId();
    }

    pub fn settleHeld(self: *DiskTierClient, s: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_settleHeld", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.settleHeld(s);
    }

    pub fn writeMeta(self: *DiskTierClient, e: IndexEntry) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_writeMeta", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), e });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.writeMeta(e);
    }

    pub fn joinSiblingSweep(self: *DiskTierClient) void {
        if (self.sibling_sweep_thread) |t| {
            t.join();
            self.sibling_sweep_thread = null;
        }
    }

    pub fn sweepSiblings(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_sweepSiblings", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.sweepSiblings();
    }

    pub fn setGrownSpec(self: *DiskTierClient, span: u32, divs: []const u32, row_bytes: u64) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_setGrownSpec", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), span, divs, row_bytes });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.setGrownSpec(span, divs, row_bytes);
    }

    pub fn entryCount(self: *const DiskTierClient) usize {
        return self.entries.items.len;
    }

    pub fn entryPoisoned(self: *const DiskTierClient, id: u64) bool {
        for (self.entries.items) |e| if (e.id == id) return e.poisoned;
        return false;
    }

    pub fn isKvpPinned(self: *DiskTierClient, id: u64) bool {
        return self.kvp_pins.count(id) > 0;
    }

    pub fn bump(self: *DiskTierClient) u64 {
        self.counter += 1;
        return self.counter;
    }

    pub fn heldIndex(self: *const DiskTierClient, id: u64, pos: u32) ?usize {
        for (self.held.items, 0..) |h, i| if (h.id == id and h.pos == pos) return i;
        return null;
    }

    pub fn diskBytes(self: *const DiskTierClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_diskBytes", .{@as(*const kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.diskBytes();
    }

    pub fn budgetBytes(self: *const DiskTierClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_budgetBytes", .{@as(*const kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.budgetBytes();
    }

    pub fn invalidateAll(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_invalidateAll", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.invalidateAll();
    }

    pub fn enforceBudget(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_enforceBudget", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.enforceBudget();
    }

    pub fn refreshDiskBudget(self: *DiskTierClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_refreshDiskBudget", .{@as(*kv_call.DiskTierHandle, @ptrCast(self))});
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.refreshDiskBudget();
    }

    pub fn flushHeld(self: *DiskTierClient, why: []const u8, s: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_flushHeld", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), why, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.flushHeld(why, s);
    }

    pub fn holdsPoint(self: *const DiskTierClient, id: u64, pos: usize) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_holdsPoint", .{ @as(*const kv_call.DiskTierHandle, @ptrCast(self)), id, pos });
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.holdsPoint(id, pos);
    }

    pub fn pointFileBytes(self: *const DiskTierClient, cp: *const ssm_cache.SSMCheckpoint) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_pointFileBytes", .{ @as(*const kv_call.DiskTierHandle, @ptrCast(self)), cp });
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.pointFileBytes(cp);
    }

    pub fn appendCommit(self: *DiskTierClient, kv_entries: []const kv_cache.KVCacheEntry, step: usize, config: kv_quant.KVQuantConfig, tokens: []const u32, has_tools: bool, ssm_checkpoints: ?[]const ssm_cache.SSMCheckpoint, s: mlx.mlx_stream) anyerror!PersistOutcome {
        return self.appendCommitWith(.{
            .kv_entries = kv_entries,
            .step = step,
            .config = config,
            .tokens = tokens,
            .has_tools = has_tools,
            .ssm_checkpoints = ssm_checkpoints,
        }, s, .{});
    }

    pub fn appendCommitWith(self: *DiskTierClient, p: kv_call.CommitParams, s: mlx.mlx_stream, opts: kv_call.CommitOpts) anyerror!PersistOutcome {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_appendCommitWith", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), p, s, opts });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.appendCommitWith(bitReinterpret(localPersist().CommitParams, p), s, .{ .whole = opts.whole, .flush_bound = opts.flush_bound });
    }

    pub fn bestHybridMatch(self: *const DiskTierClient, prompt_ids: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, limit: u32, media: MediaLimits) ?HybridMatch {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_bestHybridMatch", .{ @as(*const kv_call.DiskTierHandle, @ptrCast(self)), prompt_ids, has_tools, quant, limit, media });
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.bestHybridMatch(prompt_ids, has_tools, quant, limit, media);
    }

    pub fn fullPrefixEntryIdMedia(self: *const DiskTierClient, kv_entries: []const kv_cache.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, media: kv_disk_types.CommitMedia) ?u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_fullPrefixEntryIdMedia", .{ @as(*const kv_call.DiskTierHandle, @ptrCast(self)), kv_entries, step, tokens, has_tools, quant, media });
        const impl: *const localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.fullPrefixEntryIdMedia(kv_entries, step, tokens, has_tools, quant, media);
    }

    pub fn restoreCheckpointInto(self: *DiskTierClient, cache: *kv_cache.KVCache, idx: usize, cp_pos: u32, n_layers: usize, s: mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_restoreCheckpointInto", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), cache, idx, cp_pos, n_layers, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.restoreCheckpointInto(cache, idx, cp_pos, n_layers, s);
    }

    pub fn restoreCheckpointIntoWithAlt(self: *DiskTierClient, cache: *kv_cache.KVCache, idx: usize, cp_pos: u32, n_layers: usize, alt_n_layers: ?usize, s: mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_restoreCheckpointIntoWithAlt", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), cache, idx, cp_pos, n_layers, alt_n_layers, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.restoreCheckpointIntoWithAlt(cache, idx, cp_pos, n_layers, alt_n_layers, s);
    }

    pub fn beginPoint(self: *DiskTierClient, idx: usize, cp_pos: u32, n_layers: usize, sink: kv_call.PointSink, s: mlx.mlx_stream) anyerror!*SelfMod.PointJobClient {
        if (comptime split.call_kv_cache_io_extern) return @ptrCast(try kv_call.call("kdc_beginPoint", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), idx, cp_pos, n_layers, sink, s }));
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return @ptrCast(try impl.beginPoint(idx, cp_pos, n_layers, .{
            .ctx = sink.ctx,
            .dest = sink.dest,
            .aux_dest = sink.aux_dest,
            .alt_n_layers = sink.alt_n_layers,
            .on_meta = sink.on_meta,
        }, s));
    }

    pub fn endPoint(self: *DiskTierClient, job: *SelfMod.PointJobClient, cache: *kv_cache.KVCache, s: mlx.mlx_stream) anyerror!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_endPoint", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), @as(*kv_call.PointJobHandle, @ptrCast(job)), cache, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.endPoint(@ptrCast(@alignCast(job)), cache, s);
    }

    pub fn kvpDirPath(self: *const DiskTierClient, buf: *[std.fs.max_path_bytes]u8) error{NameTooLong}![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/kvp", .{self.root}) catch error.NameTooLong;
    }

    pub fn adoptSealedKvp(self: *DiskTierClient, entry_id: u64, live_kvp_name: ?[]const u8, kvi_bytes: u64, kvp_bytes: u64) kv_call.KvpError!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_adoptSealedKvp", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), entry_id, live_kvp_name, kvi_bytes, kvp_bytes });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.adoptSealedKvp(entry_id, live_kvp_name, kvi_bytes, kvp_bytes);
    }

    pub fn dropUnadoptedKvp(self: *DiskTierClient, entry_id: u64) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_dropUnadoptedKvp", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), entry_id });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.dropUnadoptedKvp(entry_id);
    }

    pub fn openKvpBase(self: *DiskTierClient, entry_id: u64) kv_call.KvpError!kv_disk_types.KvpBase {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_openKvpBase", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), entry_id });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.openKvpBase(entry_id);
    }

    pub fn closeKvpBase(self: *DiskTierClient, base: *kv_disk_types.KvpBase) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_closeKvpBase", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), base });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.closeKvpBase(base);
    }

    pub fn pinKvpEntry(self: *DiskTierClient, id: u64) kv_call.KvpError!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_pinKvpEntry", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), id });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.pinKvpEntry(id);
    }

    pub fn unpinKvpEntry(self: *DiskTierClient, id: u64) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_unpinKvpEntry", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), id });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.unpinKvpEntry(id);
    }

    pub fn kvpAnyPinned(self: *DiskTierClient) bool {
        return self.kvp_pins.any();
    }

    pub fn reading(self: *const DiskTierClient) SelfMod.Reading {
        return SelfMod.reading(self.arrays_on);
    }

    pub fn freeNamed(self: *DiskTierClient, list: *std.ArrayList(kv_call.NamedTensor)) void {
        for (list.items) |*item| {
            self.allocator.free(item.key);
            if (item.arr.ctx != null) _ = mlx.mlx_array_free(item.arr);
        }
        list.deinit(self.allocator);
    }

    pub fn writeSegments(self: *DiskTierClient, dir_abs: []const u8, letter: u8, list: *std.ArrayList(kv_call.NamedTensor), rows: u32, growthOf: kv_disk_types.GrowthAbiFn, ratio: u32, prev: kv_disk_types.SegPrev, kind: write_stats.Kind, s: mlx.mlx_stream) anyerror!kv_disk_types.SegResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_writeSegments", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), dir_abs, letter, list, rows, growthOf, ratio, prev, kind, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.writeSegments(dir_abs, letter, @ptrCast(list), rows, growthOf, ratio, prev, kind, s);
    }

    pub fn linkSegFile(self: *DiskTierClient, from: u64, to: u64, letter: u8, j: u32) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_linkSegFile", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), from, to, letter, j });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.linkSegFile(from, to, letter, j);
    }

    pub fn deleteSegFiles(self: *DiskTierClient, dir_abs: []const u8, letter: u8, from: usize, to: usize) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_deleteSegFiles", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), dir_abs, letter, from, to });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.deleteSegFiles(dir_abs, letter, from, to);
    }

    pub fn saveNamed(self: *DiskTierClient, path: []u8, list: []kv_call.NamedTensor, meta: []const safetensors.MetaPair, kind: write_stats.Kind, s: mlx.mlx_stream) anyerror!u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_saveNamed", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), path, list, meta, kind, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.saveNamed(path, @ptrCast(list), meta, kind, s);
    }

    pub fn joinSegments(self: *DiskTierClient, tail: *const safetensors.Loaded, id: u64, letter: u8, n: usize, growthOf: kv_disk_types.GrowthAbiFn, ratio: u32, cpu: mlx.mlx_stream) ?safetensors.Loaded {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_joinSegments", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), tail, id, letter, n, growthOf, ratio, cpu });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.joinSegments(tail, id, letter, n, growthOf, ratio, cpu);
    }

    pub fn chunkLanded(self: *DiskTierClient, abs_path: []const u8, want_size: u64) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_chunkLanded", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), abs_path, want_size });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.chunkLanded(abs_path, want_size);
    }

    pub fn restoreIntoHybrid(self: *DiskTierClient, cache: *kv_cache.KVCache, ssm_entries: []ssm_cache.SSMCacheEntry, idx: usize, cp_pos: u32, s: mlx.mlx_stream) anyerror!u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kdc_restoreIntoHybrid", .{ @as(*kv_call.DiskTierHandle, @ptrCast(self)), cache, ssm_entries, idx, cp_pos, s });
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        return impl.restoreIntoHybrid(cache, ssm_entries, idx, cp_pos, s);
    }

    pub fn armTestSpace(self: *DiskTierClient, free_bytes: u64, total_bytes: u64) void {
        if (comptime split.call_kv_cache_io_extern) {
            const f = @extern(*const fn (*kv_call.DiskTierHandle, u64, u64) callconv(.c) void, .{ .name = "sushi_kv_cache_io_test_kdc_arm_test_space" });
            f(@ptrCast(self), free_bytes, total_bytes);
            return;
        }
        const impl: *localCache().DiskTier = @ptrCast(@alignCast(self));
        impl.armTestSpace(free_bytes, total_bytes);
    }
};

pub inline fn bitReinterpret(comptime Dst: type, src: anytype) Dst {
    comptime assertIdenticalLayout(@TypeOf(src), Dst);
    var out: Dst = undefined;
    @memcpy(std.mem.asBytes(&out), std.mem.asBytes(&src));
    return out;
}

pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    @setEvalBranchQuota(10_000);
    if (@typeInfo(A) != .@"struct" or @typeInfo(B) != .@"struct") {
        @compileError("kv_cache_io ABI non-struct type: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) {
        @compileError("kv_cache_io ABI layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.layout != bi.layout or ai.is_tuple != bi.is_tuple) {
        @compileError("kv_cache_io ABI struct layout/tuple mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    if (ai.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or ai.backing_integer != bi.backing_integer)) {
        @compileError("kv_cache_io ABI packed layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    if (ai.field_names.len != bi.field_names.len) {
        @compileError("kv_cache_io ABI field count mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
    const root_seen = [_][2]type{.{ A, B }};
    inline for (ai.field_names, ai.field_types, ai.field_attrs, bi.field_names, bi.field_types, bi.field_attrs) |a_name, a_type, a_attr, b_name, b_type, b_attr| {
        if (!std.mem.eql(u8, a_name, b_name)) {
            @compileError("kv_cache_io ABI field name mismatch: " ++ a_name ++ " vs " ++ b_name);
        }
        if (a_attr.@"comptime" != b_attr.@"comptime") {
            @compileError("kv_cache_io ABI comptime field mismatch for " ++ a_name);
        }
        if (!a_attr.@"comptime") {
            const a_align = a_attr.@"align" orelse @alignOf(a_type);
            const b_align = b_attr.@"align" orelse @alignOf(b_type);
            if (a_align != b_align) {
                @compileError("kv_cache_io ABI field alignment mismatch for " ++ a_name);
            }
            if (ai.layout == .@"packed") {
                if (@bitSizeOf(a_type) != @bitSizeOf(b_type) or @bitOffsetOf(A, a_name) != @bitOffsetOf(B, b_name)) {
                    @compileError("kv_cache_io ABI packed field layout mismatch for " ++ a_name);
                }
            } else {
                if (@sizeOf(a_type) != @sizeOf(b_type) or @alignOf(a_type) != @alignOf(b_type) or @offsetOf(A, a_name) != @offsetOf(B, b_name)) {
                    @compileError("kv_cache_io ABI field offset mismatch for " ++ a_name);
                }
            }
        }
        if (a_type != b_type) {
            if (!isCompatibleFieldTypeSeen(a_type, b_type, &root_seen)) {
                @compileError("kv_cache_io ABI field type mismatch for " ++ a_name ++ ": " ++ @typeName(a_type) ++ " vs " ++ @typeName(b_type));
            }
        }
    }
}

fn sentinelsMatch(comptime Child: type, comptime a_ptr: ?*const anyopaque, comptime b_ptr: ?*const anyopaque) bool {
    if (a_ptr == null and b_ptr == null) return true;
    if (a_ptr == null or b_ptr == null) return false;
    const a_val: Child = @as(*const Child, @ptrCast(@alignCast(a_ptr.?))).*;
    const b_val: Child = @as(*const Child, @ptrCast(@alignCast(b_ptr.?))).*;
    return std.meta.eql(a_val, b_val);
}

fn pairSeen(comptime A: type, comptime B: type, comptime seen: []const [2]type) bool {
    inline for (seen) |p| {
        if (p[0] == A and p[1] == B) return true;
    }
    return false;
}

fn hasIdenticalLayoutSeen(comptime A: type, comptime B: type, comptime seen: []const [2]type) bool {
    if (pairSeen(A, B, seen)) return true;
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    const ta = @typeInfo(A);
    const tb = @typeInfo(B);
    if (ta != .@"struct" or tb != .@"struct") return false;
    const ai = ta.@"struct";
    const bi = tb.@"struct";
    if (ai.layout != bi.layout or ai.is_tuple != bi.is_tuple) return false;
    if (ai.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or ai.backing_integer != bi.backing_integer)) return false;
    if (ai.field_names.len != bi.field_names.len) return false;
    const next_seen = seen ++ [_][2]type{.{ A, B }};
    inline for (ai.field_names, ai.field_types, ai.field_attrs, bi.field_names, bi.field_types, bi.field_attrs) |a_name, a_type, a_attr, b_name, b_type, b_attr| {
        if (!std.mem.eql(u8, a_name, b_name)) return false;
        if (a_attr.@"comptime" != b_attr.@"comptime") return false;
        if (!a_attr.@"comptime") {
            const a_align = a_attr.@"align" orelse @alignOf(a_type);
            const b_align = b_attr.@"align" orelse @alignOf(b_type);
            if (a_align != b_align) return false;
            if (ai.layout == .@"packed") {
                if (@bitSizeOf(a_type) != @bitSizeOf(b_type)) return false;
                if (@bitOffsetOf(A, a_name) != @bitOffsetOf(B, b_name)) return false;
            } else {
                if (@sizeOf(a_type) != @sizeOf(b_type) or @alignOf(a_type) != @alignOf(b_type)) return false;
                if (@offsetOf(A, a_name) != @offsetOf(B, b_name)) return false;
            }
        }
        if (a_type != b_type and !isCompatibleFieldTypeSeen(a_type, b_type, next_seen)) return false;
    }
    return true;
}

pub fn isCompatibleFieldType(comptime A: type, comptime B: type) bool {
    return isCompatibleFieldTypeSeen(A, B, &.{});
}

fn isCompatibleFieldTypeSeen(comptime A: type, comptime B: type, comptime seen: []const [2]type) bool {
    if (A == B) return true;
    const ta = @typeInfo(A);
    const tb = @typeInfo(B);
    if (@backingInt(ta) != @backingInt(tb)) return false;
    return switch (ta) {
        .@"fn" => |af| blk: {
            const bf = tb.@"fn";
            if (af.is_generic != bf.is_generic or !std.meta.eql(af.attrs, bf.attrs) or af.param_types.len != bf.param_types.len) break :blk false;
            inline for (af.param_types, af.param_attrs, bf.param_types, bf.param_attrs) |pa, paa, pb, pba| {
                if (!std.meta.eql(paa, pba)) break :blk false;
                if ((pa == null) != (pb == null)) break :blk false;
                if (pa != null and !isCompatibleFieldTypeSeen(pa.?, pb.?, seen)) break :blk false;
            }
            if ((af.return_type == null) != (bf.return_type == null)) break :blk false;
            break :blk af.return_type == null or isCompatibleFieldTypeSeen(af.return_type.?, bf.return_type.?, seen);
        },
        .@"struct" => hasIdenticalLayoutSeen(A, B, seen),
        .array => |aa| blk: {
            if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) break :blk false;
            const ba = tb.array;
            if (aa.len != ba.len) break :blk false;
            if (!isCompatibleFieldTypeSeen(aa.child, ba.child, seen)) break :blk false;
            if ((aa.sentinel_ptr == null) != (ba.sentinel_ptr == null)) break :blk false;
            if (aa.sentinel_ptr != null and aa.child != ba.child) break :blk false;
            break :blk sentinelsMatch(aa.child, aa.sentinel_ptr, ba.sentinel_ptr);
        },
        .optional => |oa| blk: {
            if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) break :blk false;
            break :blk isCompatibleFieldTypeSeen(oa.child, tb.optional.child, seen);
        },
        .pointer => |ap| blk: {
            if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) break :blk false;
            const bp = tb.pointer;
            if (ap.size != bp.size or !std.meta.eql(ap.attrs, bp.attrs)) break :blk false;
            if ((ap.sentinel_ptr == null) != (bp.sentinel_ptr == null)) break :blk false;
            if (ap.sentinel_ptr != null) {
                if (ap.child != bp.child) break :blk false;
                break :blk sentinelsMatch(ap.child, ap.sentinel_ptr, bp.sentinel_ptr);
            }
            if (isCompatibleFieldTypeSeen(ap.child, bp.child, seen)) break :blk true;
            if (ap.size == .one) {
                const ca = @typeInfo(ap.child);
                const cb = @typeInfo(bp.child);
                const opaque_struct_pair = (ca == .@"opaque" and (cb == .@"struct" or cb == .@"opaque")) or
                    (cb == .@"opaque" and ca == .@"struct");
                if (opaque_struct_pair) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

pub fn verifyCompatibilityPredicates() void {
    @setEvalBranchQuota(10_000);
    const OpaqueA = opaque {};
    const OpaqueB = opaque {};
    const GoodA = struct { x: u32, y: u64 };
    const GoodB = struct { x: u32, y: u64 };
    const BadB = struct { x: u64, y: u32 };
    const AutoSameOrder = struct { x: u64, y: u32 };
    const ExternSameOrder = extern struct { x: u64, y: u32 };
    const TupleA = struct { u32, u32 };
    const NamedTuple = struct { @"0": u32, @"1": u32 };
    const PackedU16 = packed struct(u16) { a: u8, b: u8 };
    const PackedI16 = packed struct(i16) { a: u8, b: u8 };
    const Align4 = struct { a: u32 align(4), b: u32 };
    const Align8 = struct { a: u32 align(8), b: u32 };
    const SameSizeAlign4 = struct { x: u64, a: u32 align(4), b: u32 };
    const SameSizeAlign8 = struct { x: u64, a: u32 align(8), b: u32 };
    const RecA = struct { next: ?*@This(), val: u32 };
    const RecB = struct { next: ?*@This(), val: u32 };
    const RecBad = struct { next: ?*@This(), val: u64 };
    const MutA = struct {
        const A1 = struct { b: ?*A2, tag: u32 };
        const A2 = struct { a: ?*A1, tag: u64 };
    };
    const MutB = struct {
        const B1 = struct { b: ?*B2, tag: u32 };
        const B2 = struct { a: ?*B1, tag: u64 };
    };
    const MutBad = struct {
        const B1 = struct { b: ?*B2, tag: u32 };
        const B2 = struct { a: ?*B1, tag: u32 };
    };

    std.debug.assert(!isCompatibleFieldType(*u32, *u64));
    std.debug.assert(!isCompatibleFieldType([]const u8, []u8));
    std.debug.assert(!isCompatibleFieldType([]align(4096) u8, []u8));
    std.debug.assert(!isCompatibleFieldType([:0]const u8, []const u8));
    std.debug.assert(!isCompatibleFieldType([4:0]u8, [4:1]u8));
    std.debug.assert(!isCompatibleFieldType(*GoodA, *BadB));
    std.debug.assert(!isCompatibleFieldType([]const GoodA, []const BadB));
    std.debug.assert(!isCompatibleFieldType(AutoSameOrder, ExternSameOrder));
    std.debug.assert(!isCompatibleFieldType(TupleA, NamedTuple));
    std.debug.assert(!isCompatibleFieldType(PackedU16, PackedI16));
    std.debug.assert(!isCompatibleFieldType(Align4, Align8));
    std.debug.assert(!isCompatibleFieldType(SameSizeAlign4, SameSizeAlign8));
    std.debug.assert(!isCompatibleFieldType(RecA, RecBad));
    std.debug.assert(!isCompatibleFieldType(MutA.A1, MutBad.B1));
    std.debug.assert(!isCompatibleFieldType(OpaqueA, OpaqueB));
    std.debug.assert(!isCompatibleFieldType(*const OpaqueA, *GoodB));
    std.debug.assert(!isCompatibleFieldType(*const OpaqueA, *OpaqueB));
    std.debug.assert(!isCompatibleFieldType(*align(8) OpaqueA, *OpaqueB));
    std.debug.assert(!isCompatibleFieldType(*const fn (*GoodA) callconv(.c) void, *const fn (*GoodB) void));
    std.debug.assert(!isCompatibleFieldType(*const fn (noalias *GoodA) callconv(.c) void, *const fn (*GoodB) callconv(.c) void));

    std.debug.assert(isCompatibleFieldType(*GoodA, *GoodB));
    std.debug.assert(isCompatibleFieldType([]const GoodA, []const GoodB));
    std.debug.assert(isCompatibleFieldType(*OpaqueA, *GoodB));
    std.debug.assert(isCompatibleFieldType(*GoodA, *OpaqueA));
    std.debug.assert(isCompatibleFieldType(*OpaqueA, *OpaqueB));
    std.debug.assert(isCompatibleFieldType(*anyopaque, *OpaqueA));
    std.debug.assert(isCompatibleFieldType(*const fn (*GoodA) callconv(.c) void, *const fn (*GoodB) callconv(.c) void));
    std.debug.assert(isCompatibleFieldType(RecA, RecB));
    std.debug.assert(isCompatibleFieldType(MutA.A1, MutB.B1));
}
