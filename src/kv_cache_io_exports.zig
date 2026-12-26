//! C-ABI exports (`sushi_kv_cache_io_*`) compiled exclusively inside `kv_cache_io.o`.
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const safetensors = @import("safetensors.zig");
const write_stats = @import("disk_write_stats.zig");
const err_name = @import("err_name.zig");
const prefix_policy = @import("prefix_policy.zig");
const kv_disk_types = @import("kv_disk_types.zig");
const prefix_cache_types = @import("prefix_cache_types.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const timeline = @import("timeline_trace.zig");
const tape = @import("restore_tape.zig");
const unit_call = @import("unit_call.zig");

const kv_call = @import("kv_cache_io_call.zig");
const kv_disk_client = @import("kv_disk_client.zig");
const prefix_cache_client = @import("prefix_cache_client.zig");
const kv_offload_client = @import("kv_offload_client.zig");
const governor_mod = @import("ssd_io_governor.zig");

const disk_placement = @import("disk_placement.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const kv_disk_persist = @import("kv_disk_persist.zig");
const kv_disk_restore = @import("kv_disk_restore.zig");
const kv_disk_writer = @import("kv_disk_writer.zig");
const prefix_store = @import("prefix/store.zig");
const prefix_cache = @import("prefix_cache.zig");
const restore_dump = @import("restore_dump.zig");
const kv_offload = @import("kv_offload/mod.zig");
const kv_offload_store = @import("kv_offload/store.zig");
const kv_offload_pool = @import("kv_offload/pool.zig");
const kv_offload_window = @import("kv_offload/window.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

comptime {
    kv_disk_client.verifyCompatibilityPredicates();
    std.debug.assert(@import("prefix_store_client.zig").state_record_bytes == prefix_store.state_record_bytes);
    kv_disk_client.assertIdenticalLayout(kv_disk_client.FsClient, kv_disk_fs.Fs);
    kv_disk_client.assertIdenticalLayout(kv_disk_client.DiskTierClient, kv_disk_cache.DiskTier);
    kv_disk_client.assertIdenticalLayout(prefix_cache_client.HotPrefixCacheClient, prefix_cache.HotPrefixCache);
    kv_disk_client.assertIdenticalLayout(kv_call.RestoreDumpMeta, restore_dump.RestoreDumpMeta);
    kv_disk_client.assertIdenticalLayout(kv_call.PrefixStoreOptions, prefix_store.Options);
    kv_disk_client.assertIdenticalLayout(kv_call.PrefixStoreDirEntry, prefix_store.DirEntry);
    kv_disk_client.assertIdenticalLayout(kv_call.PrefixStoreStat, prefix_store.Stat);
    kv_disk_client.assertIdenticalLayout(kv_call.KvoOptions, kv_offload.Options);
    kv_disk_client.assertIdenticalLayout(kv_call.KvoStoreOptions, kv_offload_store.Options);
    kv_disk_client.assertIdenticalLayout(kv_call.NamedTensor, kv_disk_persist.NamedTensor);
    kv_disk_client.assertIdenticalLayout(kv_call.RingCommit, kv_disk_persist.RingCommit);
    kv_disk_client.assertIdenticalLayout(kv_call.SpecCommit, kv_disk_persist.SpecCommit);
    kv_disk_client.assertIdenticalLayout(kv_call.CommitParams, kv_disk_persist.CommitParams);
    kv_disk_client.assertIdenticalLayout(kv_call.CommitOpts, kv_disk_persist.CommitOpts);
    kv_disk_client.assertIdenticalLayout(kv_call.PointSink, kv_disk_restore.PointSink);
    kv_disk_client.assertIdenticalLayout(kv_offload_client.store.BaseClient, kv_offload_store.Base);
    kv_disk_client.assertIdenticalLayout(kv_offload_client.store.DeltaClient, kv_offload_store.Delta);
}

pub const fns = struct {
    // ── disk_placement ──
    pub fn dp_volumeSpace(path: []const u8) ?prefix_policy.VolumeSpace {
        return disk_placement.volumeSpace(path);
    }
    pub fn dp_volumeSpaceNear(path: []const u8) ?prefix_policy.VolumeSpace {
        return disk_placement.volumeSpaceNear(path);
    }
    pub fn dp_kvOffloadDir(override_dir: ?[]const u8, buf: *[std.fs.max_path_bytes]u8) []const u8 {
        return disk_placement.kvOffloadDir(override_dir, buf);
    }
    pub fn dp_cacheVolume(allocator: std.mem.Allocator) anyerror!prefix_policy.CacheVolume {
        return disk_placement.cacheVolume(allocator);
    }
    pub fn dp_cacheVolumeAt(allocator: std.mem.Allocator, base: []const u8, explicit: bool) anyerror!prefix_policy.CacheVolume {
        return disk_placement.cacheVolumeAt(allocator, base, explicit);
    }
    pub fn dp_lockRoot(io: std.Io, root_abs: []const u8) anyerror!?std.Io.File {
        return disk_placement.lockRoot(io, root_abs);
    }
    pub fn dp_lockNamespaceGate(io: std.Io, base_abs: []const u8, fingerprint: []const u8) anyerror!std.Io.File {
        return disk_placement.lockNamespaceGate(io, base_abs, fingerprint);
    }
    pub fn dp_rootIsLive(io: std.Io, root_abs: []const u8) bool {
        return disk_placement.rootIsLive(io, root_abs);
    }
    pub fn dp_namespaceIsLive(io: std.Io, ns_abs: []const u8) bool {
        return disk_placement.namespaceIsLive(io, ns_abs);
    }
    pub fn dp_privateRootIsLive(io: std.Io, ns_abs: []const u8) bool {
        return disk_placement.privateRootIsLive(io, ns_abs);
    }
    pub fn dp_tierBytes(io: std.Io, base_dir: []const u8, fingerprint: []const u8) u64 {
        return disk_placement.tierBytes(io, base_dir, fingerprint);
    }
    pub fn dp_dirBytes(io: std.Io, dir_abs: []const u8, seen: *prefix_policy.InodeSet) u64 {
        return disk_placement.dirBytes(io, dir_abs, seen);
    }
    pub fn dp_deleteTreeAbsolute(io: std.Io, dir_abs: []const u8) void {
        disk_placement.deleteTreeAbsolute(io, dir_abs);
    }
    pub fn dp_indexShardSet(io: std.Io, dir: std.Io.Dir) ?std.StringHashMapUnmanaged(void) {
        return disk_placement.indexShardSet(io, dir);
    }
    pub fn dp_freeShardSet(set: *std.StringHashMapUnmanaged(void)) void {
        disk_placement.freeShardSet(set);
    }
    pub fn dp_modelFingerprint(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) anyerror![]u8 {
        return disk_placement.modelFingerprint(allocator, io, model_dir);
    }
    pub fn dp_modelFingerprintWithLayout(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8) anyerror![]u8 {
        return disk_placement.modelFingerprintWithLayout(allocator, io, model_dir, layout);
    }
    pub fn dp_modelFingerprintFor(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8, yarn_factor: ?u8) anyerror![]u8 {
        return disk_placement.modelFingerprintFor(allocator, io, model_dir, layout, yarn_factor);
    }
    pub fn dp_defaultBaseDir(allocator: std.mem.Allocator) anyerror![]u8 {
        return disk_placement.defaultBaseDir(allocator);
    }
    pub fn dp_kvOffloadInitError(dir: []const u8, ename: []const u8) anyerror!void {
        return disk_placement.kvOffloadInitError(dir, err_name.toError(ename));
    }
    pub fn dp_sweepBase(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, keep_root: []const u8, sibling_budget: u64) void {
        disk_placement.sweepBase(allocator, io, base_dir, keep_root, sibling_budget);
    }

    // ── restore_dump ──
    pub fn rd_dumpRestoreIfEnabled(cache: *kv_cache.KVCache, ssm: ?[]ssm_cache.SSMCacheEntry, s: mlx.mlx_stream, meta: kv_call.RestoreDumpMeta) ?u64 {
        return restore_dump.dumpRestoreIfEnabled(cache, ssm, s, kv_disk_client.bitReinterpret(restore_dump.RestoreDumpMeta, meta));
    }
    pub fn rd_feedArray(h: *Sha256, arr: mlx.mlx_array, s: mlx.mlx_stream) anyerror!void {
        return restore_dump.feedArray(h, arr, s);
    }
    pub fn rd_feedRows(h: *Sha256, arr: mlx.mlx_array, axis: usize, rows: usize, s: mlx.mlx_stream) anyerror!void {
        return restore_dump.feedRows(h, arr, axis, rows, s);
    }
    pub fn rd_kvLayerHex(cache: *const kv_cache.KVCache, layer: usize, matched: usize, s: mlx.mlx_stream) anyerror!tape.Hex {
        return restore_dump.kvLayerHex(cache, layer, matched, s);
    }
    pub fn rd_kvWholeHex(cache: *const kv_cache.KVCache, matched: usize, s: mlx.mlx_stream) anyerror!tape.Hex {
        return restore_dump.kvWholeHex(cache, matched, s);
    }
    pub fn rd_feedSsmEntry(h: *Sha256, e: *const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) anyerror!void {
        return restore_dump.feedSsmEntry(h, e, s);
    }
    pub fn rd_ssmLayerHex(e: *const ssm_cache.SSMCacheEntry, s: mlx.mlx_stream) anyerror!tape.Hex {
        return restore_dump.ssmLayerHex(e, s);
    }

    // ── prefix/store ──
    pub fn ps_open(allocator: std.mem.Allocator, io: std.Io, root: []const u8, opts: kv_call.PrefixStoreOptions) anyerror!*kv_call.PrefixStoreHandle {
        return @ptrCast(try prefix_store.Store.open(allocator, io, root, kv_disk_client.bitReinterpret(prefix_store.Options, opts)));
    }
    pub fn ps_close(raw: *kv_call.PrefixStoreHandle) void {
        const self: *prefix_store.Store = @ptrCast(@alignCast(raw));
        self.close();
    }
    pub fn ps_list(raw: *kv_call.PrefixStoreHandle, allocator: std.mem.Allocator, ns: []const u8) anyerror![]kv_call.PrefixStoreDirEntry {
        const self: *prefix_store.Store = @ptrCast(@alignCast(raw));
        const res = try self.iterate(allocator, ns);
        return @ptrCast(res);
    }
    pub fn ps_freeEntries(allocator: std.mem.Allocator, entries: []kv_call.PrefixStoreDirEntry) void {
        prefix_store.Store.freeEntries(allocator, @ptrCast(entries));
    }
    pub fn ps_physicalBytes(raw: *kv_call.PrefixStoreHandle) u64 {
        const self: *prefix_store.Store = @ptrCast(@alignCast(raw));
        return self.physicalBytes();
    }
    pub fn ps_bytesBeyondEmpty(raw: *kv_call.PrefixStoreHandle) u64 {
        const self: *prefix_store.Store = @ptrCast(@alignCast(raw));
        return self.bytesBeyondEmpty();
    }
    pub fn ps_stat(raw: *kv_call.PrefixStoreHandle, path: []const u8) ?kv_call.PrefixStoreStat {
        const self: *prefix_store.Store = @ptrCast(@alignCast(raw));
        const st = self.stat(path) orelse return null;
        return .{ .size = st.size, .nlink = st.nlink, .ino = st.ino, .mtime_ns = st.mtime_ns, .is_dir = st.is_dir };
    }

    // ── kv_offload ──
    pub fn kvo_ringAcquire(raw: *kv_call.KvoRingHandle, timeout_ns: ?u64) kv_offload_types.WindowError!*kv_offload_types.WindowSlot {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        return self.acquire(timeout_ns);
    }
    pub fn kvo_ringCommit(raw: *kv_call.KvoRingHandle, slot: *kv_offload_types.WindowSlot, commit_seq: u64, unpin_seq: u64) kv_offload_types.WindowError!void {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        return self.commit(slot, commit_seq, unpin_seq);
    }
    pub fn kvo_ringObserveGpuStep(raw: *kv_call.KvoRingHandle, v: u64) void {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        self.observeGpuStep(v);
    }
    pub fn kvo_ringHeldPins(raw: *kv_call.KvoRingHandle) u32 {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        return self.heldPins();
    }
    pub fn kvo_ringReset(raw: *kv_call.KvoRingHandle, gpu_step_base: u64) void {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        self.reset(gpu_step_base);
    }
    pub fn kvo_ringCommitDeferredSlots(raw: *kv_call.KvoRingHandle, slots: []const *kv_offload_types.WindowSlot, unpin_seq: u64) void {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        self.commitDeferredSlots(slots, unpin_seq);
    }
    pub fn kvo_ringPrepareNonDeferredSlot(raw: *kv_call.KvoRingHandle) kv_offload_types.WindowError!bool {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        return self.prepareNonDeferredSlot();
    }
    pub fn kvo_ringReselectFreeSlot(raw: *kv_call.KvoRingHandle) void {
        const self: *kv_offload_window.Ring = @ptrCast(@alignCast(raw));
        self.reselectFreeSlot();
    }

    pub fn kvo_poolSlabBytes(raw: *kv_call.KvoPoolHandle, id: kv_offload_types.SlabId) []u8 {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.slabBytes(id);
    }
    pub fn kvo_poolLookupPin(raw: *kv_call.KvoPoolHandle, key: kv_offload_types.PageKey) ?kv_offload_types.SlabId {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.lookupPin(key);
    }
    pub fn kvo_poolUnpinSlab(raw: *kv_call.KvoPoolHandle, id: kv_offload_types.SlabId) void {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        self.unpinSlab(id);
    }
    pub fn kvo_poolOccupiedCount(raw: *kv_call.KvoPoolHandle) u32 {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.occupiedCount();
    }
    pub fn kvo_poolNSlabs(raw: *kv_call.KvoPoolHandle) u32 {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.n_slabs;
    }
    pub fn kvo_poolCensus(raw: *kv_call.KvoPoolHandle) kv_offload_types.PoolCensus {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.census();
    }
    pub fn kvo_poolTraceSnap(raw: *kv_call.KvoPoolHandle) timeline.KvPoolTraceSnap {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.traceSnap();
    }
    pub fn kvo_poolResidentBatch(raw: *kv_call.KvoPoolHandle, req_slot: u8, req_gen: u32, layer: u8, pages: []const u32, out: []bool) u32 {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.residentBatch(req_slot, req_gen, layer, pages, out);
    }
    pub fn kvo_poolInvalidateFromPageLayer(raw: *kv_call.KvoPoolHandle, req_slot: u8, req_gen: u32, layer: u8, first_page: u32) u32 {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.invalidateFromPageLayer(req_slot, req_gen, layer, first_page);
    }
    pub fn kvo_poolStateOf(raw: *kv_call.KvoPoolHandle, id: kv_offload_types.SlabId) kv_offload_types.PoolState {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.stateOf(id);
    }
    pub fn kvo_poolIsResident(raw: *kv_call.KvoPoolHandle, key: kv_offload_types.PageKey) bool {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.isResident(key);
    }
    pub fn kvo_poolVerify(raw: *kv_call.KvoPoolHandle) anyerror!void {
        const self: *kv_offload_pool.Pool = @ptrCast(@alignCast(raw));
        return self.verify();
    }

    pub fn kvo_storeOpenKvpDirFd(root: []const u8, create: bool) kv_offload_types.StoreError!c_int {
        return kv_offload_store.openKvpDirFd(root, create);
    }
    pub fn kvo_storeOpen(gpa: std.mem.Allocator, root: []const u8, opts: kv_call.KvoStoreOptions) kv_offload_types.StoreError!*kv_call.KvoStoreHandle {
        const p = try gpa.create(kv_offload_store.Store);
        errdefer gpa.destroy(p);
        p.* = try kv_offload_store.Store.open(gpa, root, kv_disk_client.bitReinterpret(kv_offload_store.Options, opts));
        return @ptrCast(p);
    }
    pub fn kvo_storeOpenAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, opts: kv_call.KvoStoreOptions) kv_offload_types.StoreError!*kv_call.KvoStoreHandle {
        const p = try gpa.create(kv_offload_store.Store);
        errdefer gpa.destroy(p);
        p.* = try kv_offload_store.Store.openAtDir(gpa, kvp_dir, kv_disk_client.bitReinterpret(kv_offload_store.Options, opts));
        return @ptrCast(p);
    }
    pub fn kvo_storeClose(raw: *kv_call.KvoStoreHandle, gpa: std.mem.Allocator) void {
        const self: *kv_offload_store.Store = @ptrCast(@alignCast(raw));
        self.close();
        gpa.destroy(self);
    }
    pub fn kvo_storeCreateDelta(raw: *kv_call.KvoStoreHandle, req_slot: u8, req_gen: u32, base_raw: ?*kv_call.KvoBaseHandle, base_limit: u32) kv_offload_types.StoreError!*kv_call.KvoDeltaHandle {
        const self: *kv_offload_store.Store = @ptrCast(@alignCast(raw));
        const b: ?*kv_offload_store.Base = if (base_raw) |p| @ptrCast(@alignCast(p)) else null;
        return @ptrCast(try self.createDelta(req_slot, req_gen, b, base_limit));
    }
    pub fn kvo_storeOpenBaseAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, entry_id: u64) kv_offload_types.StoreError!*kv_call.KvoBaseHandle {
        return @ptrCast(try kv_offload_store.Store.openBaseAtDir(gpa, kvp_dir, entry_id));
    }
    pub fn kvo_baseClose(raw: *kv_call.KvoBaseHandle) void {
        const self: *kv_offload_store.Base = @ptrCast(@alignCast(raw));
        self.close();
    }
    pub fn kvo_baseLocate(raw: *const kv_call.KvoBaseHandle, layer: u32, page: u32) ?kv_offload_types.StoreLoc {
        const self: *const kv_offload_store.Base = @ptrCast(@alignCast(raw));
        return self.locate(layer, page);
    }
    pub fn kvo_basePageBytes(raw: *const kv_call.KvoBaseHandle) u32 {
        const self: *const kv_offload_store.Base = @ptrCast(@alignCast(raw));
        return self.page_bytes;
    }
    pub fn kvo_baseLayers(raw: *const kv_call.KvoBaseHandle) u32 {
        const self: *const kv_offload_store.Base = @ptrCast(@alignCast(raw));
        return self.layers;
    }
    pub fn kvo_deltaAbandon(raw: *kv_call.KvoDeltaHandle) void {
        const self: *kv_offload_store.Delta = @ptrCast(@alignCast(raw));
        self.abandon();
    }
    pub fn kvo_deltaDestroy(raw: *kv_call.KvoDeltaHandle) void {
        const self: *kv_offload_store.Delta = @ptrCast(@alignCast(raw));
        self.destroy();
    }
    pub fn kvo_deltaAppendPages(raw: *kv_call.KvoDeltaHandle, pages: []const []const u8, crc_out: []u32, force: bool) kv_offload_types.StoreError!kv_offload_types.StoreWriteResult {
        const self: *kv_offload_store.Delta = @ptrCast(@alignCast(raw));
        return self.appendPages(pages, crc_out, force);
    }
    pub fn kvo_deltaCommit(raw: *kv_call.KvoDeltaHandle, layer: u32, page: u32, file_idx: u32, crc: u32) void {
        const self: *kv_offload_store.Delta = @ptrCast(@alignCast(raw));
        self.commit(layer, page, file_idx, crc);
    }
    pub fn kvo_deltaSeal(raw: *kv_call.KvoDeltaHandle, entry_id: u64) kv_offload_types.StoreError!u64 {
        const self: *kv_offload_store.Delta = @ptrCast(@alignCast(raw));
        return self.seal(entry_id);
    }

    pub fn kvo_mgrCreate(gpa: std.mem.Allocator, opts: kv_call.KvoOptions) kv_offload_types.ManagerError!*kv_call.KvoMgrHandle {
        return @ptrCast(try kv_offload.Manager.create(gpa, kv_disk_client.bitReinterpret(kv_offload.Options, opts)));
    }
    pub fn kvo_mgrDestroy(raw: *kv_call.KvoMgrHandle) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.destroy();
    }
    pub fn kvo_mgrPoolPtr(raw: *kv_call.KvoMgrHandle) *kv_call.KvoPoolHandle {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return @ptrCast(&self.pool);
    }
    pub fn kvo_mgrRingPtr(raw: *kv_call.KvoMgrHandle) *kv_call.KvoRingHandle {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return @ptrCast(&self.ring);
    }
    pub fn kvo_mgrGovernor(raw: *const kv_call.KvoMgrHandle) *governor_mod.Governor {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.gov;
    }
    pub fn kvo_mgrDir(raw: *const kv_call.KvoMgrHandle) ?[]const u8 {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.opts.dir;
    }
    pub fn kvo_mgrPageBytes(raw: *const kv_call.KvoMgrHandle) u32 {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.st.page_bytes;
    }
    pub fn kvo_mgrMaxPages(raw: *const kv_call.KvoMgrHandle) u32 {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.st.max_pages;
    }
    pub fn kvo_mgrVerifyReads(raw: *const kv_call.KvoMgrHandle) bool {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.st.verify_reads;
    }
    pub fn kvo_mgrDevLabel(raw: *const kv_call.KvoMgrHandle) []const u8 {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.st.devLabel();
    }
    pub fn kvo_mgrEngineReads(raw: *const kv_call.KvoMgrHandle) u64 {
        const self: *const kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.engine.reads.load(.monotonic);
    }
    pub fn kvo_mgrPreadBatch(raw: *kv_call.KvoMgrHandle, reqs: []kv_offload_types.ReadReq, prio: kv_offload_types.Prio) kv_offload_types.BatchResult {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.engine.preadBatch(reqs, prio);
    }
    pub fn kvo_mgrBeginRequest(raw: *kv_call.KvoMgrHandle, req_slot: u8, req_gen: u32, base: ?kv_offload_types.ManagerBase) kv_offload_types.ManagerError!void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.beginRequest(req_slot, req_gen, base);
    }
    pub fn kvo_mgrAttachExternalBase(raw: *kv_call.KvoMgrHandle, req_slot: u8, base_raw: *kv_call.KvoBaseHandle, layer_base_limits: []const u32) kv_offload_types.ManagerError!void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.attachExternalBase(req_slot, @ptrCast(@alignCast(base_raw)), layer_base_limits);
    }
    pub fn kvo_mgrEndRequest(raw: *kv_call.KvoMgrHandle, req_slot: u8, commit_entry: ?u64) kv_offload_types.ManagerError!u64 {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.endRequest(req_slot, commit_entry);
    }
    pub fn kvo_mgrAllocTail(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, page_id: u32) kv_offload_types.ManagerError!kv_offload_types.SlabId {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.allocTail(req_slot, layer, page_id);
    }
    pub fn kvo_mgrSealTail(raw: *kv_call.KvoMgrHandle, slab: kv_offload_types.SlabId) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.sealTail(slab);
    }
    pub fn kvo_mgrReleaseTail(raw: *kv_call.KvoMgrHandle, slab: kv_offload_types.SlabId) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.releaseTail(slab);
    }
    pub fn kvo_mgrRetagTail(raw: *kv_call.KvoMgrHandle, slab: kv_offload_types.SlabId, new_page_id: u32) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.retagTail(slab, new_page_id);
    }
    pub fn kvo_mgrFetch(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, pages: []const u32, phys_out: []kv_offload_types.SlabId, win: ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.fetch(req_slot, layer, pages, phys_out, win);
    }
    pub fn kvo_mgrFetchSpeculative(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, pages: []const u32, committed_count: usize, phys_out: []kv_offload_types.SlabId, win: ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.fetchSpeculative(req_slot, layer, pages, committed_count, phys_out, win);
    }
    pub fn kvo_mgrFetchPrefill(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, pages: []const u32, phys_out: []kv_offload_types.SlabId, win: ?*kv_offload_types.WindowSlot) kv_offload_types.ManagerError!kv_offload_types.FetchResult {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.fetchPrefill(req_slot, layer, pages, phys_out, win);
    }
    pub fn kvo_mgrPrefetch(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, pages: []const u32) kv_offload_types.ManagerError!kv_offload_types.FetchResult {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.prefetch(req_slot, layer, pages);
    }
    pub fn kvo_mgrTruncate(raw: *kv_call.KvoMgrHandle, req_slot: u8, keep_pages: u32) kv_offload_types.ManagerError!u32 {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.truncate(req_slot, keep_pages);
    }
    pub fn kvo_mgrTruncateLayer(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, keep_pages: u32) kv_offload_types.ManagerError!u32 {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.truncateLayer(req_slot, layer, keep_pages);
    }
    pub fn kvo_mgrHydrateFrozenLayerFrom(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, first_page: u32, total_pages: u32, template_pages: []const []const u8) kv_offload_types.ManagerError!u64 {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.hydrateFrozenLayerFrom(req_slot, layer, first_page, total_pages, template_pages);
    }
    pub fn kvo_mgrHydrateBoundary(raw: *kv_call.KvoMgrHandle, req_slot: u8, layer: u8, page_id: u32, dst: []u8) kv_offload_types.ManagerError!kv_offload_types.Hydrated {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.hydrateBoundary(req_slot, layer, page_id, dst);
    }
    pub fn kvo_mgrReplaceSealedPageWithTail(raw: *kv_call.KvoMgrHandle, req_slot: u8, req_gen: u32, layer_ord: u8, pg: u32, slab: kv_offload_types.SlabId) kv_offload_types.ManagerError!void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.replaceSealedPageWithTail(req_slot, req_gen, layer_ord, pg, slab);
    }
    pub fn kvo_mgrFlushStep(raw: *kv_call.KvoMgrHandle, ignore_watermark: bool) kv_offload_types.FlushStatus {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.flushStep(ignore_watermark);
    }
    pub fn kvo_mgrFlushAll(raw: *kv_call.KvoMgrHandle, timeout_ms: u64) bool {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.flushAll(timeout_ms);
    }
    pub fn kvo_mgrPoison(raw: *kv_call.KvoMgrHandle) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.poison();
    }
    pub fn kvo_mgrAbort(raw: *kv_call.KvoMgrHandle) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.abort();
    }
    pub fn kvo_mgrStats(raw: *kv_call.KvoMgrHandle) kv_offload_types.OffloadStats {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        return self.stats();
    }
    pub fn kvo_mgrSetSlotClosing(raw: *kv_call.KvoMgrHandle, slot: u8, v: bool) void {
        const self: *kv_offload.Manager = @ptrCast(@alignCast(raw));
        self.setSlotClosingForTest(slot, v);
    }
    pub fn kvo_hostPredict(prev_pages: []const u32, page_count: u32, out: []u32) usize {
        return kv_offload.hostPredict(prev_pages, page_count, out);
    }

    // ── kv_disk_writer / kv_disk_fs / PointJob / DiskTier ──
    pub fn kdw_fence(raw: *kv_call.DiskWriterHandle, path_prefix: ?[]const u8) void {
        const self: *kv_disk_writer.Writer = @ptrCast(@alignCast(raw));
        self.fence(path_prefix);
    }
    pub fn kdw_drain(raw: *kv_call.DiskWriterHandle) void {
        const self: *kv_disk_writer.Writer = @ptrCast(@alignCast(raw));
        self.drain();
    }
    pub fn kdf_size(raw: *const kv_call.DiskFsHandle, path: []const u8) ?u64 {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.size(path);
    }
    pub fn kdf_loadTensors(raw: *kv_call.DiskFsHandle, path: []const u8, s: mlx.mlx_stream) anyerror!safetensors.Loaded {
        const self: *kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.loadTensors(path, s);
    }
    pub fn kdf_deleteFile(raw: *kv_call.DiskFsHandle, path: []const u8) void {
        const self: *kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        self.deleteFile(path);
    }
    pub fn kdf_hardLink(raw: *kv_call.DiskFsHandle, old_path: []const u8, new_path: []const u8) anyerror!void {
        const self: *kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.hardLink(old_path, new_path);
    }
    pub fn kdf_mkdirExclusive(raw: *const kv_call.DiskFsHandle, dir: []const u8) anyerror!void {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.mkdirExclusive(dir);
    }
    pub fn kdf_writeAt(raw: *const kv_call.DiskFsHandle, path: []const u8, truncate: bool, off: u64, bytes: []const u8, len: u64) anyerror!void {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.writeAt(path, truncate, off, bytes, len);
    }
    pub fn kdf_writeInPlace(raw: *const kv_call.DiskFsHandle, path: []const u8, bytes: []const u8, kind: @import("disk_write_stats.zig").Kind) anyerror!void {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        return self.writeInPlace(path, bytes, kind);
    }

    pub fn kdr_pointJobStep(raw: *kv_call.PointJobHandle, max_bytes: u64) anyerror!bool {
        const self: *kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        return self.step(max_bytes);
    }
    pub fn kdr_pointJobBytesLeft(raw: *const kv_call.PointJobHandle) u64 {
        const self: *const kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        return self.bytesLeft();
    }
    pub fn kdr_pointJobBytesTotal(raw: *const kv_call.PointJobHandle) u64 {
        const self: *const kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        return self.bytes;
    }
    pub fn kdr_pointJobPos(raw: *const kv_call.PointJobHandle) u32 {
        const self: *const kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        return self.pos;
    }
    pub fn kdr_pointJobId(raw: *const kv_call.PointJobHandle) u64 {
        const self: *const kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        return self.id;
    }
    pub fn kdr_pointJobDeinit(raw: *kv_call.PointJobHandle) void {
        const self: *kv_disk_cache.DiskTier.PointJob = @ptrCast(@alignCast(raw));
        self.deinit();
    }

    pub fn kdc_initWithOut(out_raw: *kv_call.DiskTierHandle, allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, fingerprint: []const u8, max_bytes: u64, chunk_tokens: u32, opts: kv_disk_types.InitOptions) anyerror!void {
        const out: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(out_raw));
        out.* = try kv_disk_cache.DiskTier.initWith(allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, opts);
    }
    pub fn kdc_deinit(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.deinit();
    }
    pub fn kdc_enableBackgroundWriter(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.enableBackgroundWriter();
    }
    pub fn kdc_drainWriter(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.drainWriter();
    }
    pub fn kdc_writeErrors(raw: *kv_call.DiskTierHandle) u64 {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.writeErrors();
    }
    pub fn kdc_claimEntryId(raw: *kv_call.DiskTierHandle) anyerror!u64 {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.claimEntryId();
    }
    pub fn kdc_settleHeld(raw: *kv_call.DiskTierHandle, s: mlx.mlx_stream) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.settleHeld(s);
    }
    pub fn kdc_writeMeta(raw: *kv_call.DiskTierHandle, e: kv_disk_types.IndexEntry) anyerror!void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.writeMeta(e);
    }
    pub fn kdc_stagedHostBytes(raw: *kv_call.DiskTierHandle) u64 {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.stagedHostBytes();
    }
    pub fn kdc_startBackgroundSiblingSweep(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.startBackgroundSiblingSweep();
    }
    pub fn kdc_sweepSiblings(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.sweepSiblings();
    }
    pub fn kdc_setGrownSpec(raw: *kv_call.DiskTierHandle, span: u32, divs: []const u32, row_bytes: u64) anyerror!void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.setGrownSpec(span, divs, row_bytes);
    }
    pub fn kdc_diskBytes(raw: *const kv_call.DiskTierHandle) u64 {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.diskBytes();
    }
    pub fn kdc_budgetBytes(raw: *const kv_call.DiskTierHandle) u64 {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.budgetBytes();
    }
    pub fn kdc_invalidateAll(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.invalidateAll();
    }
    pub fn kdc_enforceBudget(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.enforceBudget();
    }
    pub fn kdc_refreshDiskBudget(raw: *kv_call.DiskTierHandle) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.refreshDiskBudget();
    }
    pub fn kdc_flushHeld(raw: *kv_call.DiskTierHandle, why: []const u8, s: mlx.mlx_stream) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.flushHeld(why, s);
    }
    pub fn kdc_holdsPoint(raw: *const kv_call.DiskTierHandle, id: u64, pos: usize) bool {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.holdsPoint(id, pos);
    }
    pub fn kdc_pointFileBytes(raw: *const kv_call.DiskTierHandle, cp: *const ssm_cache.SSMCheckpoint) u64 {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.pointFileBytes(cp);
    }
    pub fn kdc_appendCommitWith(raw: *kv_call.DiskTierHandle, p: kv_call.CommitParams, s: mlx.mlx_stream, opts: kv_call.CommitOpts) anyerror!kv_disk_types.PersistOutcome {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.appendCommitWith(kv_disk_client.bitReinterpret(kv_disk_persist.CommitParams, p), s, kv_disk_client.bitReinterpret(kv_disk_persist.CommitOpts, opts));
    }
    pub fn kdc_bestHybridMatch(raw: *const kv_call.DiskTierHandle, prompt_ids: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, limit: u32, media: kv_disk_types.MediaLimits) ?kv_disk_types.HybridMatch {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.bestHybridMatch(prompt_ids, has_tools, quant, limit, media);
    }
    pub fn kdc_fullPrefixEntryIdMedia(raw: *const kv_call.DiskTierHandle, kv_entries: []const kv_cache.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, media: kv_disk_types.CommitMedia) ?u64 {
        const self: *const kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.fullPrefixEntryIdMedia(kv_entries, step, tokens, has_tools, quant, media);
    }
    pub fn kdc_restoreCheckpointInto(raw: *kv_call.DiskTierHandle, cache: *kv_cache.KVCache, idx: usize, cp_pos: u32, n_layers: usize, s: mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.restoreCheckpointInto(cache, idx, cp_pos, n_layers, s);
    }
    pub fn kdc_restoreCheckpointIntoWithAlt(raw: *kv_call.DiskTierHandle, cache: *kv_cache.KVCache, idx: usize, cp_pos: u32, n_layers: usize, alt_n_layers: ?usize, s: mlx.mlx_stream) anyerror!ssm_cache.SSMCheckpoint {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.restoreCheckpointIntoWithAlt(cache, idx, cp_pos, n_layers, alt_n_layers, s);
    }
    pub fn kdc_beginPoint(raw: *kv_call.DiskTierHandle, idx: usize, cp_pos: u32, n_layers: usize, sink: kv_call.PointSink, s: mlx.mlx_stream) anyerror!*kv_call.PointJobHandle {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return @ptrCast(try self.beginPoint(idx, cp_pos, n_layers, kv_disk_client.bitReinterpret(kv_disk_restore.PointSink, sink), s));
    }
    pub fn kdc_endPoint(raw: *kv_call.DiskTierHandle, job_raw: *kv_call.PointJobHandle, cache: *kv_cache.KVCache, s: mlx.mlx_stream) anyerror!void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.endPoint(@ptrCast(@alignCast(job_raw)), cache, s);
    }
    pub fn kdc_adoptSealedKvp(raw: *kv_call.DiskTierHandle, entry_id: u64, live_kvp_name: ?[]const u8, kvi_bytes: u64, kvp_bytes: u64) kv_call.KvpError!void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.adoptSealedKvp(entry_id, live_kvp_name, kvi_bytes, kvp_bytes);
    }
    pub fn kdc_dropUnadoptedKvp(raw: *kv_call.DiskTierHandle, entry_id: u64) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.dropUnadoptedKvp(entry_id);
    }
    pub fn kdc_openKvpBase(raw: *kv_call.DiskTierHandle, entry_id: u64) kv_call.KvpError!kv_disk_types.KvpBase {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.openKvpBase(entry_id);
    }
    pub fn kdc_closeKvpBase(raw: *kv_call.DiskTierHandle, base: *kv_disk_types.KvpBase) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.closeKvpBase(base);
    }
    pub fn kdc_pinKvpEntry(raw: *kv_call.DiskTierHandle, id: u64) kv_call.KvpError!void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.pinKvpEntry(id);
    }
    pub fn kdc_unpinKvpEntry(raw: *kv_call.DiskTierHandle, id: u64) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.unpinKvpEntry(id);
    }
    pub fn kdc_writeSegments(raw: *kv_call.DiskTierHandle, dir_abs: []const u8, letter: u8, list: *std.ArrayList(kv_call.NamedTensor), rows: u32, growthOf: kv_disk_types.GrowthAbiFn, ratio: u32, prev: kv_disk_types.SegPrev, kind: write_stats.Kind, s: mlx.mlx_stream) anyerror!kv_disk_types.SegResult {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.writeSegments(dir_abs, letter, @ptrCast(list), rows, growthOf, ratio, prev, kind, s);
    }
    pub fn kdc_linkSegFile(raw: *kv_call.DiskTierHandle, from: u64, to: u64, letter: u8, j: u32) bool {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.linkSegFile(from, to, letter, j);
    }
    pub fn kdc_deleteSegFiles(raw: *kv_call.DiskTierHandle, dir_abs: []const u8, letter: u8, from: usize, to: usize) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.deleteSegFiles(dir_abs, letter, from, to);
    }
    pub fn kdc_saveNamed(raw: *kv_call.DiskTierHandle, path: []u8, list: []kv_call.NamedTensor, meta: []const safetensors.MetaPair, kind: write_stats.Kind, s: mlx.mlx_stream) anyerror!u64 {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.saveNamed(path, @ptrCast(list), meta, kind, s);
    }
    pub fn kdc_joinSegments(raw: *kv_call.DiskTierHandle, tail: *const safetensors.Loaded, id: u64, letter: u8, n: usize, growthOf: kv_disk_types.GrowthAbiFn, ratio: u32, cpu: mlx.mlx_stream) ?safetensors.Loaded {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.joinSegments(tail, id, letter, n, growthOf, ratio, cpu);
    }
    pub fn kdc_chunkLanded(raw: *kv_call.DiskTierHandle, abs_path: []const u8, want_size: u64) bool {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.chunkLanded(abs_path, want_size);
    }
    pub fn kdc_restoreIntoHybrid(raw: *kv_call.DiskTierHandle, cache: *kv_cache.KVCache, ssm_entries: []ssm_cache.SSMCacheEntry, idx: usize, cp_pos: u32, s: mlx.mlx_stream) anyerror!u32 {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        return self.restoreIntoHybrid(cache, ssm_entries, idx, cp_pos, s);
    }

    // ── HotPrefixCache ──
    pub fn hc_deinit(raw: *kv_call.HotPrefixCacheHandle) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.deinit();
    }
    pub fn hc_clearRamEntries(raw: *kv_call.HotPrefixCacheHandle, reason: []const u8) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.clearRamEntries(reason);
    }
    pub fn hc_detachDiskOut(raw: *kv_call.HotPrefixCacheHandle, out_raw: *kv_call.DiskTierHandle) bool {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        const res = self.detachDisk() orelse return false;
        const out: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(out_raw));
        out.* = res;
        return true;
    }
    pub fn hc_invalidateAll(raw: *kv_call.HotPrefixCacheHandle, reason: []const u8) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.invalidateAll(reason);
    }
    pub fn hc_clearDisk(raw: *kv_call.HotPrefixCacheHandle) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.clearDisk();
    }
    pub fn hc_takeCommitMeta(raw: *kv_call.HotPrefixCacheHandle) prefix_cache_types.CommitMeta {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.takeCommitMeta();
    }
    pub fn hc_poisonUnreadable(d_raw: *kv_call.DiskTierHandle, idx: usize, ename: []const u8, refusals_before: u64) void {
        const d: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(d_raw));
        prefix_cache.HotPrefixCache.poisonUnreadable(d, idx, err_name.toError(ename), refusals_before);
    }
    pub fn hc_lookupImpl(
        raw: *kv_call.HotPrefixCacheHandle,
        target_cache: *kv_cache.KVCache,
        target_moe_seq_offset: *usize,
        rec: prefix_cache_types.Recurrent,
        caller_stream: mlx.mlx_stream,
        prompt_ids: []const u32,
        has_tools: bool,
        vision_key: u64,
        media_start: ?usize,
        media_chain: []const prefix_cache_types.MediaSpan,
        mtp_target: ?prefix_cache_types.SpecTarget,
        slot_id: ?usize,
        skip: bool,
        live_shared_ids: []const u64,
        disk_arm: prefix_cache_types.DiskArm,
    ) anyerror!prefix_cache_types.LookupResult {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.lookupImpl(target_cache, target_moe_seq_offset, rec, caller_stream, prompt_ids, has_tools, vision_key, media_start, media_chain, mtp_target, slot_id, skip, live_shared_ids, disk_arm);
    }
    pub fn hc_restoreEntry(raw: *const kv_call.HotPrefixCacheHandle, prompt: []const u32, key: prefix_cache_types.RestoreKey) prefix_cache_types.RestoreMatch {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.restoreEntry(prompt, key);
    }
    pub fn hc_reclaimableBytes(raw: *const kv_call.HotPrefixCacheHandle) u64 {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.reclaimableBytes();
    }
    pub fn hc_digestsAlloc(raw: *const kv_call.HotPrefixCacheHandle, allocator: std.mem.Allocator) anyerror![]prefix_cache_types.EntryDigest {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.digestsAlloc(allocator);
    }
    pub fn hc_recordsStamp(raw: *const kv_call.HotPrefixCacheHandle) u64 {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.recordsStamp();
    }
    pub fn hc_respelledPromptWithMedia(raw: *const kv_call.HotPrefixCacheHandle, a: std.mem.Allocator, prompt: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, media: prefix_cache_types.MediaRule, abi_sp: kv_call.AbiSpeller) anyerror!?prefix_cache_types.RespelledPrompt {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        const Unwrap = struct {
            sp: *const kv_call.AbiSpeller,
            fn isSpecial(ctx: *const anyopaque, id: u32) bool {
                const u: *const @This() = @ptrCast(@alignCast(ctx));
                return u.sp.is_special(u.sp.ctx, id);
            }
            fn decode(ctx: *const anyopaque, alloc: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
                const u: *const @This() = @ptrCast(@alignCast(ctx));
                return u.sp.decode(u.sp.ctx, &alloc, ids.ptr, ids.len, out).unwrap();
            }
        };
        const uw: Unwrap = .{ .sp = &abi_sp };
        const sp: prefix_policy.Speller = .{
            .ctx = &uw,
            .is_special = Unwrap.isSpecial,
            .decode = Unwrap.decode,
            .extra_specials = abi_sp.extra_specials,
        };
        return self.respelledPromptWithMedia(a, prompt, has_tools, quant, media, sp);
    }
    pub fn hc_checkoutRestored(raw: *kv_call.HotPrefixCacheHandle, slot_id: usize, partial_ok: bool, live_shared_ids: []const u64) bool {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.checkoutRestored(slot_id, partial_ok, live_shared_ids);
    }
    pub fn hc_donateCheckout(raw: *kv_call.HotPrefixCacheHandle, slot_id: usize) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.donateCheckout(slot_id);
    }
    pub fn hc_donatedBytes(raw: *const kv_call.HotPrefixCacheHandle, slot_id: usize) u64 {
        const self: *const prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.donatedBytes(slot_id);
    }
    pub fn hc_releaseCheckout(raw: *kv_call.HotPrefixCacheHandle, slot_id: usize, reason: []const u8) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.releaseCheckout(slot_id, reason);
    }
    pub fn hc_releaseCheckoutMoved(raw: *kv_call.HotPrefixCacheHandle, slot_id: usize, reason: []const u8) bool {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.releaseCheckoutMoved(slot_id, reason);
    }
    pub fn hc_retainNewEntry(raw: *kv_call.HotPrefixCacheHandle, entry: prefix_cache_types.Entry) anyerror!bool {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.retainNewEntry(entry);
    }
    pub fn hc_setBudget(raw: *kv_call.HotPrefixCacheHandle, max_kv_bytes: u64) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.setBudget(max_kv_bytes);
    }
    pub fn hc_setMaxEntries(raw: *kv_call.HotPrefixCacheHandle, max_entries: u32) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.setMaxEntries(max_entries);
    }
    pub fn hc_releaseSessions(raw: *kv_call.HotPrefixCacheHandle, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_types.MediaLimits, kv: ?kv_quant.KVQuantConfig, protect_ids: []const u64, reason: []const u8) u64 {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.releaseSessions(want, prompt, has_tools, media_limits, kv, protect_ids, reason);
    }
    pub fn hc_dropLastRestored(raw: *kv_call.HotPrefixCacheHandle) bool {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.dropLastRestored();
    }
    pub fn hc_dropQsaGapEntry(raw: ?*kv_call.HotPrefixCacheHandle) bool {
        const self: ?*prefix_cache.HotPrefixCache = if (raw) |p| @ptrCast(@alignCast(p)) else null;
        return prefix_cache.HotPrefixCache.dropQsaGapEntry(self);
    }
    pub fn hc_evictOldestForTokensDeferringSpill(raw: *kv_call.HotPrefixCacheHandle, tokens: u64, protect: []const u64) u64 {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.evictOldestForTokensDeferringSpill(tokens, protect);
    }
    pub fn hc_evictAtNoSpill(raw: *kv_call.HotPrefixCacheHandle, lru_idx: usize, reason: []const u8) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.evictAtNoSpill(lru_idx, reason);
    }
    pub fn hc_beginCheckout(e: *prefix_cache_types.Entry, slot_id: usize, kind: prefix_cache_types.Checkout.Kind) void {
        prefix_cache.HotPrefixCache.beginCheckout(e, slot_id, kind);
    }
    pub fn hc_sheddableCheckpointBytes(e: *const prefix_cache_types.Entry) u64 {
        return prefix_cache.HotPrefixCache.sheddableCheckpointBytes(e);
    }
    pub fn hc_flushDeferredEvicts(raw: *kv_call.HotPrefixCacheHandle, caller_stream: mlx.mlx_stream) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.flushDeferredEvicts(caller_stream);
    }
    pub fn hc_evictLruToAdmitProtecting(raw: *kv_call.HotPrefixCacheHandle, seq_tokens: u64, ctx: ?*anyopaque, fits: *const fn (?*anyopaque) callconv(.c) bool, protect_ids: []const u64) prefix_cache_types.EvictionReport {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.evictLruToAdmitProtecting(seq_tokens, ctx, fits, protect_ids);
    }
    pub fn hc_commitWithRing(raw: *kv_call.HotPrefixCacheHandle, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?prefix_cache_types.SpecCommit, prompt_len: usize, ring_cps: prefix_cache_types.SlotRingCps) anyerror!prefix_cache_types.CommitStatus {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        return self.commitWithRing(source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps);
    }
    pub fn hc_spillIdleEntries(raw: *kv_call.HotPrefixCacheHandle, caller_stream: mlx.mlx_stream) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.spillIdleEntries(caller_stream);
    }
    pub fn hc_writeThroughHybrid(raw: *kv_call.HotPrefixCacheHandle, kv_entries: []const kv_cache.KVCacheEntry, config: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media: prefix_cache_types.MediaStamp, restored: ?kv_disk_types.RestoredRows, cps: []ssm_cache.SSMCheckpoint, live_ssm: []const ssm_cache.SSMCacheEntry, flush_bound: u64, s: mlx.mlx_stream) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.writeThroughHybrid(kv_entries, config, prompt, has_tools, media, restored, cps, live_ssm, flush_bound, s);
    }
    pub fn hc_flushPendingDisk(raw: *kv_call.HotPrefixCacheHandle, caller_stream: mlx.mlx_stream) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.flushPendingDisk(caller_stream);
    }
    pub fn hc_flushDirtyEntries(raw: *kv_call.HotPrefixCacheHandle, caller_stream: mlx.mlx_stream, why: []const u8) void {
        const self: *prefix_cache.HotPrefixCache = @ptrCast(@alignCast(raw));
        self.flushDirtyEntries(caller_stream, why);
    }
};

const test_fns = struct {
    pub fn kdf_testClearVerified(raw: *const kv_call.DiskFsHandle) callconv(.c) void {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        kv_disk_fs.testClearVerified(self);
    }
    pub fn kdf_testFlipLastTensorByte(raw: *const kv_call.DiskFsHandle, path_ptr: [*]const u8, path_len: usize) callconv(.c) bool {
        const self: *const kv_disk_fs.Fs = @ptrCast(@alignCast(raw));
        kv_disk_fs.testFlipLastTensorByte(self, path_ptr[0..path_len]) catch return false;
        return true;
    }
    pub fn kdw_permitBytesPtr(raw: *kv_call.DiskWriterHandle) callconv(.c) *u64 {
        const self: *kv_disk_writer.Writer = @ptrCast(@alignCast(raw));
        return &self.permit_bytes;
    }
    pub fn kdc_armTestSpace(raw: *kv_call.DiskTierHandle, free_bytes: u64, total_bytes: u64) callconv(.c) void {
        const self: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
        self.armTestSpace(free_bytes, total_bytes);
    }
};

pub fn exportAll() void {
    comptime {
        unit_call.verifySigs(kv_call.Sigs, fns);
        unit_call.exportAll("sushi_kv_cache_io_", fns);
        if (@import("build_options").test_seams) {
            @export(&test_fns.kdf_testClearVerified, .{ .name = "sushi_kv_cache_io_test_kdf_clear_verified", .visibility = .hidden });
            @export(&test_fns.kdf_testFlipLastTensorByte, .{ .name = "sushi_kv_cache_io_test_kdf_flip_last_tensor_byte", .visibility = .hidden });
            @export(&test_fns.kdw_permitBytesPtr, .{ .name = "sushi_kv_cache_io_test_kdw_permit_bytes_ptr", .visibility = .hidden });
            @export(&test_fns.kdc_armTestSpace, .{ .name = "sushi_kv_cache_io_test_kdc_arm_test_space", .visibility = .hidden });
        }
    }
}
