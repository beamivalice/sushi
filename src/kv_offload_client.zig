//! Lightweight client facade for `src/kv_offload/{mod,pool,store,io_engine,window,warmup}.zig` (`kv_cache_io.o`).
const std = @import("std");
const builtin = @import("builtin");
pub const types = @import("kv_offload/types.zig");
const timeline = @import("timeline_trace.zig");
const governor_mod = @import("ssd_io_governor.zig");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");

pub const ReqSlot = types.ReqSlot;
pub const LayerOrd = types.LayerOrd;
pub const PageId = types.PageId;
pub const PageGeometry = types.PageGeometry;
pub const PageKey = types.PageKey;
pub const SlabId = types.SlabId;
pub const OffloadStats = types.OffloadStats;
pub const HostPlan = types.HostPlan;
pub const Error = types.ManagerError;
pub const FetchResult = types.FetchResult;
pub const Hydrated = types.Hydrated;
pub const Options = if (split.call_kv_cache_io_extern) kv_call.KvoOptions else @import("module_root").kv_cache_io_backend.kv_offload.Options;

inline fn localMod() type {
    return @import("module_root").kv_cache_io_backend.kv_offload;
}
inline fn localStore() type {
    return @import("module_root").kv_cache_io_backend.kv_offload_store;
}
inline fn localPool() type {
    return @import("module_root").kv_cache_io_backend.kv_offload_pool;
}
inline fn localWindow() type {
    return @import("module_root").kv_cache_io_backend.kv_offload_window;
}

pub const window = struct {
    pub const W_INFLIGHT = types.W_INFLIGHT;
    pub const Health = types.WindowHealth;
    pub const SlotState = types.WindowSlotState;
    pub const Error = types.WindowError;
    pub const Slot = types.WindowSlot;

    pub const Ring = if (split.call_kv_cache_io_extern) RingClient else @import("module_root").kv_cache_io_backend.kv_offload_window.Ring;
    pub const RingClient = opaque {
        pub fn acquire(self: *RingClient, timeout_ns: ?u64) types.WindowError!*Slot {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringAcquire", .{ @as(*kv_call.KvoRingHandle, @ptrCast(self)), timeout_ns });
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            return impl.acquire(timeout_ns);
        }
        pub fn commit(self: *RingClient, slot: *Slot, commit_seq: u64, unpin_seq: u64) types.WindowError!void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringCommit", .{ @as(*kv_call.KvoRingHandle, @ptrCast(self)), slot, commit_seq, unpin_seq });
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            return impl.commit(slot, commit_seq, unpin_seq);
        }
        pub fn observeGpuStep(self: *RingClient, v: u64) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringObserveGpuStep", .{ @as(*kv_call.KvoRingHandle, @ptrCast(self)), v });
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            impl.observeGpuStep(v);
        }
        pub fn heldPins(self: *RingClient) u32 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringHeldPins", .{@as(*kv_call.KvoRingHandle, @ptrCast(self))});
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            return impl.heldPins();
        }
        pub fn reset(self: *RingClient, gpu_step_base: u64) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringReset", .{ @as(*kv_call.KvoRingHandle, @ptrCast(self)), gpu_step_base });
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            impl.reset(gpu_step_base);
        }
        pub fn commitDeferredSlots(self: *RingClient, slots: []const *Slot, unpin_seq: u64) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringCommitDeferredSlots", .{ @as(*kv_call.KvoRingHandle, @ptrCast(self)), slots, unpin_seq });
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            impl.commitDeferredSlots(slots, unpin_seq);
        }
        pub fn prepareNonDeferredSlot(self: *RingClient) types.WindowError!bool {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringPrepareNonDeferredSlot", .{@as(*kv_call.KvoRingHandle, @ptrCast(self))});
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            return impl.prepareNonDeferredSlot();
        }
        pub fn reselectFreeSlot(self: *RingClient) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_ringReselectFreeSlot", .{@as(*kv_call.KvoRingHandle, @ptrCast(self))});
            const impl: *localWindow().Ring = @ptrCast(@alignCast(self));
            impl.reselectFreeSlot();
        }
    };
};

pub const io_engine = struct {
    pub const default_workers = types.default_workers;
    pub const ReadReq = types.ReadReq;
    pub const Prio = types.Prio;
    pub const BatchResult = types.BatchResult;
    pub const FlushStatus = types.FlushStatus;

    extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    pub fn setThreadUserInteractiveQos() void {
        if (comptime builtin.os.tag == .macos) _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
};

pub const pool = struct {
    pub const State = types.PoolState;
    pub const Error = types.PoolError;
    pub const Census = types.PoolCensus;

    pub const Pool = if (split.call_kv_cache_io_extern) PoolClient else @import("module_root").kv_cache_io_backend.kv_offload_pool.Pool;
    pub const PoolClient = opaque {
        pub fn slabBytes(self: *PoolClient, id: SlabId) []u8 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolSlabBytes", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), id });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.slabBytes(id);
        }
        pub fn lookupPin(self: *PoolClient, key: PageKey) ?SlabId {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolLookupPin", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), key });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.lookupPin(key);
        }
        pub fn unpinSlab(self: *PoolClient, id: SlabId) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolUnpinSlab", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), id });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            impl.unpinSlab(id);
        }
        pub fn occupiedCount(self: *PoolClient) u32 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolOccupiedCount", .{@as(*kv_call.KvoPoolHandle, @ptrCast(self))});
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.occupiedCount();
        }
        pub fn nSlabs(self: *PoolClient) u32 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolNSlabs", .{@as(*kv_call.KvoPoolHandle, @ptrCast(self))});
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.n_slabs;
        }
        pub fn census(self: *PoolClient) Census {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolCensus", .{@as(*kv_call.KvoPoolHandle, @ptrCast(self))});
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.census();
        }
        pub fn traceSnap(self: *PoolClient) timeline.KvPoolTraceSnap {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolTraceSnap", .{@as(*kv_call.KvoPoolHandle, @ptrCast(self))});
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.traceSnap();
        }
        pub fn residentBatch(self: *PoolClient, req_slot: u8, req_gen: u32, layer: u8, pages: []const u32, out: []bool) u32 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolResidentBatch", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), req_slot, req_gen, layer, pages, out });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.residentBatch(req_slot, req_gen, layer, pages, out);
        }
        pub fn invalidateFromPageLayer(self: *PoolClient, req_slot: u8, req_gen: u32, layer: u8, first_page: u32) u32 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolInvalidateFromPageLayer", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), req_slot, req_gen, layer, first_page });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.invalidateFromPageLayer(req_slot, req_gen, layer, first_page);
        }
        pub fn stateOf(self: *PoolClient, id: SlabId) State {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolStateOf", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), id });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.stateOf(id);
        }
        pub fn isResident(self: *PoolClient, key: PageKey) bool {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolIsResident", .{ @as(*kv_call.KvoPoolHandle, @ptrCast(self)), key });
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.isResident(key);
        }
        pub fn verify(self: *PoolClient) anyerror!void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_poolVerify", .{@as(*kv_call.KvoPoolHandle, @ptrCast(self))});
            const impl: *localPool().Pool = @ptrCast(@alignCast(self));
            return impl.verify();
        }
    };
};

pub const warmup = struct {
    pub const budget_percent = types.warmup_budget_percent;
    pub const budgetSlabs = types.warmupBudgetSlabs;
    pub const TailPlan = types.TailPlan;
    pub const tailPlan = types.warmupTailPlan;
    pub const Touch = types.WarmupTouch;

    pub const Warmer = struct {
        pool: *pool.Pool,
        budget: u32,
        touched: u32 = 0,

        pub fn init(p: *pool.Pool, active_reqs: u32) Warmer {
            return .{ .pool = p, .budget = budgetSlabs(p.nSlabs(), active_reqs) };
        }
        pub fn setActiveReqs(self: *Warmer, active_reqs: u32) void {
            self.budget = budgetSlabs(self.pool.nSlabs(), active_reqs);
        }
        pub fn remaining(self: *const Warmer) u32 {
            return self.budget -| self.touched;
        }
        pub fn touch(self: *Warmer, key: PageKey) Touch {
            if (self.touched >= self.budget) return .capped;
            const id = self.pool.lookupPin(key) orelse return .absent;
            self.pool.unpinSlab(id);
            self.touched += 1;
            return .touched;
        }
        pub fn warmLayer(self: *Warmer, req_slot: u8, req_gen: u32, layer: u8, plan: TailPlan) u32 {
            var n: u32 = 0;
            var p: u32 = plan.first_page;
            const end = plan.first_page + plan.pages_per_layer;
            while (p < end) : (p += 1) {
                switch (self.touch(.fromRaw(req_slot, layer, req_gen, p))) {
                    .touched => n += 1,
                    .absent => {},
                    .capped => break,
                }
            }
            return n;
        }
    };
};

pub const store = struct {
    pub const Error = types.StoreError;
    pub const Loc = types.StoreLoc;
    pub const WriteResult = types.StoreWriteResult;
    pub const Options = if (split.call_kv_cache_io_extern) kv_call.KvoStoreOptions else @import("module_root").kv_cache_io_backend.kv_offload_store.Options;

    pub fn nextLiveInstanceId() u64 {
        const counter = types.next_live_instance_id_cell.get();
        const id = counter.fetchAdd(1, .monotonic);
        return if (id == 0) counter.fetchAdd(1, .monotonic) else id;
    }

    pub fn crc32c(bytes: []const u8) u32 {
        return std.hash.crc.@"CRC-32/ISCSI".hash(bytes);
    }

    pub fn openKvpDirFd(root: []const u8, create: bool) types.StoreError!c_int {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_storeOpenKvpDirFd", .{ root, create });
        return localStore().openKvpDirFd(root, create);
    }

    pub const Base = if (split.call_kv_cache_io_extern) BaseClient else @import("module_root").kv_cache_io_backend.kv_offload_store.Base;
    pub const BaseClient = struct {
        gpa: std.mem.Allocator,
        fd: ?std.posix.fd_t,
        entry_id: u64,
        page_bytes: u32,
        layers: u32,
        max_pages: u32,
        base_entry_id: u64,
        base_pages: u32,
        file_pages: u32,
        index: []u32,
        page_crc: []u32,
        parent: ?*BaseClient,

        pub fn close(self: *BaseClient) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_baseClose", .{@as(*kv_call.KvoBaseHandle, @ptrCast(self))});
            const impl: *localStore().Base = @ptrCast(@alignCast(self));
            impl.close();
        }
        pub fn locate(self: *const BaseClient, layer: u32, page: u32) ?Loc {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_baseLocate", .{ @as(*const kv_call.KvoBaseHandle, @ptrCast(self)), layer, page });
            const impl: *const localStore().Base = @ptrCast(@alignCast(self));
            return impl.locate(layer, page);
        }
        pub fn pageBytes(self: *const BaseClient) u32 {
            return self.page_bytes;
        }
        pub fn layersCount(self: *const BaseClient) u32 {
            return self.layers;
        }
    };

    pub const Delta = if (split.call_kv_cache_io_extern) DeltaClient else @import("module_root").kv_cache_io_backend.kv_offload_store.Delta;
    pub const DeltaClient = struct {
        store: *anyopaque,
        fd: ?std.posix.fd_t,
        req_slot: u8,
        req_gen: u32,
        name: [96:0]u8 = undefined,
        name_len: u8 = 0,
        index: []u32,
        index_crc: []u32,
        file_pages: u32 = 0,
        base: ?*BaseClient,
        base_limit: u32,
        base_limits: []u32,
        hi_page: u32 = 0,
        dead_pages: u32 = 0,
        sealed: bool = false,

        pub fn abandon(self: *DeltaClient) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_deltaAbandon", .{@as(*kv_call.KvoDeltaHandle, @ptrCast(self))});
            const impl: *localStore().Delta = @ptrCast(@alignCast(self));
            impl.abandon();
        }
        pub fn destroy(self: *DeltaClient) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_deltaDestroy", .{@as(*kv_call.KvoDeltaHandle, @ptrCast(self))});
            const impl: *localStore().Delta = @ptrCast(@alignCast(self));
            impl.destroy();
        }
        pub fn appendPages(self: *DeltaClient, pages: []const []const u8, crc_out: []u32, force: bool) types.StoreError!WriteResult {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_deltaAppendPages", .{ @as(*kv_call.KvoDeltaHandle, @ptrCast(self)), pages, crc_out, force });
            const impl: *localStore().Delta = @ptrCast(@alignCast(self));
            return impl.appendPages(pages, crc_out, force);
        }
        pub fn commit(self: *DeltaClient, layer: u32, page: u32, file_idx: u32, crc: u32) void {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_deltaCommit", .{ @as(*kv_call.KvoDeltaHandle, @ptrCast(self)), layer, page, file_idx, crc });
            const impl: *localStore().Delta = @ptrCast(@alignCast(self));
            impl.commit(layer, page, file_idx, crc);
        }
        pub fn seal(self: *DeltaClient, entry_id: u64) types.StoreError!u64 {
            if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_deltaSeal", .{ @as(*kv_call.KvoDeltaHandle, @ptrCast(self)), entry_id });
            const impl: *localStore().Delta = @ptrCast(@alignCast(self));
            return impl.seal(entry_id);
        }
    };

    pub const Store = if (split.call_kv_cache_io_extern) StoreClient else @import("module_root").kv_cache_io_backend.kv_offload_store.Store;
    pub const StoreClient = struct {
        ptr: *kv_call.KvoStoreHandle,
        gpa: std.mem.Allocator,

        pub fn open(gpa: std.mem.Allocator, root: []const u8, opts: kv_call.KvoStoreOptions) types.StoreError!StoreClient {
            if (comptime split.call_kv_cache_io_extern) {
                return .{ .ptr = try kv_call.call("kvo_storeOpen", .{ gpa, root, opts }), .gpa = gpa };
            }
            const LS = localStore();
            const p = try gpa.create(LS.Store);
            errdefer gpa.destroy(p);
            p.* = try LS.Store.open(gpa, root, .{
                .page_bytes = opts.page_bytes,
                .layers = opts.layers,
                .max_pages = opts.max_pages,
                .gov = opts.gov,
                .verify_reads = opts.verify_reads,
                .live_instance_id = opts.live_instance_id,
            });
            return .{ .ptr = @ptrCast(p), .gpa = gpa };
        }

        pub fn openAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, opts: kv_call.KvoStoreOptions) types.StoreError!StoreClient {
            if (comptime split.call_kv_cache_io_extern) {
                return .{ .ptr = try kv_call.call("kvo_storeOpenAtDir", .{ gpa, kvp_dir, opts }), .gpa = gpa };
            }
            const LS = localStore();
            const p = try gpa.create(LS.Store);
            errdefer gpa.destroy(p);
            p.* = try LS.Store.openAtDir(gpa, kvp_dir, .{
                .page_bytes = opts.page_bytes,
                .layers = opts.layers,
                .max_pages = opts.max_pages,
                .gov = opts.gov,
                .verify_reads = opts.verify_reads,
                .live_instance_id = opts.live_instance_id,
            });
            return .{ .ptr = @ptrCast(p), .gpa = gpa };
        }

        pub fn close(self: *StoreClient) void {
            if (comptime split.call_kv_cache_io_extern) {
                kv_call.call("kvo_storeClose", .{ self.ptr, self.gpa });
                return;
            }
            const LS = localStore();
            const impl: *LS.Store = @ptrCast(@alignCast(self.ptr));
            impl.close();
            self.gpa.destroy(impl);
        }

        pub fn createDelta(self: *StoreClient, req_slot: u8, req_gen: u32, base: ?*BaseClient, base_limit: u32) types.StoreError!*DeltaClient {
            if (comptime split.call_kv_cache_io_extern) {
                const b: ?*kv_call.KvoBaseHandle = if (base) |bp| @ptrCast(bp) else null;
                return @ptrCast(@alignCast(try kv_call.call("kvo_storeCreateDelta", .{ self.ptr, req_slot, req_gen, b, base_limit })));
            }
            const LS = localStore();
            const impl: *LS.Store = @ptrCast(@alignCast(self.ptr));
            const b: ?*LS.Base = if (base) |bp| @ptrCast(@alignCast(bp)) else null;
            return @ptrCast(@alignCast(try impl.createDelta(req_slot, req_gen, b, base_limit)));
        }

        pub fn openBaseAtDir(gpa: std.mem.Allocator, kvp_dir: []const u8, entry_id: u64) types.StoreError!*BaseClient {
            if (comptime split.call_kv_cache_io_extern) return @ptrCast(@alignCast(try kv_call.call("kvo_storeOpenBaseAtDir", .{ gpa, kvp_dir, entry_id })));
            return @ptrCast(@alignCast(try localStore().Store.openBaseAtDir(gpa, kvp_dir, entry_id)));
        }
    };
};

pub const Manager = if (split.call_kv_cache_io_extern) ManagerClient else @import("module_root").kv_cache_io_backend.kv_offload.Manager;
pub const ManagerClient = opaque {
    pub const Base = types.ManagerBase;

    pub fn create(gpa: std.mem.Allocator, opts: kv_call.KvoOptions) Error!*ManagerClient {
        if (comptime split.call_kv_cache_io_extern) return @ptrCast(try kv_call.call("kvo_mgrCreate", .{ gpa, opts }));
        const LM = localMod();
        return @ptrCast(try LM.ManagerClient.create(gpa, .{
            .geometry = opts.geometry,
            .n_slabs = opts.n_slabs,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .dir = opts.dir,
            .w_max = opts.w_max,
            .lru_headroom_slabs = opts.lru_headroom_slabs,
            .flush_watermark_percent = opts.flush_watermark_percent,
            .verify_reads = opts.verify_reads,
            .max_fetch = opts.max_fetch,
            .gov = opts.gov,
            .backing = opts.backing,
            .alloc_wait_ms = opts.alloc_wait_ms,
            .fill_wait_ms = opts.fill_wait_ms,
            .offloaded_layers = opts.offloaded_layers,
        }));
    }

    pub fn destroy(self: *ManagerClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrDestroy", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.destroy();
    }

    pub fn poolPtr(self: *ManagerClient) *pool.PoolClient {
        if (comptime split.call_kv_cache_io_extern) return @ptrCast(kv_call.call("kvo_mgrPoolPtr", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))}));
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return @ptrCast(&impl.pool);
    }

    pub fn ringPtr(self: *ManagerClient) *window.RingClient {
        if (comptime split.call_kv_cache_io_extern) return @ptrCast(kv_call.call("kvo_mgrRingPtr", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))}));
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return @ptrCast(&impl.ring);
    }

    pub fn governor(self: *const ManagerClient) *governor_mod.Governor {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrGovernor", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.gov;
    }

    pub fn dir(self: *const ManagerClient) ?[]const u8 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrDir", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.opts.dir;
    }

    pub fn pageBytes(self: *const ManagerClient) u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrPageBytes", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.st.page_bytes;
    }

    pub fn maxPages(self: *const ManagerClient) u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrMaxPages", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.st.max_pages;
    }

    pub fn verifyReads(self: *const ManagerClient) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrVerifyReads", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.st.verify_reads;
    }

    pub fn devLabel(self: *const ManagerClient) []const u8 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrDevLabel", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.st.devLabel();
    }

    pub fn engineReads(self: *const ManagerClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrEngineReads", .{@as(*const kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *const localMod().Manager = @ptrCast(@alignCast(self));
        return impl.engine.reads.load(.monotonic);
    }

    pub fn preadBatch(self: *ManagerClient, reqs: []io_engine.ReadReq, prio: io_engine.Prio) io_engine.BatchResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrPreadBatch", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), reqs, prio });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.engine.preadBatch(reqs, prio);
    }

    pub fn beginRequest(self: *ManagerClient, req_slot: u8, req_gen: u32, base: ?Base) Error!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrBeginRequest", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, req_gen, base });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.beginRequest(req_slot, req_gen, base);
    }

    pub fn attachExternalBase(self: *ManagerClient, req_slot: u8, base: *store.BaseClient, layer_base_limits: []const u32) Error!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrAttachExternalBase", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, @as(*kv_call.KvoBaseHandle, @ptrCast(base)), layer_base_limits });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.attachExternalBase(req_slot, @ptrCast(@alignCast(base)), layer_base_limits);
    }

    pub fn endRequest(self: *ManagerClient, req_slot: u8, commit_entry: ?u64) Error!u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrEndRequest", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, commit_entry });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.endRequest(req_slot, commit_entry);
    }

    pub fn allocTail(self: *ManagerClient, req_slot: u8, layer: u8, page_id: u32) Error!SlabId {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrAllocTail", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, page_id });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.allocTail(req_slot, layer, page_id);
    }

    pub fn sealTail(self: *ManagerClient, slab: SlabId) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrSealTail", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), slab });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.sealTail(slab);
    }

    pub fn releaseTail(self: *ManagerClient, slab: SlabId) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrReleaseTail", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), slab });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.releaseTail(slab);
    }

    pub fn retagTail(self: *ManagerClient, slab: SlabId, new_page_id: u32) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrRetagTail", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), slab, new_page_id });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.retagTail(slab, new_page_id);
    }

    pub fn fetch(self: *ManagerClient, req_slot: u8, layer: u8, pages: []const u32, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrFetch", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, pages, phys_out, win });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.fetch(req_slot, layer, pages, phys_out, win);
    }

    pub fn fetchSpeculative(self: *ManagerClient, req_slot: u8, layer: u8, pages: []const u32, committed_count: usize, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrFetchSpeculative", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, pages, committed_count, phys_out, win });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.fetchSpeculative(req_slot, layer, pages, committed_count, phys_out, win);
    }

    pub fn fetchPrefill(self: *ManagerClient, req_slot: u8, layer: u8, pages: []const u32, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrFetchPrefill", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, pages, phys_out, win });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.fetchPrefill(req_slot, layer, pages, phys_out, win);
    }

    pub fn prefetch(self: *ManagerClient, req_slot: u8, layer: u8, pages: []const u32) Error!FetchResult {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrPrefetch", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, pages });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.prefetch(req_slot, layer, pages);
    }

    pub fn truncate(self: *ManagerClient, req_slot: u8, keep_pages: u32) Error!u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrTruncate", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, keep_pages });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.truncate(req_slot, keep_pages);
    }

    pub fn truncateLayer(self: *ManagerClient, req_slot: u8, layer: u8, keep_pages: u32) Error!u32 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrTruncateLayer", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, keep_pages });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.truncateLayer(req_slot, layer, keep_pages);
    }

    pub fn hydrateFrozenLayerFrom(self: *ManagerClient, req_slot: u8, layer: u8, first_page: u32, total_pages: u32, template_pages: []const []const u8) Error!u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrHydrateFrozenLayerFrom", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, first_page, total_pages, template_pages });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.hydrateFrozenLayerFrom(req_slot, layer, first_page, total_pages, template_pages);
    }

    pub fn hydrateBoundary(self: *ManagerClient, req_slot: u8, layer: u8, page_id: u32, dst: []u8) Error!Hydrated {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrHydrateBoundary", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, layer, page_id, dst });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.hydrateBoundary(req_slot, layer, page_id, dst);
    }

    pub fn replaceSealedPageWithTail(self: *ManagerClient, req_slot: u8, req_gen: u32, layer_ord: u8, pg: u32, slab: SlabId) Error!void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrReplaceSealedPageWithTail", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), req_slot, req_gen, layer_ord, pg, slab });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.replaceSealedPageWithTail(req_slot, req_gen, layer_ord, pg, slab);
    }

    pub fn flushStep(self: *ManagerClient, ignore_watermark: bool) io_engine.FlushStatus {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrFlushStep", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), ignore_watermark });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.flushStep(ignore_watermark);
    }

    pub fn flushAll(self: *ManagerClient, timeout_ms: u64) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrFlushAll", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), timeout_ms });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.flushAll(timeout_ms);
    }

    pub fn poison(self: *ManagerClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrPoison", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.poison();
    }

    pub fn abort(self: *ManagerClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrAbort", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.abort();
    }

    pub fn stats(self: *ManagerClient) OffloadStats {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrStats", .{@as(*kv_call.KvoMgrHandle, @ptrCast(self))});
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        return impl.stats();
    }

    pub fn setSlotClosingForTest(self: *ManagerClient, slot: u8, v: bool) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_mgrSetSlotClosing", .{ @as(*kv_call.KvoMgrHandle, @ptrCast(self)), slot, v });
        const impl: *localMod().Manager = @ptrCast(@alignCast(self));
        impl.setSlotClosingForTest(slot, v);
    }
};

pub fn hostPredict(prev_pages: []const u32, page_count: u32, out: []u32) usize {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("kvo_hostPredict", .{ prev_pages, page_count, out });
    return localMod().hostPredict(prev_pages, page_count, out);
}
