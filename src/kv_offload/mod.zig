//! `KvOffloadManager`: the engine-neutral KV offload facade over the slab pool, the SSD page store, the I/O engine and
//! the encode-ahead window ring. Hosts and arch glue talk to this; everything under it is host-testable.
//!
//! Life of a page. An arch appends tokens into a pinned *tail frame* in the pool (`allocTail`); when the page is
//! full `sealTail` turns it into a dirty resident page. The flush worker writes dirty pages to the request's delta
//! file, but only once the pool is more than `flush_watermark_percent` occupied (0 SSD writes while the active pages
//! fit) and only while the governor says no read is in flight; the page becomes evictable once its bytes and its
//! index entry are on record. `fetch` pins the pages a sparse layer needs (pool hits cost nothing; misses are
//! offset-sorted and read in one `W <= 16` batch straight into slabs) and hands their slab ids to the window.
//! `truncate` rolls a request back (pool pages dropped, file index cleared, boundary page hydratable) and
//! `endRequest` either seals the delta into a cached entry by `rename()` or throws it away.
//!
//! Locking. `mu` guards the slot table and every delta's index; `fetch_mu` serializes fetches (they share scratch);
//! the pool and the ring have their own locks. Order: `mu` -> pool. File I/O never runs under `mu` except the
//! one-off forced flush at commit. The window ring's unpin never takes `mu` or the pool lock.
//! MLX-free and arch-free; zero heap allocation after `create`.

const std = @import("std");
const build_options = @import("build_options");
pub const types = @import("types.zig");
pub const pool = @import("pool.zig");
pub const store = @import("store.zig");
pub const io_engine = @import("io_engine.zig");
pub const window = @import("window.zig");
pub const warmup = @import("warmup.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const io_util = @import("../io_util.zig");
const test_wait = @import("../test_wait.zig");
const timeline = @import("../timeline_trace.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const ReqSlot = types.ReqSlot;
pub const LayerOrd = types.LayerOrd;
pub const PageId = types.PageId;
pub const PageGeometry = types.PageGeometry;
pub const PageKey = types.PageKey;
pub const SlabId = types.SlabId;
pub const OffloadStats = types.OffloadStats;
pub const HostPlan = types.HostPlan;

pub const Options = struct {
    geometry: PageGeometry,
    n_slabs: u32,
    /// Concurrent requests (`req_slot < max_slots`).
    max_slots: u8 = 4,
    /// Largest `page_id + 1` per layer per request.
    max_pages: u32,
    /// Sidecar root (`<dir>/kvp/` holds the page files). Required: a pool without an SSD tier cannot evict.
    dir: ?[]const u8,
    w_max: usize = io_engine.default_workers,
    lru_headroom_slabs: u32 = 4,
    /// Flushing starts when more than this share of the pool is occupied (plan §1: 0 writes while pages fit).
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    /// Largest page list one `fetch` takes (`0`: `geometry.max_unique_pages_per_window`).
    max_fetch: u32 = 0,
    gov: ?*governor_mod.Governor = null,
    /// External `MTLStorageModeShared` buffer memory for the slab pool (null: host-allocated).
    backing: ?[]align(4096) u8 = null,
    /// How long `allocTail` waits for a flush to free a slab before giving up.
    alloc_wait_ms: u32 = 2000,
    /// How long a fetch waits for another fetch's read into a shared slab to land.
    fill_wait_ms: u32 = 5000,
    /// Optional explicit layer count for soft per-layer `protected` fairness cap (`0`: uses `geometry.offloaded_layers`).
    offloaded_layers: u16 = 0,
};

pub const Error = types.ManagerError;
pub const FetchResult = types.FetchResult;
pub const Hydrated = types.Hydrated;

pub const ActiveSlot = struct {
    gen: u32,
    delta: *store.Delta,
};

pub const SlotState = union(enum) {
    idle,
    active: ActiveSlot,
    closing: ActiveSlot,

    pub inline fn activeSlot(self: SlotState) ?ActiveSlot {
        return switch (self) {
            .active => |a| a,
            .idle, .closing => null,
        };
    }

    pub inline fn anySlot(self: SlotState) ?ActiveSlot {
        return switch (self) {
            .active, .closing => |a| a,
            .idle => null,
        };
    }
};

const flush_batch = 32;

pub const Manager = struct {
    gpa: std.mem.Allocator,
    opts: Options,
    layers: u32,
    pool: pool.Pool,
    st: store.Store,
    engine: *io_engine.IoEngine,
    ring: window.Ring,
    gov: *governor_mod.Governor,
    slots: []SlotState,
    // Under mu, invalidates background plans located before a rollback of this slot and layer.
    layer_trunc_epoch: []u64,
    test_before_bg_dispatch: if (build_options.test_seams) ?*const fn (*Manager) Error!void else void = if (build_options.test_seams) null else {},
    mu: std.Io.Mutex = .init,
    flush_cv: std.Io.Condition = .init,
    flush_inflight: u32 = 0,
    destroying: std.atomic.Value(bool) = .init(false),
    /// Fetches/hydrations past their slot check: they hold file descriptors of the slot's delta, so `endRequest`
    /// (which closes them) waits for these to finish.
    read_inflight: u32 = 0,
    /// One flush pass at a time: the delta file is append-only, so two writers would interleave file pages.
    flush_mu: std.Io.Mutex = .init,
    fetch_mu: std.Io.Mutex = .init,
    reqs: []io_engine.ReadReq,
    miss_crc: []u32,
    miss_slab: []SlabId,
    miss_used: []bool,
    miss_indices: []u32,
    flush_errors: std.atomic.Value(u64) = .init(0),

    fn truncEpochIdx(self: *const Manager, req_slot: u8, layer: u8) usize {
        return @as(usize, req_slot) * self.layers + layer;
    }

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    /// Builds the manager (heap-pinned: the store, pool and ring point into it). The governor learns KV offload is
    /// live, which clamps expert reads' coalesce window.
    pub fn create(gpa: std.mem.Allocator, opts: Options) Error!*Manager {
        if (!opts.geometry.valid() or opts.geometry.offloaded_layers == 0 or opts.max_slots == 0 or opts.max_pages == 0) return error.InvalidSlot;
        const root_dir = opts.dir orelse return error.NoStore;
        const required = opts.geometry.requiredSlabs(opts.max_slots, opts.lru_headroom_slabs);
        const effective_slabs: u64 = if (opts.backing) |b| b.len / opts.geometry.page_bytes else opts.n_slabs;
        if (effective_slabs < required) return error.PoolTooSmall;
        const gov = opts.gov orelse governor_mod.global();
        const max_fetch: u32 = if (opts.max_fetch != 0) opts.max_fetch else @max(opts.geometry.max_unique_pages_per_window, 1);

        const self = try gpa.create(Manager);
        errdefer gpa.destroy(self);
        const dir_owned = try gpa.dupe(u8, root_dir);
        errdefer gpa.free(dir_owned);
        var owned_opts = opts;
        owned_opts.dir = dir_owned;
        var p = if (opts.backing) |b| try pool.Pool.initExternal(gpa, b, opts.geometry.page_bytes) else try pool.Pool.init(gpa, .{ .n_slabs = opts.n_slabs, .page_bytes = opts.geometry.page_bytes });
        errdefer p.deinit();
        p.setOffloadedLayers(if (opts.offloaded_layers != 0) opts.offloaded_layers else opts.geometry.offloaded_layers);
        var st = try store.Store.open(gpa, root_dir, .{
            .page_bytes = opts.geometry.page_bytes,
            .layers = opts.geometry.offloaded_layers,
            .max_pages = opts.max_pages,
            .gov = gov,
            .verify_reads = opts.verify_reads,
            .live_instance_id = store.nextLiveInstanceId(),
        });
        errdefer st.close();
        _ = st.sweepDeadLive();
        const engine = try io_engine.IoEngine.create(gpa, .{ .w_max = opts.w_max, .gov = gov });
        errdefer engine.destroy();
        const slots = try gpa.alloc(SlotState, opts.max_slots);
        errdefer gpa.free(slots);
        @memset(slots, .idle);
        const layer_trunc_epoch = try gpa.alloc(u64, @as(usize, opts.max_slots) * opts.geometry.offloaded_layers);
        errdefer gpa.free(layer_trunc_epoch);
        @memset(layer_trunc_epoch, 0);
        const reqs = try gpa.alloc(io_engine.ReadReq, max_fetch);
        errdefer gpa.free(reqs);
        const crcs = try gpa.alloc(u32, max_fetch);
        errdefer gpa.free(crcs);
        const miss_slab = try gpa.alloc(SlabId, max_fetch);
        errdefer gpa.free(miss_slab);
        const miss_used = try gpa.alloc(bool, max_fetch);
        errdefer gpa.free(miss_used);
        const miss_indices = try gpa.alloc(u32, max_fetch);
        errdefer gpa.free(miss_indices);
        @memset(miss_used, false);
        self.* = .{
            .gpa = gpa,
            .opts = owned_opts,
            .layers = opts.geometry.offloaded_layers,
            .pool = p,
            .st = st,
            .engine = engine,
            .ring = undefined,
            .gov = gov,
            .slots = slots,
            .layer_trunc_epoch = layer_trunc_epoch,
            .reqs = reqs,
            .miss_crc = crcs,
            .miss_slab = miss_slab,
            .miss_used = miss_used,
            .miss_indices = miss_indices,
        };
        // `self.pool` is final now: the ring keeps a pointer to it.
        self.ring = try window.Ring.init(gpa, &self.pool, .{ .pins_per_window = max_fetch, .phys_per_window = max_fetch });
        engine.setFlusher(self, flushThunk);
        gov.setKvOffloadActive(true);
        return self;
    }

    /// Stops the workers, abandons any request still open (its live file is deleted), and frees everything.
    pub fn destroy(self: *Manager) void {
        self.gov.setKvOffloadActive(false);
        // Quiesce the flush worker before freeing pool/store/slots: it may be mid-`flushStep`
        // appending to a delta file. Acquiring `flush_mu` waits out any in-flight pass, and
        // `flush_inflight == 0` under `mu` proves no flush still references the delta/pool.
        {
            const io_ = io();
            self.destroying.store(true, .release);
            self.flush_mu.lockUncancelable(io_);
            self.mu.lockUncancelable(io_);
            while (self.flush_inflight != 0) self.flush_cv.wait(io_, &self.mu) catch {};
            self.mu.unlock(io_);
            self.flush_mu.unlock(io_);
        }
        self.engine.destroy();
        self.ring.deinit();
        for (self.slots) |*s| {
            switch (s.*) {
                .idle => {},
                .active, .closing => |a| a.delta.abandon(),
            }
            s.* = .idle;
        }
        self.pool.deinit();
        self.st.close();
        const gpa = self.gpa;
        if (self.opts.dir) |d| gpa.free(d);
        gpa.free(self.layer_trunc_epoch);
        gpa.free(self.slots);
        gpa.free(self.reqs);
        gpa.free(self.miss_crc);
        gpa.free(self.miss_slab);
        gpa.free(self.miss_used);
        gpa.free(self.miss_indices);
        gpa.destroy(self);
    }

    // ---------------------------------------------------------------- requests

    pub const Base = types.ManagerBase;

    /// Starts request `req_gen` in `req_slot`, optionally restored from sealed entry `base.entry_id` (its first
    /// `prefix_pages` pages are read in place, never copied).
    pub fn beginRequest(self: *Manager, req_slot: u8, req_gen: u32, base: ?Base) Error!void {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const s = &self.slots[req_slot];
        if (s.* != .idle) return error.SlotBusy;
        var b: ?*store.Base = null;
        if (base) |bb| b = try self.st.openBase(bb.entry_id);
        errdefer if (b) |x| x.close();
        const delta = try self.st.createDelta(req_slot, req_gen, b, if (base) |bb| bb.prefix_pages else 0);
        s.* = .{ .active = .{ .gen = req_gen, .delta = delta } };
    }

    /// Attaches an externally opened sealed `store.Base` (e.g. from `DiskTier`'s `<root>/kvp/` sidecar)
    /// to an already-active `req_slot` so large prefix restores page directly from SSD with zero copy.
    /// `layer_base_limits[l]` is the number of full immutable prefix pages served from `base` for layer `l`
    /// (floor division, excluding any partial boundary page hydrated into a tail slab).
    /// Takes ownership of `base` (closed on `endRequest`).
    pub fn attachExternalBase(self: *Manager, req_slot: u8, base: *store.Base, layer_base_limits: []const u32) Error!void {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        if (base.page_bytes != self.st.page_bytes or base.layers != self.st.layers) return error.BadPageBytes;
        const lim_n = @min(layer_base_limits.len, self.layers);
        for (layer_base_limits[0..lim_n]) |lim| {
            if (lim > base.max_pages or lim > self.st.max_pages) return error.InvalidArgument;
        }
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        if (self.slots[req_slot].activeSlot() == null) return error.SlotInactive;
        while (self.flush_inflight != 0 or self.read_inflight != 0) self.flush_cv.wait(io_, &self.mu) catch {};
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        const d = act.delta;
        const epoch_base = self.truncEpochIdx(req_slot, 0);
        for (0..self.layers) |l| self.layer_trunc_epoch[epoch_base + l] +%= 1;
        _ = self.pool.invalidateFromPage(req_slot, act.gen, 0);
        _ = d.truncate(0);
        if (d.base) |old| old.close();
        d.base = base;
        d.setBaseLimits(layer_base_limits);
    }

    /// Ends the request. With `commit_entry` its delta is flushed (what is still dirty, forced) and promoted by
    /// `rename()` to sealed entry `e<id>` (returns the bytes the entry occupies); without, the live file is deleted
    /// (returns 0). Tail frames the caller wants persisted must be `sealTail`ed first. Pool pages are dropped.
    pub fn endRequest(self: *Manager, req_slot: u8, commit_entry: ?u64) Error!u64 {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const s = &self.slots[req_slot];
        const act = switch (s.*) {
            .active => |a| a,
            .idle, .closing => return error.SlotInactive,
        };
        s.* = .{ .closing = act };
        while (self.flush_inflight != 0 or self.read_inflight != 0) self.flush_cv.wait(io_, &self.mu) catch {};
        const d = act.delta;
        const gen = act.gen;
        var result: u64 = 0;
        var failure: ?Error = null;
        if (commit_entry) |id| {
            if (self.commitLocked(req_slot, gen, d, id)) |bytes| result = bytes else |e| failure = e;
        }
        _ = self.pool.invalidateRequest(req_slot, gen);
        s.* = .idle;
        if (commit_entry != null and failure == null) d.destroy() else d.abandon();
        if (failure) |e| return e;
        return result;
    }

    fn commitLocked(self: *Manager, req_slot: u8, gen: u32, d: *store.Delta, entry_id: u64) Error!u64 {
        var ids: [flush_batch]SlabId = undefined;
        var pages: [flush_batch][]const u8 = undefined;
        var crcs: [flush_batch]u32 = undefined;
        while (true) {
            const n = self.pool.takeDirtyFor(req_slot, gen, &ids);
            if (n == 0) break;
            var keys: [flush_batch]PageKey = undefined;
            for (0..n) |i| {
                keys[i] = self.pool.keyOf(ids[i]);
                pages[i] = self.pool.slabBytes(ids[i]);
            }
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            const res = d.appendPages(pages[0..n], &crcs, true) catch |e| {
                for (ids[0..n]) |id| _ = self.pool.finishFlush(id, false);
                return e;
            };
            if (tl_on and res.written > 0) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const bytes = @as(u64, res.written) * self.pool.page_bytes;
                const dirty_pct: f64 = if (self.pool.n_slabs > 0)
                    (@as(f64, @floatFromInt(self.pool.dirtyCount())) * 100.0) / @as(f64, @floatFromInt(self.pool.n_slabs))
                else
                    0.0;
                timeline.recordKvP2Flush(tl_t0, dur, bytes, res.written, dirty_pct, 0, self.st.devLabel());
            }
            for (0..n) |i| {
                if (i < res.written) {
                    if (self.pool.finishFlush(ids[i], true)) d.commit(keys[i].layer.raw(), keys[i].page_id.raw(), res.first_file_idx + @as(u32, @intCast(i)), crcs[i]);
                } else _ = self.pool.finishFlush(ids[i], false);
            }
            if (res.written < n) return error.IoFailed;
        }
        return d.seal(entry_id);
    }

    // ---------------------------------------------------------------- tail frames

    fn slotGen(self: *Manager, req_slot: u8) Error!u32 {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        return act.gen;
    }

    /// Registers a read on `req_slot`'s files (fetch, hydrate): fails once the slot is closing; the caller must call
    /// `endRead` when its last file read is done. `endRequest` waits for every registered read.
    fn beginRead(self: *Manager, req_slot: u8) Error!u32 {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        self.read_inflight += 1;
        return act.gen;
    }

    fn endRead(self: *Manager) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        self.read_inflight -= 1;
        self.flush_cv.broadcast(io_);
        self.mu.unlock(io_);
    }

    /// The pinned in-pool frame for page `page_id` of `(req_slot, layer)`. When every slab is pinned or dirty it
    /// kicks the flusher and waits up to `alloc_wait_ms` for one.
    pub fn allocTail(self: *Manager, req_slot: u8, layer: u8, page_id: u32) Error!SlabId {
        const gen = try self.slotGen(req_slot);
        const key: PageKey = .fromRaw(req_slot, layer, gen, page_id);
        var waited_ns: u64 = 0;
        const limit_ns = @as(u64, self.opts.alloc_wait_ms) * std.time.ns_per_ms;
        while (true) {
            if (self.pool.allocTail(key)) |id| return id else |e| {
                if (e != error.PoolExhausted or waited_ns >= limit_ns) return e;
            }
            self.engine.kickFlush();
            const req: std.c.timespec = .{ .sec = 0, .nsec = 200_000 };
            _ = std.c.nanosleep(&req, null);
            waited_ns += 200_000;
        }
    }

    /// The tail page is full and immutable: it becomes a dirty resident page; the flusher is woken when the pool is
    /// past its watermark.
    pub fn sealTail(self: *Manager, slab: SlabId) void {
        self.pool.sealTail(slab);
        self.maybeKick();
    }

    pub fn releaseTail(self: *Manager, slab: SlabId) void {
        self.pool.releaseTail(slab);
    }

    pub fn retagTail(self: *Manager, slab: SlabId, new_page_id: u32) void {
        var k = self.pool.keyOf(slab);
        k.page_id = .fromInt(new_page_id);
        self.pool.retagTail(slab, k);
    }

    fn maybeKick(self: *Manager) void {
        if (self.pool.dirtyCount() == 0) return;
        const occ = @as(u64, self.pool.occupiedCount()) * 100;
        if (occ > @as(u64, self.opts.flush_watermark_percent) * self.pool.n_slabs) self.engine.kickFlush();
    }

    // ---------------------------------------------------------------- fetch

    /// Pins the slabs of `pages` (layer `layer` of `req_slot`) and writes their slab ids to `phys_out`. Misses are
    /// read from the SSD in one offset-sorted batch. With `win`, each pin and id is handed to that window slot (the
    /// observer unpins them when the GPU passes it); otherwise the caller owns the pins (`unpin`).
    pub fn fetch(self: *Manager, req_slot: u8, layer: u8, pages: []const u32, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        return self.fetchImpl(req_slot, layer, pages, phys_out, win, true, pages.len);
    }

    /// MTP verify variant of `fetch`: `pages[0..@min(committed_count, pages.len)]` are committed Row-0 pages
    /// (normal SLRU acquire/promotion), while `pages[committed_count..]` are draft-only pages routed to
    /// `spec_quarantine` on miss and non-promoting on hit so rejected drafts never pollute `probation`/`protected`.
    pub fn fetchSpeculative(self: *Manager, req_slot: u8, layer: u8, pages: []const u32, committed_count: usize, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        return self.fetchImpl(req_slot, layer, pages, phys_out, win, true, committed_count);
    }

    /// Prefill variant of `fetch`: identical semantics, except hits/misses stay in `probation` (`hit_count = 0`,
    /// `sealed = true`) and never promote cold prefill pages into `protected` ahead of decode.
    pub fn fetchPrefill(self: *Manager, req_slot: u8, layer: u8, pages: []const u32, phys_out: []SlabId, win: ?*window.Slot) Error!FetchResult {
        return self.fetchImpl(req_slot, layer, pages, phys_out, win, false, 0);
    }

    /// Demotes all `protected` slabs back to `probation` (`hit_count = 0`) so a new decode phase starts clean.
    pub fn resetPrefillPromotion(self: *Manager) void {
        self.pool.demoteAllToProbation();
    }

    /// Promotes already-resident pages of `(req_slot, layer)` into `protected` up to `prot_cap` (zero SSD I/O,
    /// single `pool.mu` hold). Returns the number of pages promoted or refreshed in `protected`.
    pub fn promoteResident(self: *Manager, req_slot: u8, layer: u8, pages: []const u32) u32 {
        const gen = self.slotGen(req_slot) catch return 0;
        return self.pool.promoteResidentBatch(req_slot, gen, layer, pages);
    }

    const BgPlanItem = struct {
        page: u32,
        fd: std.posix.fd_t,
        offset: u64,
        crc: u32,
    };

    fn bgPlanLess(_: void, a: BgPlanItem, b: BgPlanItem) bool {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.offset < b.offset;
    }

    const BgRunSpan = struct {
        start: u16,
        len: u16,
    };

    const BgParallelCtx = struct {
        m: *Manager,
        req_slot: u8,
        layer: u8,
        gen: u32,
        trunc_epoch: u64,
        plan: []const BgPlanItem,
        runs: []const BgRunSpan,
        hits: std.atomic.Value(u32) = .init(0),
        misses: std.atomic.Value(u32) = .init(0),
        busy: std.atomic.Value(bool) = .init(false),
        io_err: std.atomic.Value(bool) = .init(false),
        stop: std.atomic.Value(bool) = .init(false),

        fn runPart(raw: *anyopaque, part: usize) void {
            const self: *BgParallelCtx = @ptrCast(@alignCast(raw));
            if (self.stop.load(.acquire)) return;
            const m = self.m;
            if (!m.engine.gov.tryAcquireBgRead(@intCast(m.engine.w_max))) {
                self.busy.store(true, .release);
                self.stop.store(true, .release);
                return;
            }
            defer m.engine.gov.releaseBgRead();
            const span = self.runs[part];
            const items = self.plan[span.start..][0..span.len];
            var run_reqs: [4]io_engine.ReadReq = undefined;
            var run_slabs: [4]SlabId = undefined;
            var run_crcs: [4]u32 = undefined;
            var i: usize = 0;
            while (i < items.len and !self.stop.load(.acquire)) {
                var run_n: usize = 0;
                // Rollback must either cancel this plan or see its pinned slabs during invalidation.
                const io_ = io();
                m.mu.lockUncancelable(io_);
                const act_opt = m.slots[self.req_slot].activeSlot();
                if (act_opt == null or act_opt.?.gen != self.gen or
                    m.layer_trunc_epoch[m.truncEpochIdx(self.req_slot, self.layer)] != self.trunc_epoch)
                {
                    m.mu.unlock(io_);
                    self.stop.store(true, .release);
                    return;
                }
                while (i < items.len and run_n < run_reqs.len) {
                    const item = items[i];
                    i += 1;
                    const key: PageKey = .fromRaw(self.req_slot, self.layer, self.gen, item.page);
                    const a = m.pool.acquirePrefetch(key) catch |e| {
                        if (e == error.PoolExhausted) {
                            self.stop.store(true, .release);
                            break;
                        }
                        m.mu.unlock(io_);
                        for (run_slabs[0..run_n]) |s| m.pool.fillFailed(s);
                        self.io_err.store(true, .release);
                        self.stop.store(true, .release);
                        return;
                    };
                    if (a.hit) {
                        m.pool.unpinSlab(a.slab);
                        _ = self.hits.fetchAdd(1, .monotonic);
                        if (run_n > 0) break;
                        continue;
                    }
                    run_reqs[run_n] = .{
                        .fd = item.fd,
                        .offset = item.offset,
                        .dst = m.pool.slabBytes(a.slab),
                        .tag = @intCast(run_n),
                    };
                    run_slabs[run_n] = a.slab;
                    run_crcs[run_n] = item.crc;
                    run_n += 1;
                }
                m.mu.unlock(io_);
                if (run_n > 0) {
                    if (!m.engine.readRunDirectBg(run_reqs[0..run_n])) {
                        for (run_slabs[0..run_n]) |s| m.pool.fillFailed(s);
                        self.io_err.store(true, .release);
                        self.stop.store(true, .release);
                        return;
                    }
                    if (m.opts.verify_reads) {
                        for (0..run_n) |k| {
                            if (store.pageCrc(run_reqs[k].dst) != run_crcs[k]) {
                                for (run_slabs[0..run_n]) |s| m.pool.fillFailed(s);
                                self.io_err.store(true, .release);
                                self.stop.store(true, .release);
                                return;
                            }
                        }
                    }
                    var misses: u32 = 0;
                    for (run_slabs[0..run_n]) |s| {
                        m.pool.fillDone(s);
                        if (!m.pool.isStale(s)) misses += 1;
                        m.pool.unpinSlab(s);
                    }
                    _ = self.misses.fetchAdd(misses, .monotonic);
                }
            }
        }
    };

    /// Host-side read-ahead of pages the next sparse layer is likely to read: background priority, refused (`busy`)
    /// while a P0 read is in flight. Runs across up to `bg_max_workers` (QD=4) coalesced `preadv` runs without
    /// ever acquiring `fetch_mu` or P0's `io_engine.part_mu`, checking the governor before every run.
    pub fn prefetch(self: *Manager, req_slot: u8, layer: u8, pages: []const u32) Error!FetchResult {
        if (layer >= self.layers) return error.InvalidSlot;
        const gen = try self.beginRead(req_slot);
        defer self.endRead();
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        var total: FetchResult = .{};
        // Fast check before scanning if P0 is already in flight.
        if (!self.engine.gov.tryAcquireBgRead(@intCast(self.engine.w_max))) {
            if (tl_on) {
                const reason: []const u8 = if (self.engine.gov.inflight_p0.load(.acquire) > 0)
                    "inflight_p0"
                else if (self.engine.gov.expert_active.load(.acquire) > 0)
                    "expert_active"
                else
                    "bg_saturated";
                timeline.recordKvP1Prefetch(tl_t0, 0, @intCast(layer), 0, 0, self.st.devLabel(), reason);
            }
            return .{ .busy = true };
        }
        self.engine.gov.releaseBgRead();

        const io_ = io();
        var plan_buf: [64]BgPlanItem = undefined;
        var cand_pages: [64]u32 = undefined;
        var run_buf: [64]BgRunSpan = undefined;
        const max_bg_run: usize = 4;
        const slab_bytes: u64 = self.pool.page_bytes;
        var i: usize = 0;
        while (i < pages.len) {
            const chunk = pages[i..][0..@min(plan_buf.len, pages.len - i)];
            i += chunk.len;
            var n_plan: usize = 0;
            // Filter out already-resident pages in one pool hold (prefetched hash probes), without touching pool
            // frequency/tier or holding `self.mu`.
            var resident: [plan_buf.len]bool = undefined;
            _ = self.pool.residentBatch(req_slot, gen, layer, chunk, resident[0..chunk.len]);
            for (chunk, resident[0..chunk.len]) |page, is_res| {
                if (is_res) {
                    total.hits += 1;
                    continue;
                }
                cand_pages[n_plan] = page;
                n_plan += 1;
            }
            if (n_plan == 0) continue;
            // Locate all candidate misses in one short `self.mu` hold.
            var n_located: usize = 0;
            self.mu.lockUncancelable(io_);
            const act = self.slots[req_slot].activeSlot() orelse {
                self.mu.unlock(io_);
                return error.SlotInactive;
            };
            if (act.gen != gen) {
                self.mu.unlock(io_);
                return error.SlotInactive;
            }
            const trunc_epoch = self.layer_trunc_epoch[self.truncEpochIdx(req_slot, layer)];
            for (cand_pages[0..n_plan]) |page| {
                if (act.delta.locate(layer, page)) |l| {
                    plan_buf[n_located] = .{ .page = page, .fd = l.fd, .offset = l.offset, .crc = l.crc };
                    n_located += 1;
                }
            }
            self.mu.unlock(io_);
            if (n_located == 0) continue;
            // Insertion sort by (fd, offset): <= 64 items that arrive in ascending page order (hence ascending
            // file offset) are already sorted, so this is O(n) in the common case and allocation-free.
            var si: usize = 1;
            while (si < n_located) : (si += 1) {
                const x = plan_buf[si];
                var sj = si;
                while (sj > 0 and bgPlanLess({}, x, plan_buf[sj - 1])) : (sj -= 1) plan_buf[sj] = plan_buf[sj - 1];
                plan_buf[sj] = x;
            }
            // Partition into contiguous runs (up to 4 pages = 64 KiB each) for parallel QD=4 `preadv`.
            var n_runs: usize = 0;
            var j: usize = 0;
            while (j < n_located) {
                const start = j;
                const run_fd = plan_buf[j].fd;
                var expected_off = plan_buf[j].offset + slab_bytes;
                j += 1;
                while (j < n_located and (j - start) < max_bg_run) : (j += 1) {
                    if (plan_buf[j].fd != run_fd or plan_buf[j].offset != expected_off) break;
                    expected_off += slab_bytes;
                }
                run_buf[n_runs] = .{ .start = @intCast(start), .len = @intCast(j - start) };
                n_runs += 1;
            }
            var bg_ctx: BgParallelCtx = .{
                .m = self,
                .req_slot = req_slot,
                .layer = layer,
                .gen = gen,
                .trunc_epoch = trunc_epoch,
                .plan = plan_buf[0..n_located],
                .runs = run_buf[0..n_runs],
            };
            if (build_options.test_seams) {
                if (self.test_before_bg_dispatch) |hook| try hook(self);
            }
            self.engine.runBgParts(n_runs, &bg_ctx, BgParallelCtx.runPart);
            total.hits += bg_ctx.hits.load(.monotonic);
            total.misses += bg_ctx.misses.load(.monotonic);
            if (bg_ctx.io_err.load(.acquire)) return error.ReadFailed;
            if (bg_ctx.busy.load(.acquire)) {
                total.busy = true;
                if (tl_on) {
                    const tl_end = timeline.nowNs();
                    const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                    const bytes = @as(u64, total.misses) * self.pool.page_bytes;
                    const reason: []const u8 = if (self.engine.gov.inflight_p0.load(.acquire) > 0)
                        "inflight_p0"
                    else if (self.engine.gov.expert_active.load(.acquire) > 0)
                        "expert_active"
                    else
                        "bg_saturated";
                    timeline.recordKvP1Prefetch(tl_t0, dur, @intCast(layer), bytes, total.misses, self.st.devLabel(), reason);
                }
                return total;
            }
            if (bg_ctx.stop.load(.acquire)) break;
        }
        if (tl_on and total.misses > 0) {
            const tl_end = timeline.nowNs();
            const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
            const bytes = @as(u64, total.misses) * self.pool.page_bytes;
            timeline.recordKvP1Prefetch(tl_t0, dur, @intCast(layer), bytes, total.misses, self.st.devLabel(), "");
        }
        return total;
    }

    pub fn unpin(self: *Manager, slabs: []const SlabId) void {
        for (slabs) |s| self.pool.unpinSlab(s);
    }

    /// Undoes a partly built fetch. `acquired` holds one pin per entry (a duplicate page id pins its slab again):
    /// each miss slab keeps exactly one of those pins for `fillFailed` to consume; every other pin is released.
    fn rollback(self: *Manager, acquired: []const SlabId, n_miss: usize) void {
        const misses = self.miss_slab[0..n_miss];
        const used = self.miss_used[0..n_miss];
        @memset(used, false);
        for (acquired) |s| {
            const at = std.mem.indexOfScalar(SlabId, misses, s);
            if (at) |i| {
                if (!used[i]) {
                    used[i] = true;
                    continue;
                }
            }
            self.pool.unpinSlab(s);
        }
        for (misses) |s| self.pool.fillFailed(s);
    }

    fn fetchImpl(self: *Manager, req_slot: u8, layer: u8, pages: []const u32, phys_out: []SlabId, win: ?*window.Slot, promote: bool, committed_count: usize) Error!FetchResult {
        std.debug.assert(phys_out.len >= pages.len);
        if (pages.len > self.reqs.len) return error.TooManyMisses;
        if (win) |w| {
            if (@as(usize, w.n_pins) + pages.len > w.pins.len) return error.TooManyPins;
            if (@as(usize, w.n_phys) + pages.len > w.phys.len) return error.TooManyPhys;
        }
        const gen = try self.beginRead(req_slot);
        defer self.endRead();
        if (pages.len == 0) return .{};

        // Zero-miss fast path: single `pool.mu` hold, NO `fetch_mu`, NO `store` lock, bulk window copy.
        if (committed_count >= pages.len and self.pool.tryAcquireBatchResident(req_slot, gen, layer, pages, phys_out, promote)) {
            if (win) |w| {
                @memcpy(w.pins[w.n_pins..][0..pages.len], phys_out[0..pages.len]);
                for (phys_out[0..pages.len], 0..) |sid, idx| w.phys[w.n_phys + idx] = sid.raw();
                w.n_pins += @intCast(pages.len);
                w.n_phys += @intCast(pages.len);
            }
            return .{ .hits = @intCast(pages.len), .misses = 0 };
        }

        const io_ = io();
        self.fetch_mu.lockUncancelable(io_);
        defer self.fetch_mu.unlock(io_);
        var wait: ?io_util.Stopwatch = null;
        const bres = while (true) {
            break self.pool.acquireBatch(
                req_slot,
                gen,
                layer,
                pages,
                phys_out,
                self.miss_indices,
                promote,
                committed_count,
            ) catch |err| {
                if (err != error.PoolExhausted) return err;
                if (wait == null) wait = io_util.Stopwatch.init(io_);
                if (wait.?.read() >= @as(u64, self.opts.alloc_wait_ms) * std.time.ns_per_ms) return err;
                // acquireBatch rolled back its pins and scratch. Other fetches can now
                // run while we help the flusher below its watermark or wait for pins.
                self.fetch_mu.unlock(io_);
                defer self.fetch_mu.lockUncancelable(io_);
                if (self.pool.dirtyCount() > 0) {
                    self.engine.kickFlush();
                    if (self.flushStep(true) == .more) continue;
                }
                const req: std.c.timespec = .{ .sec = 0, .nsec = 200_000 };
                _ = std.c.nanosleep(&req, null);
                continue;
            };
        };
        const acquired = bres.acquired;
        const n_miss: usize = bres.misses;
        const n_filling_hits: usize = bres.filling_hits;
        const res: FetchResult = .{ .hits = bres.hits, .misses = bres.misses };

        if (n_miss > 0) {
            // Single `self.mu` hold to resolve all missed pages' disk locations.
            self.mu.lockUncancelable(io_);
            const delta_opt = if (self.slots[req_slot].anySlot()) |a| a.delta else null;
            var missing_disk = false;
            for (self.miss_indices[0..n_miss], 0..) |mi, k| {
                const slab = phys_out[mi];
                self.miss_slab[k] = slab;
                const loc = if (delta_opt) |d| d.locate(layer, pages[mi]) else null;
                if (loc) |l| {
                    self.reqs[k] = .{ .fd = l.fd, .offset = l.offset, .dst = self.pool.slabBytes(slab), .tag = @intCast(k) };
                    self.miss_crc[k] = l.crc;
                } else {
                    missing_disk = true;
                }
            }
            self.mu.unlock(io_);
            if (missing_disk) {
                self.rollback(phys_out[0..acquired], n_miss);
                return error.PageNotOnDisk;
            }

            switch (self.engine.preadBatchLayer(self.reqs[0..n_miss], .p0, .fromInt(layer), self.st.devLabel())) {
                .ok => {},
                .busy => {
                    self.rollback(phys_out[0..acquired], n_miss);
                    return .{ .busy = true };
                },
                .io_error => {
                    self.rollback(phys_out[0..acquired], n_miss);
                    return error.ReadFailed;
                },
            }
            if (self.opts.verify_reads) {
                // `reqs` was sorted in place; `tag` indexes the CRC recorded for each read.
                for (self.reqs[0..n_miss]) |r| {
                    if (store.pageCrc(r.dst) != self.miss_crc[r.tag]) {
                        self.rollback(phys_out[0..acquired], n_miss);
                        return error.ReadFailed;
                    }
                }
            }
            for (self.miss_slab[0..n_miss]) |s| self.pool.fillDone(s);
        }
        if (n_filling_hits > 0) {
            self.waitFilled(phys_out[0..acquired]) catch |e| {
                for (phys_out[0..acquired]) |x| self.pool.unpinSlab(x);
                return e;
            };
        }
        if (win) |w| {
            @memcpy(w.pins[w.n_pins..][0..acquired], phys_out[0..acquired]);
            for (phys_out[0..acquired], 0..) |sid, idx| w.phys[w.n_phys + idx] = sid.raw();
            w.n_pins += @intCast(acquired);
            w.n_phys += @intCast(acquired);
        }
        return res;
    }

    /// Another fetch's read is still landing in a slab this one hit: wait (bounded) for it.
    fn waitFilled(self: *Manager, slabs: []const SlabId) Error!void {
        const sw = io_util.Stopwatch.init(io());
        for (slabs) |s| {
            while (self.pool.stateOf(s) == .filling) {
                if (sw.read() > @as(u64, self.opts.fill_wait_ms) * std.time.ns_per_ms) return error.FillTimeout;
                const req: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = std.c.nanosleep(&req, null);
            }
            if (self.pool.isStale(s)) return error.ReadFailed;
        }
    }

    // ---------------------------------------------------------------- rollback / hydrate

    /// Rolls `req_slot` back to its first `keep_pages` full pages per layer (`new_pos / page_tokens`): every pool
    /// page and file index entry at or above it goes, the base boundary drops to it. Call `hydrateBoundary` first
    /// for the partial page at `keep_pages`. Returns the pool pages dropped.
    pub fn truncate(self: *Manager, req_slot: u8, keep_pages: u32) Error!u32 {
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        const base = self.truncEpochIdx(req_slot, 0);
        for (0..self.layers) |l| self.layer_trunc_epoch[base + l] +%= 1;
        const dropped = self.pool.invalidateFromPage(req_slot, act.gen, keep_pages);
        const cleared = act.delta.truncate(keep_pages);
        if (cleared > 0) self.pool.noteSpecUnacceptedWriteBytes(@as(u64, cleared) * self.pool.page_bytes);
        return dropped;
    }

    /// Per-layer variant of `truncate`: drops ONLY pool pages and delta index entries of `(req_slot, layer)` with
    /// `page_id >= keep_pages`, leaving every other layer on `req_slot` completely untouched (critical when layers
    /// on the same request slot have different `page_tokens`, e.g. quantized trunk vs BF16 MTP).
    pub fn truncateLayer(self: *Manager, req_slot: u8, layer: u8, keep_pages: u32) Error!u32 {
        if (layer >= self.layers) return error.InvalidSlot;
        if (req_slot >= self.slots.len) return error.InvalidSlot;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        self.layer_trunc_epoch[self.truncEpochIdx(req_slot, layer)] +%= 1;
        const dropped = self.pool.invalidateFromPageLayer(req_slot, act.gen, layer, keep_pages);
        const cleared = act.delta.truncateLayer(layer, keep_pages);
        if (cleared > 0) self.pool.noteSpecUnacceptedWriteBytes(@as(u64, cleared) * self.pool.page_bytes);
        return dropped;
    }

    /// Bulk-writes pages `[0, total_pages)` of `(req_slot, layer)` straight into the slot's delta file, cycling
    /// `template_pages` (each exactly `page_bytes`), and indexes every one. Used by benchmarks to build a frozen
    /// multi-hundred-thousand-token KV on SSD without prefilling it. Returns the bytes written.
    pub fn hydrateFrozenLayer(self: *Manager, req_slot: u8, layer: u8, total_pages: u32, template_pages: []const []const u8) Error!u64 {
        return self.hydrateFrozenLayerFrom(req_slot, layer, 0, total_pages, template_pages);
    }

    /// Like `hydrateFrozenLayer` but writes only `[first_page, total_pages)`: the pages below `first_page` (e.g. a real
    /// seed prompt's sealed pages) stay untouched. `first_page` is clamped up to the delta's base boundary. Writes
    /// bypass the governor (a benchmark setup step) and never touch the pool except to drop stale pool pages `>= first_page`.
    pub fn hydrateFrozenLayerFrom(self: *Manager, req_slot: u8, layer: u8, first_page: u32, total_pages: u32, template_pages: []const []const u8) Error!u64 {
        if (template_pages.len == 0 or layer >= self.layers or total_pages > self.st.max_pages) return error.InvalidArgument;
        for (template_pages) |t| if (t.len != self.pool.page_bytes) return error.InvalidArgument;
        const gen = try self.beginRead(req_slot);
        defer self.endRead();
        const io_ = io();
        // One writer to the append-only delta file at a time (the flush path holds this too).
        self.flush_mu.lockUncancelable(io_);
        defer self.flush_mu.unlock(io_);
        var d: *store.Delta = undefined;
        var p: u32 = undefined;
        {
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
            if (act.gen != gen) return error.SlotInactive;
            d = act.delta;
            p = @max(first_page, d.layerBaseLimit(layer));
            self.layer_trunc_epoch[self.truncEpochIdx(req_slot, layer)] +%= 1;
            _ = self.pool.invalidateFromPageLayer(req_slot, gen, layer, p);
            self.flush_inflight += 1;
        }
        defer {
            self.mu.lockUncancelable(io_);
            self.flush_inflight -= 1;
            self.flush_cv.broadcast(io_);
            self.mu.unlock(io_);
        }
        var written_bytes: u64 = 0;
        var pages: [64][]const u8 = undefined;
        var crcs: [64]u32 = undefined;
        while (p < total_pages) {
            const n: usize = @min(pages.len, total_pages - p);
            // `commit` stores `file_idx + 1` as a u32: the file must stay below that many pages.
            if (@as(u64, d.file_pages) + n >= std.math.maxInt(u32)) return error.InvalidArgument;
            for (0..n) |i| pages[i] = template_pages[(p + i) % template_pages.len];
            const res = d.appendPages(pages[0..n], &crcs, true) catch return error.IoFailed;
            if (res.written == 0) return error.IoFailed;
            self.mu.lockUncancelable(io_);
            self.layer_trunc_epoch[self.truncEpochIdx(req_slot, layer)] +%= 1;
            _ = self.pool.invalidateFromPageLayer(req_slot, gen, layer, p);
            for (0..res.written) |i| d.commit(layer, p + @as(u32, @intCast(i)), res.first_file_idx + @as(u32, @intCast(i)), crcs[i]);
            self.mu.unlock(io_);
            p += @intCast(res.written);
            written_bytes += @as(u64, res.written) * self.pool.page_bytes;
        }
        return written_bytes;
    }

    /// Copies the content of page `page_id` of `(req_slot, layer)` into `dst` (`page_bytes`; the partial boundary
    /// page a restore or rollback re-seeds its tail frame with), from the pool if resident, else from disk
    /// (the delta, or the restored base even above its boundary).
    pub fn hydrateBoundary(self: *Manager, req_slot: u8, layer: u8, page_id: u32, dst: []u8) Error!Hydrated {
        const gen = try self.beginRead(req_slot);
        defer self.endRead();
        if (self.pool.lookupPin(.fromRaw(req_slot, layer, gen, page_id))) |slab| {
            @memcpy(dst, self.pool.slabBytes(slab));
            self.pool.unpinSlab(slab);
            return .pool;
        }
        const io_ = io();
        self.mu.lockUncancelable(io_);
        const loc = if (self.slots[req_slot].anySlot()) |a| (a.delta.locate(layer, page_id) orelse a.delta.locateBoundary(layer, page_id)) else null;
        self.mu.unlock(io_);
        const l = loc orelse return .absent;
        try store.readLoc(&self.st, l, dst);
        return .disk;
    }

    pub fn replaceSealedPageWithTail(self: *Manager, req_slot: u8, req_gen: u32, layer_ord: u8, pg: u32, slab: SlabId) Error!void {
        if (req_slot >= self.slots.len or layer_ord >= self.layers) return error.InvalidSlot;
        if (pg >= self.st.max_pages) return error.InvalidArgument;
        const io_ = io();
        self.flush_mu.lockUncancelable(io_);
        defer self.flush_mu.unlock(io_);
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const act = self.slots[req_slot].activeSlot() orelse return error.SlotInactive;
        if (act.gen != req_gen) return error.SlotInactive;
        self.layer_trunc_epoch[self.truncEpochIdx(req_slot, layer_ord)] +%= 1;
        try act.delta.lowerBaseLimit(layer_ord, pg);
        _ = self.pool.invalidatePage(req_slot, req_gen, layer_ord, pg);
        self.retagTail(slab, pg);
    }

    // ---------------------------------------------------------------- flush

    fn flushThunk(ctx: *anyopaque) io_engine.FlushStatus {
        const self: *Manager = @ptrCast(@alignCast(ctx));
        return self.flushStep(false);
    }

    /// One flush pass: pops up to `flush_batch` dirty pages and appends them to their requests' delta files.
    /// `.blocked` when the governor made it yield (or a write failed), `.more` after progress, `.idle` otherwise.
    pub fn flushStep(self: *Manager, ignore_watermark: bool) io_engine.FlushStatus {
        if (self.destroying.load(.acquire)) return .idle;
        if (self.pool.dirtyCount() == 0) return .idle;
        if (!ignore_watermark) {
            const occ = @as(u64, self.pool.occupiedCount()) * 100;
            if (occ <= @as(u64, self.opts.flush_watermark_percent) * self.pool.n_slabs) return .idle;
        }
        const io_ = io();
        self.flush_mu.lockUncancelable(io_);
        defer self.flush_mu.unlock(io_);
        if (self.destroying.load(.acquire)) return .idle;
        self.mu.lockUncancelable(io_);
        self.flush_inflight += 1;
        self.mu.unlock(io_);
        defer {
            self.mu.lockUncancelable(io_);
            self.flush_inflight -= 1;
            self.flush_cv.broadcast(io_);
            self.mu.unlock(io_);
        }
        var ids: [flush_batch]SlabId = undefined;
        const n = self.pool.takeDirty(&ids);
        if (n == 0) return .idle;
        var keys: [flush_batch]PageKey = undefined;
        for (0..n) |i| keys[i] = self.pool.keyOf(ids[i]);
        // Sort by `(req_slot, layer, page_id)` (insertion sort: n <= 32) so each layer's pages land
        // contiguously on SSD in ascending page order with zero extra write amplification.
        var i: usize = 1;
        while (i < n) : (i += 1) {
            var j = i;
            while (j > 0 and dirtyKeyLess(keys[j], keys[j - 1])) : (j -= 1) {
                std.mem.swap(PageKey, &keys[j - 1], &keys[j]);
                std.mem.swap(SlabId, &ids[j - 1], &ids[j]);
            }
        }
        var progressed = false;
        var yielded = false;
        var start: usize = 0;
        while (start < n) {
            var end = start + 1;
            while (end < n and keys[end].req_slot == keys[start].req_slot) end += 1;
            const r = self.flushRun(ids[start..end], keys[start..end]);
            progressed = progressed or r.progressed;
            yielded = yielded or r.yielded;
            start = end;
        }
        if (yielded) return .blocked;
        return if (progressed) .more else .idle;
    }

    const RunResult = struct { progressed: bool = false, yielded: bool = false };

    fn dirtyKeyLess(a: PageKey, b: PageKey) bool {
        if (a.req_slot != b.req_slot) return a.req_slot.raw() < b.req_slot.raw();
        if (a.layer != b.layer) return a.layer.raw() < b.layer.raw();
        return a.page_id.raw() < b.page_id.raw();
    }

    fn flushRun(self: *Manager, ids: []const SlabId, keys: []const PageKey) RunResult {
        const io_ = io();
        const slot_idx = keys[0].req_slot.raw();
        const gen = keys[0].req_gen;
        var delta: ?*store.Delta = null;
        {
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            if (slot_idx < self.slots.len) {
                if (self.slots[slot_idx].activeSlot()) |act| {
                    if (act.gen == gen) delta = act.delta;
                }
            }
        }
        const d = delta orelse {
            for (ids) |id| _ = self.pool.finishFlush(id, false);
            return .{};
        };
        var pages: [flush_batch][]const u8 = undefined;
        var crcs: [flush_batch]u32 = undefined;
        for (ids, 0..) |id, k| pages[k] = self.pool.slabBytes(id);
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        const res = d.appendPages(pages[0..ids.len], &crcs, false) catch {
            _ = self.flush_errors.fetchAdd(1, .monotonic);
            for (ids) |id| _ = self.pool.finishFlush(id, false);
            return .{ .yielded = true };
        };
        if (tl_on and (res.written > 0 or res.yielded)) {
            const tl_end = timeline.nowNs();
            const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
            const bytes = @as(u64, res.written) * self.pool.page_bytes;
            const dirty_pct: f64 = if (self.pool.n_slabs > 0)
                (@as(f64, @floatFromInt(self.pool.dirtyCount())) * 100.0) / @as(f64, @floatFromInt(self.pool.n_slabs))
            else
                0.0;
            const yielded_ns = self.engine.flush_yielded_ns.swap(0, .monotonic);
            timeline.recordKvP2Flush(tl_t0, dur, bytes, res.written, dirty_pct, yielded_ns, self.st.devLabel());
        }
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        // A commit that began meanwhile waits for `flush_inflight`, so the delta is still alive: index this page.
        const still = if (self.slots[slot_idx].anySlot()) |a| (a.gen == gen and a.delta == d) else false;
        for (ids, 0..) |id, k| {
            if (k < res.written) {
                if (self.pool.finishFlush(id, true) and still) {
                    d.commit(keys[k].layer.raw(), keys[k].page_id.raw(), res.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
                }
            } else _ = self.pool.finishFlush(id, false);
        }
        return .{ .progressed = res.written > 0, .yielded = res.yielded };
    }

    /// Drains every dirty page now, ignoring the watermark but not the governor; for tests and shutdown paths.
    /// Returns false if `timeout_ms` passed first (a read kept the governor busy).
    pub fn flushAll(self: *Manager, timeout_ms: u64) bool {
        const sw = io_util.Stopwatch.init(io());
        while (self.pool.dirtyCount() > 0) {
            const st = self.flushStep(true);
            if (st == .more) continue;
            // Blocked behind a read, or pages are mid-write on the flush worker: wait a moment.
            if (sw.read() > timeout_ms * std.time.ns_per_ms) return false;
            const req: std.c.timespec = .{ .sec = 0, .nsec = 100_000 };
            _ = std.c.nanosleep(&req, null);
        }
        return true;
    }

    // ---------------------------------------------------------------- abort / stats

    /// An error somewhere in the encode path: fail window acquisition until `abort`.
    pub fn poison(self: *Manager) void {
        self.ring.poison();
    }

    /// The committed GPU work drained: drop every window pin and stop the ring.
    pub fn abort(self: *Manager) void {
        self.ring.abort();
    }

    pub fn stats(self: *Manager) OffloadStats {
        const c = self.pool.countersSnapshot();
        const census = self.pool.census();
        return .{
            .pool_hits = c.hits,
            .pool_misses = c.misses,
            .evictions = c.evictions,
            .invalidated = c.invalidated,
            .preads = self.engine.reads.load(.monotonic),
            .pread_bytes = self.engine.read_bytes.load(.monotonic),
            .pwrites = self.st.pwrites.load(.monotonic),
            .pwrite_bytes = self.st.bytes_written.load(.monotonic),
            .pwrite_yields = self.st.pwrite_yields.load(.monotonic),
            .dirty_pages = census.dirty,
            .resident_pages = census.resident + census.soft_pinned,
            .pinned_pages = census.pinned,
            .free_slabs = census.free,
        };
    }

    /// The static plan for `geometry` in `ram_bytes` of pool for `max_c` requests.
    pub fn plan(geometry: PageGeometry, ram_bytes: u64, max_c: u32, lru_headroom_slabs: u32) HostPlan {
        return HostPlan.compute(geometry, ram_bytes, max_c, lru_headroom_slabs);
    }

    pub inline fn poolPtr(self: *Manager) *pool.Pool {
        return &self.pool;
    }
    pub inline fn ringPtr(self: *Manager) *window.Ring {
        return &self.ring;
    }
    pub inline fn governor(self: *const Manager) *governor_mod.Governor {
        return self.gov;
    }
    pub inline fn dir(self: *const Manager) ?[]const u8 {
        return self.opts.dir;
    }
    pub inline fn pageBytes(self: *const Manager) u32 {
        return self.st.page_bytes;
    }
    pub inline fn maxPages(self: *const Manager) u32 {
        return self.st.max_pages;
    }
    pub inline fn verifyReads(self: *const Manager) bool {
        return self.st.verify_reads;
    }
    pub inline fn devLabel(self: *const Manager) []const u8 {
        return self.st.devLabel();
    }
    pub inline fn engineReads(self: *const Manager) u64 {
        return self.engine.reads.load(.monotonic);
    }
    pub inline fn preadBatch(self: *Manager, reqs: []io_engine.ReadReq, prio: io_engine.Prio) io_engine.BatchResult {
        return self.engine.preadBatch(reqs, prio);
    }
    pub inline fn setSlotClosingForTest(self: *Manager, slot: u8, v: bool) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        self.slots[slot] = switch (self.slots[slot]) {
            .idle => .idle,
            .active => |a| if (v) .{ .closing = a } else .{ .active = a },
            .closing => |a| if (v) .{ .closing = a } else .{ .active = a },
        };
    }
};

/// Host-predictive page set for the next sparse layer (plan §5, policy B): the pages the previous step selected for
/// it plus each page's `+1` forward neighbour, sorted and de-duplicated, clamped below `page_count`. Returns the
/// number written to `out` (`out` bounds the result; longer sets truncate to its lowest pages).
pub fn hostPredict(prev_pages: []const u32, page_count: u32, out: []u32) usize {
    var n: usize = 0;
    for (prev_pages) |p| {
        for ([_]u32{ p, p +| 1 }) |q| {
            if (q >= page_count) continue;
            if (n < out.len) {
                out[n] = q;
                n += 1;
            }
        }
    }
    std.mem.sortUnstable(u32, out[0..n], {}, std.sort.asc(u32));
    var w: usize = 0;
    for (out[0..n]) |q| {
        if (w == 0 or out[w - 1] != q) {
            out[w] = q;
            w += 1;
        }
    }
    return w;
}

// ------------------------------------------------------------------------ tests

const testing = std.testing;

test {
    _ = types;
    _ = pool;
    _ = store;
    _ = io_engine;
    _ = window;
    _ = warmup;
}

const page_bytes: u32 = 4096;

fn pattern(buf: []u8, salt: u8, layer: u32, page: u32) void {
    for (buf, 0..) |*b, i| b.* = @truncate(i *% 131 +% page *% 17 +% layer *% 7 +% @as(u32, salt) *% 29 +% 5);
}

fn expectSlab(m: *Manager, slab: SlabId, salt: u8, layer: u32, page: u32) !void {
    var want: [page_bytes]u8 = undefined;
    pattern(&want, salt, layer, page);
    try testing.expectEqualSlices(u8, &want, m.pool.slabBytes(slab));
}

fn tmpRoot(tmp: *testing.TmpDir, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(testing.io, buf)];
}

fn testOptions(root: []const u8, gov: *governor_mod.Governor, n_slabs: u32) Options {
    return .{
        .geometry = .{ .page_bytes = page_bytes, .offloaded_layers = 2, .pinned_tail_slabs_per_layer = 1, .max_unique_pages_per_window = 8, .max_pinned_windows = 2 },
        .n_slabs = n_slabs,
        .max_slots = 2,
        .max_pages = 512,
        .dir = root,
        .gov = gov,
        .verify_reads = true,
        .flush_watermark_percent = 0,
        .w_max = 8,
    };
}

/// Writes pages `first..first+n` of `layer` into `slot` through tail frames.
fn writeTailPages(m: *Manager, slot: u8, layer: u8, first: u32, n: u32, salt: u8) !void {
    for (first..first + n) |p| {
        const slab = try m.allocTail(slot, layer, @intCast(p));
        pattern(m.pool.slabBytes(slab), salt, layer, @intCast(p));
        m.sealTail(slab);
    }
}

fn waitDirty(m: *Manager, want: u32) !void {
    var w: test_wait.Bounded = .{ .what = "dirty pages to reach the expected count", .limit_ms = 5000 };
    while (m.pool.dirtyCount() != want) try w.tick();
}

test "manager: pages evicted from the pool come back bit-exact from the SSD delta, in shuffled windows" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try testing.expect(gov.isKvOffloadActive());
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 100, 1);
    try writeTailPages(m, 0, 1, 0, 60, 1);
    try testing.expect(m.flushAll(5000));
    try m.pool.verify();
    const before = m.stats();
    try testing.expect(before.evictions > 0 and before.pwrite_bytes >= 160 * page_bytes);
    var prng = std.Random.DefaultPrng.init(0xfeed);
    const rnd = prng.random();
    for (0..60) |_| {
        const layer: u8 = rnd.uintLessThan(u8, 2);
        const limit: u32 = if (layer == 0) 100 else 60;
        var pages: [8]u32 = undefined;
        var n: usize = 0;
        while (n < 8) {
            const p = rnd.uintLessThan(u32, limit);
            if (std.mem.indexOfScalar(u32, pages[0..n], p) == null) {
                pages[n] = p;
                n += 1;
            }
        }
        var phys: [8]SlabId = undefined;
        const r = try m.fetch(0, layer, &pages, &phys, null);
        try testing.expectEqual(@as(u32, 8), r.hits + r.misses);
        for (pages, phys) |p, s| try expectSlab(m, s, 1, layer, p);
        m.unpin(&phys);
    }
    const after = m.stats();
    try testing.expect(after.preads > before.preads); // evicted pages were really read back
    try testing.expectEqual(@as(u32, 0), after.pinned_pages);
    try m.pool.verify();
}

test "manager: zero SSD writes while the active pages fit under the watermark, flushing starts past it" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    var o = testOptions(try tmpRoot(&tmp, &rb), &gov, 64);
    o.flush_watermark_percent = 75;
    const m = try Manager.create(testing.allocator, o);
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 30, 1); // 30/64 = 47%
    m.engine.kickFlush();
    var settle: test_wait.Bounded = .{ .what = "settle", .limit_ms = 30, .silent = true };
    while (true) settle.tick() catch break;
    try testing.expectEqual(@as(u64, 0), m.stats().pwrite_bytes);
    try testing.expectEqual(@as(u32, 30), m.pool.dirtyCount());
    try writeTailPages(m, 0, 0, 30, 28, 1); // 58/64 = 90% > 75%
    var w: test_wait.Bounded = .{ .what = "flusher to start past the watermark", .limit_ms = 5000 };
    while (m.stats().pwrite_bytes == 0) try w.tick();
    // It stops once the occupancy fits again? No: occupancy counts clean resident pages too, so it drains fully.
    try waitDirty(m, 0);
    try testing.expect(m.stats().pwrite_bytes >= 58 * page_bytes);
}

test "manager: the flusher yields to a P0 read and resumes when it ends" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    gov.enterP0();
    try writeTailPages(m, 0, 0, 0, 10, 1);
    var w: test_wait.Bounded = .{ .what = "flusher to yield to P0", .limit_ms = 5000 };
    while (m.stats().pwrite_yields == 0) try w.tick();
    try testing.expectEqual(@as(u64, 0), m.stats().pwrite_bytes);
    try testing.expectEqual(@as(u32, 10), m.pool.dirtyCount());
    gov.exitP0();
    try waitDirty(m, 0);
    try testing.expect(m.stats().pwrite_bytes >= 10 * page_bytes);
    // And while an expert read streams, it holds off too.
    gov.enterExpertRead();
    const bytes = m.stats().pwrite_bytes;
    try writeTailPages(m, 0, 0, 10, 4, 1);
    var w2: test_wait.Bounded = .{ .what = "second yield", .limit_ms = 5000 };
    while (m.stats().pwrite_yields < 2) try w2.tick();
    try testing.expectEqual(bytes, m.stats().pwrite_bytes);
    gov.exitExpertRead();
    try waitDirty(m, 0);
}

test "manager: rollback drops pool pages and file entries, boundary hydrates, req_gen isolates a new request" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 20, 1);
    try testing.expect(m.flushAll(5000));
    var boundary: [page_bytes]u8 = undefined;
    try testing.expect((try m.hydrateBoundary(0, 0, 10, &boundary)) != .absent);
    var want: [page_bytes]u8 = undefined;
    pattern(&want, 1, 0, 10);
    try testing.expectEqualSlices(u8, &want, &boundary);
    _ = try m.truncate(0, 10);
    // Pages >= 10 are gone from pool and disk; < 10 are intact.
    var phys: [1]SlabId = undefined;
    try expectError(error.PageNotOnDisk, m.fetch(0, 0, &.{15}, &phys, null));
    try expectError(error.PageNotOnDisk, m.fetch(0, 0, &.{10}, &phys, null));
    _ = try m.fetch(0, 0, &.{3}, &phys, null);
    try expectSlab(m, phys[0], 1, 0, 3);
    m.unpin(&phys);
    try m.pool.verify();
    // Re-seed the boundary page with a new token's content and continue: the new bytes win.
    const tail = try m.allocTail(0, 0, 10);
    pattern(m.pool.slabBytes(tail), 9, 0, 10);
    m.sealTail(tail);
    try testing.expect(m.flushAll(5000));
    _ = try m.fetch(0, 0, &.{10}, &phys, null);
    try expectSlab(m, phys[0], 9, 0, 10);
    m.unpin(&phys);
    // A new request in the same slot (new generation) sees none of the old pages, even those still in the pool.
    _ = try m.endRequest(0, null);
    try m.beginRequest(0, 2, null);
    try expectError(error.PageNotOnDisk, m.fetch(0, 0, &.{3}, &phys, null));
    try m.pool.verify();
    try testing.expect(m.stats().invalidated > 0);
}

test "manager: commit seals the delta by rename; a restored request reads the base in place and appends only its own pages" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    // Turn 1: 12 pages on each of 2 layers; the last page of layer 0 is a partial tail that is persisted too.
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 12, 1);
    try writeTailPages(m, 0, 1, 0, 12, 1);
    const sealed_bytes = try m.endRequest(0, 100);
    try testing.expect(sealed_bytes > 24 * page_bytes);
    try testing.expectEqual(@as(u64, 24 * page_bytes), m.st.bytes_written.load(.monotonic)); // each page written exactly once
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    // Turn 2 restores 8 pages of entry 100 into slot 1.
    try m.beginRequest(1, 1, .{ .entry_id = 100, .prefix_pages = 8 });
    const written_before = m.st.bytes_written.load(.monotonic);
    var phys: [8]SlabId = undefined;
    const r = try m.fetch(1, 1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &phys, null);
    try testing.expectEqual(@as(u32, 8), r.misses);
    for (phys, 0..) |s, p| try expectSlab(m, s, 1, 1, @intCast(p));
    m.unpin(&phys);
    // Boundary page 8 hydrates from the base (not in the delta yet).
    var hyd: [page_bytes]u8 = undefined;
    try testing.expectEqual(Hydrated.disk, try m.hydrateBoundary(1, 0, 8, &hyd));
    var want: [page_bytes]u8 = undefined;
    pattern(&want, 1, 0, 8);
    try testing.expectEqualSlices(u8, &want, &hyd);
    // The new turn appends pages 8..13 of its own (salt 2) and commits as entry 101.
    try writeTailPages(m, 1, 0, 8, 6, 2);
    const bytes2 = try m.endRequest(1, 101);
    try testing.expect(bytes2 > 6 * page_bytes);
    try testing.expectEqual(written_before + 6 * page_bytes, m.st.bytes_written.load(.monotonic)); // no copy of the base
    // Reading entry 101 back through its chain: base pages from 100, own pages from 101.
    const chain = try m.st.openBase(101);
    defer chain.close();
    try testing.expectEqual(@as(u64, 100), chain.base_entry_id);
    var got: [page_bytes]u8 = undefined;
    try store.readLoc(&m.st, chain.locate(1, 5).?, &got);
    pattern(&want, 1, 1, 5);
    try testing.expectEqualSlices(u8, &want, &got);
    try store.readLoc(&m.st, chain.locate(0, 10).?, &got);
    pattern(&want, 2, 0, 10);
    try testing.expectEqualSlices(u8, &want, &got);
    try testing.expect(chain.locate(1, 10) == null);
}

test "manager: a symlinked kvp directory is refused and a failed create leaks nothing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var decoy_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const decoy = try std.fmt.bufPrintSentinel(&decoy_b, "{s}/decoy", .{root}, 0);
    try io_util.makeDirPath(testing.io, decoy);
    var link_b: [std.fs.max_path_bytes:0]u8 = undefined;
    const link = try std.fmt.bufPrintSentinel(&link_b, "{s}/kvp", .{root}, 0);
    try testing.expectEqual(@as(c_int, 0), std.c.symlink(decoy.ptr, link.ptr));
    var gov: governor_mod.Governor = .{};
    try expectError(error.SymlinkRejected, Manager.create(testing.allocator, testOptions(root, &gov, 48)));
    try testing.expect(!gov.isKvOffloadActive());
}

test "manager: static admission refuses a pool the evictor could deadlock in, and requires a store" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    // required = 2 slots * 2 layers * 1 tail + 2 * 8 * 2 windows + 4 headroom = 40
    try expectError(error.PoolTooSmall, Manager.create(testing.allocator, testOptions(root, &gov, 39)));
    var o = testOptions(root, &gov, 48);
    o.dir = null;
    try expectError(error.NoStore, Manager.create(testing.allocator, o));
    const m = try Manager.create(testing.allocator, testOptions(root, &gov, 40));
    m.destroy();
}

test "manager: window pins hold slabs off the evictor until the GPU passes, wakeups are exact-count, poison+abort releases" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 60, 1);
    try testing.expect(m.flushAll(5000));
    // 3 misses: caller + 2 workers, no more.
    const slot = try m.ring.acquire(null);
    var phys: [3]SlabId = undefined;
    const r = try m.fetch(0, 0, &.{ 1, 2, 3 }, &phys, slot);
    try testing.expect(r.misses >= 1);
    try testing.expect(m.engine.n_workers <= 2);
    try testing.expectEqual(@as(u32, 3), slot.n_pins);
    try testing.expectEqual(@as(u32, 3), slot.n_phys);
    try m.ring.commit(slot, 1, 2);
    // Churn the whole pool: pinned window slabs survive.
    for (0..40) |i| {
        var p2: [1]SlabId = undefined;
        _ = try m.fetch(0, 0, &.{@intCast(20 + i)}, &p2, null);
        m.unpin(&p2);
    }
    for (phys, 1..) |s, p| {
        try testing.expectEqual(@as(u16, 1), m.pool.pinCount(s));
        try expectSlab(m, s, 1, 0, @intCast(p));
    }
    m.ring.observeGpuStep(2);
    for (phys) |s| try testing.expectEqual(@as(u16, 0), m.pool.pinCount(s));
    // Poison/abort: a window with pins is released by abort and the ring stops handing out slots until reset.
    const s2 = try m.ring.acquire(null);
    _ = try m.fetch(0, 0, &.{ 5, 6 }, phys[0..2], s2);
    try m.ring.commit(s2, 3, 4);
    m.poison();
    try expectError(error.Poisoned, m.ring.acquire(null));
    try testing.expectEqual(@as(u32, 2), m.ring.heldPins());
    m.abort();
    try testing.expectEqual(@as(u32, 0), m.ring.heldPins());
    try m.pool.verify();
    m.ring.reset(10);
}

test "manager: prefetch is background priority and refuses while a P0 read is in flight" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 70, 1);
    try testing.expect(m.flushAll(5000));
    gov.enterP0();
    const busy = try m.prefetch(0, 0, &.{ 0, 1, 2 });
    try testing.expect(busy.busy);
    gov.exitP0();
    const got = try m.prefetch(0, 0, &.{ 0, 1, 2, 3 });
    try testing.expect(!got.busy);
    try testing.expectEqual(@as(u32, 4), got.hits + got.misses);
    // Prefetched pages are resident and unpinned.
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    var phys: [4]SlabId = undefined;
    const r = try m.fetch(0, 0, &.{ 0, 1, 2, 3 }, &phys, null);
    try testing.expectEqual(@as(u32, 4), r.hits);
    m.unpin(&phys);
}

test "hostPredict: previous pages plus the +1 stride neighbour, sorted, unique, clamped" {
    var out: [16]u32 = undefined;
    const n = hostPredict(&.{ 7, 3, 4, 3, 9 }, 10, &out);
    try testing.expectEqualSlices(u32, &.{ 3, 4, 5, 7, 8, 9 }, out[0..n]);
    const n2 = hostPredict(&.{ 5, 9 }, 10, &out);
    try testing.expectEqualSlices(u32, &.{ 5, 6, 9 }, out[0..n2]);
    try testing.expectEqual(@as(usize, 0), hostPredict(&.{}, 10, &out));
    var small: [3]u32 = undefined;
    try testing.expectEqual(@as(usize, 3), hostPredict(&.{ 1, 8, 20 }, 100, &small));
}

test "manager: warm-up touches only resident tail pages within its budget" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 30, 1);
    try testing.expect(m.flushAll(5000));
    var w = warmup.Warmer.init(&m.pool, 1);
    try testing.expectEqual(@as(u32, 7), w.budget); // 15% of 48
    const plan = warmup.tailPlan(30, 2, 48, 1);
    try testing.expectEqual(@as(u32, 3), plan.pages_per_layer);
    try testing.expect(w.warmLayer(0, 1, 0, plan) <= 3);
    try testing.expect(w.touched <= w.budget);
}

const StressCtx = struct {
    m: *Manager,
    stop: std.atomic.Value(bool) = .init(false),
    bad: std.atomic.Value(u32) = .init(0),
    fetches: std.atomic.Value(u64) = .init(0),
    exhausted: std.atomic.Value(u64) = .init(0),
};

fn stressFetcher(ctx: *StressCtx, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    while (!ctx.stop.load(.acquire)) {
        const slot: u8 = rnd.uintLessThan(u8, 2);
        const layer: u8 = rnd.uintLessThan(u8, 2);
        var pages: [6]u32 = undefined;
        var n: usize = 0;
        while (n < 6) {
            const p = rnd.uintLessThan(u32, 50);
            if (std.mem.indexOfScalar(u32, pages[0..n], p) == null) {
                pages[n] = p;
                n += 1;
            }
        }
        var phys: [6]SlabId = undefined;
        _ = ctx.m.fetch(slot, layer, &pages, &phys, null) catch |e| {
            if (e == error.PoolExhausted) {
                _ = ctx.exhausted.fetchAdd(1, .monotonic);
                continue;
            }
            _ = ctx.bad.fetchAdd(1, .monotonic);
            return;
        };
        for (pages, phys) |p, s| {
            var want: [page_bytes]u8 = undefined;
            pattern(&want, @as(u8, slot) + 1, layer, p);
            if (!std.mem.eql(u8, &want, ctx.m.pool.slabBytes(s))) _ = ctx.bad.fetchAdd(1, .monotonic);
        }
        ctx.m.unpin(&phys);
        _ = ctx.fetches.fetchAdd(1, .monotonic);
    }
}

fn stressSealer(ctx: *StressCtx) void {
    // New pages on slot 0 layer 1 while the fetchers hammer the old ones.
    var p: u32 = 50;
    while (p < 200 and !ctx.stop.load(.acquire)) : (p += 1) {
        const slab = ctx.m.allocTail(0, 1, p) catch {
            _ = ctx.bad.fetchAdd(1, .monotonic);
            return;
        };
        pattern(ctx.m.pool.slabBytes(slab), 1, 1, p);
        ctx.m.sealTail(slab);
    }
}

test "manager stress: fetchers, a sealer, the live flusher and an observer hammer a small pool; no corruption, no leaks" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    var o = testOptions(try tmpRoot(&tmp, &rb), &gov, 96);
    o.verify_reads = true;
    const m = try Manager.create(testing.allocator, o);
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try m.beginRequest(1, 1, null);
    for (0..2) |slot| for (0..2) |layer| try writeTailPages(m, @intCast(slot), @intCast(layer), 0, 50, @as(u8, @intCast(slot)) + 1);
    try testing.expect(m.flushAll(10000));
    var ctx: StressCtx = .{ .m = m };
    var ts: [3]std.Thread = undefined;
    for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, stressFetcher, .{ &ctx, @as(u64, i) + 11 });
    const sealer = try std.Thread.spawn(.{}, stressSealer, .{&ctx});
    sealer.join();
    var w: test_wait.Bounded = .{ .what = "stress fetches to accumulate", .limit_ms = 20000 };
    while (ctx.fetches.load(.acquire) < 600) try w.tick();
    ctx.stop.store(true, .release);
    for (ts) |t| t.join();
    try testing.expectEqual(@as(u32, 0), ctx.bad.load(.acquire));
    try testing.expect(m.flushAll(10000));
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
    // Everything the sealer produced reads back intact after the dust settles.
    var phys: [4]SlabId = undefined;
    _ = try m.fetch(0, 1, &.{ 50, 120, 199, 77 }, &phys, null);
    for ([_]u32{ 50, 120, 199, 77 }, phys) |p, s| try expectSlab(m, s, 1, 1, p);
    m.unpin(&phys);
}

fn failAllHook(_: ?*anyopaque, _: io_engine.ReadReq) bool {
    return false;
}

fn startWithPages(tmp: *testing.TmpDir, rb: *[std.fs.max_path_bytes]u8, gov: *governor_mod.Governor, pages: u32, tweak: ?*const fn (*Options) void) !*Manager {
    var o = testOptions(try tmpRoot(tmp, rb), gov, 48);
    if (tweak) |t| t(&o);
    const m = try Manager.create(testing.allocator, o);
    errdefer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, pages, 1);
    try testing.expect(m.flushAll(5000));
    return m;
}

test "manager: duplicate page ids roll back every pin on a failed read and pin once per occurrence on success" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 60, null);
    defer m.destroy();
    // Pages 0 and 1 were evicted by the later ones.
    try testing.expect(m.pool.lookupPin(.fromRaw(0, 0, 1, 0)) == null);
    var phys: [3]SlabId = undefined;
    m.engine.test_hook = .{ .pread = failAllHook };
    try expectError(error.ReadFailed, m.fetch(0, 0, &.{ 0, 0, 1 }, &phys, null));
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try testing.expectEqual(@as(u32, 0), m.pool.census().stale);
    try m.pool.verify();
    // A page that is not on disk fails the same clean way, duplicates and all.
    try expectError(error.PageNotOnDisk, m.fetch(0, 0, &.{ 0, 0, 900 }, &phys, null));
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
    m.engine.test_hook = null;
    const r = try m.fetch(0, 0, &.{ 0, 0, 1 }, &phys, null);
    try testing.expectEqual(@as(u32, 2), r.misses); // one read per distinct page
    try testing.expectEqual(@as(u32, 1), r.hits); // the repeat joins the first's slab
    try testing.expectEqual(phys[0], phys[1]);
    try testing.expectEqual(@as(u16, 2), m.pool.pinCount(phys[0]));
    try expectSlab(m, phys[0], 1, 0, 0);
    try expectSlab(m, phys[2], 1, 0, 1);
    m.unpin(&phys);
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

test "manager: a window that cannot take every pin takes none, and retiring it never double-unpins" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 40, null);
    defer m.destroy();
    const slot = try m.ring.acquire(null);
    var a: [6]SlabId = undefined;
    _ = try m.fetch(0, 0, &.{ 20, 21, 22, 23, 24, 25 }, &a, slot);
    try testing.expectEqual(@as(u32, 6), slot.n_pins);
    var b: [4]SlabId = undefined;
    try expectError(error.TooManyPins, m.fetch(0, 0, &.{ 26, 27, 28, 29 }, &b, slot));
    try testing.expectEqual(@as(u32, 6), slot.n_pins);
    try testing.expectEqual(@as(u32, 6), slot.n_phys);
    try testing.expectEqual(@as(u32, 6), m.stats().pinned_pages); // the refused fetch holds nothing
    try m.ring.commit(slot, 1, 2);
    m.ring.observeGpuStep(2); // would assert on a double unpin
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

fn shortFillWait(o: *Options) void {
    o.fill_wait_ms = 20;
}

test "manager: a fetch that times out waiting for another fill releases its pins" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 10, shortFillWait);
    defer m.destroy();
    // Someone else claimed page 500 and is still reading it (never finishes).
    const raw = try m.pool.acquire(.fromRaw(0, 0, 1, 500));
    var phys: [2]SlabId = undefined;
    try expectError(error.FillTimeout, m.fetch(0, 0, &.{ 3, 500 }, &phys, null));
    try testing.expectEqual(@as(u16, 1), m.pool.pinCount(raw.slab)); // only the claimant's pin remains
    try testing.expectEqual(@as(u32, 1), m.stats().pinned_pages);
    m.pool.fillFailed(raw.slab);
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

const Gate = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),

    fn hook(ctx: ?*anyopaque, req: io_engine.ReadReq) bool {
        const self: *Gate = @ptrCast(@alignCast(ctx.?));
        self.entered.store(true, .release);
        var w: test_wait.Bounded = .{ .what = "the test to release the gated read", .limit_ms = 10000 };
        while (!self.release.load(.acquire)) w.tick() catch return false;
        return store.preadAll(req.fd, req.dst, req.offset);
    }
};

const GateRun = struct {
    m: *Manager,
    phys: [1]SlabId = undefined,
    fetch_ok: std.atomic.Value(bool) = .init(false),
    ended: std.atomic.Value(bool) = .init(false),

    fn doFetch(self: *GateRun) void {
        if (self.m.fetch(0, 0, &.{0}, &self.phys, null)) |_| self.fetch_ok.store(true, .release) else |_| {}
    }

    fn doEnd(self: *GateRun) void {
        _ = self.m.endRequest(0, null) catch {};
        self.ended.store(true, .release);
    }
};

test "manager: endRequest waits for a fetch that is mid-read instead of closing its descriptors" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 60, null);
    defer m.destroy();
    var gate: Gate = .{};
    m.engine.test_hook = .{ .ctx = &gate, .pread = Gate.hook };
    var run: GateRun = .{ .m = m };
    const fetcher = try std.Thread.spawn(.{}, GateRun.doFetch, .{&run});
    var w: test_wait.Bounded = .{ .what = "the fetch to reach its pread" };
    while (!gate.entered.load(.acquire)) try w.tick();
    const ender = try std.Thread.spawn(.{}, GateRun.doEnd, .{&run});
    // The close must wait for the read in flight.
    var settle: test_wait.Bounded = .{ .what = "settle", .limit_ms = 40, .silent = true };
    while (true) settle.tick() catch break;
    try testing.expect(!run.ended.load(.acquire));
    // New work on the closing slot is refused at once.
    var other: [1]SlabId = undefined;
    try expectError(error.SlotInactive, m.fetch(0, 0, &.{1}, &other, null));
    gate.release.store(true, .release);
    fetcher.join();
    ender.join();
    try testing.expect(run.fetch_ok.load(.acquire));
    try testing.expect(run.ended.load(.acquire));
    m.unpin(&run.phys);
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

test "manager: fetchPrefill does not promote multi-chunk prefill reads into protected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 60, null);
    defer m.destroy();
    // Simulate multi-chunk prefill re-reading earlier pages multiple times via fetchPrefill.
    var phys: [8]SlabId = undefined;
    const prefill_pages = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for (0..4) |_| {
        _ = try m.fetchPrefill(0, 0, &prefill_pages, &phys, null);
        for (prefill_pages, phys) |pg, s| try expectSlab(m, s, 1, 0, pg);
        m.unpin(&phys);
    }
    // Protected tier must remain completely empty after prefill; promoteResident promotes only resident
    // pages into protected with zero SSD I/O, and decode claims protected normally.
    try testing.expectEqual(@as(u32, 0), m.pool.census().prot_n);
    const promoted = m.promoteResident(0, 0, &.{ 0, 1, 2, 3, 9999 });
    try testing.expectEqual(@as(u32, 4), promoted);
    try testing.expectEqual(@as(u32, 4), m.pool.census().prot_n);
    m.resetPrefillPromotion();
    try testing.expectEqual(@as(u32, 0), m.pool.census().prot_n);
    const decode_pages = [_]u32{ 40, 41, 42, 43, 44, 45, 46, 47 };
    for (0..2) |_| {
        _ = try m.fetch(0, 0, &decode_pages, &phys, null);
        m.unpin(&phys);
    }
    try testing.expect(m.pool.census().prot_n >= decode_pages.len);
    m.resetPrefillPromotion();
    try testing.expectEqual(@as(u32, 0), m.pool.census().prot_n);
    try m.pool.verify();
}

const BgGate = struct {
    target_offset: u64,
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),

    fn hook(ctx: ?*anyopaque, r: io_engine.ReadReq) bool {
        const self: *BgGate = @ptrCast(@alignCast(ctx.?));
        if (r.offset == self.target_offset) {
            self.entered.store(true, .release);
            var w: test_wait.Bounded = .{ .what = "BgGate release", .limit_ms = 5000 };
            while (!self.release.load(.acquire)) w.tick() catch return false;
        }
        return store.preadAll(r.fd, r.dst, r.offset);
    }
};

const BgPrefetchRunner = struct {
    m: *Manager,
    pages: []const u32,
    res: ?FetchResult = null,
    err: ?anyerror = null,

    fn run(self: *BgPrefetchRunner) void {
        if (self.m.prefetch(0, 0, self.pages)) |r| {
            self.res = r;
        } else |e| {
            self.err = e;
        }
    }
};

test "manager: P1 prefetch never blocks concurrent P0 fetch on fetch_mu or io_engine.part_mu" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try startWithPages(&tmp, &rb, &gov, 60, null);
    defer m.destroy();
    // Locate page 0's file offset so the hook stalls ONLY P1's read of page 0.
    const loc0 = m.slots[0].active.delta.locate(0, 0).?;
    var gate: BgGate = .{ .target_offset = loc0.offset };
    m.engine.test_hook = .{ .ctx = &gate, .pread = BgGate.hook };
    defer m.engine.test_hook = null;
    // Launch P1 prefetch for pages 0 and 1: it stalls inside page 0's direct pread.
    var bg: BgPrefetchRunner = .{ .m = m, .pages = &.{ 0, 1 } };
    const t = try std.Thread.spawn(.{}, BgPrefetchRunner.run, .{&bg});
    var w: test_wait.Bounded = .{ .what = "P1 prefetch to reach page 0 pread" };
    while (!gate.entered.load(.acquire)) try w.tick();
    // While P1 is mid-pread on page 0, P0 fetch for pages 2 and 3 must finish immediately without blocking!
    var phys: [2]SlabId = undefined;
    const p0_res = try m.fetch(0, 0, &.{ 2, 3 }, &phys, null);
    try testing.expectEqual(@as(u32, 2), p0_res.misses);
    try expectSlab(m, phys[0], 1, 0, 2);
    try expectSlab(m, phys[1], 1, 0, 3);
    m.unpin(&phys);
    // Release P1 and join cleanly.
    gate.release.store(true, .release);
    t.join();
    try testing.expect(bg.err == null);
    try testing.expect(bg.res != null);
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

test "manager: hydrateFrozenLayerFrom bulk-writes template pages after a real seed and fetch reads them back bit-exact" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    // A real 10-page seed, then 120 frozen pages cycling 3 template pages: 130 pages total (> pool of 48 slabs).
    try writeTailPages(m, 0, 0, 0, 10, 1);
    try testing.expect(m.flushAll(5000));
    var tmpl_bufs: [3][page_bytes]u8 = undefined;
    var tmpl: [3][]const u8 = undefined;
    for (&tmpl_bufs, 0..) |*b, i| {
        pattern(b, 9, 0, @intCast(i));
        tmpl[i] = b;
    }
    const bytes = try m.hydrateFrozenLayerFrom(0, 0, 10, 130, &tmpl);
    try testing.expectEqual(@as(u64, 120) * page_bytes, bytes);
    try expectError(error.InvalidArgument, m.hydrateFrozenLayer(0, 0, 130, &.{}));
    try expectError(error.InvalidArgument, m.hydrateFrozenLayer(0, 0, 100_000, &tmpl)); // > max_pages
    var phys: [4]SlabId = undefined;
    var p: u32 = 0;
    while (p < 130) : (p += 4) {
        const n: usize = @min(4, 130 - p);
        var ids: [4]u32 = undefined;
        for (0..n) |i| ids[i] = p + @as(u32, @intCast(i));
        _ = try m.fetch(0, 0, ids[0..n], phys[0..n], null);
        for (0..n) |i| {
            const pg = ids[i];
            if (pg < 10) {
                try expectSlab(m, phys[i], 1, 0, pg);
            } else {
                try testing.expectEqualSlices(u8, tmpl[pg % 3], m.pool.slabBytes(phys[i]));
            }
        }
        m.unpin(phys[0..n]);
    }
    try testing.expectEqual(@as(u32, 0), m.stats().pinned_pages);
    try m.pool.verify();
}

test "manager: truncateLayer drops only the targeted layer while preserving other layers' higher page_ids" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    // Layer 0 has 10 pages (0..9), Layer 1 has 20 pages (0..19) — simulating mixed page_tokens on one slot.
    try writeTailPages(m, 0, 0, 0, 10, 1);
    try writeTailPages(m, 0, 1, 0, 20, 1);
    try testing.expect(m.flushAll(5000));
    try expectError(error.InvalidSlot, m.prefetch(0, 2, &.{5}));
    try expectError(error.InvalidSlot, m.truncateLayer(0, 2, 5));
    // Truncate ONLY layer 0 from page 5 onward.
    const dropped = try m.truncateLayer(0, 0, 5);
    try testing.expectEqual(@as(u32, 5), dropped);
    var phys: [4]SlabId = undefined;
    // Layer 0: pages 0..4 survive; page 5 is gone from both pool and disk index.
    _ = try m.fetch(0, 0, &.{ 0, 4 }, phys[0..2], null);
    try expectSlab(m, phys[0], 1, 0, 0);
    try expectSlab(m, phys[1], 1, 0, 4);
    m.unpin(phys[0..2]);
    try expectError(error.PageNotOnDisk, m.fetch(0, 0, &.{5}, phys[0..1], null));
    // Layer 1: ALL pages 0..19 (including 5..19 > 5!) survive completely untouched!
    _ = try m.fetch(0, 1, &.{ 0, 5, 12, 19 }, &phys, null);
    for ([_]u32{ 0, 5, 12, 19 }, phys) |pg, s| try expectSlab(m, s, 1, 1, pg);
    m.unpin(&phys);
    try m.pool.verify();
}

test "manager: fetchSpeculative quarantines draft-only pages and flushStep sorts dirty pages contiguously by (layer, page_id)" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    var o = testOptions(try tmpRoot(&tmp, &rb), &gov, 64);
    o.flush_watermark_percent = 100; // hold dirty pages until manual flushStep
    const m = try Manager.create(testing.allocator, o);
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    // Interleave dirty seals across layers 0 and 1 in reverse page order (16 pages total).
    var p_rev: u32 = 8;
    while (p_rev > 0) {
        p_rev -= 1;
        for ([_]u8{ 1, 0 }) |layer| {
            const slab = try m.allocTail(0, layer, p_rev);
            pattern(m.pool.slabBytes(slab), 3, layer, p_rev);
            m.sealTail(slab);
        }
    }
    // One flushStep pops all 16 dirty slabs and sorts them by (req_slot, layer, page_id).
    try testing.expectEqual(io_engine.FlushStatus.more, m.flushStep(true));
    try testing.expectEqual(@as(u32, 0), m.pool.dirtyCount());
    // Verify each layer's pages 0..7 landed at strictly ascending contiguous file offsets!
    const d = m.slots[0].active.delta;
    for ([_]u32{ 0, 1 }) |layer| {
        const off0 = d.locate(layer, 0).?.offset;
        for (1..8) |pg| {
            try testing.expectEqual(off0 + pg * page_bytes, d.locate(layer, @intCast(pg)).?.offset);
        }
    }
    // Evict pages 0..7 of layer 0 so fetchSpeculative must read them from SSD.
    _ = m.pool.invalidateFromPageLayer(0, 1, 0, 0);
    var phys: [6]SlabId = undefined;
    const r = try m.fetchSpeculative(0, 0, &.{ 0, 1, 2, 3, 4, 5 }, 2, &phys, null);
    try testing.expectEqual(@as(u32, 6), r.misses);
    for (0..6) |k| try expectSlab(m, phys[k], 3, 0, @intCast(k));
    m.unpin(&phys);
    // Pages 2..5 (indices >= committed_count=2) landed in spec_quarantine; pages 0..1 are in committed probation.
    try testing.expectEqual(@as(u32, 4), m.pool.census().spec_n);
    try m.pool.verify();
}

test "kv_offload: a miss flushes a full dirty pool below the background threshold" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    var opts = testOptions(try tmpRoot(&tmp, &rb), &gov, 48);
    opts.flush_watermark_percent = 100;
    const m = try Manager.create(testing.allocator, opts);
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 1, 7);
    try testing.expect(m.flushAll(5000));
    try writeTailPages(m, 0, 0, 1, opts.n_slabs, 7);
    try testing.expectEqual(opts.n_slabs, m.pool.dirtyCount());
    var phys: [1]SlabId = undefined;
    const result = try m.fetch(0, 0, &.{0}, &phys, null);
    defer m.unpin(&phys);
    try testing.expectEqual(1, result.misses);
    try expectSlab(m, phys[0], 7, 0, 0);
}

test "kv_offload timeline trace emits valid P0 pread, P1 prefetch/skip, P2 flush, and mem.kv_pool JSONL" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);

    var path_buf: [std.fs.max_path_bytes:0]u8 = undefined;
    const trace_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/kv_trace.jsonl", .{root}, 0);
    try timeline.openPathForTest(trace_path.ptr);
    defer timeline.closeForTest();

    var gov: governor_mod.Governor = .{};
    var o = testOptions(root, &gov, 48);
    o.flush_watermark_percent = 100;
    const m = try Manager.create(testing.allocator, o);
    defer m.destroy();
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 8, 5);
    // P2 flush -> ssd.kv_p2_flush
    try testing.expect(m.flushAll(5000));
    // Evict layer 0 pages so P0 fetch + P1 prefetch hit SSD
    _ = m.pool.invalidateFromPageLayer(0, 1, 0, 0);
    // P1 skip marker while P0 is active -> ssd.kv_p1_prefetch with skipped_reason="inflight_p0"
    gov.enterP0();
    const skipped = try m.prefetch(0, 0, &.{ 0, 1 });
    try testing.expect(skipped.busy);
    gov.exitP0();
    // P1 prefetch -> ssd.kv_p1_prefetch
    const pf = try m.prefetch(0, 0, &.{ 0, 1 });
    try testing.expect(!pf.busy);
    try testing.expectEqual(@as(u32, 2), pf.misses);
    // P0 demand fetch -> hits 0,1 (pf_hit!) and misses 2, 4 (1-page gap at 3 bridged!)
    var phys: [4]SlabId = undefined;
    const fr = try m.fetch(0, 0, &.{ 0, 1, 2, 4 }, &phys, null);
    defer m.unpin(&phys);
    try testing.expectEqual(@as(u32, 2), fr.hits);
    try testing.expectEqual(@as(u32, 2), fr.misses);
    // Snapshot pool state -> mem.kv_pool
    timeline.recordKvPoolSnapshot(0, m.pool.traceSnap());
    timeline.flush();

    try testing.expectEqual(@as(u64, 0), timeline.droppedCount());
    const data = try tmp.dir.readFileAlloc(testing.io, "kv_trace.jsonl", testing.allocator, .limited(64 * 1024));
    defer testing.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(i64, 1), parsed.value.object.get("v").?.integer);
        lines += 1;
    }
    try testing.expect(lines >= 4);
    try testing.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p2_flush\"") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p1_prefetch\"") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"skipped_reason\":\"inflight_p0\"") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p0_pread\"") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"event\":\"mem.kv_pool\"") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"pf_hit\":2") != null);
    try testing.expect(std.mem.indexOf(u8, data, "\"pf_issued\":2") != null);
}

fn checkPrefetchRollback(full: bool) !void {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(try tmpRoot(&tmp, &rb), &gov, 48));
    defer m.destroy();
    try m.beginRequest(1, 7, null);
    try writeTailPages(m, 1, 0, 0, 4, 1);
    try testing.expect(m.flushAll(5000));
    const seed: [page_bytes]u8 = @splat(42);
    _ = try m.hydrateFrozenLayer(1, 1, 4, &.{&seed});

    // Force rollback after locate and before the first slab acquisition.
    const Rollback = struct {
        fn all(manager: *Manager) Error!void {
            _ = try manager.truncate(1, 1);
        }
        fn one(manager: *Manager) Error!void {
            _ = try manager.truncateLayer(1, 1, 1);
        }
    };
    m.test_before_bg_dispatch = if (full) Rollback.all else Rollback.one;
    const pages = [_]u32{ 1, 2, 3 };
    const result = try m.prefetch(1, 1, &pages);
    var dst: [page_bytes]u8 = undefined;
    var resident: [pages.len]bool = undefined;
    _ = m.pool.residentBatch(1, 7, 1, &pages, &resident);
    for (pages, resident) |page, present| {
        try testing.expectEqual(Hydrated.absent, try m.hydrateBoundary(1, 1, page, &dst));
        try testing.expect(!present);
        try testing.expectEqual(if (full) Hydrated.absent else Hydrated.pool, try m.hydrateBoundary(1, 0, page, &dst));
    }
    try testing.expectEqual(Hydrated.disk, try m.hydrateBoundary(1, 1, 0, &dst));
    try testing.expectEqualSlices(u8, &seed, &dst);
    try testing.expectEqual(0, result.misses);
    try testing.expect(!result.busy);
    try m.pool.verify();
}

test "kv_offload: prefetch paused before acquirePrefetch drops stale pages after truncateLayer" {
    try checkPrefetchRollback(false);
}

test "kv_offload: prefetch racing with full truncate never re-inserts invalidated pages" {
    try checkPrefetchRollback(true);
}

test "issue 1388: managers sharing kv_offload dir survive stranded live_r0_g1.kvp and concurrent multi-model slot 0 gen 1" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};

    // Simulate a stranded legacy `live_r0_g1.kvp` left behind in `<kv_offload_dir>/kvp/` by a prior crash.
    {
        var raw_st = try store.Store.open(testing.allocator, root, .{
            .page_bytes = page_bytes,
            .layers = 2,
            .max_pages = 32,
            .gov = &gov,
        });
        defer raw_st.close();
        const stranded = try raw_st.createDelta(0, 1, null, 0);
        stranded.destroy(); // leaked without abandon
    }

    // Two concurrent Managers (simulating `--max-resident-models 3` in `sushi serve --kv-offload on`)
    // share the exact same `kv_offload` directory and both start at `(req_slot=0, req_gen=1)`.
    const m1 = try Manager.create(testing.allocator, testOptions(root, &gov, 48));
    defer m1.destroy();
    const m2 = try Manager.create(testing.allocator, testOptions(root, &gov, 48));
    defer m2.destroy();

    try m1.beginRequest(0, 1, null);
    try m2.beginRequest(0, 1, null);
    try writeTailPages(m1, 0, 0, 0, 2, 11);
    try writeTailPages(m2, 0, 0, 0, 2, 22);
    try testing.expect(m1.flushAll(5000));
    try testing.expect(m2.flushAll(5000));

    var out1: [page_bytes]u8 = undefined;
    var out2: [page_bytes]u8 = undefined;
    try testing.expectEqual(Hydrated.pool, try m1.hydrateBoundary(0, 0, 0, &out1));
    try testing.expectEqual(Hydrated.pool, try m2.hydrateBoundary(0, 0, 0, &out2));
    try testing.expect(!std.mem.eql(u8, &out1, &out2));

    _ = try m1.endRequest(0, null);
    _ = try m2.endRequest(0, null);
}

fn createManagerFromStackDir(gpa: std.mem.Allocator, root: []const u8, gov: *governor_mod.Governor) !*Manager {
    var stack_buf: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(stack_buf[0..root.len], root);
    const dir_slice = stack_buf[0..root.len];
    const m = try Manager.create(gpa, testOptions(dir_slice, gov, 48));
    @memset(stack_buf[0..root.len], 'X');
    return m;
}

test "kv_offload: Manager.create owns a heap copy of opts.dir past caller stack lifetime" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    const m = try createManagerFromStackDir(testing.allocator, root, &gov);
    defer m.destroy();
    try testing.expectEqualStrings(root, m.opts.dir.?);
}

test "kv_offload: Manager.create enforces requiredSlabs against external backing capacity (V2-19)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};

    var opts = testOptions(root, &gov, 64);
    const req = opts.geometry.requiredSlabs(opts.max_slots, opts.lru_headroom_slabs);
    try testing.expect(req > 4);
    const too_small = try testing.allocator.alignedAlloc(u8, .fromByteUnits(4096), @as(usize, @intCast(req - 1)) * page_bytes);
    defer testing.allocator.free(too_small);
    opts.backing = too_small;
    try expectError(error.PoolTooSmall, Manager.create(testing.allocator, opts));

    const exact = try testing.allocator.alignedAlloc(u8, .fromByteUnits(4096), @as(usize, @intCast(req)) * page_bytes);
    defer testing.allocator.free(exact);
    opts.backing = exact;
    const m = try Manager.create(testing.allocator, opts);
    defer m.destroy();
    try testing.expectEqual(@as(u32, @intCast(req)), m.pool.nSlabs());
}

test "kv_offload: replaceSealedPageWithTail validates slot/layer/gen, preserves dirty pages above pg, and bumps trunc epoch (V2-03)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(root, &gov, 48));
    defer m.destroy();

    // Seed sealed entry 1 with pages 0..3 on layer 0.
    try m.beginRequest(0, 1, null);
    try writeTailPages(m, 0, 0, 0, 4, 1);
    _ = try m.endRequest(0, 1);

    // Restore slot 0 gen 2 from entry 1 (base_limit = 2), then write dirty unflushed page 2 and page 3.
    try m.beginRequest(0, 2, .{ .entry_id = 1, .prefix_pages = 2 });
    const s2 = try m.allocTail(0, 0, 2);
    pattern(m.pool.slabBytes(s2), 20, 0, 2);
    m.sealTail(s2);
    const s3 = try m.allocTail(0, 0, 3);
    pattern(m.pool.slabBytes(s3), 20, 0, 3);
    m.sealTail(s3);

    // Allocate replacement tail for page 0.
    const repl = try m.allocTail(0, 0, std.math.maxInt(u32));
    pattern(m.pool.slabBytes(repl), 99, 0, 0);

    // Validation: OOB slot, OOB layer, OOB page, inactive slot 1, stale gen 1, closing slot 0 must all fail without mutating base_limit.
    try expectError(error.InvalidSlot, m.replaceSealedPageWithTail(9, 2, 0, 0, repl));
    try expectError(error.InvalidSlot, m.replaceSealedPageWithTail(0, 2, 9, 0, repl));
    try expectError(error.InvalidArgument, m.replaceSealedPageWithTail(0, 2, 0, m.st.max_pages, repl));
    try expectError(error.InvalidArgument, m.replaceSealedPageWithTail(0, 2, 0, m.st.max_pages + 7, repl));
    try expectError(error.SlotInactive, m.replaceSealedPageWithTail(1, 2, 0, 0, repl));
    try expectError(error.SlotInactive, m.replaceSealedPageWithTail(0, 1, 0, 0, repl));
    m.setSlotClosingForTest(0, true);
    try expectError(error.SlotInactive, m.replaceSealedPageWithTail(0, 2, 0, 0, repl));
    m.setSlotClosingForTest(0, false);
    try testing.expectEqual(@as(u32, 2), m.slots[0].active.delta.layerBaseLimit(0));

    // Valid replacement on page 0 must bump layer_trunc_epoch, replace page 0, and preserve dirty pages 2 and 3.
    const ep_before = m.layer_trunc_epoch[m.truncEpochIdx(0, 0)];
    try m.replaceSealedPageWithTail(0, 2, 0, 0, repl);
    m.sealTail(repl);
    try testing.expectEqual(ep_before + 1, m.layer_trunc_epoch[m.truncEpochIdx(0, 0)]);

    var phys: [4]SlabId = undefined;
    _ = try m.fetch(0, 0, &.{ 0, 1, 2, 3 }, &phys, null);
    defer m.unpin(&phys);
    try expectSlab(m, phys[0], 99, 0, 0); // replaced page 0
    try expectSlab(m, phys[1], 1, 0, 1); // materialized base suffix page 1
    try expectSlab(m, phys[2], 20, 0, 2); // dirty unflushed page 2 survived!
    try expectSlab(m, phys[3], 20, 0, 3); // dirty unflushed page 3 survived!
    try m.pool.verify();

    // Racing prefetch paused before acquirePrefetch must observe the trunc epoch bump and drop stale bytes.
    try testing.expect(m.flushAll(5000));
    _ = m.pool.invalidateFromPageLayer(0, 2, 0, 0);
    const Hook = struct {
        fn replacePage(manager: *Manager) Error!void {
            const t = try manager.allocTail(0, 0, std.math.maxInt(u32));
            pattern(manager.pool.slabBytes(t), 77, 0, 0);
            try manager.replaceSealedPageWithTail(0, 2, 0, 0, t);
            manager.sealTail(t);
        }
    };
    m.test_before_bg_dispatch = Hook.replacePage;
    defer m.test_before_bg_dispatch = null;
    const pf = try m.prefetch(0, 0, &.{0});
    try testing.expectEqual(@as(u32, 0), pf.misses);
    var p0: [1]SlabId = undefined;
    _ = try m.fetch(0, 0, &.{0}, &p0, null);
    defer m.unpin(&p0);
    try expectSlab(m, p0[0], 77, 0, 0);
    try m.pool.verify();
}

test "kv_offload: attachExternalBase invalidates stale resident pages and validates geometry (V2-04, V2-05)" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(root, &gov, 48));
    defer m.destroy();

    // Create two compatible sidecar bases (max_pages=4 < store.max_pages=512) with distinct content.
    const kvp_dir = try std.fmt.allocPrint(testing.allocator, "{s}/kvp", .{root});
    defer testing.allocator.free(kvp_dir);
    var side_st = try store.Store.openAtDir(testing.allocator, kvp_dir, .{
        .page_bytes = page_bytes,
        .layers = 2,
        .max_pages = 4,
        .gov = &gov,
        .verify_reads = true,
    });
    defer side_st.close();
    for ([_]struct { id: u64, byte: u8 }{ .{ .id = 10, .byte = 1 }, .{ .id = 11, .byte = 2 } }) |spec| {
        const d = try side_st.createDelta(10, @intCast(spec.id), null, 0);
        defer d.destroy();
        var buf: [page_bytes]u8 = @splat(spec.byte);
        var crc: [1]u32 = undefined;
        const w = try d.appendPages(&.{&buf}, &crc, true);
        d.commit(0, 0, w.first_file_idx, crc[0]);
        _ = try d.seal(spec.id);
    }

    // Create incompatible bases: wrong page_bytes (8192) and wrong layers (1).
    var bad_tmp = testing.tmpDir(.{ .iterate = true });
    defer bad_tmp.cleanup();
    var bad_rb: [std.fs.max_path_bytes]u8 = undefined;
    const bad_root = try tmpRoot(&bad_tmp, &bad_rb);
    var bad_pb_st = try store.Store.open(testing.allocator, bad_root, .{
        .page_bytes = page_bytes * 2,
        .layers = 2,
        .max_pages = 4,
        .gov = &gov,
    });
    defer bad_pb_st.close();
    {
        const d = try bad_pb_st.createDelta(0, 1, null, 0);
        defer d.destroy();
        var buf: [page_bytes * 2]u8 = @splat(0x55);
        var crc: [1]u32 = undefined;
        const w = try d.appendPages(&.{&buf}, &crc, true);
        d.commit(0, 0, w.first_file_idx, crc[0]);
        _ = try d.seal(20);
    }
    var bad_layers_tmp = testing.tmpDir(.{ .iterate = true });
    defer bad_layers_tmp.cleanup();
    var bad_l_rb: [std.fs.max_path_bytes]u8 = undefined;
    const bad_l_root = try tmpRoot(&bad_layers_tmp, &bad_l_rb);
    var bad_l_st = try store.Store.open(testing.allocator, bad_l_root, .{
        .page_bytes = page_bytes,
        .layers = 1,
        .max_pages = 4,
        .gov = &gov,
    });
    defer bad_l_st.close();
    {
        const d = try bad_l_st.createDelta(0, 1, null, 0);
        defer d.destroy();
        var buf: [page_bytes]u8 = @splat(0x66);
        var crc: [1]u32 = undefined;
        const w = try d.appendPages(&.{&buf}, &crc, true);
        d.commit(0, 0, w.first_file_idx, crc[0]);
        _ = try d.seal(21);
    }

    try m.beginRequest(0, 1, null);

    // V2-05: incompatible page_bytes, layers, or out-of-range limit must be rejected cleanly.
    const bad_pb = try bad_pb_st.openBase(20);
    defer bad_pb.close();
    try expectError(error.BadPageBytes, m.attachExternalBase(0, bad_pb, &.{ 1, 0 }));

    const bad_l = try bad_l_st.openBase(21);
    defer bad_l.close();
    try expectError(error.BadPageBytes, m.attachExternalBase(0, bad_l, &.{1}));

    const b1_oob = try store.Store.openBaseAtDir(testing.allocator, kvp_dir, 10);
    defer b1_oob.close();
    try expectError(error.InvalidArgument, m.attachExternalBase(0, b1_oob, &.{ 5, 0 }));

    // V2-04: attach base 10 (max_pages=4 < store.max_pages=512), warm page 0 into resident pool,
    // then replace with base 11 -> must invalidate resident page 0 and serve bytes from base 11.
    const b1 = try store.Store.openBaseAtDir(testing.allocator, kvp_dir, 10);
    try m.attachExternalBase(0, b1, &.{ 1, 0 });
    var phys: [1]SlabId = undefined;
    _ = try m.fetch(0, 0, &.{0}, &phys, null);
    try testing.expectEqual(@as(u8, 1), m.pool.slabBytes(phys[0])[0]);
    m.unpin(&phys);

    const ep0_before = m.layer_trunc_epoch[m.truncEpochIdx(0, 0)];
    const ep1_before = m.layer_trunc_epoch[m.truncEpochIdx(0, 1)];
    const b2 = try store.Store.openBaseAtDir(testing.allocator, kvp_dir, 11);
    try m.attachExternalBase(0, b2, &.{ 1, 0 });
    try testing.expectEqual(ep0_before + 1, m.layer_trunc_epoch[m.truncEpochIdx(0, 0)]);
    try testing.expectEqual(ep1_before + 1, m.layer_trunc_epoch[m.truncEpochIdx(0, 1)]);

    _ = try m.fetch(0, 0, &.{0}, &phys, null);
    try testing.expectEqual(@as(u8, 2), m.pool.slabBytes(phys[0])[0]);
    m.unpin(&phys);

    // Committing a delta page on layer 0 page 0 and flushing it into `d.index` before attaching
    // a replacement base must NOT allow the stale `d.index` entry to shadow the new base.
    const t0 = try m.allocTail(0, 0, std.math.maxInt(u32));
    @memset(m.pool.slabBytes(t0), 0x77);
    try m.replaceSealedPageWithTail(0, 1, 0, 0, t0);
    m.sealTail(t0);
    try testing.expect(m.flushAll(5000));
    const b3 = try store.Store.openBaseAtDir(testing.allocator, kvp_dir, 10);
    try m.attachExternalBase(0, b3, &.{ 1, 0 });
    _ = try m.fetch(0, 0, &.{0}, &phys, null);
    defer m.unpin(&phys);
    try testing.expectEqual(@as(u8, 1), m.pool.slabBytes(phys[0])[0]);
    try m.pool.verify();
}

test "manager: SlotState union prevents illegal idle/closing states and rejects reads while closing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(&tmp, &rb);
    var gov: governor_mod.Governor = .{};
    const m = try Manager.create(testing.allocator, testOptions(root, &gov, 48));
    defer m.destroy();

    try testing.expectEqual(SlotState.idle, m.slots[0]);
    m.setSlotClosingForTest(0, true);
    try testing.expectEqual(SlotState.idle, m.slots[0]);
    try expectError(error.SlotInactive, m.endRequest(0, null));

    try m.beginRequest(0, 1, null);
    try testing.expect(m.slots[0] == .active);
    try testing.expectEqual(@as(u32, 1), m.slots[0].active.gen);
    try expectError(error.SlotBusy, m.beginRequest(0, 2, null));

    m.setSlotClosingForTest(0, true);
    try testing.expect(m.slots[0] == .closing);
    try expectError(error.SlotInactive, m.allocTail(0, 0, 0));
    try expectError(error.SlotInactive, m.endRequest(0, null));

    m.setSlotClosingForTest(0, false);
    try testing.expect(m.slots[0] == .active);
    try testing.expectEqual(@as(u64, 0), try m.endRequest(0, null));
    try testing.expectEqual(SlotState.idle, m.slots[0]);
}
