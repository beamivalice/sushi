//! Background prefetch worker (`Prefetcher`), overlapping prefill fill worker (`PrefillTask`),
//! async bulk-load handle (`AsyncTask`), and read-rate probe constants (`ProbeReading`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/` leaves
//! (`cache`, `metrics`, `store`, `slabs`, `txn`) and shared IO/plan modules. Never imports
//! `expert_stream.zig`, `scheduler.zig`, `server.zig`, or architecture modules.
const std = @import("std");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_quant.zig");
const expert_drop = @import("../expert_drop.zig");
const prefetch_plan = @import("../prefetch_plan.zig");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const store_mod = @import("store.zig");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");

const GroupResolution = cache_mod.GroupResolution;
const Clock = metrics.Clock;
const ExpertStore = store_mod.ExpertStore;
const LayerState = slabs_mod.LayerState;
const FillTxn = txn_mod.FillTxn;
const PrefetchCredit = prefetch_plan.PrefetchCredit;

pub const FILL_WORKERS: usize = 4;
/// A serving fill reads ~0.25 MB spans: an SSD reaches its rate at that size only with 8+ reads in flight.
pub const SERVE_FILL_WORKERS: usize = 8;
pub const COALESCE_MAX: u64 = 16 * 1024 * 1024;

pub const probe_widths = [_]usize{ 2, 4, 8 };
pub const probe_ns: u64 = 50 * std.time.ns_per_ms;

/// What `Engine.probeReadRate` read: the rate at each of `probe_widths` and the best of them, in bytes a second.
pub const ProbeReading = struct { bps: [probe_widths.len]f64, max_bps: f64 };

pub const AsyncKind = enum { resident, warm_cache };

pub const AsyncTask = struct {
    thread: std.Thread,
    kind: AsyncKind,
    err: ?anyerror = null,
    handled: bool = false,
    bytes: u64 = 0,
    elapsed_ns: u64 = 0,
};

/// Persistent background coordinator for overlapping prefill SSD fills (`startPrefillSplit` / `finishPrefillSplit`
/// and cooperative yield during `runFill`).
pub const PrefillTask = struct {
    comptime {
        const cl = std.atomic.cache_line;
        if (@alignOf(PrefillTask) < cl) @compileError("PrefillTask alignment must be at least one cache line");
        const done_start = @offsetOf(PrefillTask, "done") / cl;
        const done_end = (@offsetOf(PrefillTask, "done") + @sizeOf(@FieldType(PrefillTask, "done")) - 1) / cl;
        for (@typeInfo(PrefillTask).@"struct".field_names) |fname| {
            const fsize = @sizeOf(@FieldType(PrefillTask, fname));
            if (fsize == 0) continue;
            if (std.mem.eql(u8, fname, "done")) continue;
            const f_start = @offsetOf(PrefillTask, fname) / cl;
            const f_end = (@offsetOf(PrefillTask, fname) + fsize - 1) / cl;
            if (!(done_end < f_start or f_end < done_start)) {
                @compileError("PrefillTask.done shares a cache line with PrefillTask." ++ fname);
            }
        }
    }

    /// Lock-free completion flag polled by the inference thread during cooperative fill-wait yield,
    /// isolated on its own cache line from mutex/job-state writes.
    done: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(true),

    mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    cv: std.Io.Condition = .init,
    thread: std.Thread = undefined,
    quit: bool = false,
    has_job: bool = false,
    pool: *io_mod.FillPool,
    fds: []const std.c.fd_t,
    plan: ?io_mod.FillPlan = null,
    err: ?anyerror = null,
    elapsed_ns: u64 = 0,

    pub const WaitOutcome = struct {
        elapsed_ns: u64,
        err: ?anyerror,
        waited: bool,
    };

    pub fn create(allocator: std.mem.Allocator, pool: *io_mod.FillPool, fds: []const std.c.fd_t) !*PrefillTask {
        const task = try allocator.create(PrefillTask);
        errdefer allocator.destroy(task);
        task.* = .{ .pool = pool, .fds = fds };
        task.thread = try std.Thread.spawn(.{ .stack_size = 128 * 1024 }, main, .{task});
        return task;
    }

    pub fn stop(self: *PrefillTask, allocator: std.mem.Allocator) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.quit = true;
        self.cv.broadcast(io);
        self.mu.unlock(io);
        self.thread.join();
        if (self.plan) |*p| {
            p.deinit();
            self.plan = null;
        }
        allocator.destroy(self);
    }

    pub fn submit(self: *PrefillTask, plan: io_mod.FillPlan) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.plan = plan;
        self.err = null;
        self.elapsed_ns = 0;
        self.done.store(false, .release);
        self.has_job = true;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    pub fn trySubmitIfIdle(self: *PrefillTask, plan: io_mod.FillPlan) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (!self.done.load(.acquire) or self.plan != null) return false;
        self.plan = plan;
        self.err = null;
        self.elapsed_ns = 0;
        self.done.store(false, .release);
        self.has_job = true;
        self.cv.broadcast(io);
        return true;
    }

    pub fn waitAndTake(self: *PrefillTask) WaitOutcome {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        var waited = false;
        while (!self.done.load(.acquire)) {
            waited = true;
            self.cv.wait(io, &self.mu) catch {};
        }
        var plan = self.plan;
        self.plan = null;
        const fill_err = self.err;
        self.err = null;
        const elapsed = self.elapsed_ns;
        self.mu.unlock(io);
        if (plan) |*p| p.deinit();
        return .{ .elapsed_ns = elapsed, .err = fill_err, .waited = waited };
    }

    pub fn cancel(self: *PrefillTask) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (!self.done.load(.acquire)) self.cv.wait(io, &self.mu) catch {};
        var plan = self.plan;
        self.plan = null;
        self.err = null;
        self.mu.unlock(io);
        if (plan) |*p| p.deinit();
    }

    fn main(self: *PrefillTask) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (!self.quit) {
            while (!self.has_job and !self.quit) self.cv.wait(io, &self.mu) catch {};
            if (self.quit) break;
            self.has_job = false;
            var plan = self.plan.?;
            self.mu.unlock(io);
            var clock = Clock.init();
            const outcome = self.pool.run(self.fds, &plan);
            const elapsed = clock.lap();
            self.mu.lockUncancelable(io);
            self.elapsed_ns = elapsed;
            self.err = if (outcome) |_| null else |e| e;
            self.done.store(true, .release);
            self.cv.broadcast(io);
        }
    }
};

/// Logical visit and resolved physical layer targeted by a lookahead prefetch.
pub const VisitTarget = struct {
    visit: usize,
    layer: u16,
};

/// Optional visit-to-physical-layer schedule mapping logical forward steps (`0..visitCount() - 1`) to physical
/// layer indices (`0..layer_count - 1`). When `visit_layers == null`, visits map 1:1 to physical layers with
/// zero extra memory or runtime overhead.
pub const VisitSchedule = struct {
    layer_count: usize,
    visit_layers: ?[]const u16 = null,

    pub fn visitCount(self: VisitSchedule) usize {
        return if (self.visit_layers) |v| v.len else self.layer_count;
    }

    pub fn visitLayer(self: VisitSchedule, visit: usize) ?u16 {
        if (self.visit_layers) |vl| {
            if (visit >= vl.len) return null;
            const layer = vl[visit];
            return if (layer < self.layer_count) layer else null;
        }
        if (visit >= self.layer_count) return null;
        return @intCast(visit);
    }

    /// Resolves the visit and physical layer `lead` steps ahead of `visit`. Returns `null` when `lead == 0`,
    /// past the end of the schedule, or when the target physical layer is visited again in `[visit, visit + lead)`
    /// (prefetching into a layer pool while an earlier visit of that same layer is active would contend on it).
    pub fn lookaheadTarget(self: VisitSchedule, visit: usize, lead: usize) ?VisitTarget {
        if (lead == 0) return null;
        const target_visit = std.math.add(usize, visit, lead) catch return null;
        const target_layer = self.visitLayer(target_visit) orelse return null;
        if (self.visit_layers != null) {
            for (visit..target_visit) |w| {
                if (self.visitLayer(w) == target_layer) return null;
            }
        }
        return .{ .visit = target_visit, .layer = target_layer };
    }
};

/// Per-visit speculative expert-pick cache: keeps distinct ranked candidates and scores per logical visit
/// so repeated visits of the same physical layer track their own picks without overwriting earlier passes.
pub const VisitSpecCache = struct {
    pub const Entry = struct {
        layer: u16 = 0,
        rows: u8 = 0,
        n: u8 = 0,
        cand: [prefetch_plan.candidates_max]u16 = @splat(0),
        score: [prefetch_plan.candidates_max]f32 = @splat(0),

        pub fn candidates(self: *const Entry) []const u16 {
            return self.cand[0 .. @as(usize, self.rows) * self.n];
        }

        pub fn scores(self: *const Entry) []const f32 {
            return self.score[0 .. @as(usize, self.rows) * self.n];
        }
    };

    entries: []Entry = &.{},

    pub fn init(allocator: std.mem.Allocator, visit_count: usize) !VisitSpecCache {
        if (visit_count == 0) return .{};
        const entries = try allocator.alloc(Entry, visit_count);
        @memset(entries, .{});
        return .{ .entries = entries };
    }

    pub fn deinit(self: *VisitSpecCache, allocator: std.mem.Allocator) void {
        if (self.entries.len != 0) allocator.free(self.entries);
        self.entries = &.{};
    }

    pub fn clear(self: *VisitSpecCache) void {
        @memset(self.entries, .{});
    }

    pub fn record(self: *VisitSpecCache, visit: usize, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize) void {
        if (visit >= self.entries.len) return;
        const total = std.math.mul(usize, rows, n) catch return;
        if (rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != total or score.len != total) return;
        var e = &self.entries[visit];
        e.layer = layer;
        e.rows = @intCast(rows);
        e.n = @intCast(n);
        @memcpy(e.cand[0..total], cand);
        @memcpy(e.score[0..total], score);
    }

    pub fn get(self: *const VisitSpecCache, visit: usize) ?*const Entry {
        if (visit >= self.entries.len) return null;
        const e = &self.entries[visit];
        return if (e.rows > 0 and e.n > 0) e else null;
    }
};

/// Reads experts a later layer is expected to pick into that layer's pool, on a thread of its own, so a miss the router
/// has not made yet is a hit when the layer is queued. A job owns its layer's cache until `waitLayer` returns.
pub const Prefetcher = struct {
    pub const rows_max = 16;
    pub const cand_max = 12;
    pub const jobs_max = 32;
    comptime {
        std.debug.assert(rows_max * cand_max <= prefetch_plan.candidates_max);
        const cl = std.atomic.cache_line;
        if (@alignOf(Prefetcher) < cl) @compileError("Prefetcher alignment must be at least one cache line");
        const live_start = @offsetOf(Prefetcher, "live") / cl;
        const live_end = (@offsetOf(Prefetcher, "live") + @sizeOf(@FieldType(Prefetcher, "live")) - 1) / cl;
        for (@typeInfo(Prefetcher).@"struct".field_names) |fname| {
            const fsize = @sizeOf(@FieldType(Prefetcher, fname));
            if (fsize == 0) continue;
            if (std.mem.eql(u8, fname, "live")) continue;
            const f_start = @offsetOf(Prefetcher, fname) / cl;
            const f_end = (@offsetOf(Prefetcher, fname) + fsize - 1) / cl;
            if (!(live_end < f_start or f_end < live_start)) {
                @compileError("Prefetcher.live shares a cache line with Prefetcher." ++ fname);
            }
        }
    }

    pub const Job = struct {
        layer: u16,
        visit: u16 = 0,
        rows: u8,
        n: u8,
        m: u8,
        reserved: u64 = 0,
        /// `rows` rows of `n` ranked candidates, and the router pick score predicted for each.
        cand: [prefetch_plan.candidates_max]u16,
        score: [prefetch_plan.candidates_max]f32,
    };

    /// Stable engine fields the prefetch worker accesses without importing `expert_stream.zig`.
    pub const Host = struct {
        allocator: std.mem.Allocator,
        store: *const ExpertStore,
        fds: []const std.c.fd_t,
        layers: []LayerState,
        drop: ?*const expert_drop.DropSet,
        cache_snapshots: *u64,

        pub fn isDropped(self: *const Host, layer: u16, expert: u16) bool {
            const d = self.drop orelse return false;
            return d.isDropped(layer, expert);
        }

        pub fn expertReadBytes(self: *const Host, layer: u16, expert: u16) u64 {
            var bytes: u64 = 0;
            for (0..quant.component_count) |ci| bytes += self.store.spanAt(layer, expert, ci).len;
            return bytes;
        }

        /// The experts the rows want of `layer`, best first, into `want` (`prefetch_plan.rankWanted`); the pool's ready
        /// experts and the dropped ones are not wanted.
        pub fn rankedWanted(self: *const Host, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize, want: []u16) usize {
            const gl = self.layers[layer].grouped.?;
            var held: [prefetch_plan.candidates_max]bool = undefined;
            for (cand, held[0..cand.len]) |expert, *h| {
                h.* = expert >= gl.expertCount() or self.isDropped(layer, expert) or blk: {
                    const g = gl.groups.groupOf(expert);
                    const raw = gl.caches[g].expert_to_slot[expert - gl.groups.base[g]];
                    break :blk raw >= 0 and gl.caches[g].ready[@intCast(raw)];
                };
            }
            return prefetch_plan.rankWanted(cand, score, held[0..cand.len], rows, n, m, want);
        }
    };

    /// Jobs queued or running; zero lets the host skip the lock on every layer.
    /// Isolated on its own cache line from lock traffic and worker telemetry counters.
    live: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    host: Host,
    pool: *io_mod.FillPool,
    thread: std.Thread,
    /// Read budget; `mu` guards it, the host refills it and the thread spends it.
    credit: PrefetchCredit,
    /// The fewest bytes one expert read takes; below it in credit no prediction is worth making.
    min_bytes: u64 = 0,
    cv: std.Io.Condition = .init,
    jobs: [jobs_max]Job = undefined,
    head: usize = 0,
    len: usize = 0,
    busy: i32 = -1,
    quit: bool = false,
    jobs_queued: std.atomic.Value(u64) = .init(0),
    jobs_run: std.atomic.Value(u64) = .init(0),
    experts_read: std.atomic.Value(u64) = .init(0),
    /// Wanted experts a job did not read for lack of credit.
    experts_skipped: std.atomic.Value(u64) = .init(0),
    host_wait_ns: std.atomic.Value(u64) = .init(0),
    job_ns: std.atomic.Value(u64) = .init(0),

    pub fn create(host: Host, serving_opts: io_mod.FillOptions, credit: PrefetchCredit, min_bytes: u64) !*Prefetcher {
        const pf = try host.allocator.create(Prefetcher);
        errdefer host.allocator.destroy(pf);
        const pool = try io_mod.FillPool.create(host.allocator, .{
            .workers = @min(serving_opts.workers, FILL_WORKERS),
            .bounce_cap = serving_opts.bounce_cap,
            .coalesce_max = @max(COALESCE_MAX, serving_opts.coalesce_max),
        });
        errdefer pool.destroy();
        pf.* = .{ .host = host, .pool = pool, .thread = undefined, .credit = credit, .min_bytes = min_bytes };
        pf.thread = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, workerMain, .{pf});
        return pf;
    }

    pub fn stop(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.quit = true;
        self.cv.broadcast(io);
        self.mu.unlock(io);
        self.thread.join();
        self.pool.destroy();
        self.host.allocator.destroy(self);
    }

    pub fn refillCredit(self: *Prefetcher, wall_ns: u64, fill_bytes: u64) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.credit.refill(wall_ns, fill_bytes);
        self.mu.unlock(io);
    }

    pub fn nextAffords(self: *Prefetcher) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.credit.nextAffords(self.min_bytes);
    }

    pub fn touches(self: *const Prefetcher, layer: u16) bool {
        if (self.busy == layer) return true;
        for (0..self.len) |i| {
            if (self.jobs[(self.head + i) % jobs_max].layer == layer) return true;
        }
        return false;
    }

    pub fn isLayerBusy(self: *Prefetcher, layer: u16) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        const busy = self.touches(layer);
        self.mu.unlock(io);
        return busy;
    }

    pub fn pending(self: *Prefetcher, layer: u16) bool {
        if (self.live.load(.acquire) == 0) return false;
        return self.isLayerBusy(layer);
    }

    pub fn waitLayer(self: *Prefetcher, layer: u16) void {
        if (self.live.load(.acquire) == 0) return;
        var clock = Clock.init();
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.touches(layer)) self.cv.wait(io, &self.mu) catch {};
        self.mu.unlock(io);
        _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
    }

    pub fn quiesce(self: *Prefetcher) void {
        if (self.live.load(.acquire) == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (self.len != 0 or self.busy >= 0) self.cv.wait(io, &self.mu) catch {};
        self.mu.unlock(io);
    }

    pub fn tryEnqueue(self: *Prefetcher, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        self.tryEnqueueForVisit(layer, layer, cand, score, rows, n, m);
    }

    pub fn tryEnqueueForVisit(self: *Prefetcher, visit: u16, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (!self.credit.affords(self.min_bytes) or self.len == jobs_max) return;
        // With no job on the layer the host owns its cache map, so a prediction that holds nothing new queues and wakes nothing.
        if (!self.touches(layer)) {
            var want: [prefetch_plan.candidates_max]u16 = undefined;
            if (self.host.rankedWanted(layer, cand, score, rows, n, m, &want) == 0) {
                self.credit.beginJob();
                return;
            }
        }
        self.credit.beginJob();
        self.credit.reserve(self.min_bytes);
        const job = &self.jobs[(self.head + self.len) % jobs_max];
        job.layer = layer;
        job.visit = visit;
        job.rows = @intCast(rows);
        job.n = @intCast(n);
        job.m = @intCast(@min(m, n));
        job.reserved = self.min_bytes;
        @memcpy(job.cand[0..cand.len], cand);
        @memcpy(job.score[0..score.len], score);
        self.len += 1;
        _ = self.live.fetchAdd(1, .release);
        _ = self.jobs_queued.fetchAdd(1, .monotonic);
        self.cv.broadcast(io);
    }

    fn workerMain(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.mu.lockUncancelable(io);
            while (self.len == 0 and !self.quit) self.cv.wait(io, &self.mu) catch {};
            if (self.len == 0) {
                self.mu.unlock(io);
                return;
            }
            const job = self.jobs[self.head];
            self.head = (self.head + 1) % jobs_max;
            self.len -= 1;
            self.busy = job.layer;
            self.mu.unlock(io);
            var clock = Clock.init();
            self.fillJob(&job) catch {};
            _ = self.job_ns.fetchAdd(clock.lap(), .monotonic);
            self.mu.lockUncancelable(io);
            self.busy = -1;
            _ = self.live.fetchSub(1, .release);
            self.cv.broadcast(io);
            self.mu.unlock(io);
        }
    }

    /// Reads the job's uncached experts into their pools. Where anything fails before the read the pool is left as it
    /// was; a read that fails has written into the slots it took, which are then left empty.
    fn fillJob(self: *Prefetcher, job: *const Job) !void {
        var reserved = job.reserved;
        defer if (reserved != 0) {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            self.credit.unreserve(reserved);
            self.mu.unlock(io);
        };
        const layer = &self.host.layers[job.layer];
        const gl = layer.grouped orelse return;
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        var want: [prefetch_plan.candidates_max]u16 = undefined;
        const total = @as(usize, job.rows) * job.n;
        const ranked = self.host.rankedWanted(job.layer, job.cand[0..total], job.score[0..total], job.rows, job.n, job.m, &want);
        if (ranked == 0) return;
        var wanted: usize = 0;
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            self.credit.unreserve(reserved);
            reserved = 0;
            while (wanted < ranked and self.credit.take(self.host.expertReadBytes(job.layer, want[wanted]))) wanted += 1;
        }
        _ = self.experts_skipped.fetchAdd(ranked - wanted, .monotonic);
        if (wanted == 0) return;

        if (layer.slabs.len != n) return error.MissingExpertSlab;
        const allocator = self.host.allocator;
        var txn = FillTxn.init(allocator, null);
        defer txn.deinit();
        for (0..count) |g| try txn.captureSnapshot(&gl.caches[g], self.host.cache_snapshots);

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        defer for (resolutions[0..resolved]) |*resolution| resolution.deinit(allocator);
        var local: std.ArrayList(u16) = .empty;
        defer local.deinit(allocator);
        while (resolved < count) {
            local.clearRetainingCapacity();
            for (want[0..wanted]) |expert| {
                if (gl.groups.groupOf(expert) == resolved) try local.append(allocator, expert - gl.groups.base[resolved]);
            }
            resolutions[resolved] = try gl.caches[resolved].resolvePrefetch(allocator, local.items);
            resolved += 1;
            if (resolutions[resolved - 1].workspace) return error.PrefetchTooWide;
        }

        var admitted_experts: usize = 0;
        for (resolutions[0..count]) |resolution| {
            for (resolution.bindings) |binding| {
                if (!binding.hit and binding.slot != null) admitted_experts += 1;
            }
        }
        if (admitted_experts == 0) {
            _ = txn.commit();
            return;
        }

        const slab_set = try txn.beginSlabs(layer.slabs, .all);

        var spans: std.ArrayList(io_mod.FillSpan) = .empty;
        defer spans.deinit(allocator);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                const slot = binding.slot orelse continue;
                for (0..n) |ci| {
                    const source = self.host.store.spanAt(job.layer, gl.groups.base[g] + binding.expert, ci);
                    const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                    try spans.append(allocator, gl.fillSpan(source, dst, g, ci));
                }
            }
        }
        {
            var plan = try io_mod.FillPlan.init(allocator, spans.items, self.pool.opts.coalesce_max, self.pool.opts.workers, false);
            defer plan.deinit();
            txn.markIoStarted();
            try self.pool.run(self.host.fds, &plan);
        }
        try txn.retireSet(slab_set);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (!binding.hit) if (binding.slot) |slot| gl.caches[g].markReady(slot);
            }
        }
        _ = txn.commit();
        _ = self.jobs_run.fetchAdd(1, .monotonic);
        _ = self.experts_read.fetchAdd(admitted_experts, .monotonic);
    }
};

/// Router activation used to rank speculative expert-prefetch candidates on the host.
pub const PickScore = enum {
    /// `sigmoid(logit) + bias + penalty`.
    sigmoid,
    /// `sqrt(softplus(logit)) + bias + penalty` (with `softplus(x) = x` for `x > 20`).
    sqrt_softplus,
};

/// Ranks the `out.len` highest-scoring experts of `logits` (plus `bias` and optional cache-bias
/// `penalty`) descending into `out` and `best`. Skips NaN scores and fills any unfilled tail slots
/// with `maxInt(u16)` / `-inf` (skipped as held by `Prefetcher.Host.rankedWanted`).
pub fn rankPicks(
    comptime mode: PickScore,
    logits: []const f32,
    bias: []const f32,
    penalty: ?[]const f32,
    out: []u16,
    best: []f32,
) void {
    if (out.len == 0) return;
    var filled: usize = 0;
    for (logits, bias, 0..) |x, b, e| {
        const base: f32 = switch (mode) {
            .sigmoid => 1.0 / (1.0 + std.math.exp(-x)),
            .sqrt_softplus => @sqrt(if (x > 20) x else std.math.log1p(std.math.exp(x))),
        };
        const score = base + b + (if (penalty) |p| p[e] else 0);
        if (std.math.isNan(score)) continue;
        if (filled == out.len and score <= best[filled - 1]) continue;
        var at_i = if (filled < out.len) filled else filled - 1;
        while (at_i > 0 and best[at_i - 1] < score) : (at_i -= 1) {
            best[at_i] = best[at_i - 1];
            out[at_i] = out[at_i - 1];
        }
        best[at_i] = score;
        out[at_i] = @intCast(e);
        if (filled < out.len) filled += 1;
    }
    for (filled..out.len) |i| {
        out[i] = std.math.maxInt(u16);
        best[i] = -std.math.inf(f32);
    }
}

test "prefetcher: rankPicks ranks sigmoid and sqrt_softplus descending, skips NaNs, and fills sentinels" {
    const t = std.testing;
    const nan = std.math.nan(f32);
    const logits = [_]f32{ 0.0, nan, 2.0, -2.0 };
    const bias = [_]f32{ 0.1, 10.0, 0.0, 0.5 };
    const pen = [_]f32{ 0.0, 0.0, -0.5, 0.2 };
    var out: [4]u16 = undefined;
    var best: [4]f32 = undefined;
    rankPicks(.sigmoid, &logits, &bias, &pen, &out, &best);
    // e=3: sig(-2)+0.7 ≈ 0.8192, e=0: sig(0)+0.1 = 0.6, e=2: sig(2)-0.5 ≈ 0.3808, e=1: NaN -> sentinel.
    try t.expectEqualSlices(u16, &.{ 3, 0, 2, std.math.maxInt(u16) }, &out);
    try t.expect(best[0] > best[1] and best[1] > best[2]);
    try t.expectEqual(-std.math.inf(f32), best[3]);

    var out_sp: [2]u16 = undefined;
    var best_sp: [2]f32 = undefined;
    rankPicks(.sqrt_softplus, &.{ 25.0, 0.0, 4.0 }, &.{ 0.0, 0.0, 0.0 }, null, &out_sp, &best_sp);
    try t.expectEqualSlices(u16, &.{ 0, 2 }, &out_sp);
    try t.expectApproxEqAbs(@as(f32, 5.0), best_sp[0], 1e-5);
}

test "prefetcher: touches inspects busy layer and wrapped job ring accurately" {
    const t = std.testing;
    var pf: Prefetcher = .{
        .host = undefined,
        .pool = undefined,
        .thread = undefined,
        .credit = PrefetchCredit.unmetered,
        .head = Prefetcher.jobs_max - 1,
        .len = 2,
        .busy = 7,
    };
    pf.jobs[Prefetcher.jobs_max - 1] = .{ .layer = 11, .rows = 1, .n = 1, .m = 1, .cand = @splat(0), .score = @splat(0) };
    pf.jobs[0] = .{ .layer = 19, .rows = 1, .n = 1, .m = 1, .cand = @splat(0), .score = @splat(0) };

    try t.expect(pf.touches(7));
    try t.expect(pf.touches(11));
    try t.expect(pf.touches(19));
    try t.expect(!pf.touches(3));
}

test "PrefillTask stop releases an untaken FillPlan without leaking" {
    const t = std.testing;
    const pool = try io_mod.FillPool.create(t.allocator, .{
        .workers = 1,
        .bounce_cap = 64 * 1024,
        .coalesce_max = COALESCE_MAX,
    });
    defer pool.destroy();

    const task = try PrefillTask.create(t.allocator, pool, &.{});
    const plan = try io_mod.FillPlan.init(t.allocator, &.{}, COALESCE_MAX, 1, false);
    task.submit(plan);
    task.stop(t.allocator);
}

test "prefetcher: VisitSchedule and VisitSpecCache keep distinct picks across repeated physical layers and match 1:1 when null" {
    const t = std.testing;

    // 1:1 default when visit_layers == null (zero extra allocations, identical layer mapping).
    const linear: VisitSchedule = .{ .layer_count = 4, .visit_layers = null };
    try t.expectEqual(@as(usize, 4), linear.visitCount());
    for (0..4) |v| try t.expectEqual(@as(?u16, @intCast(v)), linear.visitLayer(v));
    try t.expectEqual(@as(?u16, null), linear.visitLayer(4));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 2, .layer = 2 }), linear.lookaheadTarget(1, 1));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 3, .layer = 3 }), linear.lookaheadTarget(1, 2));
    try t.expectEqual(@as(?VisitTarget, null), linear.lookaheadTarget(3, 1));
    try t.expectEqual(@as(?VisitTarget, null), linear.lookaheadTarget(1, 0));

    var empty_cache = try VisitSpecCache.init(t.allocator, 0);
    defer empty_cache.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), empty_cache.entries.len);
    try t.expectEqual(@as(?*const VisitSpecCache.Entry, null), empty_cache.get(0));

    // Repeated-layer schedule: [0, 1, 2, 1, 2, 3] visits physical L1 at visit 1 (pass 0) and visit 3 (pass 1).
    const schedule = [_]u16{ 0, 1, 2, 1, 2, 3 };
    const repeated: VisitSchedule = .{ .layer_count = 4, .visit_layers = &schedule };
    try t.expectEqual(@as(usize, 6), repeated.visitCount());
    try t.expectEqual(@as(?u16, 1), repeated.visitLayer(1));
    try t.expectEqual(@as(?u16, 1), repeated.visitLayer(3));
    try t.expectEqual(@as(?u16, 3), repeated.visitLayer(5));
    try t.expectEqual(@as(?u16, null), repeated.visitLayer(6));

    // Lookahead with lead = 1 targets the next visit's physical layer, including pass 1 of L1 from visit 2.
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 1, .layer = 1 }), repeated.lookaheadTarget(0, 1));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 2, .layer = 2 }), repeated.lookaheadTarget(1, 1));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 3, .layer = 1 }), repeated.lookaheadTarget(2, 1));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 4, .layer = 2 }), repeated.lookaheadTarget(3, 1));
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 5, .layer = 3 }), repeated.lookaheadTarget(4, 1));
    try t.expectEqual(@as(?VisitTarget, null), repeated.lookaheadTarget(5, 1));

    // Lookahead with lead = 2 refuses to target a physical layer currently active in [visit, visit + lead).
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 2, .layer = 2 }), repeated.lookaheadTarget(0, 2));
    try t.expectEqual(@as(?VisitTarget, null), repeated.lookaheadTarget(1, 2)); // visit 1 and visit 3 are both L1
    try t.expectEqual(@as(?VisitTarget, null), repeated.lookaheadTarget(2, 2)); // visit 2 and visit 4 are both L2
    try t.expectEqual(@as(?VisitTarget, .{ .visit = 5, .layer = 3 }), repeated.lookaheadTarget(3, 2));

    // Per-visit speculative pick cache tracks visit 1 (L1 pass 0) and visit 3 (L1 pass 1) independently.
    var cache = try VisitSpecCache.init(t.allocator, repeated.visitCount());
    defer cache.deinit(t.allocator);

    cache.record(1, repeated.visitLayer(1).?, &.{ 4, 7 }, &.{ 0.9, 0.4 }, 1, 2);
    cache.record(3, repeated.visitLayer(3).?, &.{ 12, 15 }, &.{ 0.85, 0.5 }, 1, 2);

    const pass0_target = repeated.lookaheadTarget(0, 1).?;
    const pass1_target = repeated.lookaheadTarget(2, 1).?;
    try t.expectEqual(@as(u16, 1), pass0_target.layer);
    try t.expectEqual(@as(u16, 1), pass1_target.layer);

    const e0 = cache.get(pass0_target.visit).?;
    const e1 = cache.get(pass1_target.visit).?;
    try t.expectEqual(@as(u16, 1), e0.layer);
    try t.expectEqual(@as(u16, 1), e1.layer);
    try t.expectEqualSlices(u16, &.{ 4, 7 }, e0.candidates());
    try t.expectEqualSlices(u16, &.{ 12, 15 }, e1.candidates());

    // Updating pass 1 (visit 3) never clobbers pass 0 (visit 1).
    cache.record(3, 1, &.{ 19, 21 }, &.{ 0.95, 0.6 }, 1, 2);
    try t.expectEqualSlices(u16, &.{ 4, 7 }, cache.get(1).?.candidates());
    try t.expectEqualSlices(u16, &.{ 19, 21 }, cache.get(3).?.candidates());
}
