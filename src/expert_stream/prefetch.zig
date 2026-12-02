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
pub const COALESCE_MAX: u64 = 64 * 1024 * 1024;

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
    thread: std.Thread = undefined,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    quit: bool = false,
    has_job: bool = false,
    done: std.atomic.Value(bool) = .init(true),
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

/// Reads experts a later layer is expected to pick into that layer's pool, on a thread of its own, so a miss the router
/// has not made yet is a hit when the layer is queued. A job owns its layer's cache until `waitLayer` returns.
pub const Prefetcher = struct {
    pub const rows_max = 16;
    pub const cand_max = 12;
    pub const jobs_max = 32;
    comptime {
        std.debug.assert(rows_max * cand_max <= prefetch_plan.candidates_max);
    }

    pub const Job = struct {
        layer: u16,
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

    host: Host,
    pool: *io_mod.FillPool,
    thread: std.Thread,
    mu: std.Io.Mutex = .init,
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
    /// Jobs queued or running; zero lets the host skip the lock.
    live: std.atomic.Value(u32) = .init(0),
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
            .coalesce_max = COALESCE_MAX,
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
            resolutions[resolved] = try gl.caches[resolved].resolve(allocator, local.items);
            resolved += 1;
            if (resolutions[resolved - 1].workspace) return error.PrefetchTooWide;
        }

        const slab_set = try txn.beginSlabs(layer.slabs, .all);

        var spans: std.ArrayList(io_mod.FillSpan) = .empty;
        defer spans.deinit(allocator);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                for (0..n) |ci| {
                    const source = self.host.store.spanAt(job.layer, gl.groups.base[g] + binding.expert, ci);
                    const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, binding.slot orelse return error.ExpertBindingMissing);
                    try spans.append(allocator, gl.fillSpan(source, dst, g, ci));
                }
            }
        }
        {
            var plan = try io_mod.FillPlan.init(allocator, spans.items, COALESCE_MAX, self.pool.opts.workers, false);
            defer plan.deinit();
            txn.markIoStarted();
            try self.pool.run(self.host.fds, &plan);
        }
        try txn.retireSet(slab_set);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (!binding.hit) gl.caches[g].markReady(binding.slot.?);
            }
        }
        _ = txn.commit();
        _ = self.jobs_run.fetchAdd(1, .monotonic);
        _ = self.experts_read.fetchAdd(wanted, .monotonic);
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
