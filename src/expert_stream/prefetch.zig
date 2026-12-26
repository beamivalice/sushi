//! Background prefetch worker (`Prefetcher`), overlapping prefill fill worker (`PrefillTask`),
//! async bulk-load handle (`AsyncTask`), and read-rate probe constants (`ProbeReading`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/` leaves
//! (`cache`, `metrics`, `store`, `slabs`, `txn`) and shared IO/plan modules. Never imports
//! `expert_stream.zig`, `scheduler.zig`, `server.zig`, or architecture modules.
const std = @import("std");
const io_mod = @import("../expert_io.zig");
const io_util = @import("../io_util.zig");
const err_name = @import("../err_name.zig");
const quant = @import("../expert_store.zig");
const expert_drop = @import("../expert_drop.zig");
const prefetch_plan = @import("../prefetch_plan.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const store_mod = @import("store.zig");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");
const expectError = @import("../test_expect.zig").expectError;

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
    err: err_name.Result(void) = .of({}),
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
    err: err_name.Result(void) = .of({}),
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
        self.err = .of({});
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
        self.err = .of({});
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
        self.err = .of({});
        const elapsed = self.elapsed_ns;
        self.mu.unlock(io);
        if (plan) |*p| p.deinit();
        const err_opt: ?anyerror = if (fill_err.ok) null else if (fill_err.unwrap()) |_| null else |e| e;
        return .{ .elapsed_ns = elapsed, .err = err_opt, .waited = waited };
    }

    pub fn cancel(self: *PrefillTask) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (!self.done.load(.acquire)) self.cv.wait(io, &self.mu) catch {};
        var plan = self.plan;
        self.plan = null;
        self.err = .of({});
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
            self.err = .from(outcome);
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

    pub const parked_max: usize = 4;
    /// Soft cap for steady-state retained staging buffers (`self.staging` and `self.parked[*].buf`); buffers grown
    /// beyond `@max(bounce_cap, staging_retain_cap)` are freed once idle so multi-row bursts never pin unbilled RAM.
    pub const staging_retain_cap: usize = 16 * 1024 * 1024;
    /// Per-job staging cap for Phase 1 reads (always admits at least 1 expert; widens to `bounce_cap` for wide BF16).
    pub const staging_job_cap: usize = 24 * 1024 * 1024;

    const ParkedSlot = struct {
        valid: bool = false,
        layer: u16 = 0,
        gen: u32 = 0,
        want_len: u8 = 0,
        want: [prefetch_plan.candidates_max]u16 = undefined,
        offsets: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined,
        lens: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined,
        seq: u64 = 0,
        buf: []align(io_mod.align_bytes) u8 = &.{},
    };

    pub const Job = struct {
        layer: u16,
        visit: u16 = 0,
        rows: u8,
        n: u8,
        m: u8,
        want_len: u8 = 0,
        gen: u32 = 0,
        epoch: u64 = 0,
        reserved: u64 = 0,
        /// Pre-ranked uncached experts captured on the host at enqueue time so Phase 1 never reads `gl.caches`.
        want: [prefetch_plan.candidates_max]u16 = undefined,
        /// `rows` rows of `n` ranked candidates, and the router pick score predicted for each.
        cand: [prefetch_plan.candidates_max]u16 = undefined,
        score: [prefetch_plan.candidates_max]f32 = undefined,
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
            const total = prefetch_plan.rankWanted(cand, score, held[0..cand.len], rows, n, m, want);
            // Cap accepted experts per rate group to that group's cache slot capacity so Phase 1 never wastes SSD I/O
            // on experts that Phase 2 would reject with `error.PrefetchTooWide`.
            var group_used: [quant.rate_group_limit]usize = @splat(0);
            var out_len: usize = 0;
            for (want[0..total]) |expert| {
                const g = gl.groups.groupOf(expert);
                if (group_used[g] >= gl.caches[g].ready.len) continue;
                group_used[g] += 1;
                want[out_len] = expert;
                out_len += 1;
            }
            return out_len;
        }

        /// Fast lock-held check matching `spec.zig:tryConfirmSpecHit` without mutating cache state.
        pub fn allSpecReady(self: *const Host, layer: u16, occurrences: []const u16, map: []const i32) bool {
            if (layer >= self.layers.len) return false;
            const st = &self.layers[layer];
            if (!st.active or st.borrowed) return false;
            const gl = st.grouped orelse return false;
            for (occurrences) |expert| {
                if (expert >= gl.expertCount() or self.isDropped(layer, expert)) return false;
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const cache = &gl.caches[g];
                if (local >= cache.expert_to_slot.len) return false;
                const raw = cache.expert_to_slot[local];
                if (raw < 0 or !cache.ready[@intCast(raw)]) return false;
                const global_slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
                if (!cache_mod.specPickHeld(map, expert, global_slot)) return false;
            }
            return true;
        }

        /// Whether any uncached expert in `occurrences` overlaps the experts currently being staged in Phase 1.
        pub fn anyMissIn(self: *const Host, layer: u16, occurrences: []const u16, staged: []const u16) bool {
            if (staged.len == 0 or layer >= self.layers.len) return false;
            const st = &self.layers[layer];
            if (!st.active or st.borrowed) return false;
            const gl = st.grouped orelse return false;
            for (occurrences) |expert| {
                if (expert >= gl.expertCount() or self.isDropped(layer, expert)) continue;
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const cache = &gl.caches[g];
                if (local >= cache.expert_to_slot.len) continue;
                const raw = cache.expert_to_slot[local];
                if (raw >= 0 and cache.ready[@intCast(raw)]) continue;
                if (std.mem.indexOfScalar(u16, staged, expert) != null) return true;
            }
            return false;
        }
    };

    /// Jobs queued or running; zero lets the host skip the lock on every layer.
    /// Isolated on its own cache line from lock traffic and worker telemetry counters.
    live: std.atomic.Value(u32) align(2 * std.atomic.cache_line) = .init(0),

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
    /// Layer currently in Phase 1 (lock-free SSD read into worker-private `staging`; touches zero cache/slab state).
    reading_layer: i32 = -1,
    reading_gen: u32 = 0,
    reading_count: usize = 0,
    reading_experts: [prefetch_plan.candidates_max]u16 = undefined,
    /// Layer currently in Phase 2 (microsecond RAM->slab commit; only this blocks `claimForSpec`/`claimForRoute`).
    committing_layer: i32 = -1,
    /// Per-layer atomic generation allocated to `host.layers.len` (freed in `stop`).
    layer_gen: []std.atomic.Value(u32) = &.{},
    /// Per-layer encode-time hold allocated to `host.layers.len` (guarded by `mu`, freed in `stop`):
    /// when true, Phase 1 finishes into `parked` instead of mutating `layer.slabs`/`gl.caches`.
    layer_held: []bool = &.{},
    /// Per-layer "claimed this forward" dedup for the controller's coverage counters (allocated to
    /// `host.layers.len`, freed in `stop`): without it repeated claims of one layer inflate `claims_total`.
    /// Host-thread only (claim paths and `resetClaimed` both run on the host), cleared per forward.
    layer_claimed: []bool = &.{},
    /// Forward boundary counter incremented by `resetClaimed` under `mu` and stamped onto each job at
    /// enqueue time. Worker Phase-2 landings whose `job.epoch != forward_epoch` are discarded under `mu`
    /// so an in-flight commit across a forward boundary never resurrects stale ids into the next forward.
    forward_epoch: u64 = 0,
    /// Per-layer experts an on-time Phase-2 commit actually admitted this forward: count, ids, and any
    /// Phase-1-read experts that Phase 2 did not admit (all guarded by `mu`, cleared by `resetClaimed`).
    layer_landed_len: []u16 = &.{},
    layer_landed_wasted: []u16 = &.{},
    layer_landed_want: [][prefetch_plan.candidates_max]u16 = &.{},
    /// True while a measurement-only probe (`prefetch_ctl`) runs its own claims: they must not consume
    /// on-time landings or write the route trace, or the landing would be double-counted by the next
    /// real claim after restore and the phantom trace would leak into the next forward's acc.
    measuring: bool = false,
    /// Zero-copy parked Phase-1 staging slots awaiting `claimForSpec`/`claimForRoute` (buffers freed in `stop`).
    parked: [parked_max]ParkedSlot = @splat(.{}),
    parked_seq: u64 = 0,
    /// Worker-private page-aligned staging buffer reused across Phase-1 reads (freed in `stop`).
    staging: []align(io_mod.align_bytes) u8 = &.{},
    quit: bool = false,
    jobs_queued: std.atomic.Value(u64) = .init(0),
    jobs_run: std.atomic.Value(u64) = .init(0),
    experts_read: std.atomic.Value(u64) = .init(0),
    /// Wanted experts a job did not read for lack of credit.
    experts_skipped: std.atomic.Value(u64) = .init(0),
    /// Stale or overtaken jobs dropped before Phase 2 without touching layer caches or slabs.
    jobs_stale_dropped: std.atomic.Value(u64) = .init(0),
    /// Speculative hit checks that bypassed an in-flight or parked Phase-1 read with zero SSD wait.
    claims_fast_hit: std.atomic.Value(u64) = .init(0),
    /// Every host claim, and the subset that found no prefetch work for the layer (coverage denominator).
    claims_total: std.atomic.Value(u64) = .init(0),
    claims_nowork: std.atomic.Value(u64) = .init(0),
    /// Miss claims that harvested a parked Phase-1 buffer or joined a matching in-flight Phase-1 read.
    claims_hit_inflight: std.atomic.Value(u64) = .init(0),
    /// Subset of `claims_hit_inflight` satisfied immediately from an already-parked Phase-1 buffer (0 SSD wait).
    claims_parked_harvest: std.atomic.Value(u64) = .init(0),
    /// Encode-time (`groupedLayer`) calls that held Phase-2 commit with zero SSD wait while letting Phase 1 continue.
    claims_detached_encode: std.atomic.Value(u64) = .init(0),
    host_wait_ns: std.atomic.Value(u64) = .init(0),
    job_ns: std.atomic.Value(u64) = .init(0),

    pub fn create(host: Host, serving_opts: io_mod.FillOptions, credit: PrefetchCredit, min_bytes: u64) !*Prefetcher {
        const pf = try host.allocator.create(Prefetcher);
        errdefer host.allocator.destroy(pf);
        const pool = try io_mod.FillPool.create(host.allocator, .{
            .workers = @min(serving_opts.workers, FILL_WORKERS),
            .bounce_cap = serving_opts.bounce_cap,
            .coalesce_max = @max(COALESCE_MAX, serving_opts.coalesce_max),
            .priority = .prefetch,
        });
        errdefer pool.destroy();
        const layer_gen = try host.allocator.alloc(std.atomic.Value(u32), host.layers.len);
        errdefer host.allocator.free(layer_gen);
        @memset(layer_gen, .init(0));
        const layer_held = try host.allocator.alloc(bool, host.layers.len);
        errdefer host.allocator.free(layer_held);
        @memset(layer_held, false);
        const layer_claimed = try host.allocator.alloc(bool, host.layers.len);
        errdefer host.allocator.free(layer_claimed);
        @memset(layer_claimed, false);
        const layer_landed_len = try host.allocator.alloc(u16, host.layers.len);
        errdefer host.allocator.free(layer_landed_len);
        @memset(layer_landed_len, 0);
        const layer_landed_wasted = try host.allocator.alloc(u16, host.layers.len);
        errdefer host.allocator.free(layer_landed_wasted);
        @memset(layer_landed_wasted, 0);
        const layer_landed_want = try host.allocator.alloc([prefetch_plan.candidates_max]u16, host.layers.len);
        errdefer host.allocator.free(layer_landed_want);
        pf.* = .{
            .host = host,
            .pool = pool,
            .thread = undefined,
            .credit = credit,
            .min_bytes = min_bytes,
            .layer_gen = layer_gen,
            .layer_held = layer_held,
            .layer_claimed = layer_claimed,
            .layer_landed_len = layer_landed_len,
            .layer_landed_wasted = layer_landed_wasted,
            .layer_landed_want = layer_landed_want,
        };
        pf.thread = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, workerMain, .{pf});
        return pf;
    }

    /// Clears per-layer claim dedup and on-time landing state at forward start, advancing `forward_epoch`
    /// under `mu` so any worker Phase-2 commit still finishing from the previous forward is discarded cleanly
    /// without blocking or racing on `layer_landed_want` / `layer_landed_len`.
    pub fn resetClaimed(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        @memset(self.layer_claimed, false);
        self.mu.lockUncancelable(io);
        self.forward_epoch +%= 1;
        @memset(self.layer_landed_len, 0);
        @memset(self.layer_landed_wasted, 0);
        self.mu.unlock(io);
    }

    /// Folds any remaining Phase-2 landings (unclaimed admissions and unadmitted reads)
    /// into per-layer route traces at forward end (host thread).
    pub fn drainLandedWaste(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        const n = @min(self.layer_landed_wasted.len, self.layer_landed_len.len);
        for (0..n) |l| {
            const wasted = self.layer_landed_wasted[l];
            const unclaimed = self.layer_landed_len[l];
            if (wasted > 0 or unclaimed > 0) {
                self.host.layers[l].route_trace.pf_wasted += @as(u64, wasted) + unclaimed;
                self.layer_landed_wasted[l] = 0;
                self.layer_landed_len[l] = 0;
            }
        }
        self.mu.unlock(io);
    }

    /// Claim accounting state saved around a measurement-only probe (`prefetch_ctl`): the probe's own
    /// claims are not serving traffic and must never reach the adaptive credit or shadow a real claim
    /// through the per-layer dedup bit. Landings need no snapshot: `measuring` keeps them untouched.
    pub const ClaimState = struct {
        total: u64,
        nowork: u64,
        claimed: []bool,
    };

    pub fn snapshotClaims(self: *Prefetcher, allocator: std.mem.Allocator) !ClaimState {
        self.measuring = true;
        errdefer self.measuring = false;
        const claimed = try allocator.dupe(bool, self.layer_claimed);
        return .{
            .total = self.claims_total.load(.monotonic),
            .nowork = self.claims_nowork.load(.monotonic),
            .claimed = claimed,
        };
    }

    pub fn restoreClaims(self: *Prefetcher, allocator: std.mem.Allocator, snap: ClaimState) void {
        self.claims_total.store(snap.total, .monotonic);
        self.claims_nowork.store(snap.nowork, .monotonic);
        @memcpy(self.layer_claimed, snap.claimed);
        allocator.free(snap.claimed);
        self.measuring = false;
    }

    pub fn stop(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.quit = true;
        for (0..self.layer_gen.len) |l| self.bumpGen(@intCast(l));
        self.pool.requestCancel();
        self.pool.notifyCancelWatch();
        self.cv.broadcast(io);
        self.mu.unlock(io);
        self.thread.join();
        if (self.staging.len != 0) self.host.allocator.free(self.staging);
        for (&self.parked) |*slot| {
            if (slot.buf.len != 0) {
                self.host.allocator.free(slot.buf);
                slot.buf = &.{};
            }
        }
        if (self.layer_gen.len != 0) self.host.allocator.free(self.layer_gen);
        if (self.layer_held.len != 0) self.host.allocator.free(self.layer_held);
        if (self.layer_claimed.len != 0) self.host.allocator.free(self.layer_claimed);
        if (self.layer_landed_len.len != 0) self.host.allocator.free(self.layer_landed_len);
        if (self.layer_landed_wasted.len != 0) self.host.allocator.free(self.layer_landed_wasted);
        if (self.layer_landed_want.len != 0) self.host.allocator.free(self.layer_landed_want);
        self.pool.destroy();
        self.host.allocator.destroy(self);
    }

    pub fn refillCredit(self: *Prefetcher, wall_ns: u64, fill_bytes: u64, sig: prefetch_plan.PfSignals) ?prefetch_plan.Adjustment {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.credit.refillObserved(wall_ns, fill_bytes, sig);
    }

    pub fn nextAffords(self: *Prefetcher) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.credit.nextAffords(self.min_bytes);
    }

    fn genOf(self: *const Prefetcher, layer: u16) u32 {
        return if (layer < self.layer_gen.len) self.layer_gen[layer].load(.acquire) else 0;
    }

    fn bumpGen(self: *Prefetcher, layer: u16) void {
        if (layer < self.layer_gen.len) _ = self.layer_gen[layer].fetchAdd(1, .release);
    }

    fn isLayerHeld(self: *const Prefetcher, layer: u16) bool {
        return layer < self.layer_held.len and self.layer_held[layer];
    }

    fn setLayerHeld(self: *Prefetcher, layer: u16, held: bool) void {
        if (layer >= self.layer_held.len) return;
        if (self.layer_held[layer] == held) return;
        self.layer_held[layer] = held;
        if (held) {
            _ = self.live.fetchAdd(1, .release);
        } else {
            _ = self.live.fetchSub(1, .release);
        }
    }

    fn findParked(self: *const Prefetcher, layer: u16) ?usize {
        if (layer >= self.layer_gen.len) return null;
        const g = self.genOf(layer);
        for (&self.parked, 0..) |*slot, i| {
            if (slot.valid and slot.layer == layer and slot.gen == g) return i;
        }
        return null;
    }

    fn trimIdleBuf(self: *Prefetcher, buf: *[]align(io_mod.align_bytes) u8) void {
        if (buf.*.len == 0) return;
        const cap = @max(self.pool.opts.bounce_cap, staging_retain_cap);
        if (buf.*.len > cap) {
            self.host.allocator.free(buf.*);
            buf.* = &.{};
        }
    }

    fn copyMatchingStaged(
        slot: *const ParkedSlot,
        occurrences: []const u16,
        want_out: *[prefetch_plan.candidates_max]u16,
        offsets_out: *[prefetch_plan.candidates_max][quant.component_count]u32,
        lens_out: *[prefetch_plan.candidates_max][quant.component_count]u32,
    ) usize {
        var out_len: usize = 0;
        for (slot.want[0..slot.want_len], 0..) |expert, wi| {
            if (std.mem.indexOfScalar(u16, occurrences, expert) == null) continue;
            want_out[out_len] = expert;
            offsets_out[out_len] = slot.offsets[wi];
            lens_out[out_len] = slot.lens[wi];
            out_len += 1;
        }
        return out_len;
    }

    fn dropParkedForLayer(self: *Prefetcher, layer: u16, count_stale: bool) bool {
        var dropped = false;
        for (&self.parked) |*slot| {
            if (slot.valid and slot.layer == layer) {
                slot.valid = false;
                slot.want_len = 0;
                self.trimIdleBuf(&slot.buf);
                _ = self.live.fetchSub(1, .release);
                if (count_stale) _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
                dropped = true;
            }
        }
        return dropped;
    }

    fn isActiveReading(self: *const Prefetcher, layer: u16) bool {
        return layer < self.layer_gen.len and self.reading_layer == layer and self.reading_gen == self.genOf(layer);
    }

    /// True if any non-stale queued, Phase-1, parked, or Phase-2 work currently targets `layer`.
    pub fn touches(self: *const Prefetcher, layer: u16) bool {
        if (layer >= self.layer_gen.len) return false;
        const g = self.genOf(layer);
        if (self.committing_layer == layer) return true;
        if (self.reading_layer == layer and self.reading_gen == g) return true;
        if (self.findParked(layer) != null) return true;
        for (0..self.len) |i| {
            const j = &self.jobs[(self.head + i) % jobs_max];
            if (j.layer == layer and j.gen == g) return true;
        }
        return false;
    }

    /// Strict worker-owned check including stale/detached Phase-1 reads still unwinding from `FillPool`.
    /// Excludes host-owned `parked` slots (dropped before waiting) so `waitLayer` never deadlocks.
    fn touchesAny(self: *const Prefetcher, layer: u16) bool {
        if (self.committing_layer == layer or self.reading_layer == layer) return true;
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

    /// Clears any leftover encode-time holds and unharvested parked slots at forward boundaries.
    pub fn clearEncodeHolds(self: *Prefetcher) void {
        if (self.live.load(.acquire) == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        for (0..self.layer_held.len) |l| {
            if (self.layer_held[l]) {
                const li: u16 = @intCast(l);
                const active = self.isActiveReading(li);
                self.setLayerHeld(li, false);
                if (self.touches(li)) {
                    self.bumpGen(li);
                    if (active) self.pool.notifyCancelWatch();
                }
            }
        }
        for (&self.parked) |*slot| {
            if (slot.valid) {
                // A forward that ends with a parked read unharvested wasted that read: count it before the drop.
                self.host.layers[slot.layer].route_trace.pf_wasted += slot.want_len;
                slot.valid = false;
                slot.want_len = 0;
                _ = self.live.fetchSub(1, .release);
                _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
            }
            self.trimIdleBuf(&slot.buf);
        }
        self.mu.unlock(io);
    }

    /// Strict wait: waits until all queued, Phase-1, and Phase-2 prefetch work for `layer` finishes.
    /// Drops any parked slot for `layer`, cancels an unsettled encode hold, and waits for worker exit.
    /// Used by `borrow`, `prepareWide`, and deterministic tests.
    pub fn waitLayer(self: *Prefetcher, layer: u16) void {
        if (self.live.load(.acquire) == 0) return;
        var clock = Clock.init();
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        _ = self.dropParkedForLayer(layer, true);
        if (self.isLayerHeld(layer)) {
            const active_reading = self.isActiveReading(layer);
            self.setLayerHeld(layer, false);
            if (self.touches(layer)) {
                self.bumpGen(layer);
                if (active_reading) self.pool.notifyCancelWatch();
            }
        }
        while (self.touchesAny(layer)) self.cv.wait(io, &self.mu) catch {};
        self.mu.unlock(io);
        _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
    }

    /// Non-blocking encode-time barrier for `groupedLayer`: waits only for an active Phase-2 commit, and holds
    /// queued/Phase-1 work via `layer_held[layer]` so SSD reads continue into `self.parked` without mutating slabs.
    pub fn detachForEncode(self: *Prefetcher, layer: u16) void {
        if (self.live.load(.acquire) == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.committing_layer == layer) {
            var clock = Clock.init();
            while (self.committing_layer == layer) self.cv.wait(io, &self.mu) catch {};
            _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
        }
        if (layer >= self.layer_held.len) return;
        if (self.layer_held[layer]) return;
        if (!self.touches(layer)) return;
        self.setLayerHeld(layer, true);
        _ = self.claims_detached_encode.fetchAdd(1, .monotonic);
    }

    /// Consumes this forward's on-time landings for `layer` into the route trace while holding `self.mu`:
    /// every admitted expert the claim actually routed is a hit, the rest (plus any Phase-1-read experts
    /// Phase 2 did not admit) is waste. Returns true when at least one admitted landing was consumed.
    fn consumeLandedLocked(self: *Prefetcher, layer: u16, occurrences: []const u16) bool {
        if (self.measuring) return false;
        if (layer >= self.layer_landed_len.len) return false;
        const n = self.layer_landed_len[layer];
        const unadmitted = self.layer_landed_wasted[layer];
        self.layer_landed_len[layer] = 0;
        self.layer_landed_wasted[layer] = 0;
        if (unadmitted > 0) self.host.layers[layer].route_trace.pf_wasted += unadmitted;
        if (n == 0) return false;
        var hit: u16 = 0;
        for (self.layer_landed_want[layer][0..n]) |e| {
            if (std.mem.indexOfScalar(u16, occurrences, e) != null) hit += 1;
        }
        self.host.layers[layer].route_trace.pf_hit += hit;
        self.host.layers[layer].route_trace.pf_wasted += n - hit;
        return true;
    }

    fn consumeLanded(self: *Prefetcher, layer: u16, occurrences: []const u16) bool {
        if (self.measuring) return false;
        if (layer >= self.layer_landed_len.len) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.consumeLandedLocked(layer, occurrences);
    }

    /// Non-blocking host claim for `tryConfirmSpecHit`: waits only for Phase-2 commit; drops/cancels on Spec HIT,
    /// and preserves matching parked or Phase-1 reads under `layer_held` for `prepareHost` on Spec MISS.
    pub fn claimForSpec(self: *Prefetcher, layer: u16, occurrences: []const u16, map: []const i32) void {
        if (self.live.load(.acquire) == 0) {
            // An on-time Phase-2 landing this forward means the prefetch supplied the layer: the claim is
            // coverage (hit), not "no work" — the common case on archs that never park.
            if (self.consumeLanded(layer, occurrences)) {
                if (layer < self.layer_claimed.len and !self.layer_claimed[layer]) {
                    self.layer_claimed[layer] = true;
                    _ = self.claims_total.fetchAdd(1, .monotonic);
                }
                return;
            }
            // No prefetch reads are live: the claim had no work, and the controller must still see it —
            // once per layer per forward — or a dead spell freezes the percent.
            if (layer < self.layer_claimed.len and !self.layer_claimed[layer]) {
                self.layer_claimed[layer] = true;
                _ = self.claims_total.fetchAdd(1, .monotonic);
                _ = self.claims_nowork.fetchAdd(1, .monotonic);
            }
            return;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.committing_layer == layer) {
            var clock = Clock.init();
            while (self.committing_layer == layer) self.cv.wait(io, &self.mu) catch {};
            _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
        }
        if (layer >= self.layer_gen.len) return;
        const first_claim = !self.layer_claimed[layer];
        if (first_claim) {
            self.layer_claimed[layer] = true;
            _ = self.claims_total.fetchAdd(1, .monotonic);
        }
        const parked_idx = self.findParked(layer);
        const active_reading = self.isActiveReading(layer);
        const has_work = parked_idx != null or self.touches(layer);
        if (!has_work) {
            // An on-time Phase-2 landing this forward means the prefetch supplied the layer: the claim is
            // coverage (hit), not "no work". Landed experts the route did not pick count as waste, like parked.
            if (!self.consumeLandedLocked(layer, occurrences) and first_claim) {
                // Both claim paths can run for one layer in a forward (Spec MISS): only the first
                // claim counts toward coverage, or `cover` is biased toward 0.
                _ = self.claims_nowork.fetchAdd(1, .monotonic);
            }
            self.setLayerHeld(layer, false);
            return;
        }
        if (layer < self.layer_landed_len.len and (self.layer_landed_len[layer] > 0 or self.layer_landed_wasted[layer] > 0)) {
            _ = self.consumeLandedLocked(layer, occurrences);
        }
        if (self.host.allSpecReady(layer, occurrences, map)) {
            if (parked_idx) |pi| self.host.layers[layer].route_trace.pf_wasted += self.parked[pi].want_len;
            // The cache already had everything: the in-flight Phase-1 read this claim cancels is pure waste
            // (reads in flight are whole-expert, so each one burned or will burn its bytes).
            if (active_reading) self.host.layers[layer].route_trace.pf_wasted += self.reading_count;
            self.setLayerHeld(layer, false);
            _ = self.dropParkedForLayer(layer, true);
            if (self.touches(layer)) {
                self.bumpGen(layer);
                if (active_reading) self.pool.notifyCancelWatch();
            }
            _ = self.claims_fast_hit.fetchAdd(1, .monotonic);
            return;
        }
        if (parked_idx) |pi| {
            const slot = &self.parked[pi];
            if (self.host.anyMissIn(layer, occurrences, slot.want[0..slot.want_len])) {
                self.setLayerHeld(layer, true);
                return;
            }
            self.host.layers[layer].route_trace.pf_wasted += slot.want_len;
            _ = self.dropParkedForLayer(layer, true);
        }
        if (active_reading and self.host.anyMissIn(layer, occurrences, self.reading_experts[0..self.reading_count])) {
            self.setLayerHeld(layer, true);
            return;
        }
        // The claim found nothing usable: the read it cancels never serves this route, so it is waste.
        if (active_reading) self.host.layers[layer].route_trace.pf_wasted += self.reading_count;
        self.setLayerHeld(layer, false);
        self.bumpGen(layer);
        if (active_reading) self.pool.notifyCancelWatch();
    }

    /// Host claim for `prepareHost` (called after `drainPendingReaders`): harvests a matching parked buffer or joins
    /// a matching Phase-1 read (pinning `occurrences` against eviction), else cancels non-matching work.
    pub fn claimForRoute(self: *Prefetcher, layer: u16, occurrences: []const u16) void {
        if (self.live.load(.acquire) == 0) {
            // An on-time Phase-2 landing this forward means the prefetch supplied the layer: the claim is
            // coverage (hit), not "no work" — the common case on archs that never park.
            if (self.consumeLanded(layer, occurrences)) {
                if (layer < self.layer_claimed.len and !self.layer_claimed[layer]) {
                    self.layer_claimed[layer] = true;
                    _ = self.claims_total.fetchAdd(1, .monotonic);
                }
                return;
            }
            // No prefetch reads are live: the claim had no work, and the controller must still see it —
            // once per layer per forward — or a dead spell freezes the percent.
            if (layer < self.layer_claimed.len and !self.layer_claimed[layer]) {
                self.layer_claimed[layer] = true;
                _ = self.claims_total.fetchAdd(1, .monotonic);
                _ = self.claims_nowork.fetchAdd(1, .monotonic);
            }
            return;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        if (self.committing_layer == layer) {
            var clock = Clock.init();
            while (self.committing_layer == layer) self.cv.wait(io, &self.mu) catch {};
            _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
        }
        if (layer >= self.layer_gen.len) {
            self.mu.unlock(io);
            return;
        }
        const first_claim = !self.layer_claimed[layer];
        if (first_claim) {
            self.layer_claimed[layer] = true;
            _ = self.claims_total.fetchAdd(1, .monotonic);
        }

        // A dropped non-matching parked read was real (wasted) work, so the claim is not a no-work one.
        var had_work = false;
        if (self.findParked(layer)) |pi| {
            const slot = &self.parked[pi];
            if (self.host.anyMissIn(layer, occurrences, slot.want[0..slot.want_len])) {
                if (layer < self.layer_landed_len.len and (self.layer_landed_len[layer] > 0 or self.layer_landed_wasted[layer] > 0)) {
                    _ = self.consumeLandedLocked(layer, occurrences);
                }
                var want_buf: [prefetch_plan.candidates_max]u16 = undefined;
                var offsets_buf: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
                var lens_buf: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
                const slot_want_len: u64 = slot.want_len;
                const want_len = copyMatchingStaged(slot, occurrences, &want_buf, &offsets_buf, &lens_buf);
                const taken_buf = slot.buf;
                slot.valid = false;
                slot.want_len = 0;
                slot.buf = &.{};
                _ = self.live.fetchSub(1, .release);
                self.setLayerHeld(layer, false);
                self.bumpGen(layer);
                _ = self.claims_hit_inflight.fetchAdd(1, .monotonic);
                _ = self.claims_parked_harvest.fetchAdd(1, .monotonic);
                self.mu.unlock(io);

                const admitted_n: usize = if (want_len > 0)
                    self.commitStaged(layer, want_buf[0..want_len], &offsets_buf, &lens_buf, taken_buf, occurrences, null) catch 0
                else
                    0;
                self.host.layers[layer].route_trace.pf_hit += admitted_n;
                self.host.layers[layer].route_trace.pf_wasted += slot_want_len -| admitted_n;

                self.mu.lockUncancelable(io);
                const retain_cap = @max(self.pool.opts.bounce_cap, staging_retain_cap);
                if (!self.parked[pi].valid and self.parked[pi].buf.len == 0 and taken_buf.len <= retain_cap) {
                    self.parked[pi].buf = taken_buf;
                } else {
                    self.host.allocator.free(taken_buf);
                }
                self.mu.unlock(io);
                return;
            }
            self.host.layers[layer].route_trace.pf_wasted += slot.want_len;
            _ = self.dropParkedForLayer(layer, true);
            had_work = true;
        }

        const active_reading = self.isActiveReading(layer);
        if (active_reading and self.host.anyMissIn(layer, occurrences, self.reading_experts[0..self.reading_count])) {
            self.setLayerHeld(layer, true);
            _ = self.claims_hit_inflight.fetchAdd(1, .monotonic);
            var clock = Clock.init();
            while (self.isActiveReading(layer) or self.committing_layer == layer) self.cv.wait(io, &self.mu) catch {};
            _ = self.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
            if (layer < self.layer_landed_len.len and (self.layer_landed_len[layer] > 0 or self.layer_landed_wasted[layer] > 0)) {
                _ = self.consumeLandedLocked(layer, occurrences);
            }

            if (self.findParked(layer)) |pi| {
                const slot = &self.parked[pi];
                var want_buf: [prefetch_plan.candidates_max]u16 = undefined;
                var offsets_buf: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
                var lens_buf: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
                const slot_want_len: u64 = slot.want_len;
                const want_len = copyMatchingStaged(slot, occurrences, &want_buf, &offsets_buf, &lens_buf);
                const taken_buf = slot.buf;
                slot.valid = false;
                slot.want_len = 0;
                slot.buf = &.{};
                _ = self.live.fetchSub(1, .release);
                self.setLayerHeld(layer, false);
                self.bumpGen(layer);
                self.mu.unlock(io);

                const admitted_n: usize = if (want_len > 0)
                    self.commitStaged(layer, want_buf[0..want_len], &offsets_buf, &lens_buf, taken_buf, occurrences, null) catch 0
                else
                    0;
                self.host.layers[layer].route_trace.pf_late += admitted_n;
                self.host.layers[layer].route_trace.pf_wasted += slot_want_len -| admitted_n;

                self.mu.lockUncancelable(io);
                const retain_cap = @max(self.pool.opts.bounce_cap, staging_retain_cap);
                if (!self.parked[pi].valid and self.parked[pi].buf.len == 0 and taken_buf.len <= retain_cap) {
                    self.parked[pi].buf = taken_buf;
                } else {
                    self.host.allocator.free(taken_buf);
                }
                self.mu.unlock(io);
                return;
            }
            self.setLayerHeld(layer, false);
            self.bumpGen(layer);
            self.mu.unlock(io);
            return;
        }

        self.setLayerHeld(layer, false);
        if (self.touches(layer)) {
            if (layer < self.layer_landed_len.len and (self.layer_landed_len[layer] > 0 or self.layer_landed_wasted[layer] > 0)) {
                _ = self.consumeLandedLocked(layer, occurrences);
            }
            // The claim cancels an in-flight read no route of this forward wanted: pure waste.
            if (active_reading) self.host.layers[layer].route_trace.pf_wasted += self.reading_count;
            self.bumpGen(layer);
            if (active_reading) self.pool.notifyCancelWatch();
        } else {
            // An on-time Phase-2 landing this forward means the prefetch supplied the layer: the claim is
            // coverage (hit), not "no work". Landed experts the route did not pick count as waste, like parked.
            const landed_hit = self.consumeLandedLocked(layer, occurrences);
            if (!had_work and !landed_hit and first_claim) {
                // Both claim paths can run for one layer in a forward (Spec MISS): only the first
                // claim counts toward coverage, or `cover` is biased toward 0.
                _ = self.claims_nowork.fetchAdd(1, .monotonic);
            }
        }
        self.mu.unlock(io);
    }

    pub fn quiesce(self: *Prefetcher) void {
        if (self.live.load(.acquire) == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        for (0..self.layer_held.len) |l| {
            if (self.layer_held[l]) {
                const li: u16 = @intCast(l);
                const active = self.isActiveReading(li);
                self.setLayerHeld(li, false);
                if (self.touches(li)) {
                    self.bumpGen(li);
                    if (active) self.pool.notifyCancelWatch();
                }
            }
        }
        for (&self.parked) |*slot| {
            if (slot.valid) {
                slot.valid = false;
                slot.want_len = 0;
                _ = self.live.fetchSub(1, .release);
                _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
            }
            self.trimIdleBuf(&slot.buf);
        }
        while (self.len != 0 or self.reading_layer >= 0 or self.committing_layer >= 0) self.cv.wait(io, &self.mu) catch {};
        self.mu.unlock(io);
    }

    pub fn tryEnqueue(self: *Prefetcher, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        self.tryEnqueueForVisit(layer, layer, cand, score, rows, n, m);
    }

    pub fn tryEnqueueForVisit(self: *Prefetcher, visit: u16, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (layer >= self.layer_gen.len or !self.credit.affords(self.min_bytes) or self.len == jobs_max) return;
        // Skip duplicate prefetch on a layer that already has live work in flight or queued.
        if (self.touches(layer)) return;
        // The host is the sole owner of `layer`'s cache map right now: rank uncached experts upfront so Phase 1
        // never touches `gl.caches` while executing SSD I/O.
        var want: [prefetch_plan.candidates_max]u16 = undefined;
        const ranked = self.host.rankedWanted(layer, cand, score, rows, n, m, &want);
        if (ranked == 0) {
            self.credit.beginJob();
            return;
        }
        self.credit.beginJob();
        self.credit.reserve(self.min_bytes);
        const job = &self.jobs[(self.head + self.len) % jobs_max];
        job.layer = layer;
        job.visit = visit;
        job.rows = @intCast(rows);
        job.n = @intCast(n);
        job.m = @intCast(@min(m, n));
        job.want_len = @intCast(ranked);
        job.gen = self.genOf(layer);
        job.epoch = self.forward_epoch;
        job.reserved = self.min_bytes;
        @memcpy(job.want[0..ranked], want[0..ranked]);
        @memcpy(job.cand[0..cand.len], cand);
        @memcpy(job.score[0..score.len], score);
        self.len += 1;
        _ = self.live.fetchAdd(1, .release);
        _ = self.jobs_queued.fetchAdd(1, .monotonic);
        self.cv.broadcast(io);
    }

    /// Overflow-safe staging placement (`ExpertPlacement.stage_guard_fused`):
    /// rounds `prev` up to a page boundary and adds `len` using checked `u64` arithmetic,
    /// rejecting any span whose exclusive end exceeds `maxInt(u32)`.
    pub fn stageSpanChecked(prev: usize, len: u64) error{InvalidExpertSlab}!struct { off: u32, end: usize } {
        const off = io_mod.checkedPageRoundUp(prev) catch return error.InvalidExpertSlab;
        const end = std.math.add(u64, off, len) catch return error.InvalidExpertSlab;
        if (end > std.math.maxInt(u32)) return error.InvalidExpertSlab;
        return .{ .off = @intCast(off), .end = @intCast(end) };
    }

    /// Applies the staging cap (`ExpertPlacement.first_expert_exception`) BEFORE debiting prefetch
    /// credit (`PrefetchGovernor.trimmed_charge`), so experts dropped by the staging cutoff never
    /// lose prefetch credit.
    pub fn debitAdmitted(
        credit: *PrefetchCredit,
        stage_ends: []const usize,
        read_bytes: []const u64,
        stage_cap: usize,
    ) usize {
        std.debug.assert(stage_ends.len == read_bytes.len);
        var stage_admitted: usize = 0;
        for (stage_ends) |end_pos| {
            if (stage_admitted > 0 and end_pos > stage_cap) break;
            stage_admitted += 1;
        }
        var wanted: usize = 0;
        while (wanted < stage_admitted and credit.take(read_bytes[wanted])) wanted += 1;
        return wanted;
    }

    fn planStaging(
        store: *const ExpertStore,
        layer: u16,
        want: []const u16,
        stage_cap: usize,
        offsets: *[prefetch_plan.candidates_max][quant.component_count]u32,
        lens: *[prefetch_plan.candidates_max][quant.component_count]u32,
        stage_ends: *[prefetch_plan.candidates_max]usize,
        exp_bytes: *[prefetch_plan.candidates_max]u64,
    ) error{InvalidExpertSlab}!usize {
        var total_stage: usize = 0;
        var admitted: usize = 0;
        for (want, 0..) |expert, wi| {
            var next_stage: usize = total_stage;
            var exp_offs: [quant.component_count]u32 = undefined;
            var exp_lens: [quant.component_count]u32 = undefined;
            var bytes: u64 = 0;
            for (0..quant.component_count) |ci| {
                const src_span = store.spanAt(layer, expert, ci);
                if (src_span.strided) |st| {
                    if (io_mod.checkedStridedFileLen(src_span.len, st) == null) return error.InvalidExpertSlab;
                }
                const placed = try stageSpanChecked(next_stage, src_span.len);
                exp_offs[ci] = placed.off;
                exp_lens[ci] = @intCast(src_span.len);
                next_stage = placed.end;
                bytes += src_span.len;
            }
            if (admitted > 0 and next_stage > stage_cap) break;
            offsets[wi] = exp_offs;
            lens[wi] = exp_lens;
            stage_ends[wi] = next_stage;
            exp_bytes[wi] = bytes;
            total_stage = next_stage;
            admitted += 1;
        }
        return admitted;
    }

    fn ensureStaging(self: *Prefetcher, need: usize) ![]align(io_mod.align_bytes) u8 {
        if (self.staging.len >= need) return self.staging[0..need];
        const cap: usize = std.math.cast(usize, try io_mod.checkedPageRoundUp(need)) orelse return error.Overflow;
        const fresh = try self.host.allocator.alignedAlloc(u8, .fromByteUnits(io_mod.align_bytes), cap);
        if (self.staging.len != 0) self.host.allocator.free(self.staging);
        self.staging = fresh;
        return self.staging[0..need];
    }

    fn workerMain(self: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.mu.lockUncancelable(io);
            while (self.len == 0 and !self.quit) self.cv.wait(io, &self.mu) catch {};
            if (self.quit) {
                while (self.len > 0) {
                    const dropped = self.jobs[self.head];
                    self.head = (self.head + 1) % jobs_max;
                    self.len -= 1;
                    if (dropped.reserved != 0) self.credit.unreserve(dropped.reserved);
                    _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
                    _ = self.live.fetchSub(1, .release);
                }
                self.cv.broadcast(io);
                self.mu.unlock(io);
                return;
            }
            if (self.len == 0) {
                self.mu.unlock(io);
                return;
            }
            const job = self.jobs[self.head];
            self.head = (self.head + 1) % jobs_max;
            self.len -= 1;

            // Drop jobs already superseded by a host claim or forward boundary before touching credit or NVMe.
            const stale_before = job.epoch != self.forward_epoch or job.layer >= self.layer_gen.len or job.gen != self.layer_gen[job.layer].load(.acquire);
            if (stale_before or job.want_len == 0) {
                if (job.reserved != 0) self.credit.unreserve(job.reserved);
                _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
                _ = self.live.fetchSub(1, .release);
                self.cv.broadcast(io);
                self.mu.unlock(io);
                continue;
            }

            if (job.reserved != 0) self.credit.unreserve(job.reserved);
            const layer = &self.host.layers[job.layer];
            if (!layer.active or layer.borrowed or layer.grouped == null or layer.slabs.len != quant.component_count) {
                _ = self.experts_skipped.fetchAdd(job.want_len, .monotonic);
                _ = self.live.fetchSub(1, .release);
                self.cv.broadcast(io);
                self.mu.unlock(io);
                continue;
            }
            const stage_cap: usize = @max(self.pool.opts.bounce_cap, staging_job_cap);
            var offsets: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
            var lens: [prefetch_plan.candidates_max][quant.component_count]u32 = undefined;
            var stage_ends: [prefetch_plan.candidates_max]usize = undefined;
            var exp_bytes: [prefetch_plan.candidates_max]u64 = undefined;
            const stage_admitted = planStaging(
                self.host.store,
                job.layer,
                job.want[0..job.want_len],
                stage_cap,
                &offsets,
                &lens,
                &stage_ends,
                &exp_bytes,
            ) catch {
                _ = self.experts_skipped.fetchAdd(job.want_len, .monotonic);
                _ = self.live.fetchSub(1, .release);
                self.cv.broadcast(io);
                self.mu.unlock(io);
                continue;
            };
            const wanted = debitAdmitted(&self.credit, stage_ends[0..stage_admitted], exp_bytes[0..stage_admitted], stage_cap);
            const total_stage: usize = if (wanted > 0) stage_ends[wanted - 1] else 0;
            _ = self.experts_skipped.fetchAdd(@as(usize, job.want_len) - wanted, .monotonic);
            if (wanted == 0 or total_stage == 0) {
                _ = self.live.fetchSub(1, .release);
                self.cv.broadcast(io);
                self.mu.unlock(io);
                continue;
            }

            // Enter Phase 1: SSD read into worker-private staging buffer (zero cache/slab ownership).
            self.reading_layer = job.layer;
            self.reading_gen = job.gen;
            self.reading_count = wanted;
            @memcpy(self.reading_experts[0..wanted], job.want[0..wanted]);
            self.mu.unlock(io);

            var landed: Landed = .{};
            var clock = Clock.init();
            self.fillJobStaged(&job, job.want[0..wanted], &offsets, &lens, total_stage, &landed) catch {};
            _ = self.job_ns.fetchAdd(clock.lap(), .monotonic);

            self.mu.lockUncancelable(io);
            if (landed.committed and job.epoch == self.forward_epoch and job.layer < self.layer_landed_len.len) {
                if (landed.admitted_len > 0) {
                    const cur = self.layer_landed_len[job.layer];
                    const room: u16 = @as(u16, prefetch_plan.candidates_max) -| cur;
                    const n_copy: u16 = @min(room, landed.admitted_len);
                    @memcpy(self.layer_landed_want[job.layer][cur .. cur + n_copy], landed.admitted[0..n_copy]);
                    self.layer_landed_len[job.layer] = cur + n_copy;
                }
                if (landed.unadmitted > 0) {
                    self.layer_landed_wasted[job.layer] +|= landed.unadmitted;
                }
            }
            self.reading_layer = -1;
            self.reading_count = 0;
            self.committing_layer = -1;
            _ = self.live.fetchSub(1, .release);
            self.cv.broadcast(io);
            self.mu.unlock(io);
        }
    }

    const Landed = struct {
        committed: bool = false,
        admitted_len: u16 = 0,
        unadmitted: u16 = 0,
        admitted: [prefetch_plan.candidates_max]u16 = undefined,
    };

    /// Two-phase staged prefetch: Phase 1 reads uncached experts into worker-private `self.staging` without touching
    /// caches or slabs; Phase 2 verifies `job.gen` and copies RAM->slab under `committing_layer` (or parks if held).
    fn fillJobStaged(
        self: *Prefetcher,
        job: *const Job,
        active_want: []const u16,
        offsets: *const [prefetch_plan.candidates_max][quant.component_count]u32,
        lens: *const [prefetch_plan.candidates_max][quant.component_count]u32,
        total_stage: usize,
        landed: *Landed,
    ) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const layer = &self.host.layers[job.layer];
        const gl = layer.grouped orelse return;
        const n = quant.component_count;
        if (layer.slabs.len != n) return error.MissingExpertSlab;
        if (!layer.active or layer.borrowed) return;
        if (total_stage == 0 or active_want.len == 0) return;
        const allocator = self.host.allocator;
        const stage = try self.ensureStaging(total_stage);

        var spans: std.ArrayList(io_mod.FillSpan) = .empty;
        defer spans.deinit(allocator);
        try spans.ensureTotalCapacity(allocator, active_want.len * n);
        for (active_want, 0..) |expert, wi| {
            const g = gl.groups.groupOf(expert);
            for (0..n) |ci| {
                const source = self.host.store.spanAt(job.layer, expert, ci);
                const dst = stage[offsets[wi][ci]..][0..lens[wi][ci]];
                spans.appendAssumeCapacity(gl.fillSpan(source, dst, g, ci));
            }
        }
        const watch: io_mod.CancelWatch = .{ .ptr = &self.layer_gen[job.layer], .expected = job.gen };
        {
            var plan = try io_mod.FillPlan.init(allocator, spans.items, self.pool.opts.coalesce_max, self.pool.opts.workers, false);
            plan.layer = @intCast(job.layer);
            defer plan.deinit();
            self.pool.runWithWatch(self.host.fds, &plan, watch) catch |err| switch (err) {
                error.FillCancelled => {
                    _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
                    self.trimIdleBuf(&self.staging);
                    return;
                },
                else => {
                    self.trimIdleBuf(&self.staging);
                    return err;
                },
            };
        }

        // Transition Phase 1 -> Phase 2 (or park) atomically under `self.mu`.
        self.mu.lockUncancelable(io);
        self.reading_layer = -1;
        self.reading_count = 0;
        const stale_after = job.epoch != self.forward_epoch or job.layer >= self.layer_gen.len or job.gen != self.layer_gen[job.layer].load(.acquire);
        if (self.quit or stale_after or !layer.active or layer.borrowed or layer.grouped == null or layer.slabs.len != n) {
            _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
            self.trimIdleBuf(&self.staging);
            self.cv.broadcast(io);
            self.mu.unlock(io);
            return;
        }
        if (self.isLayerHeld(job.layer)) {
            self.parkJob(job, active_want, offsets, lens);
            self.cv.broadcast(io);
            self.mu.unlock(io);
            return;
        }
        self.committing_layer = job.layer;
        self.cv.broadcast(io);
        self.mu.unlock(io);

        // Phase 2: microsecond RAM->slab commit of staged experts. Publish only the actually-admitted ids
        // in `workerMain` under `self.mu` (checked against `forward_epoch`), and count unadmitted reads as waste.
        defer self.trimIdleBuf(&self.staging);
        const admitted_n = self.commitStaged(job.layer, active_want, offsets, lens, stage, &.{}, &landed.admitted) catch |err| {
            landed.committed = true;
            landed.admitted_len = 0;
            landed.unadmitted = @intCast(@min(active_want.len, std.math.maxInt(u16)));
            return err;
        };
        landed.committed = true;
        landed.admitted_len = @intCast(@min(admitted_n, std.math.maxInt(u16)));
        landed.unadmitted = @intCast(@min(active_want.len -| admitted_n, std.math.maxInt(u16)));
    }

    fn parkJob(
        self: *Prefetcher,
        job: *const Job,
        want: []const u16,
        offsets: *const [prefetch_plan.candidates_max][quant.component_count]u32,
        lens: *const [prefetch_plan.candidates_max][quant.component_count]u32,
    ) void {
        var chosen: ?usize = null;
        for (&self.parked, 0..) |*slot, i| {
            if (slot.valid and slot.layer == job.layer) {
                chosen = i;
                break;
            }
        }
        if (chosen == null) {
            for (&self.parked, 0..) |*slot, i| {
                if (!slot.valid and slot.buf.len != 0) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen == null) {
            for (&self.parked, 0..) |*slot, i| {
                if (!slot.valid) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen == null) {
            var oldest_idx: usize = 0;
            var oldest_seq: u64 = self.parked[0].seq;
            for (self.parked[1..], 1..) |*slot, i| {
                if (slot.seq < oldest_seq) {
                    oldest_seq = slot.seq;
                    oldest_idx = i;
                }
            }
            chosen = oldest_idx;
        }
        const idx = chosen.?;
        const slot = &self.parked[idx];
        if (slot.valid) {
            _ = self.jobs_stale_dropped.fetchAdd(1, .monotonic);
        } else {
            slot.valid = true;
            _ = self.live.fetchAdd(1, .release);
        }
        slot.layer = job.layer;
        slot.gen = job.gen;
        slot.want_len = @intCast(want.len);
        @memcpy(slot.want[0..want.len], want);
        for (0..want.len) |wi| {
            slot.offsets[wi] = offsets[wi];
            slot.lens[wi] = lens[wi];
        }
        self.parked_seq +%= 1;
        slot.seq = self.parked_seq;
        std.mem.swap([]align(io_mod.align_bytes) u8, &self.staging, &slot.buf);
    }

    fn commitStaged(
        self: *Prefetcher,
        layer_idx: u16,
        want: []const u16,
        offsets: *const [prefetch_plan.candidates_max][quant.component_count]u32,
        lens: *const [prefetch_plan.candidates_max][quant.component_count]u32,
        stage: []const u8,
        pinned: []const u16,
        admitted_out: ?[]u16,
    ) !usize {
        const layer = &self.host.layers[layer_idx];
        const gl = layer.grouped orelse return 0;
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        if (!layer.active or layer.borrowed or layer.slabs.len != n) return 0;
        const allocator = self.host.allocator;

        var txn = FillTxn.init(allocator, null);
        defer txn.deinit();
        for (0..count) |g| try txn.captureSnapshot(&gl.caches[g], self.host.cache_snapshots);

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        defer for (resolutions[0..resolved]) |*resolution| resolution.deinit(allocator);
        var local: std.ArrayList(u16) = .empty;
        defer local.deinit(allocator);
        var pin_local: std.ArrayList(u16) = .empty;
        defer pin_local.deinit(allocator);
        while (resolved < count) {
            local.clearRetainingCapacity();
            pin_local.clearRetainingCapacity();
            for (want) |expert| {
                if (gl.groups.groupOf(expert) == resolved) try local.append(allocator, expert - gl.groups.base[resolved]);
            }
            for (pinned) |expert| {
                if (expert < gl.expertCount() and gl.groups.groupOf(expert) == resolved) {
                    try pin_local.append(allocator, expert - gl.groups.base[resolved]);
                }
            }
            resolutions[resolved] = try gl.caches[resolved].resolvePrefetchPinned(allocator, local.items, pin_local.items);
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
            return 0;
        }

        const slab_set = try txn.beginSlabs(layer.slabs, .all);
        txn.markIoStarted();
        var written: usize = 0;
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                const slot = binding.slot orelse continue;
                const expert: u16 = gl.groups.base[g] + binding.expert;
                const wi = std.mem.indexOfScalar(u16, want, expert) orelse continue;
                for (0..n) |ci| {
                    const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                    const staged_bytes = stage[offsets[wi][ci]..][0..lens[wi][ci]];
                    if (dst.len < staged_bytes.len) return error.InvalidExpertSlab;
                    io_util.fastCopy(dst[0..staged_bytes.len], staged_bytes);
                }
                if (admitted_out) |out| {
                    if (written < out.len) out[written] = expert;
                }
                written += 1;
            }
        }
        try txn.retireSet(slab_set);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (!binding.hit) if (binding.slot) |slot| gl.caches[g].markReady(slot);
            }
        }
        _ = txn.commit();
        _ = self.jobs_run.fetchAdd(1, .monotonic);
        _ = self.experts_read.fetchAdd(written, .monotonic);
        return written;
    }
};

/// Router activation used to rank speculative expert-prefetch candidates on the host.
pub const PickScore = enum {
    /// `sigmoid(logit) + bias`.
    sigmoid,
    /// `sqrt(softplus(logit)) + bias` (numerically stable across all finite `x`, matching `dsv41/msl.zig`).
    sqrt_softplus,
};

inline fn activationScore(comptime mode: PickScore, x: f32) f32 {
    return switch (mode) {
        .sigmoid => 1.0 / (1.0 + std.math.exp(-x)),
        .sqrt_softplus => expert_bias_math.stableSoftplusSqrt(x),
    };
}

inline fn insertRankedPick(e: usize, score: f32, filled: *usize, out: []u16, best: []f32) void {
    if (std.math.isNan(score)) return;
    if (filled.* == out.len and score <= best[filled.* - 1]) return;
    var at_i = if (filled.* < out.len) filled.* else filled.* - 1;
    while (at_i > 0 and best[at_i - 1] < score) : (at_i -= 1) {
        best[at_i] = best[at_i - 1];
        out[at_i] = out[at_i - 1];
    }
    best[at_i] = score;
    out[at_i] = @intCast(e);
    if (filled.* < out.len) filled.* += 1;
}

/// Ranks the `out.len` highest-scoring experts of `logits` (plus `bias` and optional additive cache-bias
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
        const base = activationScore(mode, x);
        const score = base + b + (if (penalty) |p| p[e] else 0);
        insertRankedPick(e, score, &filled, out, best);
    }
    for (filled..out.len) |i| {
        out[i] = std.math.maxInt(u16);
        best[i] = -std.math.inf(f32);
    }
}

/// Ranks the `out.len` highest-scoring experts of `logits` + `bias` under the unified `expert_bias`
/// `q05`-centered multiplicative score bias (`applyScoreBias(..., .positive_score_with_bias)`):
/// matches the fused `[2 * E]` DSv4.1 and Hy4.1 router kernels bit-for-bit when `cached_map != null`
/// and `delta > 0`, and falls back to exact `activationScore(mode, x) + b` when unbiased.
pub fn rankPicksBiased(
    comptime mode: PickScore,
    logits: []const f32,
    bias: []const f32,
    cached_map: ?[]const i32,
    delta: f32,
    b0: f32,
    out: []u16,
    best: []f32,
) void {
    if (out.len == 0) return;
    const use_bias = cached_map != null and std.math.isFinite(delta) and delta > 0.0;
    var filled: usize = 0;
    for (logits, bias, 0..) |x, b, e| {
        const base = activationScore(mode, x);
        const score = if (use_bias)
            expert_bias_math.applyScoreBias(base, b, b0, cached_map.?[e] >= 0, delta, .positive_score_with_bias)
        else
            base + b;
        insertRankedPick(e, score, &filled, out, best);
    }
    for (filled..out.len) |i| {
        out[i] = std.math.maxInt(u16);
        best[i] = -std.math.inf(f32);
    }
}

test "prefetcher: rankPicksBiased matches fillPackedBias for sigmoid and sqrt_softplus and stableSoftplusSqrt has no x=20 cliff" {
    const t = std.testing;
    const logits = [_]f32{ 19.99, 20.01, -3.5, 1.2, 0.5, 2.0 };
    const bias = [_]f32{ 57.52, 57.64, 57.60, 57.55, -0.4567, -std.math.inf(f32) };
    const cmap = [_]i32{ -1, -1, 0, -1, -1, -1 };
    var scratch: [6]f32 = undefined;
    const b0 = expert_bias_math.biasAnchorQ05(&bias, &scratch);
    const delta: f32 = 0.70;

    var packed_buf: [12]f32 = undefined;
    expert_bias_math.fillPackedBias(&cmap, &bias, b0, delta, &packed_buf);

    inline for ([_]PickScore{ .sigmoid, .sqrt_softplus }) |mode| {
        var out: [6]u16 = undefined;
        var best: [6]f32 = undefined;
        rankPicksBiased(mode, &logits, &bias, &cmap, delta, b0, &out, &best);

        // Verify exact score parity with `[2 * E]` packed fma (`s * mult + eff_bias`) and -inf stays last.
        for (0..5) |rank| {
            const e = out[rank];
            const s = activationScore(mode, logits[e]);
            const want = s * packed_buf[6 + e] + packed_buf[e];
            try t.expectApproxEqAbs(want, best[rank], 1e-4);
            if (rank > 0) try t.expect(best[rank - 1] >= best[rank]);
        }
        try t.expectEqual(@as(u16, 5), out[5]);
        try t.expect(std.math.isNegativeInf(best[5]));
    }

    // Continuity across x=20 where old `if (x > 20) x else log1p(exp(x))` had a branch discontinuity.
    var out_c: [2]u16 = undefined;
    var best_c: [2]f32 = undefined;
    rankPicksBiased(.sqrt_softplus, &.{ 19.9999, 20.0001 }, &.{ 0.0, 0.0 }, null, 0.0, 0.0, &out_c, &best_c);
    try t.expectEqualSlices(u16, &.{ 1, 0 }, &out_c);
    try t.expect(@abs(best_c[0] - best_c[1]) < 1e-4);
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

test "prefetcher: touches inspects active Phase-1/Phase-2/parked layers, gen staleness, and wrapped job ring accurately" {
    const t = std.testing;
    var gens: [32]std.atomic.Value(u32) = @splat(.init(0));
    var held: [32]bool = @splat(false);
    var pf: Prefetcher = .{
        .host = undefined,
        .pool = undefined,
        .thread = undefined,
        .credit = PrefetchCredit.unmetered,
        .head = Prefetcher.jobs_max - 1,
        .len = 2,
        .reading_layer = 7,
        .reading_gen = 0,
        .committing_layer = 9,
        .layer_gen = &gens,
        .layer_held = &held,
    };
    pf.jobs[Prefetcher.jobs_max - 1] = .{ .layer = 11, .rows = 1, .n = 1, .m = 1, .gen = 0, .cand = @splat(0), .score = @splat(0) };
    pf.jobs[0] = .{ .layer = 19, .rows = 1, .n = 1, .m = 1, .gen = 0, .cand = @splat(0), .score = @splat(0) };
    pf.parked[0] = .{ .valid = true, .layer = 23, .gen = 0, .want_len = 1 };

    try t.expect(pf.touches(7));
    try t.expect(pf.touches(9));
    try t.expect(pf.touches(11));
    try t.expect(pf.touches(19));
    try t.expect(pf.touches(23));
    try t.expect(!pf.touches(3));

    // Bumping generation invalidates reading, queued, and parked entries for `touches` while `touchesAny` tracks worker-owned layers.
    pf.bumpGen(7);
    pf.bumpGen(11);
    pf.bumpGen(23);
    try t.expect(!pf.touches(7));
    try t.expect(pf.touchesAny(7));
    try t.expect(!pf.touches(11));
    try t.expect(pf.touchesAny(11));
    try t.expect(!pf.touches(23));
    try t.expect(!pf.touchesAny(23));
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

// Proof anchor: `proof/expert-stream/PrefetchGovernor.lean` (`trimmed_charge`),
// `proof/expert-stream/ExpertPlacement.lean` (`stage_guard_fused`, `first_expert_exception`).
test "prefetcher: staging cutoff precedes credit debit and stageSpanChecked guards u32/u64 overflow" {
    const t = std.testing;
    const mib: u64 = 1024 * 1024;

    // PrefetchGovernor.trimmed_charge: 32 MiB credit & slice, two 16 MiB experts, 24 MiB staging cap.
    // Only expert 0 is admitted; expert 1 dropped by staging cap MUST NOT lose 16 MiB of credit.
    var credit: PrefetchCredit = .{
        .pct = 100,
        .max_bps = @floatFromInt(32 * mib),
        .target_layers = 1,
        .credit = @floatFromInt(32 * mib),
        .share = @floatFromInt(32 * mib),
        .slice = @floatFromInt(32 * mib),
    };
    const stage_ends = [_]usize{ 16 * mib, 32 * mib };
    const read_bytes = [_]u64{ 16 * mib, 16 * mib };
    const admitted = Prefetcher.debitAdmitted(&credit, &stage_ends, &read_bytes, Prefetcher.staging_job_cap);
    try t.expectEqual(@as(usize, 1), admitted);
    try t.expectApproxEqAbs(@as(f64, @floatFromInt(16 * mib)), credit.credit, 1.0);
    try t.expectApproxEqAbs(@as(f64, @floatFromInt(16 * mib)), credit.slice, 1.0);

    // ExpertPlacement.first_expert_exception: a single 25 MiB expert is still admitted alone.
    var credit_big: PrefetchCredit = .{
        .pct = 100,
        .max_bps = @floatFromInt(32 * mib),
        .target_layers = 1,
        .credit = @floatFromInt(32 * mib),
        .share = @floatFromInt(32 * mib),
        .slice = @floatFromInt(32 * mib),
    };
    const single_big_end = [_]usize{25 * mib};
    const single_big_bytes = [_]u64{25 * mib};
    try t.expectEqual(@as(usize, 1), Prefetcher.debitAdmitted(&credit_big, &single_big_end, &single_big_bytes, Prefetcher.staging_job_cap));

    // ExpertPlacement.stage_guard_fused: checked page round-up + checked u64 addition against maxInt(u32).
    const max32: usize = std.math.maxInt(u32);
    try expectError(error.InvalidExpertSlab, Prefetcher.stageSpanChecked(max32, 1));
    try expectError(error.InvalidExpertSlab, Prefetcher.stageSpanChecked(0, std.math.maxInt(u64)));
    try expectError(error.InvalidExpertSlab, Prefetcher.stageSpanChecked(std.math.maxInt(usize) - 1, 1));
    const ok_place = try Prefetcher.stageSpanChecked(1, 128);
    try t.expectEqual(@as(u32, @intCast(io_mod.pageSize())), ok_place.off);
    try t.expectEqual(io_mod.pageSize() + 128, ok_place.end);
}

test "prefetcher: drainLandedWaste folds unclaimed admissions and overlapping landed+active claims account hits and waste" {
    const t = std.testing;
    var layers: [3]LayerState = @splat(.{ .cache = cache_mod.GroupCache.empty(t.allocator) });
    var pool: io_mod.FillPool = .{
        .allocator = t.allocator,
        .opts = .{},
        .threads = &.{},
        .workers = &.{},
    };
    var gens: [3]std.atomic.Value(u32) = @splat(.init(0));
    var held: [3]bool = @splat(false);
    var claimed: [3]bool = @splat(false);
    var landed_len: [3]u16 = .{ 2, 2, 2 };
    var landed_wasted: [3]u16 = .{ 1, 1, 1 };
    var landed_want: [3][prefetch_plan.candidates_max]u16 = @splat(@splat(0));
    landed_want[0][0] = 4;
    landed_want[0][1] = 9;
    landed_want[1][0] = 5;
    landed_want[1][1] = 11;
    landed_want[2][0] = 6;
    landed_want[2][1] = 12;

    var pf: Prefetcher = .{
        .live = .init(2),
        .host = .{
            .allocator = t.allocator,
            .store = undefined,
            .fds = &.{},
            .layers = &layers,
            .drop = null,
            .cache_snapshots = undefined,
        },
        .pool = &pool,
        .thread = undefined,
        .credit = PrefetchCredit.unmetered,
        .layer_gen = &gens,
        .layer_held = &held,
        .layer_claimed = &claimed,
        .layer_landed_len = &landed_len,
        .layer_landed_wasted = &landed_wasted,
        .layer_landed_want = &landed_want,
    };

    // 1. Overlapping landed + parked in claimForSpec: layer 0 has landed {4, 9} (+1 unadmitted) AND a non-matching parked read (want_len=3).
    pf.parked[0] = .{ .valid = true, .layer = 0, .gen = 0, .want_len = 3 };
    pf.claimForSpec(0, &.{ 4, 8 }, &.{});
    try t.expectEqual(@as(u64, 1), layers[0].route_trace.pf_hit); // expert 4 hit
    try t.expectEqual(@as(u64, 5), layers[0].route_trace.pf_wasted); // 1 unadmitted + 1 missed landing (9) + 3 dropped parked
    try t.expectEqual(@as(u16, 0), landed_len[0]);
    try t.expectEqual(@as(u16, 0), landed_wasted[0]);

    // 2. Overlapping landed + parked in claimForRoute: layer 1 has landed {5, 11} (+1 unadmitted) AND a non-matching parked read (want_len=2).
    pf.parked[1] = .{ .valid = true, .layer = 1, .gen = 0, .want_len = 2 };
    pf.claimForRoute(1, &.{ 5, 10 });
    try t.expectEqual(@as(u64, 1), layers[1].route_trace.pf_hit); // expert 5 hit
    try t.expectEqual(@as(u64, 4), layers[1].route_trace.pf_wasted); // 2 dropped parked + 1 unadmitted + 1 missed landing (11)
    try t.expectEqual(@as(u16, 0), landed_len[1]);
    try t.expectEqual(@as(u16, 0), landed_wasted[1]);

    // 3. Forward ends without claiming layer 2: drainLandedWaste folds BOTH unclaimed admissions (2) and unadmitted (1).
    pf.drainLandedWaste();
    try t.expectEqual(@as(u64, 0), layers[2].route_trace.pf_hit);
    try t.expectEqual(@as(u64, 3), layers[2].route_trace.pf_wasted);
    try t.expectEqual(@as(u16, 0), landed_len[2]);
    try t.expectEqual(@as(u16, 0), landed_wasted[2]);

    // Calling drainLandedWaste again is a no-op.
    pf.drainLandedWaste();
    try t.expectEqual(@as(u64, 3), layers[2].route_trace.pf_wasted);
}
