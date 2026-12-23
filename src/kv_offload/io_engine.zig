//! Page I/O engine: a persistent offset-sorted `pread` worker pool for slab fills, and one low-priority flush worker
//! that drains sealed pages to SSD while yielding to reads.
//!
//! The read pool is `engram_store.PoolCore`'s exact-count scheme: `preadBatch` sorts the misses by `(fd, offset)`,
//! cuts them into `parts = min(misses, W_max)` contiguous runs, runs part 0 on the *caller*, and wakes exactly
//! `parts - 1` workers (`part_cv.signal` once per wake, a `wake_budget` so a worker that is late finds nothing and
//! sleeps again). Waking more threads than there are runs regresses small miss lists on `8P+2E` cores (plan §2.4.1:
//! 4 pages: `W=4` 150 us vs `W=16` 179 us vs `W=32` 296 us). Workers spawn lazily, block on a condition variable (no
//! idle spin) and are joined by `destroy`. One batch runs at a time; callers queue behind it.
//!
//! Reads announce themselves to the governor: a P0 batch holds `enterP0` for its duration (so flushes yield), a
//! background batch takes a `tryAcquireBgRead` slot and reports `busy` when none is free or a P0 read is in flight.
//!
//! The flush worker runs a registered `FlushFn` when kicked. The function reports `more` (call again), `blocked` (the
//! governor said a read is in flight: retry after a short sleep, with backoff) or `idle` (nothing dirty: sleep until
//! kicked). It runs at background QoS so it stays on efficiency cores.
//! MLX-free and arch-free.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const governor_mod = @import("../ssd_io_governor.zig");
const store = @import("store.zig");
const io_util = @import("../io_util.zig");
const timeline = @import("../timeline_trace.zig");

pub const max_workers: usize = 16;
pub const default_workers: usize = 16;
pub const bg_max_workers: usize = 4;
pub const max_coalesce_iovecs: usize = 16;
pub const max_coalesce_bytes: usize = 256 * 1024;
/// Maximum single-page gap bridged with a thread-local discard iovec inside one `preadv` syscall.
pub const max_gap_bridge_bytes: usize = 16 * 1024;

pub const ReadReq = struct {
    fd: c_int,
    offset: u64,
    dst: []u8,
    /// Caller bookkeeping that survives the in-place offset sort (e.g. the slab the read lands in).
    tag: u32 = 0,
};

pub const Prio = enum { p0, bg };
pub const BatchResult = enum { ok, io_error, busy };

pub const FlushStatus = enum { idle, more, blocked };
pub const FlushFn = *const fn (ctx: *anyopaque) FlushStatus;
pub const BgPartFn = *const fn (ctx: *anyopaque, part: usize) void;

pub const TestHook = struct {
    ctx: ?*anyopaque = null,
    /// Replaces the `pread` of one request (tests: failure injection, barriers).
    pread: *const fn (ctx: ?*anyopaque, req: ReadReq) bool,
};

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
const QOS_CLASS_USER_INITIATED: u32 = 0x19;

/// Pins the calling thread to `QOS_CLASS_USER_INTERACTIVE` on Darwin (P-core scheduling, no E-core wake jitter).
/// Every P0 read worker calls it at entry; callers that block on P0 reads (the GPU-encode worker) may too.
/// No-op on other platforms.
pub fn setThreadUserInteractiveQos() void {
    if (comptime builtin.os.tag == .macos) _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

/// Background (P1 prefetch) workers run one class lower so P0 always wins P-core scheduling.
fn setBackgroundWorkerQos() void {
    if (comptime builtin.os.tag == .macos) _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}

fn setInteractiveQos() void {
    setThreadUserInteractiveQos();
}

fn ioNow() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn lessThan(_: void, a: ReadReq, b: ReadReq) bool {
    if (a.fd != b.fd) return a.fd < b.fd;
    return a.offset < b.offset;
}

fn lessThanStrict(_: void, a: ReadReq, b: ReadReq) bool {
    if (a.fd != b.fd) return a.fd < b.fd;
    if (a.offset != b.offset) return a.offset < b.offset;
    if (a.tag != b.tag) return a.tag < b.tag;
    if (a.dst.len != b.dst.len) return a.dst.len < b.dst.len;
    return @intFromPtr(a.dst.ptr) < @intFromPtr(b.dst.ptr);
}

/// Largest batch the allocation-free radix path handles (stack scratch); bigger batches fall back to pdq.
const radix_max: usize = 256;
/// Below this the O(n^2) insertion sort beats the radix passes' fixed histogram cost.
const insertion_max: usize = 24;
const offset_bits: u6 = 45; // offsets >= 32 TiB fall back to the comparison sort
const max_fds: usize = 8;

/// Sorts `reqs` by `(fd, offset)` without allocating. Tiny batches (`<= insertion_max`) use stable insertion
/// sort (O(n) on already-ascending P0 miss lists); batches up to `radix_max` (`<= max_fds`, offsets `< 32 TiB`)
/// use stable LSD radix sort over packed `rank|offset|index` u64 keys; anything else falls back to unstable pdq
/// with deterministic `(tag, dst.len, dst.ptr)` tie-breaking.
pub fn sortReqs(reqs: []ReadReq) void {
    const n = reqs.len;
    if (n < 2) return;
    if (n <= insertion_max) {
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const x = reqs[i];
            var j = i;
            while (j > 0 and lessThan({}, x, reqs[j - 1])) : (j -= 1) reqs[j] = reqs[j - 1];
            reqs[j] = x;
        }
        return;
    }
    if (n > radix_max or !radixSortReqs(reqs)) std.mem.sortUnstable(ReadReq, reqs, {}, lessThanStrict);
}

/// Returns false (leaving `reqs` untouched) when the batch does not fit the packed key layout.
fn radixSortReqs(reqs: []ReadReq) bool {
    const n = reqs.len;
    // Distinct fds, sorted: their rank is the key's top bits (`rank < max_fds`).
    var fds: [max_fds]c_int = undefined;
    var nf: usize = 0;
    for (reqs) |r| {
        if (r.offset >> offset_bits != 0) return false;
        var seen = false;
        for (fds[0..nf]) |f| {
            if (f == r.fd) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (nf == max_fds) return false;
        var k = nf;
        while (k > 0 and fds[k - 1] > r.fd) : (k -= 1) fds[k] = fds[k - 1];
        fds[k] = r.fd;
        nf += 1;
    }
    // key = rank << 53 | offset << 8 | index; the index byte is only a payload (LSD is stable), so passes start at byte 1.
    var a: [radix_max]u64 = undefined;
    var b: [radix_max]u64 = undefined;
    var any_bits: u64 = 0;
    var all_and: u64 = ~@as(u64, 0);
    for (reqs, 0..) |r, i| {
        var rank: u64 = 0;
        while (fds[rank] != r.fd) rank += 1;
        const key = (rank << 53) | (r.offset << 8) | @as(u64, i);
        a[i] = key;
        any_bits |= key;
        all_and &= key;
    }
    // Bytes where every key agrees need no pass.
    const varying = any_bits ^ all_and;
    var src: []u64 = a[0..n];
    var dst: []u64 = b[0..n];
    var byte: u6 = 1;
    while (byte < 8) : (byte += 1) {
        if ((varying >> (byte * 8)) & 0xFF == 0) continue;
        var count: [256]u32 = @splat(0);
        const shift = byte * 8;
        for (src) |k| count[@as(u8, @truncate(k >> shift))] += 1;
        var sum: u32 = 0;
        for (&count) |*c| {
            const t = c.*;
            c.* = sum;
            sum += t;
        }
        for (src) |k| {
            const d = @as(u8, @truncate(k >> shift));
            dst[count[d]] = k;
            count[d] += 1;
        }
        std.mem.swap([]u64, &src, &dst);
    }
    var scratch: [radix_max]ReadReq = undefined;
    @memcpy(scratch[0..n], reqs);
    for (src, 0..) |k, i| reqs[i] = scratch[@as(u8, @truncate(k))];
    return true;
}

const BatchCtx = struct {
    engine: *IoEngine,
    reqs: []ReadReq,
    parts: usize,
    trace_enabled: bool = false,
    trace_iovecs: std.atomic.Value(u64) = .init(0),
    trace_gap_bytes: std.atomic.Value(u64) = .init(0),
    trace_bytes: std.atomic.Value(u64) = .init(0),
};

pub const IoEngine = struct {
    gpa: std.mem.Allocator,
    gov: *governor_mod.Governor,
    w_max: usize,

    // Read pool (guarded by `part_mu`).
    part_mu: std.Io.Mutex = .init,
    part_cv: std.Io.Condition = .init,
    part_done_cv: std.Io.Condition = .init,
    batch: ?*PartBatch = null,
    batch_seq: u64 = 0,
    part_busy: bool = false,
    part_stop: bool = false,
    workers: [max_workers - 1]?std.Thread = @splat(null),
    n_workers: usize = 0,

    // Background prefetch pool (guarded by `bg_mu`, completely disjoint from P0's `part_mu`).
    bg_mu: std.Io.Mutex = .init,
    bg_cv: std.Io.Condition = .init,
    bg_done_cv: std.Io.Condition = .init,
    bg_batch: ?*BgBatch = null,
    bg_seq: u64 = 0,
    bg_busy: bool = false,
    bg_stop: bool = false,
    bg_workers: [bg_max_workers - 1]?std.Thread = @splat(null),
    n_bg_workers: usize = 0,

    // Flush worker (guarded by `fl_mu`).
    fl_mu: std.Io.Mutex = .init,
    fl_cv: std.Io.Condition = .init,
    fl_kick: bool = false,
    fl_stop: bool = false,
    fl_thread: ?std.Thread = null,
    fl_ctx: ?*anyopaque = null,
    fl_fn: ?FlushFn = null,

    // Counters.
    reads: std.atomic.Value(u64) = .init(0),
    read_bytes: std.atomic.Value(u64) = .init(0),
    batches: std.atomic.Value(u64) = .init(0),
    /// Actual `pread`/`preadv` syscalls issued after contiguous-run coalescing (tests assert coalescing).
    coalesced_syscalls: std.atomic.Value(u64) = .init(0),
    /// 1-page gaps bridged inside `preadv` via a thread-local discard iovec (tests assert gap bridging).
    gap_bridges: std.atomic.Value(u64) = .init(0),
    /// Total worker entries into batches (tests assert exact-count wakeups).
    workers_entered: std.atomic.Value(u64) = .init(0),
    flush_runs: std.atomic.Value(u64) = .init(0),
    /// Accumulated P2 flush yield sleep nanoseconds (populated only when `SUSHI_TIMELINE_TRACE` is active).
    flush_yielded_ns: std.atomic.Value(u64) = .init(0),

    test_hook: ?TestHook = null,

    const PartBatch = struct {
        next_part: std.atomic.Value(usize) align(2 * std.atomic.cache_line),
        failed: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
        ctx: *BatchCtx align(std.atomic.cache_line),
        parts: usize,
        wake_budget: usize = 0,
        active_workers: usize = 0,
    };

    const BgBatch = struct {
        next_part: std.atomic.Value(usize) align(2 * std.atomic.cache_line),
        ctx: *anyopaque align(2 * std.atomic.cache_line),
        run_fn: BgPartFn,
        parts: usize,
        wake_budget: usize = 0,
        active_workers: usize = 0,
    };

    pub const Options = struct {
        w_max: usize = default_workers,
        gov: ?*governor_mod.Governor = null,
    };

    pub fn create(gpa: std.mem.Allocator, opts: Options) std.mem.Allocator.Error!*IoEngine {
        const self = try gpa.create(IoEngine);
        self.* = .{
            .gpa = gpa,
            .gov = opts.gov orelse governor_mod.global(),
            .w_max = std.math.clamp(opts.w_max, 1, max_workers),
        };
        return self;
    }

    /// Stops and joins every worker, then frees the engine. A running batch finishes first.
    pub fn destroy(self: *IoEngine) void {
        const io = ioNow();
        // Flush worker.
        self.fl_mu.lockUncancelable(io);
        self.fl_stop = true;
        const ft = self.fl_thread;
        self.fl_thread = null;
        self.fl_cv.broadcast(io);
        self.fl_mu.unlock(io);
        if (ft) |t| t.join();
        // Read workers.
        self.part_mu.lockUncancelable(io);
        while (self.part_busy) self.part_done_cv.wait(io, &self.part_mu) catch {};
        self.part_stop = true;
        var to_join: [max_workers - 1]?std.Thread = undefined;
        for (&to_join, 0..) |*slot, i| {
            slot.* = self.workers[i];
            self.workers[i] = null;
        }
        self.n_workers = 0;
        self.part_cv.broadcast(io);
        self.part_mu.unlock(io);
        for (to_join) |maybe| if (maybe) |t| t.join();
        // Background prefetch workers.
        self.bg_mu.lockUncancelable(io);
        while (self.bg_busy) self.bg_done_cv.wait(io, &self.bg_mu) catch {};
        self.bg_stop = true;
        var bg_to_join: [bg_max_workers - 1]?std.Thread = undefined;
        for (&bg_to_join, 0..) |*slot, i| {
            slot.* = self.bg_workers[i];
            self.bg_workers[i] = null;
        }
        self.n_bg_workers = 0;
        self.bg_cv.broadcast(io);
        self.bg_mu.unlock(io);
        for (bg_to_join) |maybe| if (maybe) |t| t.join();
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    // ---------------------------------------------------------------- reads

    /// Reads every request, `min(reqs.len, w_max)` parts wide, offset-sorted per part (`reqs` is sorted in place).
    /// `.busy` (background only): the governor had no background slot, or a P0 read is in flight; nothing was read.
    pub fn preadBatch(self: *IoEngine, reqs: []ReadReq, prio: Prio) BatchResult {
        return self.preadBatchLayer(reqs, prio, -1, "");
    }

    /// Like `preadBatch`, attributing the `ssd.kv_p0_pread` timeline span to `layer` and `dev` when tracing is enabled.
    pub fn preadBatchLayer(self: *IoEngine, reqs: []ReadReq, prio: Prio, layer: i32, dev: []const u8) BatchResult {
        if (reqs.len == 0) return .ok;
        switch (prio) {
            .p0 => self.gov.enterP0(),
            .bg => if (!self.gov.tryAcquireBgRead(@intCast(self.w_max))) return .busy,
        }
        defer switch (prio) {
            .p0 => self.gov.exitP0(),
            .bg => self.gov.releaseBgRead(),
        };
        const tl_on = timeline.enabled();
        const tl_t0 = if (tl_on) timeline.nowNs() else 0;
        sortReqs(reqs);
        const parts = @min(reqs.len, self.w_max);
        var ctx: BatchCtx = .{ .engine = self, .reqs = reqs, .parts = parts, .trace_enabled = tl_on };
        _ = self.batches.fetchAdd(1, .monotonic);
        const ok = self.runParts(&ctx, parts);
        if (tl_on and prio == .p0) {
            const tl_end = timeline.nowNs();
            const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
            const dev_label = if (dev.len > 0) dev else "default";
            timeline.recordKvP0Pread(
                tl_t0,
                dur,
                layer,
                ctx.trace_bytes.load(.monotonic),
                reqs.len,
                ctx.trace_iovecs.load(.monotonic),
                ctx.trace_gap_bytes.load(.monotonic),
                @intCast(parts),
                dev_label,
            );
        }
        return if (ok) .ok else .io_error;
    }

    fn runPart(ctx: *BatchCtx, part: usize) bool {
        const n = ctx.reqs.len;
        const lo = part * n / ctx.parts;
        const hi = (part + 1) * n / ctx.parts;
        const slice = ctx.reqs[lo..hi];
        const allow_bridge = !(if (comptime build_options.test_seams) ctx.engine.test_hook != null else false);
        const tl_on = ctx.trace_enabled;
        var part_iovecs: u64 = 0;
        var part_gap_bytes: u64 = 0;
        var part_bytes: u64 = 0;
        var ok = true;
        var i: usize = 0;
        while (i < slice.len) {
            const fd = slice[i].fd;
            const page_len = slice[i].dst.len;
            var expected_off = slice[i].offset + page_len;
            var run_bytes = page_len;
            var iov_slots: usize = 1;
            var bridges: u64 = 0;
            var j = i + 1;
            while (j < slice.len) : (j += 1) {
                const r = slice[j];
                if (r.fd != fd) break;
                if (r.offset == expected_off) {
                    if (iov_slots + 1 > max_coalesce_iovecs or run_bytes + r.dst.len > max_coalesce_bytes) break;
                    iov_slots += 1;
                    run_bytes += r.dst.len;
                    expected_off += r.dst.len;
                } else if (allow_bridge and page_len > 0 and page_len <= max_gap_bridge_bytes and r.offset == expected_off + page_len) {
                    // Exact 1-page gap (<= 16 KiB): bridge into the same `preadv` with a discard iovec slot.
                    if (iov_slots + 2 > max_coalesce_iovecs or run_bytes + page_len + r.dst.len > max_coalesce_bytes) break;
                    iov_slots += 2;
                    run_bytes += page_len + r.dst.len;
                    expected_off = r.offset + r.dst.len;
                    bridges += 1;
                } else {
                    break;
                }
            }
            if (bridges > 0) _ = ctx.engine.gap_bridges.fetchAdd(bridges, .monotonic);
            if (tl_on) {
                const gap_b = bridges * page_len;
                part_iovecs += iov_slots;
                part_gap_bytes += gap_b;
                part_bytes += run_bytes -| gap_b;
            }
            if (!ctx.engine.readRun(slice[i..j])) ok = false;
            i = j;
        }
        if (tl_on) {
            _ = ctx.trace_iovecs.fetchAdd(part_iovecs, .monotonic);
            _ = ctx.trace_gap_bytes.fetchAdd(part_gap_bytes, .monotonic);
            _ = ctx.trace_bytes.fetchAdd(part_bytes, .monotonic);
        }
        return ok;
    }

    /// Runs `n_parts` background work items across up to `bg_max_workers` (QD=4: caller + up to 3 persistent
    /// lazy-spawned workers) using `bg_mu`, completely disjoint from P0's `part_mu` so P0 never waits on P1.
    pub fn runBgParts(self: *IoEngine, n_parts: usize, ctx: *anyopaque, run_fn: BgPartFn) void {
        if (n_parts == 0) return;
        if (n_parts == 1) {
            run_fn(ctx, 0);
            return;
        }
        const io = ioNow();
        var batch: BgBatch = .{ .next_part = .init(1), .ctx = ctx, .run_fn = run_fn, .parts = n_parts };
        var inline_only = false;
        {
            self.bg_mu.lockUncancelable(io);
            defer self.bg_mu.unlock(io);
            while (self.bg_busy and !self.bg_stop) self.bg_done_cv.wait(io, &self.bg_mu) catch {};
            if (self.bg_stop) {
                inline_only = true;
            } else {
                const want = @min(n_parts - 1, self.bg_workers.len);
                while (self.n_bg_workers < want) : (self.n_bg_workers += 1) {
                    const slot_idx = self.n_bg_workers;
                    self.bg_workers[slot_idx] = std.Thread.spawn(.{}, bgWorkerMain, .{self}) catch break;
                }
                const wake_n = @min(want, self.n_bg_workers);
                batch.wake_budget = wake_n;
                self.bg_batch = &batch;
                self.bg_seq +%= 1;
                self.bg_busy = true;
                for (0..wake_n) |_| self.bg_cv.signal(io);
            }
        }
        if (inline_only) {
            for (0..n_parts) |k| run_fn(ctx, k);
            return;
        }
        run_fn(ctx, 0);
        while (true) {
            const k = batch.next_part.fetchAdd(1, .monotonic);
            if (k >= n_parts) break;
            run_fn(ctx, k);
        }
        self.bg_mu.lockUncancelable(io);
        if (self.bg_batch == &batch) self.bg_batch = null;
        while (batch.active_workers > 0) self.bg_done_cv.wait(io, &self.bg_mu) catch {};
        self.bg_busy = false;
        self.bg_done_cv.broadcast(io);
        self.bg_mu.unlock(io);
    }

    fn bgWorkerMain(self: *IoEngine) void {
        setBackgroundWorkerQos();
        const io = ioNow();
        var seen_seq: u64 = 0;
        while (true) {
            self.bg_mu.lockUncancelable(io);
            while (!self.bg_stop and (self.bg_batch == null or self.bg_seq == seen_seq or self.bg_batch.?.wake_budget == 0)) {
                self.bg_cv.wait(io, &self.bg_mu) catch {};
            }
            if (self.bg_stop) {
                self.bg_mu.unlock(io);
                return;
            }
            seen_seq = self.bg_seq;
            const b = self.bg_batch.?;
            b.wake_budget -= 1;
            b.active_workers += 1;
            self.bg_mu.unlock(io);
            while (true) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                b.run_fn(b.ctx, k);
            }
            self.bg_mu.lockUncancelable(io);
            b.active_workers -= 1;
            if (b.active_workers == 0) self.bg_done_cv.broadcast(io);
            self.bg_mu.unlock(io);
        }
    }

    /// Reads one contiguous background run (up to `max_coalesce_iovecs` / `max_coalesce_bytes`) directly on
    /// the caller's thread via `preadv` without touching `part_mu` or the P0 worker pool.
    /// Caller must hold a governor background read slot (`gov.tryAcquireBgRead` / `gov.releaseBgRead`).
    pub fn readRunDirectBg(self: *IoEngine, run: []const ReadReq) bool {
        if (run.len == 0) return true;
        _ = self.batches.fetchAdd(1, .monotonic);
        return self.readRun(run);
    }

    fn readRun(self: *IoEngine, run: []const ReadReq) bool {
        var total_bytes: usize = 0;
        for (run) |r| total_bytes += r.dst.len;
        _ = self.reads.fetchAdd(run.len, .monotonic);
        _ = self.read_bytes.fetchAdd(total_bytes, .monotonic);
        if (comptime build_options.test_seams) {
            if (self.test_hook) |h| {
                var ok = true;
                for (run) |r| {
                    if (!h.pread(h.ctx, r)) ok = false;
                }
                return ok;
            }
        }
        _ = self.coalesced_syscalls.fetchAdd(1, .monotonic);
        if (run.len == 1) return store.preadAll(run[0].fd, run[0].dst, run[0].offset);
        return preadvAll(run[0].fd, run);
    }

    /// Coalesced `preadv` over a sorted `(fd, offset)` run (contiguous or with `<= max_gap_bridge_bytes` 1-page gaps
    /// bridged into a thread-local stack discard slice), handling short reads and `EINTR` until every byte lands.
    fn preadvAll(fd: c_int, run: []const ReadReq) bool {
        if (fd < 0 or run.len == 0 or run.len > max_coalesce_iovecs) return false;
        var discard_buf: [max_gap_bridge_bytes]u8 = undefined;
        var bufs: [max_coalesce_iovecs][]u8 = undefined;
        var n_bufs: usize = 0;
        var expected_off: u64 = run[0].offset;
        for (run) |r| {
            if (r.offset > expected_off) {
                const gap = r.offset - expected_off;
                if (gap > max_gap_bridge_bytes or n_bufs >= max_coalesce_iovecs) return false;
                bufs[n_bufs] = discard_buf[0..@intCast(gap)];
                n_bufs += 1;
            } else if (r.offset < expected_off) {
                return false;
            }
            if (n_bufs >= max_coalesce_iovecs) return false;
            bufs[n_bufs] = r.dst;
            n_bufs += 1;
            expected_off = r.offset + r.dst.len;
        }
        var iov: [max_coalesce_iovecs]std.posix.iovec = undefined;
        var next: usize = 0;
        var head = bufs[0];
        var at: u64 = run[0].offset;
        while (next < n_bufs) {
            while (head.len == 0) {
                next += 1;
                if (next >= n_bufs) return true;
                head = bufs[next];
            }
            iov[0] = .{ .base = head.ptr, .len = head.len };
            var n: usize = 1;
            var total: usize = head.len;
            var j = next + 1;
            while (j < n_bufs and n < iov.len) : (j += 1) {
                const d = bufs[j];
                if (d.len == 0) continue;
                iov[n] = .{ .base = d.ptr, .len = d.len };
                n += 1;
                total += d.len;
            }
            if (io_util.checkedOffT(at, total) == null) return false;
            const rc = std.c.preadv(fd, &iov, @intCast(n), @intCast(at));
            if (rc < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return false;
            }
            if (rc == 0) return false;
            var got: usize = @intCast(rc);
            at += got;
            while (got > 0) {
                if (got < head.len) {
                    head = head[got..];
                    break;
                }
                got -= head.len;
                next += 1;
                if (next >= n_bufs) break;
                head = bufs[next];
            }
        }
        return true;
    }

    fn runParts(self: *IoEngine, ctx: *BatchCtx, parts: usize) bool {
        const io = ioNow();
        var batch: PartBatch = .{ .ctx = ctx, .parts = parts, .next_part = .init(1) };
        var inline_only = false;
        {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            while (self.part_busy and !self.part_stop) self.part_done_cv.wait(io, &self.part_mu) catch {};
            if (self.part_stop) {
                inline_only = true;
            } else {
                const want = @min(parts - 1, @min(self.w_max - 1, self.workers.len));
                while (self.n_workers < want) : (self.n_workers += 1) {
                    const slot_idx = self.n_workers;
                    self.workers[slot_idx] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
                }
                const wake_n = @min(want, self.n_workers);
                batch.wake_budget = wake_n;
                self.batch = &batch;
                self.batch_seq +%= 1;
                self.part_busy = true;
                for (0..wake_n) |_| self.part_cv.signal(io);
            }
        }
        if (inline_only) {
            var ok = true;
            for (0..parts) |k| ok = runPart(ctx, k) and ok;
            return ok;
        }
        var failed = false;
        if (!runPart(ctx, 0)) failed = true;
        while (true) {
            const k = batch.next_part.fetchAdd(1, .monotonic);
            if (k >= parts) break;
            if (!runPart(ctx, k)) failed = true;
        }
        self.part_mu.lockUncancelable(io);
        if (self.batch == &batch) self.batch = null;
        while (batch.active_workers > 0) self.part_done_cv.wait(io, &self.part_mu) catch {};
        self.part_busy = false;
        self.part_done_cv.broadcast(io);
        self.part_mu.unlock(io);
        return !failed and !batch.failed.load(.acquire);
    }

    fn workerMain(self: *IoEngine) void {
        setInteractiveQos();
        const io = ioNow();
        var seen_seq: u64 = 0;
        while (true) {
            self.part_mu.lockUncancelable(io);
            while (!self.part_stop and (self.batch == null or self.batch_seq == seen_seq or self.batch.?.wake_budget == 0)) {
                self.part_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.part_stop) {
                self.part_mu.unlock(io);
                return;
            }
            seen_seq = self.batch_seq;
            const b = self.batch.?;
            b.wake_budget -= 1;
            b.active_workers += 1;
            _ = self.workers_entered.fetchAdd(1, .monotonic);
            self.part_mu.unlock(io);

            while (true) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                if (!runPart(b.ctx, k)) b.failed.store(true, .release);
            }

            self.part_mu.lockUncancelable(io);
            b.active_workers -= 1;
            if (b.active_workers == 0) self.part_done_cv.broadcast(io);
            self.part_mu.unlock(io);
        }
    }

    // ---------------------------------------------------------------- flush

    /// Registers the drain function (call once, before the first `kickFlush`).
    pub fn setFlusher(self: *IoEngine, ctx: *anyopaque, f: FlushFn) void {
        const io = ioNow();
        self.fl_mu.lockUncancelable(io);
        defer self.fl_mu.unlock(io);
        self.fl_ctx = ctx;
        self.fl_fn = f;
    }

    /// Wakes the flush worker (spawning it on first use). Cheap and idempotent.
    pub fn kickFlush(self: *IoEngine) void {
        const io = ioNow();
        self.fl_mu.lockUncancelable(io);
        defer self.fl_mu.unlock(io);
        if (self.fl_stop or self.fl_fn == null) return;
        if (self.fl_thread == null) {
            self.fl_thread = std.Thread.spawn(.{}, flushMain, .{self}) catch return;
        }
        self.fl_kick = true;
        self.fl_cv.signal(io);
    }

    fn flushMain(self: *IoEngine) void {
        io_util.setBackgroundThreadQos();
        const io = ioNow();
        var backoff_ns: u64 = 100_000;
        while (true) {
            self.fl_mu.lockUncancelable(io);
            while (!self.fl_kick and !self.fl_stop) self.fl_cv.wait(io, &self.fl_mu) catch {};
            if (self.fl_stop) {
                self.fl_mu.unlock(io);
                return;
            }
            self.fl_kick = false;
            const f = self.fl_fn.?;
            const ctx = self.fl_ctx.?;
            self.fl_mu.unlock(io);

            backoff_ns = 100_000;
            while (true) {
                self.fl_mu.lockUncancelable(io);
                const stop = self.fl_stop;
                self.fl_mu.unlock(io);
                if (stop) return;
                _ = self.flush_runs.fetchAdd(1, .monotonic);
                switch (f(ctx)) {
                    .idle => break,
                    .more => backoff_ns = 100_000,
                    .blocked => {
                        // A read is in flight: sleep (woken early by stop), doubling up to 2 ms.
                        const tl_on = timeline.enabled();
                        const y_t0 = if (tl_on) timeline.nowNs() else 0;
                        self.fl_mu.lockUncancelable(io);
                        if (!self.fl_stop) {
                            self.fl_cv.waitTimeout(io, &self.fl_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(backoff_ns)),
                                .clock = .awake,
                            } }) catch {};
                        }
                        self.fl_mu.unlock(io);
                        if (tl_on) {
                            const y_end = timeline.nowNs();
                            if (y_end > y_t0) _ = self.flush_yielded_ns.fetchAdd(y_end - y_t0, .monotonic);
                        }
                        backoff_ns = @min(backoff_ns * 2, 2_000_000);
                    },
                }
            }
        }
    }
};

// ------------------------------------------------------------------------ tests

const testing = std.testing;
const test_wait = @import("../test_wait.zig");

const page: usize = 4096;

fn makePatternFile(tmp: *testing.TmpDir, name: [:0]const u8, pages: usize) !c_int {
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(testing.io, &rb)];
    var pb: [std.fs.max_path_bytes:0]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ root, name }, 0);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try testing.expect(fd >= 0);
    var buf: [page]u8 = undefined;
    for (0..pages) |p| {
        for (&buf, 0..) |*b, i| b.* = @truncate(i *% 31 +% p *% 7);
        try testing.expectEqual(@as(isize, page), std.c.pwrite(fd, &buf, page, @intCast(p * page)));
    }
    return fd;
}

fn expectPattern(buf: []const u8, p: usize) !void {
    for (buf, 0..) |b, i| try testing.expectEqual(@as(u8, @truncate(i *% 31 +% p *% 7)), b);
}

test "io engine: sortReqs sorts by (fd, offset) stably across insertion, radix and fallback paths" {
    var prng = std.Random.DefaultPrng.init(0x5017);
    const rnd = prng.random();
    var buf: [10][4096]u8 = undefined;
    const sizes = [_]usize{ 0, 1, 2, 5, 24, 25, 43, 64, 128, 255, 256, 257, 300 };
    for (sizes) |n| {
        for (0..4) |mode| {
            var reqs: [300]ReadReq = undefined;
            for (reqs[0..n], 0..) |*r, i| {
                const fd: c_int = switch (mode) {
                    0 => 7, // single fd
                    1 => @intCast(3 + rnd.uintLessThan(u32, 3)), // a few fds
                    2 => @intCast(rnd.uintLessThan(u32, 12)), // > 8 distinct fds -> pdq fallback
                    else => 5,
                };
                const off: u64 = if (mode == 3 and i % 17 == 0) (@as(u64, 1) << 46) + rnd.uintLessThan(u64, 100) * 4096 else 4096 + rnd.uintLessThan(u64, 40) * 16384;
                r.* = .{ .fd = fd, .offset = off, .dst = &buf[i % buf.len], .tag = @intCast(i) };
            }
            sortReqs(reqs[0..n]);
            var seen: [300]bool = @splat(false);
            for (reqs[0..n], 0..) |r, i| {
                try testing.expect(!seen[r.tag]);
                seen[r.tag] = true;
                if (i == 0) continue;
                const p = reqs[i - 1];
                try testing.expect(p.fd < r.fd or (p.fd == r.fd and p.offset <= r.offset));
                // Stability only holds on the insertion/radix paths (pdq is unstable): check it when no fallback ran.
                const stable_path = n <= insertion_max or (n <= radix_max and mode != 2 and mode != 3);
                if (stable_path and p.fd == r.fd and p.offset == r.offset) try testing.expect(p.tag < r.tag);
            }
        }
    }
}

test "io engine: shuffled batch of reads lands every page intact, spawning only needed workers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 8, .gov = &gov });
    defer eng.destroy();
    var bufs: [40][page]u8 = undefined;
    var reqs: [40]ReadReq = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    var ids: [64]usize = undefined;
    for (&ids, 0..) |*v, i| v.* = i;
    prng.random().shuffle(usize, &ids);
    for (&reqs, 0..) |*r, i| r.* = .{ .fd = fd, .offset = ids[i] * page, .dst = &bufs[i] };
    // Map back from sorted order via the page bytes: every request's dst must hold its own page.
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    for (reqs) |r| try expectPattern(r.dst, @intCast(r.offset / page));
    try testing.expectEqual(@as(usize, 7), eng.n_workers); // parts = min(40, 8) -> 7 workers
    try testing.expectEqual(@as(u64, 40), eng.reads.load(.monotonic));
    // Offsets are sorted after the call.
    for (reqs[1..], 0..) |r, i| try testing.expect(reqs[i].offset <= r.offset);
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
}

const Barrier = struct {
    need: usize,
    arrived: std.atomic.Value(usize) = .init(0),
    threads_seen: std.atomic.Value(usize) = .init(0),

    fn hook(ctx: ?*anyopaque, req: ReadReq) bool {
        const self: *Barrier = @ptrCast(@alignCast(ctx.?));
        _ = req;
        // Each part's first read joins the barrier: all parts must run at the same time.
        const n = self.arrived.fetchAdd(1, .acq_rel) + 1;
        var w: test_wait.Bounded = .{ .what = "all parts of the batch to run concurrently", .limit_ms = 5000, .silent = false };
        while (self.arrived.load(.acquire) < self.need) w.tick() catch return false;
        _ = n;
        return true;
    }
};

test "io engine: exactly min(misses, W_max) parts run, waking exactly parts-1 workers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 8, .gov = &gov });
    defer eng.destroy();
    var bufs: [64][page]u8 = undefined;

    // 3 misses: 3 parts run at once (caller + 2 workers), never more.
    var b3: Barrier = .{ .need = 3 };
    eng.test_hook = .{ .ctx = &b3, .pread = Barrier.hook };
    var r3: [3]ReadReq = undefined;
    for (&r3, 0..) |*r, i| r.* = .{ .fd = fd, .offset = i * 5 * page, .dst = &bufs[i] };
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r3, .p0));
    try testing.expectEqual(@as(usize, 2), eng.n_workers);
    try testing.expectEqual(@as(u64, 2), eng.workers_entered.load(.monotonic));

    // 1 miss: the caller alone, no wakeups.
    eng.test_hook = null;
    const entered = eng.workers_entered.load(.monotonic);
    var r1 = [_]ReadReq{.{ .fd = fd, .offset = 9 * page, .dst = &bufs[0] }};
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r1, .p0));
    try expectPattern(&bufs[0], 9);
    try testing.expectEqual(entered, eng.workers_entered.load(.monotonic));

    // 64 misses with W_max=8: 8 parts, 7 workers woken (the third batch reuses the 2 and spawns 5 more).
    var b8: Barrier = .{ .need = 8 };
    eng.test_hook = .{ .ctx = &b8, .pread = Barrier.hook };
    var r64: [64]ReadReq = undefined;
    for (&r64, 0..) |*r, i| r.* = .{ .fd = fd, .offset = i * page, .dst = &bufs[i] };
    // The barrier needs 8 arrivals; the remaining 56 reads pass straight through.
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r64, .bg));
    try testing.expectEqual(@as(usize, 7), eng.n_workers);
    try testing.expectEqual(entered + 7, eng.workers_entered.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
}

const Peek = struct {
    gov: *governor_mod.Governor,
    p0_seen: std.atomic.Value(u32) = .init(0),
    fail_offset: u64 = std.math.maxInt(u64),

    fn hook(ctx: ?*anyopaque, req: ReadReq) bool {
        const self: *Peek = @ptrCast(@alignCast(ctx.?));
        self.p0_seen.store(self.gov.inflight_p0.load(.acquire), .release);
        @memset(req.dst, 0xCD);
        return req.offset != self.fail_offset;
    }
};

test "io engine: P0 batches hold the governor (flush yields), bg batches yield to P0, failures surface" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 4, .gov = &gov });
    defer eng.destroy();
    var peek: Peek = .{ .gov = &gov };
    eng.test_hook = .{ .ctx = &peek, .pread = Peek.hook };
    var buf: [2][page]u8 = undefined;
    var reqs = [_]ReadReq{ .{ .fd = 3, .offset = 0, .dst = &buf[0] }, .{ .fd = 3, .offset = page, .dst = &buf[1] } };
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    try testing.expectEqual(@as(u32, 1), peek.p0_seen.load(.acquire));
    try testing.expect(gov.canIssuePwrite());
    // A background batch refuses while a P0 read is in flight, and takes no slot.
    gov.enterP0();
    try testing.expectEqual(BatchResult.busy, eng.preadBatch(&reqs, .bg));
    gov.exitP0();
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
    // Saturated background slots also refuse.
    for (0..4) |_| try testing.expect(gov.tryAcquireBgRead(4));
    try testing.expectEqual(BatchResult.busy, eng.preadBatch(&reqs, .bg));
    for (0..4) |_| gov.releaseBgRead();
    // A failing read fails the batch (and still releases the governor).
    peek.fail_offset = page;
    try testing.expectEqual(BatchResult.io_error, eng.preadBatch(&reqs, .p0));
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
}

test "io engine: concurrent callers serialize onto the pool without losing or mixing reads" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 6, .gov = &gov });
    defer eng.destroy();
    const Caller = struct {
        fn run(e: *IoEngine, f: c_int, seed: u64, ok: *std.atomic.Value(u32)) void {
            var prng = std.Random.DefaultPrng.init(seed);
            var bufs: [20][page]u8 = undefined;
            for (0..100) |_| {
                var reqs: [20]ReadReq = undefined;
                const n = prng.random().intRangeAtMost(usize, 1, 20);
                for (reqs[0..n], 0..) |*r, i| r.* = .{ .fd = f, .offset = prng.random().uintLessThan(u64, 64) * page, .dst = &bufs[i] };
                if (e.preadBatch(reqs[0..n], if (seed % 2 == 0) .p0 else .bg) == .busy) continue;
                for (reqs[0..n]) |r| {
                    for (r.dst, 0..) |b, i| {
                        const want: u8 = @truncate(i *% 31 +% (r.offset / page) *% 7);
                        if (b != want) return;
                    }
                }
                _ = ok.fetchAdd(1, .monotonic);
            }
        }
    };
    var ok: std.atomic.Value(u32) = .init(0);
    var ts: [4]std.Thread = undefined;
    for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Caller.run, .{ eng, fd, @as(u64, i) + 1, &ok });
    for (ts) |t| t.join();
    // Every batch that ran verified clean; the p0 callers (seeds 2, 4) always run.
    try testing.expect(ok.load(.monotonic) >= 200);
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
}

const FlushScript = struct {
    calls: std.atomic.Value(u32) = .init(0),
    script: []const FlushStatus,
    done: std.atomic.Value(bool) = .init(false),

    fn run(ctx: *anyopaque) FlushStatus {
        const self: *FlushScript = @ptrCast(@alignCast(ctx));
        const i = self.calls.fetchAdd(1, .acq_rel);
        if (i >= self.script.len) {
            self.done.store(true, .release);
            return .idle;
        }
        const st = self.script[i];
        if (st == .idle) self.done.store(true, .release);
        return st;
    }
};

test "io engine: flush worker drains on kick, backs off while blocked, sleeps when idle, joins on destroy" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .gov = &gov });
    var script: FlushScript = .{ .script = &.{ .more, .more, .blocked, .blocked, .more, .idle } };
    eng.setFlusher(&script, FlushScript.run);
    try testing.expect(eng.fl_thread == null); // lazy
    eng.kickFlush();
    var w: test_wait.Bounded = .{ .what = "flush script to finish" };
    while (!script.done.load(.acquire)) try w.tick();
    try testing.expectEqual(@as(u32, 6), script.calls.load(.monotonic));
    // Idle: no further calls without a kick.
    var spin: test_wait.Bounded = .{ .what = "idle settle", .limit_ms = 20, .silent = true };
    while (true) spin.tick() catch break;
    try testing.expectEqual(@as(u32, 6), script.calls.load(.monotonic));
    // A second kick runs again.
    script.script = &.{.idle};
    script.calls.store(0, .release);
    script.done.store(false, .release);
    eng.kickFlush();
    var w2: test_wait.Bounded = .{ .what = "second flush" };
    while (!script.done.load(.acquire)) try w2.tick();
    eng.destroy();
}

test "io engine: destroy interrupts a flusher that is blocked behind reads" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .gov = &gov });
    const forever: [1000]FlushStatus = @splat(.blocked);
    var script: FlushScript = .{ .script = &forever };
    eng.setFlusher(&script, FlushScript.run);
    eng.kickFlush();
    var w: test_wait.Bounded = .{ .what = "flusher to start blocking" };
    while (script.calls.load(.acquire) < 3) try w.tick();
    eng.destroy(); // returns: stop wakes the timed wait and the loop exits
    try testing.expect(script.calls.load(.monotonic) < 1000);
}

test "io engine: preadv coalesces contiguous sorted runs into minimal syscalls for P0 and direct BG" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const page_len: usize = 16384;
    const total_pages: usize = 12;
    const file = try tmp.dir.createFile(ioNow(), "coalesce.kvp", .{ .read = true, .truncate = true });
    defer file.close(ioNow());
    var write_buf: [page_len]u8 = undefined;
    for (0..total_pages) |p| {
        @memset(&write_buf, @intCast(0x20 + p));
        write_buf[0] = @intCast(p);
        write_buf[page_len - 1] = @intCast(0xF0 - p);
        try file.writePositionalAll(ioNow(), &write_buf, p * page_len);
    }
    const fd: c_int = file.handle;
    var gov: governor_mod.Governor = .{};
    // w_max = 1 puts all 10 requests in one sorted part: pages 0..7 (contiguous 8) + gap at 8..9 + pages 10..11 (contiguous 2).
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 1, .gov = &gov });
    defer eng.destroy();
    const bufs = try testing.allocator.alloc([page_len]u8, 10);
    defer testing.allocator.free(bufs);
    const idxs = [_]usize{ 7, 11, 2, 0, 5, 10, 1, 6, 3, 4 }; // scrambled order
    var reqs: [10]ReadReq = undefined;
    for (idxs, 0..) |pg, i| {
        reqs[i] = .{ .fd = fd, .offset = pg * page_len, .dst = &bufs[i], .tag = @intCast(pg) };
    }
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    // Two contiguous runs (0..7 and 10..11) -> exactly 2 preadv syscalls instead of 10!
    try testing.expectEqual(@as(u64, 2), eng.coalesced_syscalls.load(.monotonic));
    try testing.expectEqual(@as(u64, 10), eng.reads.load(.monotonic));
    for (reqs) |r| {
        const pg: u8 = @intCast(r.tag);
        try testing.expectEqual(pg, r.dst[0]);
        try testing.expectEqual(@as(u8, 0x20 + pg), r.dst[17]);
        try testing.expectEqual(@as(u8, 0xF0 - pg), r.dst[page_len - 1]);
    }
    // Direct background 4-page contiguous run uses exactly 1 preadv syscall.
    try testing.expect(gov.tryAcquireBgRead(1));
    defer gov.releaseBgRead();
    var bg_reqs: [4]ReadReq = undefined;
    for (0..4) |k| {
        @memset(&bufs[k], 0);
        bg_reqs[k] = .{ .fd = fd, .offset = (4 + k) * page_len, .dst = &bufs[k], .tag = @intCast(4 + k) };
    }
    try testing.expect(eng.readRunDirectBg(&bg_reqs));
    try testing.expectEqual(@as(u64, 3), eng.coalesced_syscalls.load(.monotonic));
    for (bg_reqs) |r| {
        const pg: u8 = @intCast(r.tag);
        try testing.expectEqual(pg, r.dst[0]);
        try testing.expectEqual(@as(u8, 0xF0 - pg), r.dst[page_len - 1]);
    }
}

test "io engine: runBgParts executes parallel QD=4 parts independently of P0 part_mu and joins cleanly" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .gov = &gov });
    defer eng.destroy();
    const Ctx = struct {
        seen: [16]std.atomic.Value(u32) = @splat(.init(0)),
        fn run(raw: *anyopaque, part: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.seen[part].fetchAdd(1, .acq_rel);
        }
    };
    var ctx: Ctx = .{};
    // Hold P0's `part_mu` while `runBgParts` executes to prove zero lock dependency on P0!
    eng.part_mu.lockUncancelable(ioNow());
    eng.runBgParts(16, &ctx, Ctx.run);
    eng.part_mu.unlock(ioNow());
    for (&ctx.seen) |*s| try testing.expectEqual(@as(u32, 1), s.load(.acquire));
    try testing.expectEqual(@as(usize, bg_max_workers - 1), eng.n_bg_workers);
}

test "io engine: preadv bridges 1-page gaps via stack discard iovec with fewer syscalls and exact bytes" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const page_len: usize = 16384;
    const total_pages: usize = 12;
    const file = try tmp.dir.createFile(ioNow(), "gap_bridge.kvp", .{ .read = true, .truncate = true });
    defer file.close(ioNow());
    var write_buf: [page_len]u8 = undefined;
    for (0..total_pages) |p| {
        @memset(&write_buf, @intCast(0x40 + p));
        write_buf[0] = @intCast(p);
        write_buf[page_len - 1] = @intCast(0xE0 - p);
        try file.writePositionalAll(ioNow(), &write_buf, p * page_len);
    }
    const fd: c_int = file.handle;
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 1, .gov = &gov });
    defer eng.destroy();
    const bufs = try testing.allocator.alloc([page_len]u8, 6);
    defer testing.allocator.free(bufs);
    // Pages {0, 1, [gap 2], 3, 4, [gap 5], 6} + 2-page gap {7, 8} + {9}:
    // First 5 pages bridge two 1-page gaps into ONE preadv (7 iovecs, 112 KiB); page 9 is a 2nd syscall.
    const idxs = [_]usize{ 6, 1, 9, 3, 0, 4 };
    var reqs: [6]ReadReq = undefined;
    for (idxs, 0..) |pg, i| {
        @memset(&bufs[i], 0xAA);
        reqs[i] = .{ .fd = fd, .offset = pg * page_len, .dst = &bufs[i], .tag = @intCast(pg) };
    }
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    try testing.expectEqual(@as(u64, 2), eng.coalesced_syscalls.load(.monotonic));
    try testing.expectEqual(@as(u64, 2), eng.gap_bridges.load(.monotonic));
    try testing.expectEqual(@as(u64, 6), eng.reads.load(.monotonic));
    for (reqs) |r| {
        const pg: u8 = @intCast(r.tag);
        try testing.expectEqual(pg, r.dst[0]);
        try testing.expectEqual(@as(u8, 0x40 + pg), r.dst[123]);
        try testing.expectEqual(@as(u8, 0xE0 - pg), r.dst[page_len - 1]);
    }
}
