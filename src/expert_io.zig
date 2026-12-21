const std = @import("std");
const io_util = @import("io_util.zig");
const uncached_read = @import("uncached_read.zig");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const wired_pin = @import("wired_pin.zig");
const ssd_io_governor = @import("ssd_io_governor.zig");
const fill_marks = @import("fill_marks.zig");
const timeline = @import("timeline_trace.zig");
const safetensors = @import("safetensors.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const expectError = @import("test_expect.zig").expectError;
const layout = @import("sushi_exl3").group_layout;

pub const align_bytes: usize = std.heap.page_size_max;

pub fn pageSize() usize {
    return std.heap.pageSize();
}

pub fn checkedRoundUp(n: u64, unit: u64) error{Overflow}!u64 {
    std.debug.assert(unit > 0);
    const rem = n % unit;
    if (rem == 0) return n;
    return std.math.add(u64, n, unit - rem);
}

pub fn checkedPageRoundUp(n: u64) error{Overflow}!u64 {
    return checkedRoundUp(n, @intCast(pageSize()));
}

pub fn pageRoundUp(n: u64) u64 {
    return checkedPageRoundUp(n) catch std.math.maxInt(u64);
}

pub fn pageRoundDown(n: u64) u64 {
    const p: u64 = @intCast(pageSize());
    return n / p * p;
}

pub const ReadHints = struct {
    nocache: bool = true,
    readahead_off: bool = true,
};

var hint_failure_logged: bool = false;

pub fn applyReadHints(fd: std.c.fd_t, hints: ReadHints) void {
    var failed = false;
    const want: c_int = if (hints.nocache) 1 else 0;
    if (std.c.fcntl(fd, std.c.F.NOCACHE, want) != 0) failed = true;
    if (hints.readahead_off and std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0)) != 0) failed = true;
    if (failed and !hint_failure_logged) {
        hint_failure_logged = true;
        log.warn("[expert-io] read hints declined (fd {d})\n", .{fd});
    }
}

pub fn openHinted(path: [:0]const u8, hints: ReadHints) !std.c.fd_t {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        var buf: [2 * std.fs.max_path_bytes + 128]u8 = undefined;
        log.err("{s}\n", .{openFailureLine(&buf, path, std.posix.errno(fd))});
        return error.FillOpenFailed;
    }
    applyReadHints(fd, hints);
    return fd;
}

/// The log line of a failed open: the path and errno, and the target when the path is a link to nothing (a pack copied
/// from another Mac whose shard links point into that Mac's folders).
pub fn openFailureLine(buf: []u8, path: [:0]const u8, e: std.posix.E) []const u8 {
    var target: [std.fs.max_path_bytes]u8 = undefined;
    const n = std.c.readlink(path.ptr, &target, target.len);
    if (n > 0 and e == .NOENT)
        return std.fmt.bufPrint(buf, "cannot open {s}: a link to {s}, which does not exist", .{ path, target[0..@intCast(n)] }) catch "cannot open a shard";
    return std.fmt.bufPrint(buf, "cannot open {s}: {s}", .{ path, @tagName(e) }) catch "cannot open a shard";
}

/// A trellis span's tile grid: the fill lands it in `layout.tileMajor` order instead of the file's.
pub const TileShape = struct { it: u32, ot: u32, n: u32 };

/// Strided intra-span slice for on-the-fly TP slicing (`outer` strips of `piece` bytes spaced by `stride` bytes).
pub const Strided = @import("sushi_exl3").pack.Strided;

pub const FillSpan = struct {
    file: u16,
    offset: u64,
    len: u64,
    dst: [*]u8,
    tile: ?TileShape = null,
    strided: ?Strided = null,
};

pub fn checkedStridedFileLen(len: u64, st: Strided) ?u64 {
    if (st.outer == 0) return null;
    const prod = std.math.mul(u64, st.outer, st.piece) catch return null;
    if (prod != len or (st.outer > 1 and st.stride < st.piece)) return null;
    const span_tail = std.math.mul(u64, @as(u64, st.outer) - 1, st.stride) catch return null;
    return std.math.add(u64, span_tail, st.piece) catch null;
}

pub fn checkedSpanFileLen(s: FillSpan) ?u64 {
    if (s.strided) |st| return checkedStridedFileLen(s.len, st);
    return s.len;
}

fn spanFileLen(s: FillSpan) u64 {
    return checkedSpanFileLen(s) orelse 0;
}

pub const ReadJob = struct {
    file: u16,
    offset: u64,
    len: u64,
    first: usize,
    count: usize,
    direct: bool = false,
};

pub const FailureReason = enum {
    read_failed,
    short_read,
    past_eof,
    bounce_unavailable,
};

pub const FillFailure = struct {
    span: usize,
    file: u16,
    offset: u64,
    len: u64,
    dst: [*]u8,
    reason: FailureReason,
};

pub fn failureError(reason: FailureReason) anyerror {
    return switch (reason) {
        .read_failed => error.FillReadFailed,
        .short_read => error.FillShortRead,
        .past_eof => error.FillSpanPastEof,
        .bounce_unavailable => error.FillBounceUnavailable,
    };
}

fn spanLess(_: void, a: FillSpan, b: FillSpan) bool {
    if (a.file != b.file) return a.file < b.file;
    return a.offset < b.offset;
}

fn onPages(s: FillSpan) bool {
    const page: u64 = @intCast(pageSize());
    return s.offset % page == 0 and s.len % page == 0 and @intFromPtr(s.dst) % page == 0;
}

pub fn coalesceSpans(allocator: std.mem.Allocator, spans: []const FillSpan, max_bytes: u64) ![]ReadJob {
    if (max_bytes == 0) return error.InvalidCoalesceBound;
    var jobs: std.ArrayList(ReadJob) = .empty;
    errdefer jobs.deinit(allocator);
    var i: usize = 0;
    while (i < spans.len) {
        const first = i;
        const file = spans[i].file;
        const offset = spans[i].offset;
        var len = checkedSpanFileLen(spans[i]) orelse return error.InvalidFillSpan;
        if (len == 0 or len > max_bytes) return error.InvalidFillSpan;
        i += 1;
        while (i < spans.len) : (i += 1) {
            const next = spans[i];
            if (next.len == 0) return error.InvalidFillSpan;
            const span_end = std.math.add(u64, offset, len) catch null;
            if (next.file != file or span_end == null or next.offset != span_end.?) break;
            if (next.tile != null or spans[first].tile != null or next.strided != null or spans[first].strided != null) break;
            // A page-aligned span whose neighbour in the file lands elsewhere reads alone, straight into its slot,
            // instead of inside a bounced run.
            const prev = spans[i - 1];
            if (next.dst != prev.dst + @as(usize, @intCast(prev.len)) and (onPages(prev) or onPages(next))) break;
            if (next.len > max_bytes - len) break;
            len += next.len;
        }
        try jobs.append(allocator, .{ .file = file, .offset = offset, .len = len, .first = first, .count = i - first });
    }
    return jobs.toOwnedSlice(allocator);
}

fn jobIsDirect(spans: []const FillSpan, job: ReadJob, page: u64) bool {
    var expect = spans[job.first].dst;
    var k: usize = 0;
    while (k < job.count) : (k += 1) {
        const s = spans[job.first + k];
        if (s.tile != null or s.strided != null) return false;
        if (s.dst != expect) return false;
        expect = s.dst + @as(usize, @intCast(s.len));
    }
    if (job.offset % page != 0) return false;
    if (job.len % page != 0) return false;
    if (@intFromPtr(spans[job.first].dst) % page != 0) return false;
    return true;
}

/// A read's latency in bytes the SSD could move meanwhile; without it a byte split piles a run of small reads onto
/// one worker.
pub const READ_COST_BYTES: u64 = 1 << 20;

pub fn partitionByMidpoint(allocator: std.mem.Allocator, jobs: []const ReadJob, workers: usize) ![]usize {
    if (workers == 0) return error.InvalidFillPool;
    const bounds = try allocator.alloc(usize, workers + 1);
    errdefer allocator.free(bounds);
    var total: u64 = 0;
    for (jobs) |j| total += j.len + READ_COST_BYTES;
    for (bounds) |*b| b.* = jobs.len;
    bounds[0] = 0;
    if (total == 0 or jobs.len == 0) {
        for (bounds) |*b| b.* = 0;
        return bounds;
    }
    var cursor: u64 = 0;
    var owner = try allocator.alloc(usize, jobs.len);
    defer allocator.free(owner);
    for (jobs, 0..) |j, i| {
        const mid = cursor + (j.len + READ_COST_BYTES) / 2;
        var w = @as(usize, @intCast(mid * @as(u64, workers) / total));
        if (w >= workers) w = workers - 1;
        owner[i] = w;
        cursor += j.len + READ_COST_BYTES;
    }
    var w: usize = 0;
    var i: usize = 0;
    while (w < workers) : (w += 1) {
        bounds[w] = i;
        while (i < jobs.len and owner[i] <= w) i += 1;
    }
    bounds[workers] = jobs.len;
    return bounds;
}

/// The merge bound a plan coalesces under: `max_bytes`, or the SSD governor's smaller expert cap while KV offload is
/// active (a merged multi-MiB expert read would stall a 16 KiB KV miss queued behind it, plan section 2.4.3). It never
/// drops below the largest lone span (clamped to `max_bytes`, so an oversize span still refuses exactly as before):
/// the cap only stops neighbours merging, a single read is never split.
fn effectiveCoalesceBound(spans: []const FillSpan, max_bytes: u64) u64 {
    const eff = ssd_io_governor.global().effectiveExpertCoalesceMax(max_bytes);
    if (eff >= max_bytes) return max_bytes;
    var largest: u64 = 0;
    for (spans) |s| largest = @max(largest, checkedSpanFileLen(s) orelse 0);
    return @min(max_bytes, @max(eff, largest));
}

var demand_split_bytes: std.atomic.Value(u64) = .init(0);

/// Experiment: the size a demand fill's lone plain reads are cut to (`0` = never cut). Set once at load by the arch that
/// reads the experiment switch; prefetch fills never read it.
pub fn setDemandSplitBytes(n: u64) void {
    demand_split_bytes.store(n, .monotonic);
}

pub fn demandSplitBytes() u64 {
    return demand_split_bytes.load(.monotonic);
}

const SplitPlan = struct { spans: []FillSpan, jobs: []ReadJob };

/// The pieces a job is cut into: one unless it is a lone plain span (no tile, no stride, no neighbour merged in) longer
/// than `split_bytes`. The pieces are one page-multiple length (the last is what remains) of at most `split_bytes`, so a
/// page-aligned read stays page-aligned piece by piece.
fn splitPieceLen(spans: []const FillSpan, job: ReadJob, split_bytes: u64, page: u64) u64 {
    if (split_bytes < page or job.count != 1 or job.len <= split_bytes) return job.len;
    const s = spans[job.first];
    if (s.tile != null or s.strided != null) return job.len;
    _ = std.math.add(u64, job.offset, job.len) catch return job.len;
    const n = std.math.divCeil(u64, job.len, split_bytes) catch return job.len;
    const even = std.math.divCeil(u64, job.len, n) catch return job.len;
    return @min(job.len, checkedRoundUp(even, page) catch return job.len);
}

/// Cuts each lone plain job longer than `split_bytes` into pieces (one span and one job each, in file order), so
/// `partitionByMidpoint` can hand them to different workers; every byte keeps its file offset and destination.
/// Null when nothing is cut (`split_bytes == 0` included): the caller keeps its spans and jobs.
fn splitLoneJobs(allocator: std.mem.Allocator, spans: []const FillSpan, jobs: []const ReadJob, split_bytes: u64) !?SplitPlan {
    if (split_bytes == 0) return null;
    const page: u64 = @intCast(pageSize());
    var extra: usize = 0;
    for (jobs) |j| {
        const piece = splitPieceLen(spans, j, split_bytes, page);
        if (piece < j.len) extra += @intCast(j.len / piece - @intFromBool(j.len % piece == 0));
    }
    if (extra == 0) return null;
    const out_spans = try allocator.alloc(FillSpan, spans.len + extra);
    errdefer allocator.free(out_spans);
    const out_jobs = try allocator.alloc(ReadJob, jobs.len + extra);
    errdefer allocator.free(out_jobs);
    var si: usize = 0;
    var ji: usize = 0;
    for (jobs) |j| {
        const piece = splitPieceLen(spans, j, split_bytes, page);
        if (piece >= j.len) {
            @memcpy(out_spans[si..][0..j.count], spans[j.first..][0..j.count]);
            out_jobs[ji] = j;
            out_jobs[ji].first = si;
            si += j.count;
            ji += 1;
            continue;
        }
        const s = spans[j.first];
        var done: u64 = 0;
        while (done < j.len) : (ji += 1) {
            const len = @min(piece, j.len - done);
            out_spans[si] = .{ .file = s.file, .offset = j.offset + done, .len = len, .dst = s.dst + @as(usize, @intCast(done)) };
            out_jobs[ji] = .{ .file = j.file, .offset = j.offset + done, .len = len, .first = si, .count = 1 };
            si += 1;
            done += len;
        }
    }
    std.debug.assert(si == out_spans.len and ji == out_jobs.len);
    return .{ .spans = out_spans, .jobs = out_jobs };
}

pub const FillPlan = struct {
    allocator: std.mem.Allocator,
    spans: []FillSpan,
    jobs: []ReadJob,
    bounds: []usize,
    layer: i32 = -1,

    pub fn init(
        allocator: std.mem.Allocator,
        spans_in: []const FillSpan,
        max_bytes: u64,
        workers: usize,
        force_bounce: bool,
    ) !FillPlan {
        return initSplit(allocator, spans_in, max_bytes, workers, force_bounce, 0);
    }

    /// `init` for a demand fill (a miss the forward waits on): its lone plain reads are cut by `demandSplitBytes()`.
    pub fn initDemand(
        allocator: std.mem.Allocator,
        spans_in: []const FillSpan,
        max_bytes: u64,
        workers: usize,
        force_bounce: bool,
    ) !FillPlan {
        return initSplit(allocator, spans_in, max_bytes, workers, force_bounce, demandSplitBytes());
    }

    /// `init` with each lone plain read longer than `split_bytes` cut into page-multiple pieces (see
    /// `splitLoneJobs`); `0` is `init`.
    pub fn initSplit(
        allocator: std.mem.Allocator,
        spans_in: []const FillSpan,
        max_bytes: u64,
        workers: usize,
        force_bounce: bool,
        split_bytes: u64,
    ) !FillPlan {
        var spans = try allocator.dupe(FillSpan, spans_in);
        errdefer allocator.free(spans);
        std.mem.sort(FillSpan, spans, {}, spanLess);
        var jobs = try coalesceSpans(allocator, spans, effectiveCoalesceBound(spans, max_bytes));
        errdefer allocator.free(jobs);
        if (try splitLoneJobs(allocator, spans, jobs, split_bytes)) |cut| {
            allocator.free(spans);
            allocator.free(jobs);
            spans = cut.spans;
            jobs = cut.jobs;
        }
        const page: u64 = @intCast(pageSize());
        for (jobs) |*j| j.direct = !force_bounce and jobIsDirect(spans, j.*, page);
        const bounds = try partitionByMidpoint(allocator, jobs, workers);
        return .{ .allocator = allocator, .spans = spans, .jobs = jobs, .bounds = bounds };
    }

    pub fn deinit(self: *FillPlan) void {
        self.allocator.free(self.spans);
        self.allocator.free(self.jobs);
        self.allocator.free(self.bounds);
        self.* = undefined;
    }
};

pub const FillStats = struct {
    bytes_read: u64 = 0,
    bytes_issued: u64 = 0,
    bytes_bounced: u64 = 0,
    /// Tile bytes `layout.tileMajor` moved on the CPU while landing them.
    bytes_reshuffled: u64 = 0,
    reads_direct: u64 = 0,
    reads_issued: u64 = 0,
    pread_ns: u64 = 0,
    max_worker_bytes: u64 = 0,
    min_worker_bytes: u64 = 0,
};

pub const FillPriority = enum {
    /// Foreground serving fill: announces P0 to `ssd_io_governor` so background prefetch and P2 flushes yield.
    serving,
    /// Background speculative prefetch fill: yields to active P0 serving reads and aborts promptly on cancel.
    prefetch,
};

/// Optional job-scoped lock-free cancel predicate polled by `.prefetch` workers before and during P0 yields.
/// Eliminates the lost-cancel race between enqueue/unlock and `FillPool.submit`.
pub const CancelWatch = struct {
    ptr: *const std.atomic.Value(u32),
    expected: u32,
};

pub const FillOptions = struct {
    workers: usize = 8,
    queue_capacity: usize = 1,
    bounce_cap: usize = 16 * 1024 * 1024,
    coalesce_max: u64 = 16 * 1024 * 1024,
    force_bounce: bool = false,
    priority: FillPriority = .serving,
};

const Worker = struct {
    end: usize = 0,
    pushed: usize = 0,
    taken: usize = 0,
    completed: usize = 0,
    bytes: u64 = 0,
    bounce: []align(align_bytes) u8 = &.{},
    /// Page-aligned window for `uncached_read` when a job's payload does not fit
    /// the bounce capacity with its alignment padding (see `runJob`).
    scratch: []align(align_bytes) u8 = &.{},
};

pub const FillPool = struct {
    allocator: std.mem.Allocator,
    opts: FillOptions,
    threads: []std.Thread,
    workers: []Worker,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    quit: bool = false,
    cancel: bool = false,
    cancel_flag: std.atomic.Value(bool) = .init(false),
    cancel_watch: ?CancelWatch = null,
    skipped_cancelled: bool = false,
    files: []const std.c.fd_t = &.{},
    plan: ?*const FillPlan = null,
    failure: ?FillFailure = null,
    accepted: u64 = 0,
    max_depth: usize = 0,
    stats_acc: FillStats = .{},
    batch_id: u64 = 0,
    dev_cache_fds: [32]std.c.fd_t = @splat(-1),
    dev_cache_buf: [32][32]u8 = undefined,
    dev_cache_len: [32]u8 = @splat(0),
    /// Test seam: runs on the worker after it takes job `index`, before it reads, so a test can hold a read open.
    job_hook: ?*const fn (*FillPool, usize) void = null,

    /// The coalesce window a plan for this pool's reads may use right now: `opts.coalesce_max`, clamped to the SSD
    /// governor's expert cap while KV offload is active (unchanged, 16 MiB by default, when it is not).
    pub fn effectiveCoalesceMax(self: *const FillPool) u64 {
        return ssd_io_governor.global().effectiveExpertCoalesceMax(self.opts.coalesce_max);
    }

    pub fn create(allocator: std.mem.Allocator, opts: FillOptions) !*FillPool {
        if (opts.workers == 0 or opts.workers > 64) return error.InvalidFillPool;
        if (opts.queue_capacity == 0) return error.InvalidFillPool;
        if (opts.bounce_cap == 0 or opts.coalesce_max == 0) return error.InvalidFillPool;
        const pool = try allocator.create(FillPool);
        errdefer allocator.destroy(pool);
        const threads = try allocator.alloc(std.Thread, opts.workers);
        errdefer allocator.free(threads);
        const workers = try allocator.alloc(Worker, opts.workers);
        errdefer allocator.free(workers);
        for (workers) |*w| w.* = .{};
        pool.* = .{ .allocator = allocator, .opts = opts, .threads = threads, .workers = workers };
        var started: usize = 0;
        errdefer pool.shutdown(started);
        for (threads, 0..) |*thread, i| {
            thread.* = try std.Thread.spawn(.{ .stack_size = 128 * 1024 }, workerMain, .{ pool, i });
            started += 1;
        }
        return pool;
    }

    fn shutdown(self: *FillPool, started: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.quit = true;
        self.cv.broadcast(io);
        self.mu.unlock(io);
        for (self.threads[0..started]) |thread| thread.join();
    }

    pub fn destroy(self: *FillPool) void {
        const allocator = self.allocator;
        self.shutdown(self.threads.len);
        for (self.workers) |w| {
            if (w.bounce.len != 0) allocator.free(w.bounce);
            if (w.scratch.len != 0) allocator.free(w.scratch);
        }
        allocator.free(self.workers);
        allocator.free(self.threads);
        allocator.destroy(self);
    }

    pub fn resetStats(self: *FillPool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.stats_acc = .{};
        for (self.workers) |*w| w.bytes = 0;
        self.mu.unlock(io);
    }

    pub fn stats(self: *FillPool) FillStats {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        var out = self.stats_acc;
        var max_b: u64 = 0;
        var min_b: u64 = std.math.maxInt(u64);
        for (self.workers) |w| {
            if (w.bytes > max_b) max_b = w.bytes;
            if (w.bytes < min_b) min_b = w.bytes;
        }
        out.max_worker_bytes = max_b;
        out.min_worker_bytes = if (min_b == std.math.maxInt(u64)) 0 else min_b;
        return out;
    }

    pub fn maxQueueDepth(self: *FillPool) usize {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.max_depth;
    }

    pub fn acceptedCount(self: *FillPool) u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.accepted;
    }

    pub fn firstFailure(self: *FillPool) ?FillFailure {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.failure;
    }

    pub fn requestCancel(self: *FillPool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.cancel_flag.store(true, .release);
        self.mu.lockUncancelable(io);
        self.cancel = true;
        self.cancel_flag.store(true, .release);
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    fn isCancelledWith(self: *const FillPool, watch: ?CancelWatch) bool {
        if (self.cancel_flag.load(.acquire)) return true;
        if (watch) |w| return w.ptr.load(.acquire) != w.expected;
        return false;
    }

    fn isCancelled(self: *const FillPool) bool {
        return self.isCancelledWith(self.cancel_watch);
    }

    /// Wakes `submitWithWatch`, `join`, and parked workers after an external `CancelWatch` atomic changes,
    /// without latching `self.cancel` (so a late wake can never poison a subsequent run).
    pub fn notifyCancelWatch(self: *FillPool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    pub fn submit(self: *FillPool, files: []const std.c.fd_t, plan: *const FillPlan) !void {
        return self.submitWithWatch(files, plan, null);
    }

    pub fn submitWithWatch(self: *FillPool, files: []const std.c.fd_t, plan: *const FillPlan, watch: ?CancelWatch) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.files = files;
        self.plan = plan;
        self.cancel = false;
        self.cancel_flag.store(false, .release);
        self.cancel_watch = watch;
        self.skipped_cancelled = false;
        self.failure = null;
        self.accepted = 0;
        self.max_depth = 0;
        if (timeline.enabled()) {
            self.batch_id = timeline.nextBatchId();
            const n_cache = @min(files.len, self.dev_cache_fds.len);
            for (0..n_cache) |fi| {
                if (self.dev_cache_fds[fi] != files[fi]) {
                    const lbl = timeline.fdDevLabel(files[fi], &self.dev_cache_buf[fi]);
                    self.dev_cache_fds[fi] = files[fi];
                    self.dev_cache_len[fi] = @intCast(lbl.len);
                }
            }
        } else {
            self.batch_id = 0;
        }
        for (self.workers, 0..) |*w, i| {
            w.end = plan.bounds[i + 1];
            w.pushed = plan.bounds[i];
            w.taken = plan.bounds[i];
            w.completed = plan.bounds[i];
        }
        self.cv.broadcast(io);
        while (!self.cancel) {
            if (self.isCancelled()) {
                self.cancel = true;
                self.cv.broadcast(io);
                break;
            }
            var remaining = false;
            var pushed_any = false;
            for (self.workers) |*w| {
                if (w.pushed >= w.end) continue;
                remaining = true;
                if (w.pushed - w.taken < self.opts.queue_capacity) {
                    w.pushed += 1;
                    pushed_any = true;
                    const depth = w.pushed - w.completed;
                    if (depth > self.max_depth) self.max_depth = depth;
                }
            }
            if (!remaining) break;
            if (pushed_any) {
                self.cv.broadcast(io);
            } else {
                self.cv.wait(io, &self.mu) catch {};
            }
        }
        self.mu.unlock(io);
    }

    pub fn join(self: *FillPool) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        while (true) {
            const cancelled_now = self.cancel or self.isCancelled();
            if (cancelled_now and !self.cancel) {
                self.cancel = true;
                self.cv.broadcast(io);
            }
            var done = true;
            for (self.workers) |w| {
                const wanted = if (cancelled_now) w.taken else w.pushed;
                if (w.completed < wanted) done = false;
            }
            if (done) break;
            self.cv.wait(io, &self.mu) catch {};
        }
        const failure = self.failure;
        var incomplete = false;
        for (self.workers) |w| {
            if (w.completed < w.end) incomplete = true;
        }
        const cancelled = self.cancel or self.isCancelled();
        const skipped = self.skipped_cancelled;
        self.cancel_watch = null;
        self.plan = null;
        self.mu.unlock(io);
        if (failure) |f| return failureError(f.reason);
        if (skipped or (cancelled and incomplete)) return error.FillCancelled;
    }

    pub fn run(self: *FillPool, files: []const std.c.fd_t, plan: *const FillPlan) !void {
        return self.runWithWatch(files, plan, null);
    }

    pub fn runWithWatch(self: *FillPool, files: []const std.c.fd_t, plan: *const FillPlan, watch: ?CancelWatch) !void {
        var submit_err: ?anyerror = null;
        self.submitWithWatch(files, plan, watch) catch |e| {
            submit_err = e;
        };
        var join_err: ?anyerror = null;
        self.join() catch |e| {
            join_err = e;
        };
        if (submit_err) |e| return e;
        if (join_err) |e| return e;
    }

    fn recordFailure(self: *FillPool, f: FillFailure) void {
        if (self.failure) |old| {
            if (old.span <= f.span) return;
        }
        self.failure = f;
    }

    fn scratchFor(self: *FillPool, worker: usize) ?[]align(align_bytes) u8 {
        const w = &self.workers[worker];
        if (w.scratch.len != 0) return w.scratch;
        const fresh = self.allocator.alignedAlloc(u8, .fromByteUnits(align_bytes), uncached_read.scratch_bytes) catch return null;
        w.scratch = fresh;
        return w.scratch;
    }

    fn bounceFor(self: *FillPool, worker: usize, len: usize) ?[]align(align_bytes) u8 {
        const w = &self.workers[worker];
        if (w.bounce.len >= len) return w.bounce;
        if (len > self.opts.bounce_cap) return null;
        const want_u64 = checkedPageRoundUp(len) catch return null;
        const want = std.math.cast(usize, want_u64) orelse return null;
        const fresh = self.allocator.alignedAlloc(u8, .fromByteUnits(align_bytes), want) catch return null;
        if (w.bounce.len != 0) self.allocator.free(w.bounce);
        w.bounce = fresh;
        return w.bounce;
    }

    const ReadResult = struct { done: usize, reason: ?FailureReason };

    fn preadInto(fd: std.c.fd_t, dst: []u8, offset: u64, required: usize) ReadResult {
        return preadIntoScratch(fd, dst, offset, required, &.{});
    }

    /// Like `preadInto`, but when `scratch` is usable and the read is not already
    /// page-aligned (offset AND buffer), routes through `uncached_read.readPartial`
    /// so an `F_NOCACHE` fd never sees an unaligned pread. Always preserves the
    /// exact delivered byte count on error and tolerates EOF past `required`.
    fn preadIntoScratch(fd: std.c.fd_t, dst: []u8, offset: u64, required: usize, scratch: []u8) ReadResult {
        const page = pageSize();
        const usable = scratch.len >= page and scratch.len % page == 0 and @intFromPtr(scratch.ptr) % page == 0;
        if (!usable or (offset % @as(u64, @intCast(page)) == 0 and @intFromPtr(dst.ptr) % page == 0)) {
            if (required > 0 and io_util.checkedOffT(offset, required) == null) {
                return .{ .done = 0, .reason = .read_failed };
            }
            var done: usize = 0;
            while (done < dst.len) {
                const off = io_util.checkedOffT(offset, done) orelse
                    return .{ .done = done, .reason = if (done < required) .read_failed else null };
                const req_len = @min(dst.len - done, uncached_read.max_pread_bytes);
                const got = std.c.pread(fd, dst[done..].ptr, req_len, off);
                if (got < 0) {
                    if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                    return .{ .done = done, .reason = if (done < required) .read_failed else null };
                }
                if (got == 0) return .{ .done = done, .reason = if (done < required) .past_eof else null };
                done += @intCast(got);
            }
            return .{ .done = done, .reason = null };
        }
        // Unaligned read through aligned scratch: only `required` payload bytes are
        // mandatory (trailing alignment padding in `dst[required..]` is never needed
        // when `uncached_read` already handles page-rounded syscalls internally).
        const target = dst[0..@min(dst.len, required)];
        if (target.len > 0 and io_util.checkedOffT(offset, target.len) == null) {
            return .{ .done = 0, .reason = .read_failed };
        }
        var done: usize = 0;
        uncached_read.readPartial(fd, target, offset, scratch, &done) catch |e| {
            const reason: FailureReason = if (e == error.FillShortRead) .past_eof else .read_failed;
            return .{ .done = done, .reason = if (done < required) reason else null };
        };
        return .{ .done = done, .reason = if (done < required) .past_eof else null };
    }

    fn runJob(self: *FillPool, worker: usize, files: []const std.c.fd_t, plan: *const FillPlan, index: usize, watch: ?CancelWatch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const is_prefetch = self.opts.priority == .prefetch;
        if (is_prefetch and self.isCancelledWith(watch)) {
            self.finishCancelled(worker);
            return;
        }
        const job = plan.jobs[index];
        const len: usize = @intCast(job.len);
        var head: usize = 0;
        var reshuffled: u64 = 0;
        var read_offset: u64 = job.offset;
        var target: []u8 = undefined;
        if (job.direct) {
            target = plan.spans[job.first].dst[0..len];
        } else {
            if (job.len > self.opts.bounce_cap) {
                self.finishFailed(worker, plan, job, .bounce_unavailable);
                return;
            }
            read_offset = pageRoundDown(job.offset);
            head = @intCast(job.offset - read_offset);
            const padded = std.math.add(u64, @as(u64, head), job.len) catch null;
            const want_u64 = if (padded) |p| checkedPageRoundUp(p) catch null else null;
            var want: usize = if (want_u64) |w| std.math.cast(usize, w) orelse std.math.maxInt(usize) else std.math.maxInt(usize);
            self.mu.lockUncancelable(io);
            var buf = self.bounceFor(worker, want);
            if (buf == null and want > self.opts.bounce_cap) {
                // Alignment padding pushed the window past the bounce cap: read
                // the exact payload through the aligned scratch instead (the
                // landing copy below still runs; `want` shrinks to the payload).
                read_offset = job.offset;
                head = 0;
                want = len;
                buf = self.bounceFor(worker, want);
            }
            self.mu.unlock(io);
            if (buf == null) {
                self.finishFailed(worker, plan, job, .bounce_unavailable);
                return;
            }
            target = buf.?[0..want];
        }
        const required = head + len;
        // Coordinate NVMe queue priority with `ssd_io_governor`: serving fills claim P0 so background prefetch
        // and P2 flushes yield; prefetch fills defer briefly while any P0 serving read is in flight and abort on cancel.
        const governor = ssd_io_governor.global();
        if (is_prefetch) {
            if (self.isCancelledWith(watch)) {
                self.finishCancelled(worker);
                return;
            }
            var waited_us: usize = 0;
            while (governor.inflight_p0.load(.acquire) > 0 and waited_us < 8000) : (waited_us += 100) {
                if (self.isCancelledWith(watch)) {
                    self.finishCancelled(worker);
                    return;
                }
                const req: std.c.timespec = .{ .sec = 0, .nsec = 100_000 };
                _ = std.c.nanosleep(&req, null);
            }
            if (self.isCancelledWith(watch)) {
                self.finishCancelled(worker);
                return;
            }
        }
        const tl_on = timeline.enabled();
        const tl_pread_t0 = if (tl_on) timeline.nowNs() else 0;
        const started = std.Io.Timestamp.now(io, .boot);
        if (!is_prefetch) governor.enterP0();
        governor.enterExpertRead();
        const page = pageSize();
        const aligned_window = read_offset % @as(u64, @intCast(page)) == 0 and @intFromPtr(target.ptr) % page == 0;
        const result = if (aligned_window) preadInto(files[job.file], target, read_offset, required) else blk: {
            self.mu.lockUncancelable(io);
            const scr = self.scratchFor(worker);
            self.mu.unlock(io);
            const sc: []u8 = if (scr) |b| b else &.{};
            break :blk preadIntoScratch(files[job.file], target, read_offset, required, sc);
        };
        governor.exitExpertRead();
        if (!is_prefetch) governor.exitP0();
        const elapsed: u64 = @intCast(@max(@as(i96, 0), started.untilNow(io, .boot).nanoseconds));
        const delivered: usize = if (result.done > head) result.done - head else 0;
        const tl_pread_end = if (tl_on) timeline.nowNs() else 0;
        if (tl_on) {
            const tl_dur = if (tl_pread_end > tl_pread_t0) tl_pread_end - tl_pread_t0 else elapsed;
            var local_dev_buf: [32]u8 = undefined;
            const dev_label: []const u8 = if (job.file < self.dev_cache_fds.len and self.dev_cache_fds[job.file] == files[job.file] and self.dev_cache_len[job.file] > 0)
                self.dev_cache_buf[job.file][0..self.dev_cache_len[job.file]]
            else
                timeline.fdDevLabel(files[job.file], &local_dev_buf);
            const tl_batch_id: ?u64 = if (self.batch_id != 0) self.batch_id else null;
            timeline.recordSsdPreadEx(worker, tl_pread_t0, tl_dur, plan.layer, delivered, job.direct, result.done, dev_label, tl_batch_id);
        }
        const tl_copy_t0 = tl_pread_end;
        if (!job.direct) {
            var reshuffle_ns: u64 = 0;
            var written: usize = 0;
            var k: usize = 0;
            while (k < job.count and written < delivered) : (k += 1) {
                const s1 = plan.spans[job.first + k];
                const sl: usize = @intCast(s1.len);
                const fl: usize = @intCast(spanFileLen(s1));
                if (s1.strided) |st| {
                    if (delivered - written >= fl) {
                        const src_base = target[head + written ..];
                        const p: usize = @intCast(st.piece);
                        const stride: usize = @intCast(st.stride);
                        for (0..st.outer) |o| {
                            io_util.fastCopy(s1.dst[o * p ..][0..p], src_base[o * stride ..][0..p]);
                        }
                        if (s1.tile) |tile| {
                            const bytes = 2 * @as(usize, tile.n);
                            io_util.fastCopy(target[head + written ..][0..sl], s1.dst[0..sl]);
                            const r_t0 = if (tl_on) timeline.nowNs() else 0;
                            layout.tileMajor(u8, s1.dst[0..sl], target[head + written ..][0..sl], tile.it, tile.ot, bytes);
                            if (tl_on) {
                                const r_end = timeline.nowNs();
                                if (r_end > r_t0) reshuffle_ns += r_end - r_t0;
                            }
                            reshuffled += sl;
                        }
                    }
                    written += fl;
                    continue;
                }
                const take = @min(sl, delivered - written);
                if (s1.tile) |tile| if (take == sl) {
                    const bytes = 2 * @as(usize, tile.n);
                    const r_t0 = if (tl_on) timeline.nowNs() else 0;
                    layout.tileMajor(u8, s1.dst[0..sl], target[head + written ..][0..sl], tile.it, tile.ot, bytes);
                    if (tl_on) {
                        const r_end = timeline.nowNs();
                        if (r_end > r_t0) reshuffle_ns += r_end - r_t0;
                    }
                    reshuffled += sl;
                    written += sl;
                    continue;
                };
                io_util.fastCopy(s1.dst[0..take], target[head + written .. head + written + take]);
                written += sl;
            }
            if (tl_on) {
                const copy_end = timeline.nowNs();
                if (copy_end > tl_copy_t0) timeline.recordBounceCopyEx(worker, tl_copy_t0, copy_end - tl_copy_t0, plan.layer, delivered, reshuffle_ns);
            }
        }
        self.mu.lockUncancelable(io);
        self.stats_acc.bytes_read += delivered;
        self.stats_acc.bytes_issued += result.done;
        self.stats_acc.bytes_bounced += if (job.direct) 0 else delivered;
        self.stats_acc.bytes_reshuffled += reshuffled;
        self.stats_acc.reads_direct += @intFromBool(job.direct);
        self.stats_acc.reads_issued += 1;
        self.stats_acc.pread_ns += elapsed;
        self.workers[worker].bytes += delivered;
        if (result.reason) |reason| {
            var acc: u64 = 0;
            var span_index = job.first;
            var k: usize = 0;
            while (k < job.count) : (k += 1) {
                const s1 = plan.spans[job.first + k];
                if (acc + s1.len > delivered) {
                    span_index = job.first + k;
                    break;
                }
                acc += s1.len;
            }
            self.recordFailure(.{
                .span = span_index,
                .file = job.file,
                .offset = plan.spans[span_index].offset,
                .len = plan.spans[span_index].len,
                .dst = plan.spans[span_index].dst,
                .reason = reason,
            });
        }
        self.workers[worker].completed += 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    fn finishCancelled(self: *FillPool, worker: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.cancel = true;
        self.cancel_flag.store(true, .release);
        self.skipped_cancelled = true;
        self.workers[worker].completed += 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    fn finishFailed(self: *FillPool, worker: usize, plan: *const FillPlan, job: ReadJob, reason: FailureReason) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.recordFailure(.{
            .span = job.first,
            .file = job.file,
            .offset = plan.spans[job.first].offset,
            .len = plan.spans[job.first].len,
            .dst = plan.spans[job.first].dst,
            .reason = reason,
        });
        self.workers[worker].completed += 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }

    fn workerMain(self: *FillPool, worker: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.mu.lockUncancelable(io);
            var index: usize = 0;
            while (true) {
                if (self.quit) {
                    self.mu.unlock(io);
                    return;
                }
                const w = &self.workers[worker];
                if (!self.cancel and w.taken < w.pushed) {
                    if (self.isCancelled()) {
                        self.cancel = true;
                        self.skipped_cancelled = true;
                        self.cv.broadcast(io);
                        continue;
                    }
                    index = w.taken;
                    w.taken += 1;
                    self.accepted += 1;
                    self.cv.broadcast(io);
                    break;
                }
                // Park under the lock; `submit` broadcasts after every push, so a
                // broadcast here only wakes idle siblings into broadcasting again.
                self.cv.wait(io, &self.mu) catch {};
            }
            const files = self.files;
            const plan = self.plan.?;
            const watch = self.cancel_watch;
            self.mu.unlock(io);
            if (self.job_hook) |hook| hook(self, index);
            self.runJob(worker, files, plan, index, watch);
        }
    }
};

pub const SlabState = enum {
    free,
    filling,
    ready,
    leased,
    readers_complete,
    reclaimable,
};

pub const Lease = struct {
    epoch: u64,
    id: u64,
};

/// Bytes mapped by live PageSlabs: sushi-owned memory MLX sees through no-copy imports (`/props` owned_bytes).
pub var slab_bytes: std.atomic.Value(u64) = .init(0);

/// Tracks only live owned `PageSlab`s whose initial `mlock` failed (empty on the happy path),
/// so `retryUnpinned` can re-pin them after transient load-time memory drops.
/// Uses `pthread_mutex_t` (not a busy-wait spinlock) so concurrent `PageSlab.destroy` sleeps
/// cleanly if `retryUnpinned` is mid-`mlock(2)`, and `retryUnpinned` releases the mutex between
/// slabs so concurrent create/destroy can interleave without starving.
var failed_pin_mu: std.c.pthread_mutex_t = .{};
var failed_pin_count: std.atomic.Value(usize) = .init(0);
var failed_pin_gen: std.atomic.Value(u64) = .init(0);
var failed_pin_slabs: std.ArrayList(*PageSlab) = .empty;

fn lockFailedPins() void {
    _ = std.c.pthread_mutex_lock(&failed_pin_mu);
}

fn unlockFailedPins() void {
    _ = std.c.pthread_mutex_unlock(&failed_pin_mu);
}

/// Retries `mlock` on any live owned `PageSlab` that failed to pin during load.
pub fn retryUnpinned() void {
    if (failed_pin_count.load(.acquire) == 0) return;
    const gen = failed_pin_gen.fetchAdd(1, .monotonic) + 1;
    while (true) {
        lockFailedPins();
        var pick: ?usize = null;
        for (failed_pin_slabs.items, 0..) |slab, idx| {
            if (slab.last_retry_gen < gen) {
                pick = idx;
                break;
            }
        }
        const idx = pick orelse {
            unlockFailedPins();
            return;
        };
        const slab = failed_pin_slabs.items[idx];
        slab.last_retry_gen = gen;
        if (wired_pin.retryPin(slab.bytes.ptr, slab.bytes.len, &slab.pin_state)) {
            _ = failed_pin_slabs.swapRemove(idx);
            _ = failed_pin_count.fetchSub(1, .acq_rel);
        }
        unlockFailedPins();
    }
}

pub const PageSlab = struct {
    allocator: std.mem.Allocator,
    bytes: []align(align_bytes) u8,
    owns_mapping: bool = true,
    pin_state: wired_pin.PinState = .none,
    last_retry_gen: u64 = 0,
    state: SlabState = .free,
    epoch: u64 = 0,
    next_id: u64 = 1,
    live: std.ArrayList(u64) = .empty,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,

    pub fn create(allocator: std.mem.Allocator, len: usize) !*PageSlab {
        if (len == 0) return error.SlabEmpty;
        const slab = try allocator.create(PageSlab);
        errdefer allocator.destroy(slab);
        const mapped_u64 = try checkedPageRoundUp(len);
        const mapped_len = std.math.cast(usize, mapped_u64) orelse return error.Overflow;
        const mapped = try std.posix.mmap(
            null,
            mapped_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        const pin_state = wired_pin.pin(mapped.ptr, mapped.len);
        slab.* = .{ .allocator = allocator, .bytes = @alignCast(mapped), .pin_state = pin_state };
        if (pin_state == .failed) {
            lockFailedPins();
            defer unlockFailedPins();
            if (failed_pin_slabs.append(std.heap.c_allocator, slab)) |_| {
                _ = failed_pin_count.fetchAdd(1, .acq_rel);
            } else |_| {}
        }
        _ = slab_bytes.fetchAdd(slab.bytes.len, .monotonic);
        return slab;
    }

    /// Wraps a caller-owned page-aligned slice without mmap/munmap or counting it in `slab_bytes`.
    pub fn createAliased(allocator: std.mem.Allocator, backing: []align(align_bytes) u8) !*PageSlab {
        if (backing.len == 0) return error.SlabEmpty;
        const slab = try allocator.create(PageSlab);
        slab.* = .{ .allocator = allocator, .bytes = backing, .owns_mapping = false };
        return slab;
    }

    pub fn destroy(self: *PageSlab) void {
        const allocator = self.allocator;
        fill_marks.remove(@intFromPtr(self.bytes.ptr));
        self.live.deinit(allocator);
        if (self.owns_mapping) {
            if (failed_pin_count.load(.acquire) > 0) {
                lockFailedPins();
                defer unlockFailedPins();
                for (failed_pin_slabs.items, 0..) |s, idx| {
                    if (s == self) {
                        _ = failed_pin_slabs.swapRemove(idx);
                        _ = failed_pin_count.fetchSub(1, .acq_rel);
                        break;
                    }
                }
            }
            wired_pin.unpin(self.bytes.ptr, self.bytes.len, &self.pin_state);
            _ = slab_bytes.fetchSub(self.bytes.len, .monotonic);
            std.posix.munmap(self.bytes);
        }
        allocator.destroy(self);
    }

    pub fn stateOf(self: *PageSlab) SlabState {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.state;
    }

    pub fn currentEpoch(self: *PageSlab) u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.epoch;
    }

    fn startFillLocked(self: *PageSlab) u64 {
        self.state = .filling;
        fill_marks.add(@intFromPtr(self.bytes.ptr), self.bytes.len);
        self.epoch += 1;
        return self.epoch;
    }

    pub fn tryBeginFill(self: *PageSlab) !u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (self.state) {
            .free, .reclaimable => return self.startFillLocked(),
            .filling => return error.SlabFilling,
            .ready, .readers_complete => return error.SlabPublished,
            .leased => return error.SlabLeased,
        }
    }

    /// The fill goes on but the slab as a whole is no longer marked: the caller marks the ranges still being written, so a
    /// pass may bind the rest.
    pub fn dropMark(self: *PageSlab) void {
        fill_marks.remove(@intFromPtr(self.bytes.ptr));
    }

    pub fn beginFillTimeout(self: *PageSlab, nanoseconds: u64) !u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        const deadline = std.Io.Timestamp.now(io, .awake);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (true) {
            switch (self.state) {
                .free, .reclaimable => return self.startFillLocked(),
                .filling => return error.SlabFilling,
                .ready, .readers_complete => return error.SlabPublished,
                .leased => {},
            }
            const spent: i96 = deadline.untilNow(io, .awake).nanoseconds;
            if (spent >= @as(i96, @intCast(nanoseconds))) return error.SlabRefillTimeout;
            const left: u64 = nanoseconds - @as(u64, @intCast(@max(@as(i96, 0), spent)));
            self.cv.waitTimeout(io, &self.mu, .{ .duration = .{
                .raw = .fromNanoseconds(@intCast(left)),
                .clock = .awake,
            } }) catch {};
        }
    }

    pub fn writable(self: *PageSlab) ![]u8 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (self.state) {
            .filling => return self.bytes,
            .free, .reclaimable => return error.SlabNotFilling,
            .ready, .leased, .readers_complete => return error.SlabPublished,
        }
    }

    pub fn publish(self: *PageSlab) !u64 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (self.state) {
            .filling => {
                self.state = .ready;
                fill_marks.remove(@intFromPtr(self.bytes.ptr));
                self.cv.broadcast(io);
                return self.epoch;
            },
            .free, .reclaimable => return error.SlabNotFilling,
            .ready, .leased, .readers_complete => return error.SlabPublished,
        }
    }

    pub fn lease(self: *PageSlab) !Lease {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (self.state) {
            .ready, .leased => {
                const id = self.next_id;
                try self.live.append(self.allocator, id);
                self.next_id += 1;
                self.state = .leased;
                return .{ .epoch = self.epoch, .id = id };
            },
            .free, .reclaimable => return error.SlabNotReady,
            .filling => return error.SlabFilling,
            .readers_complete => return error.SlabRetired,
        }
    }

    pub fn release(self: *PageSlab, held: Lease) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (held.epoch != self.epoch) return error.SlabEpochMismatch;
        switch (self.state) {
            .leased => {},
            .free, .filling, .ready, .readers_complete, .reclaimable => return error.SlabNotLeased,
        }
        for (self.live.items, 0..) |id, i| {
            if (id != held.id) continue;
            _ = self.live.swapRemove(i);
            if (self.live.items.len == 0) {
                self.state = .readers_complete;
                self.cv.broadcast(io);
            }
            return;
        }
        return error.SlabLeaseUnknown;
    }

    pub fn retire(self: *PageSlab) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        switch (self.state) {
            .ready, .readers_complete => {
                self.state = .reclaimable;
                self.cv.broadcast(io);
            },
            .reclaimable, .free => {},
            .filling => return error.SlabFilling,
            .leased => return error.SlabLeased,
        }
    }

    pub fn readerCount(self: *PageSlab) usize {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.live.items.len;
    }
};

pub const ImportPayload = struct {
    released: std.atomic.Value(u32) = .init(0),
    epoch: u64 = 0,
};

pub const ImportedOperand = struct {
    array: mlx.mlx_array,
    aliased: bool,
    data_ptr: ?*const anyopaque,
    host_ptr: *const anyopaque,
};

pub var aliased_imports: std.atomic.Value(u64) = .init(0);
pub var fallback_imports: std.atomic.Value(u64) = .init(0);

fn payloadRelease(raw: ?*anyopaque) callconv(.c) void {
    const payload: *ImportPayload = @ptrCast(@alignCast(raw orelse return));
    _ = payload.released.fetchAdd(1, .release);
}

fn dtypeBytes(dtype: mlx.mlx_dtype) !usize {
    return switch (dtype) {
        .uint8, .int8, .bool_ => 1,
        .bfloat16, .float16, .uint16, .int16 => 2,
        .float32, .uint32, .int32 => 4,
        .float64, .uint64, .int64 => 8,
        else => error.UnsupportedImportDtype,
    };
}

fn dataPointerOf(array: mlx.mlx_array, dtype: mlx.mlx_dtype) ?*const anyopaque {
    return switch (dtype) {
        .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(array)),
        .uint8 => @ptrCast(mlx.mlx_array_data_uint8(array)),
        .uint16 => @ptrCast(mlx.mlx_array_data_uint16(array)),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(array)),
        .uint32 => @ptrCast(mlx.mlx_array_data_uint32(array)),
        .float32 => @ptrCast(mlx.mlx_array_data_float32(array)),
        else => null,
    };
}

pub const ImportOptions = struct {
    copy: bool = false,
    /// The engine of our own wraps the bytes as its buffer, and MLX never sees them.
    engine: bool = false,
    /// Backing pages are already owned and accounted for under another Metal buffer (e.g. a `PageSlab.createAliased`
    /// slice of the static arena's tail); on the engine path, wraps via `wrapMappedAliased` so Metal double-counting is
    /// tracked separately.
    aliased: bool = false,
    /// Backing pages belong to a streaming `PageSlab` that may be asynchronously filled under `fill_marks`.
    fillable: bool = false,
};

pub fn importHostBytes(
    bytes: []u8,
    shape: []const c_int,
    dtype: mlx.mlx_dtype,
    payload: *ImportPayload,
    opts: ImportOptions,
) !ImportedOperand {
    if (shape.len == 0) return error.InvalidImportShape;
    var elements: usize = 1;
    for (shape) |d| {
        if (d <= 0) return error.InvalidImportShape;
        elements *= @intCast(d);
    }
    if (elements * try dtypeBytes(dtype) != bytes.len) return error.ImportShapeMismatch;
    if (opts.engine) {
        if (opts.copy) return error.ImportFailed;
        const array = if (opts.aliased)
            (if (opts.fillable)
                mlx.engine.wrapMappedAliasedFillable(bytes.ptr, shape, dtype, @ptrCast(payload), payloadRelease)
            else
                mlx.engine.wrapMappedAliased(bytes.ptr, shape, dtype, @ptrCast(payload), payloadRelease))
        else
            (if (opts.fillable)
                mlx.engine.wrapMappedFillable(bytes.ptr, shape, dtype, @ptrCast(payload), payloadRelease)
            else
                mlx.engine.wrapMapped(bytes.ptr, shape, dtype, @ptrCast(payload), payloadRelease));
        if (array.ctx == null) return error.ImportFailed;
        _ = aliased_imports.fetchAdd(1, .monotonic);
        return .{ .array = array, .aliased = true, .data_ptr = @ptrCast(bytes.ptr), .host_ptr = @ptrCast(bytes.ptr) };
    }
    const array = if (opts.copy)
        try mlx.newData(@ptrCast(bytes.ptr), shape, dtype)
    else
        mlx.mlx_array_new_data_managed_payload(
            @ptrCast(bytes.ptr),
            shape.ptr,
            @intCast(shape.len),
            dtype,
            @ptrCast(payload),
            payloadRelease,
        );
    if (array.ctx == null) return error.ImportFailed;
    errdefer _ = mlx.mlx_array_free(array);
    if (mlx.mlx_array_eval(array) != 0) return error.ImportFailed;
    const got = dataPointerOf(array, dtype);
    const aliased = !opts.copy and got != null and @intFromPtr(got.?) == @intFromPtr(bytes.ptr);
    if (aliased) {
        _ = aliased_imports.fetchAdd(1, .monotonic);
    } else {
        _ = fallback_imports.fetchAdd(1, .monotonic);
        if (opts.copy) payloadRelease(@ptrCast(payload));
    }
    return .{ .array = array, .aliased = aliased, .data_ptr = got, .host_ptr = @ptrCast(bytes.ptr) };
}

pub fn importSlab(
    slab: *PageSlab,
    shape: []const c_int,
    dtype: mlx.mlx_dtype,
    payload: *ImportPayload,
    opts: ImportOptions,
) !ImportedOperand {
    if (slab.stateOf() == .filling) return error.SlabFilling;
    var elements: usize = 1;
    for (shape) |d| {
        if (d <= 0) return error.InvalidImportShape;
        elements *= @intCast(d);
    }
    const needed = elements * try dtypeBytes(dtype);
    if (needed > slab.bytes.len) return error.ImportShapeMismatch;
    payload.epoch = slab.currentEpoch();
    var import_opts = opts;
    if (!slab.owns_mapping) import_opts.aliased = true;
    import_opts.fillable = true;
    return importHostBytes(slab.bytes[0..needed], shape, dtype, payload, import_opts);
}

const TestFile = struct {
    dir: std.testing.TmpDir,
    path: []u8,
    bytes: []u8,

    fn make(allocator: std.mem.Allocator, name: []const u8, len: usize, seed: u64) !TestFile {
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const bytes = try allocator.alloc(u8, len);
        errdefer allocator.free(bytes);
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().bytes(bytes);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = bytes });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_len = try tmp.dir.realPath(io, &buf);
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ buf[0..dir_len], name });
        return .{ .dir = tmp, .path = path, .bytes = bytes };
    }

    fn deinit(self: *TestFile, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.bytes);
        self.dir.cleanup();
    }

    fn open(self: *const TestFile, allocator: std.mem.Allocator) !std.c.fd_t {
        const z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{self.path}, 0);
        defer allocator.free(z);
        return openHinted(z, .{});
    }
};

fn alignedDest(allocator: std.mem.Allocator, len: usize) ![]align(align_bytes) u8 {
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(align_bytes), pageRoundUp(len));
    @memset(buf, 0);
    return buf;
}

test "a shard that cannot be opened is named, with the missing target of a dangling link" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.symLink(io, "/nonexistent-sushi-test/model-00047.safetensors", "engram.safetensors", .{});
    const link = try std.fmt.allocPrintSentinel(a, "{s}/engram.safetensors", .{root}, 0);
    defer a.free(link);
    try expectError(error.FillOpenFailed, openHinted(link, .{}));
    var buf: [2 * std.fs.max_path_bytes + 128]u8 = undefined;
    const dangling = openFailureLine(&buf, link, .NOENT);
    try std.testing.expect(std.mem.indexOf(u8, dangling, link) != null);
    try std.testing.expect(std.mem.indexOf(u8, dangling, "a link to /nonexistent-sushi-test/model-00047.safetensors, which does not exist") != null);
    const plain = try std.fmt.allocPrintSentinel(a, "{s}/absent.safetensors", .{root}, 0);
    defer a.free(plain);
    const missing = openFailureLine(&buf, plain, .NOENT);
    try std.testing.expect(std.mem.indexOf(u8, missing, plain) != null);
    try std.testing.expect(std.mem.indexOf(u8, missing, "NOENT") != null);
    try std.testing.expect(std.mem.indexOf(u8, missing, "a link") == null);
}

test "expert io fill reads identical bytes for aligned and unaligned spans" {
    const t = std.testing;
    const page = pageSize();
    var file = try TestFile.make(t.allocator, "blob.bin", page * 6 + 777, 0x51ee);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const aligned = try alignedDest(t.allocator, page * 2);
    defer t.allocator.free(aligned);
    const unaligned_buf = try t.allocator.alloc(u8, 4096 + 1000);
    defer t.allocator.free(unaligned_buf);
    @memset(unaligned_buf, 0);
    const unaligned = unaligned_buf[3..];

    const spans = [_]FillSpan{
        .{ .file = 0, .offset = @intCast(page), .len = @intCast(page * 2), .dst = aligned.ptr },
        .{ .file = 0, .offset = @intCast(page * 4 + 13), .len = 1000, .dst = unaligned.ptr },
    };
    var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 2, false);
    defer plan.deinit();
    const pool = try FillPool.create(t.allocator, .{ .workers = 2 });
    defer pool.destroy();
    try pool.run(&.{fd}, &plan);

    try t.expectEqualSlices(u8, file.bytes[page .. page * 3], aligned[0 .. page * 2]);
    try t.expectEqualSlices(u8, file.bytes[page * 4 + 13 .. page * 4 + 13 + 1000], unaligned[0..1000]);
}

test "expert io fill cuts a lone read into pieces and lands the same bytes" {
    const t = std.testing;
    const page = pageSize();
    var file = try TestFile.make(t.allocator, "cut.bin", page * 12 + 777, 0xc07);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const aligned = try alignedDest(t.allocator, page * 5);
    defer t.allocator.free(aligned);
    const odd_buf = try t.allocator.alloc(u8, page * 2 + 100);
    defer t.allocator.free(odd_buf);
    @memset(odd_buf, 0);
    const odd = odd_buf[5..][0 .. page * 2 + 11];
    var left: [128]u8 = @splat(0);
    var right: [128]u8 = @splat(0);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = @intCast(page), .len = @intCast(page * 5), .dst = aligned.ptr },
        .{ .file = 0, .offset = @intCast(page * 6 + 13), .len = @intCast(page * 2 + 11), .dst = odd.ptr },
        .{ .file = 0, .offset = @intCast(page * 10 + 64), .len = 128, .dst = &left },
        .{ .file = 0, .offset = @intCast(page * 10 + 192), .len = 128, .dst = &right },
    };
    var whole = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 3, false);
    defer whole.deinit();
    var cut = try FillPlan.initSplit(t.allocator, &spans, 64 * 1024 * 1024, 3, false, page * 2);
    defer cut.deinit();
    // 5 pages -> 2 + 2 + 1; 2 pages + 11 bytes -> 2 pages + 11 bytes; the coalesced pair is left whole.
    try t.expectEqual(@as(usize, 3), whole.jobs.len);
    try t.expectEqual(@as(usize, 6), cut.jobs.len);
    var cut_bytes: u64 = 0;
    for (cut.jobs) |j| cut_bytes += j.len;
    try t.expectEqual(@as(u64, page * 7 + 11 + 256), cut_bytes);
    const pool = try FillPool.create(t.allocator, .{ .workers = 3 });
    defer pool.destroy();
    try pool.run(&.{fd}, &cut);

    try t.expectEqualSlices(u8, file.bytes[page .. page * 6], aligned[0 .. page * 5]);
    try t.expectEqualSlices(u8, file.bytes[page * 6 + 13 ..][0 .. page * 2 + 11], odd);
    try t.expectEqualSlices(u8, file.bytes[page * 10 + 64 ..][0..128], &left);
    try t.expectEqualSlices(u8, file.bytes[page * 10 + 192 ..][0..128], &right);
}

test "expert io fill coalesces only adjacent spans up to the bound" {
    const t = std.testing;
    var sink: [1]u8 = undefined;
    const input = [_]FillSpan{
        .{ .file = 0, .offset = 0, .len = 8, .dst = &sink },
        .{ .file = 0, .offset = 8, .len = 8, .dst = &sink },
        .{ .file = 0, .offset = 16, .len = 8, .dst = &sink },
        .{ .file = 1, .offset = 24, .len = 8, .dst = &sink },
    };
    const jobs = try coalesceSpans(t.allocator, &input, 16);
    defer t.allocator.free(jobs);
    try t.expectEqual(@as(usize, 3), jobs.len);
    try t.expectEqual(@as(u64, 16), jobs[0].len);
    try t.expectEqual(@as(usize, 2), jobs[0].count);
    try t.expectEqual(@as(u64, 16), jobs[1].offset);
    try t.expectEqual(@as(usize, 1), jobs[1].count);
    try t.expectEqual(@as(u16, 1), jobs[2].file);
}

test "expert io fill scatters one coalesced read into disjoint destinations" {
    const t = std.testing;
    var file = try TestFile.make(t.allocator, "pair.bin", 4096, 0x1234);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    var left: [128]u8 = @splat(0);
    var right: [128]u8 = @splat(0);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = 512, .len = 128, .dst = &left },
        .{ .file = 0, .offset = 640, .len = 128, .dst = &right },
    };
    var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 1, false);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 1), plan.jobs.len);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    try pool.run(&.{fd}, &plan);
    try t.expectEqualSlices(u8, file.bytes[512..640], &left);
    try t.expectEqualSlices(u8, file.bytes[640..768], &right);
}

test "expert io fill lands a tile span in tile-major order and leaves its neighbour as read" {
    const t = std.testing;
    var file = try TestFile.make(t.allocator, "tiles.bin", 4096, 0x77);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const it = 3;
    const ot = 4;
    const n = 2;
    var tiled: [it * ot * n * 2]u8 = @splat(0);
    var plain: [16]u8 = @splat(0);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = 515, .len = tiled.len, .dst = &tiled, .tile = .{ .it = it, .ot = ot, .n = n } },
        .{ .file = 0, .offset = 515 + tiled.len, .len = plain.len, .dst = &plain },
    };
    var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 1, false);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 2), plan.jobs.len);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    try pool.run(&.{fd}, &plan);

    var want: [tiled.len]u8 = undefined;
    layout.tileMajor(u8, &want, file.bytes[515..][0..tiled.len], it, ot, n * 2);
    try t.expectEqualSlices(u8, &want, &tiled);
    try t.expectEqualSlices(u8, file.bytes[515 + tiled.len ..][0..plain.len], &plain);
}

test "expert io fill plan keeps a layer's tail scale reads off its last big read's worker" {
    const t = std.testing;
    // Three big reads first in the file, six small ones last, each landing in its own destination.
    var dst: [9 * 4096]u8 align(align_bytes) = undefined;
    var spans: [9]FillSpan = undefined;
    for (&spans, 0..) |*s, i| s.* = .{ .file = 0, .offset = i * (4 << 20), .len = if (i < 3) 2211840 else 10240, .dst = dst[i * 4096 ..].ptr };
    var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 4, false);
    defer plan.deinit();
    var w: usize = 0;
    while (!(plan.bounds[w] <= 2 and 2 < plan.bounds[w + 1])) w += 1;
    try t.expect(plan.bounds[w + 1] - 3 <= 2);
}

test "expert io fill counts the tile bytes it reshuffles, and a page-aligned span with no tile reads direct" {
    const t = std.testing;
    const page = pageSize();
    var file = try TestFile.make(t.allocator, "tm.bin", page * 4, 0x31);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();

    const it = 2;
    const ot = 4;
    const n = 4;
    const bytes = it * ot * n * 2;
    const dst = try alignedDest(t.allocator, page);
    defer t.allocator.free(dst);
    {
        const spans = [_]FillSpan{.{ .file = 0, .offset = 0, .len = bytes, .dst = dst.ptr, .tile = .{ .it = it, .ot = ot, .n = n } }};
        var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 1, false);
        defer plan.deinit();
        try pool.run(&.{fd}, &plan);
        try t.expectEqual(@as(u64, bytes), pool.stats().bytes_reshuffled);
    }
    pool.resetStats();
    {
        const spans = [_]FillSpan{.{ .file = 0, .offset = page, .len = page, .dst = dst.ptr }};
        var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 1, false);
        defer plan.deinit();
        try pool.run(&.{fd}, &plan);
        const st = pool.stats();
        try t.expectEqual(@as(u64, 0), st.bytes_reshuffled);
        try t.expectEqual(@as(u64, 0), st.bytes_bounced);
        try t.expectEqual(@as(u64, page), st.bytes_read);
        try t.expectEqualSlices(u8, file.bytes[page..][0..page], dst[0..page]);
    }
}

test "expert io fill attributes a span past eof while other spans complete" {
    const t = std.testing;
    var file = try TestFile.make(t.allocator, "short.bin", 8192, 0xabc);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    var good: [256]u8 = @splat(0);
    var bad: [256]u8 = @splat(0);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = 0, .len = 256, .dst = &good },
        .{ .file = 0, .offset = 8000, .len = 256, .dst = &bad },
    };
    var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 2, false);
    defer plan.deinit();
    const pool = try FillPool.create(t.allocator, .{ .workers = 2 });
    defer pool.destroy();
    try expectError(error.FillSpanPastEof, pool.run(&.{fd}, &plan));
    const failure = pool.firstFailure().?;
    try t.expectEqual(@as(u64, 8000), failure.offset);
    try t.expectEqual(@as(*u8, &bad[0]), @as(*u8, @ptrCast(failure.dst)));
    try t.expectEqualSlices(u8, file.bytes[0..256], &good);
}

test "expert io unaligned coalesced payload fits at the bounce capacity" {
    const t = std.testing;
    const cap = pageSize();
    var file = try TestFile.make(t.allocator, "boundary.bin", cap * 2, 0x941);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);
    const left = try t.allocator.alloc(u8, cap / 2);
    defer t.allocator.free(left);
    const right = try t.allocator.alloc(u8, cap / 2);
    defer t.allocator.free(right);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = 17, .len = cap / 2, .dst = left.ptr },
        .{ .file = 0, .offset = 17 + cap / 2, .len = cap / 2, .dst = right.ptr },
    };
    var plan = try FillPlan.init(t.allocator, &spans, cap, 1, false);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 1), plan.jobs.len);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .bounce_cap = cap });
    defer pool.destroy();
    try pool.run(&.{fd}, &plan);
    try t.expectEqualSlices(u8, file.bytes[17..][0 .. cap / 2], left);
    try t.expectEqualSlices(u8, file.bytes[17 + cap / 2 ..][0 .. cap / 2], right);
    try t.expect(pool.workers[0].bounce.len <= cap);
}

const Canceller = struct {
    pool: *FillPool,
    fn main(self: *Canceller) void {
        var spins: usize = 0;
        while (self.pool.acceptedCount() == 0 and spins < 100_000_000) : (spins += 1) std.atomic.spinLoopHint();
        self.pool.requestCancel();
    }
};

/// Holds job 0's read open until `done` is true, bounded at one second.
fn holdFirstJobUntil(pool: *FillPool, index: usize, done: *const fn (*FillPool) bool) void {
    if (index != 0) return;
    for (0..1000) |_| {
        if (done(pool)) return;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .real) catch {};
    }
}

fn cancelRequested(pool: *FillPool) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    pool.mu.lockUncancelable(io);
    defer pool.mu.unlock(io);
    return pool.cancel;
}

fn queuedAhead(pool: *FillPool) bool {
    return pool.maxQueueDepth() == 2;
}

fn holdUntilCancelled(pool: *FillPool, index: usize) void {
    holdFirstJobUntil(pool, index, cancelRequested);
}

fn holdUntilQueuedAhead(pool: *FillPool, index: usize) void {
    holdFirstJobUntil(pool, index, queuedAhead);
}

test "expert io fill cancel drains accepted work and reports" {
    const t = std.testing;
    const chunk: usize = 1024 * 1024;
    var file = try TestFile.make(t.allocator, "big.bin", chunk * 4, 0x777);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const dst = try alignedDest(t.allocator, chunk * 4);
    defer t.allocator.free(dst);
    var spans: [4]FillSpan = undefined;
    for (&spans, 0..) |*s, i| {
        s.* = .{ .file = 0, .offset = @intCast(i * chunk), .len = @intCast(chunk), .dst = dst.ptr + i * chunk };
    }
    var plan = try FillPlan.init(t.allocator, &spans, @intCast(chunk), 1, false);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 4), plan.jobs.len);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 1 });
    defer pool.destroy();
    pool.job_hook = holdUntilCancelled;
    var canceller = Canceller{ .pool = pool };
    const thread = try std.Thread.spawn(.{}, Canceller.main, .{&canceller});
    const outcome = pool.run(&.{fd}, &plan);
    thread.join();
    try expectError(error.FillCancelled, outcome);
    try t.expectEqualSlices(u8, file.bytes[0..chunk], dst[0..chunk]);
    try t.expectEqual(@as(u64, chunk), pool.stats().bytes_read);
}

test "expert io fill keeps a worker fed while it is reading" {
    const t = std.testing;
    const chunk: usize = 1024 * 1024;
    var file = try TestFile.make(t.allocator, "fed.bin", chunk * 2, 0x5eed);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const dst = try alignedDest(t.allocator, chunk * 2);
    defer t.allocator.free(dst);
    const spans = [_]FillSpan{
        .{ .file = 0, .offset = 0, .len = @intCast(chunk), .dst = dst.ptr },
        .{ .file = 0, .offset = @intCast(chunk), .len = @intCast(chunk), .dst = dst.ptr + chunk },
    };
    var plan = try FillPlan.init(t.allocator, &spans, @intCast(chunk), 1, false);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 2), plan.jobs.len);
    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 1 });
    defer pool.destroy();
    // The first read is held open until the second job is queued, so a pool that never queues ahead fails.
    pool.job_hook = holdUntilQueuedAhead;
    try pool.run(&.{fd}, &plan);
    try t.expectEqualSlices(u8, file.bytes, dst[0 .. chunk * 2]);
    try t.expectEqual(@as(usize, 2), pool.maxQueueDepth());
}

pub const Dtype = enum { bf16, f16, u8, u16, u32, f32, f8e4m3, other };

pub fn dtypeFromWire(w: safetensors.WireDtype) Dtype {
    return switch (w) {
        .bf16 => .bf16,
        .f16 => .f16,
        .u16 => .u16,
        .u8, .i8, .f8_e8m0 => .u8,
        .u32 => .u32,
        .f32 => .f32,
        .f8_e4m3 => .f8e4m3,
        else => .other,
    };
}

pub const TensorRegion = struct {
    data_offset: u64,
    tensor_offset: u64,
    tensor_bytes: u64,
    shape: [5]u64,
    rank: u8,
    dtype: Dtype,
};

pub fn tensorRegionFromEntry(shard: *const catalog_mod.ShardMeta, entry: *const catalog_mod.TensorEntry) !TensorRegion {
    if (entry.ndim < 2 or entry.ndim > 5) return error.InvalidSafetensorsTensor;
    var dims: [5]u64 = .{ 0, 0, 0, 0, 0 };
    for (0..entry.ndim) |i| {
        if (entry.shape[i] == 0) return error.InvalidSafetensorsTensor;
        dims[i] = entry.shape[i];
    }
    return .{
        .data_offset = shard.data_start,
        .tensor_offset = entry.rel_offset,
        .tensor_bytes = entry.nbytes,
        .shape = dims,
        .rank = entry.ndim,
        .dtype = dtypeFromWire(entry.wire_dtype),
    };
}

pub const readExact = io_util.readExact;

/// A shard's parsed safetensors header; tensor payloads start at `data_start`.
/// Framing and bounds validation delegate to `safetensors.readHeaderJsonFd`.
pub const SafetensorsHeader = struct {
    parsed: std.json.Parsed(std.json.Value),
    data_start: u64,

    pub fn read(allocator: std.mem.Allocator, fd: std.c.fd_t) !SafetensorsHeader {
        const raw = safetensors.readHeaderJsonFd(allocator, fd) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.FillReadFailed => error.FillReadFailed,
            error.SafetensorsUnexpectedEof => error.FillShortRead,
            else => error.InvalidSafetensorsHeader,
        };
        defer allocator.free(raw.bytes);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw.bytes, .{ .allocate = .alloc_always }) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidSafetensorsHeader;
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;
        return .{ .parsed = parsed, .data_start = raw.data_start };
    }

    pub fn deinit(self: *SafetensorsHeader) void {
        self.parsed.deinit();
    }
};

/// The string a shard's `__metadata__` holds under `key` (the empty string for a value that is not one), or null.
pub fn metadataString(header: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const meta = header.get("__metadata__") orelse return null;
    if (meta != .object) return null;
    const v = meta.object.get(key) orelse return null;
    return if (v == .string) v.string else "";
}

/// Optional post-read validation executed inside `IoPool` workers while freshly read bytes are hot in L1/L2.
pub const ReadValidate = enum(u8) {
    none = 0,
    fp8_codes,
    fp8_scales,
};

/// Validates raw FP8 E4M3FN weight code bytes, rejecting any NaN code (`0x7f` / `0xff`),
/// using 32-byte SIMD (`@Vector(32, u8)`) with an exact scalar tail.
pub fn validateFp8Codes(codes: []const u8) error{InvalidFp8Value}!void {
    const V = @Vector(32, u8);
    const mask: V = @splat(0x7f);
    var i: usize = 0;
    while (i + 32 <= codes.len) : (i += 32) {
        const v: V = codes[i..][0..32].*;
        if (@reduce(.Or, (v & mask) == mask)) return error.InvalidFp8Value;
    }
    for (codes[i..]) |code| {
        if (code & 0x7f == 0x7f) return error.InvalidFp8Value;
    }
}

/// Validates little-endian f32 FP8 block scales (`|scale| * 448.0 <= bf16_max` and finite),
/// using 8-lane f32 SIMD (`@Vector(8, f32)`) on little-endian targets with an exact scalar tail.
pub fn validateFp8Scales(scales: []const u8) error{ SafetensorsPayloadMismatch, InvalidFp8Scale }!void {
    if (scales.len % 4 != 0) return error.SafetensorsPayloadMismatch;
    const bf16_max: f32 = @bitCast(@as(u32, 0x7f7f0000));
    const F8 = @Vector(8, f32);
    const U32x8 = @Vector(8, u32);
    const max_v: F8 = @splat(bf16_max);
    const mul_v: F8 = @splat(448.0);
    const abs_mask: U32x8 = @splat(0x7fff_ffff);
    var i: usize = 0;
    if (comptime @import("builtin").cpu.arch.endian() == .little) {
        while (i + 32 <= scales.len) : (i += 32) {
            const words: U32x8 = @bitCast(scales[i..][0..32].*);
            const abs_f: F8 = @bitCast(words & abs_mask);
            if (!@reduce(.And, abs_f * mul_v <= max_v)) return error.InvalidFp8Scale;
        }
    }
    while (i < scales.len) : (i += 4) {
        const scale: f32 = @bitCast(std.mem.readInt(u32, scales[i..][0..4], .little));
        if (!std.math.isFinite(scale) or @abs(scale) * 448.0 > bf16_max) return error.InvalidFp8Scale;
    }
}

/// One contiguous or strided positioned read target for `IoPool` and `preadBatch`.
pub const BatchRead = struct {
    fd: std.c.fd_t,
    offset: u64,
    dst: []u8,
    validate: ReadValidate = .none,
    /// When `outer > 1`, reads `outer` rows of `piece_bytes` spaced by `run_bytes` starting at
    /// `offset` into contiguous `dst[0 .. outer * piece_bytes]`, coalescing small strided reads
    /// into 2 MiB bounce chunks to avoid per-row `F_NOCACHE` `pread` syscalls.
    outer: usize = 1,
    run_bytes: u64 = 0,
    piece_bytes: usize = 0,
};
pub const ReadOp = BatchRead;

fn readOpLess(_: void, a: ReadOp, b: ReadOp) bool {
    if (a.fd != b.fd) return a.fd < b.fd;
    return a.offset < b.offset;
}

/// Persistent worker pool for sequential offset-sorted, page-aligned `F_NOCACHE` reads.
/// Sorts jobs by `(fd, offset)` for NVMe throughput, splits reads larger than `chunk_bytes` so huge
/// tensors parallelize across workers, coalesces small strided TP reads into 2 MiB bounce chunks,
/// optionally runs SIMD FP8 validation inside workers while bytes are hot in L1/L2, and reuses
/// persistent helper threads across repeated batches.
/// Must not move in memory once `readBatch` / `readOne` has been called; call `deinit` to join workers.
pub const IoPool = struct {
    pub const default_chunk: usize = 16 << 20;
    pub const strided_bounce_bytes: usize = 2 << 20;
    pub const default_workers: usize = 8;
    pub const max_workers: usize = 8;

    // Dedicated cache line for the contended work-stealing cursor (`fetchAdd` across all workers).
    next: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),

    // Synchronization, read-mostly dispatch state, and lifecycle fields on separate cache lines.
    mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    cv: std.Io.Condition = .init,
    allocator: std.mem.Allocator,
    max_threads: usize,
    chunk_bytes: usize,
    threads: [max_workers - 1]std.Thread = undefined,
    spawned: usize = 0,
    quit: bool = false,

    generation: u64 = 0,
    active_helpers: usize = 0,
    done_helpers: usize = 0,
    items: []const ReadOp = &.{},
    bounce_pool: []u8 = &.{},
    bounce_stride: usize = 0,
    failed: std.atomic.Value(bool) = .init(false),
    err: anyerror = error.FillReadFailed,

    chunks: std.ArrayList(ReadOp) = .empty,
    scratch: []align(align_bytes) u8 = &.{},

    pub fn init(allocator: std.mem.Allocator, workers_in: usize) IoPool {
        return initWithChunk(allocator, workers_in, default_chunk);
    }

    pub fn initWithChunk(allocator: std.mem.Allocator, workers_in: usize, chunk_bytes_in: usize) IoPool {
        const clamped = std.math.clamp(workers_in, 1, max_workers);
        return .{
            .allocator = allocator,
            .max_threads = clamped - 1,
            .chunk_bytes = @max(chunk_bytes_in, 1),
        };
    }

    pub fn deinit(self: *IoPool) void {
        if (self.spawned > 0) {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            self.quit = true;
            self.cv.broadcast(io);
            self.mu.unlock(io);
            for (self.threads[0..self.spawned]) |th| th.join();
            self.spawned = 0;
        }
        self.chunks.deinit(self.allocator);
        self.allocator.free(self.scratch);
    }

    /// Reads `dst.len` bytes from `fd` at `offset`, splitting huge reads across workers.
    pub fn readOne(self: *IoPool, fd: std.c.fd_t, dst: []u8, offset: u64) !void {
        if (dst.len == 0) return;
        return self.readBatch(&.{.{ .fd = fd, .offset = offset, .dst = dst }});
    }

    fn appendContiguousChunks(self: *IoPool, fd: std.c.fd_t, offset: u64, dst: []u8, validate: ReadValidate) !void {
        if (dst.len == 0) return;
        _ = io_util.checkedOffT(offset, dst.len) orelse return error.FillReadFailed;
        const max_chunk_u64 = ssd_io_governor.global().effectiveExpertCoalesceMax(self.chunk_bytes);
        const max_chunk: usize = @max(@as(usize, 1), @as(usize, @intCast(@min(max_chunk_u64, @as(u64, std.math.maxInt(usize))))));
        const step: usize = if (validate == .fp8_scales)
            (if (max_chunk >= 4) max_chunk & ~@as(usize, 3) else 4)
        else
            max_chunk;
        var pos: usize = 0;
        while (pos < dst.len) {
            const take = @min(dst.len - pos, step);
            try self.chunks.append(self.allocator, .{
                .fd = fd,
                .offset = offset + pos,
                .dst = dst[pos .. pos + take],
                .validate = validate,
            });
            pos += take;
        }
    }

    fn executeReadOp(item: ReadOp, bounce: []u8, scratch: []u8) !void {
        if (item.outer <= 1) {
            try uncached_read.read(item.fd, item.dst, item.offset, scratch);
        } else {
            const stride: usize = @intCast(item.run_bytes);
            const piece = item.piece_bytes;
            const span = (item.outer - 1) * stride + piece;
            try uncached_read.read(item.fd, bounce[0..span], item.offset, scratch);
            for (0..item.outer) |k| {
                io_util.fastCopy(item.dst[k * piece ..][0..piece], bounce[k * stride ..][0..piece]);
            }
        }
        switch (item.validate) {
            .none => {},
            .fp8_codes => try validateFp8Codes(item.dst),
            .fp8_scales => try validateFp8Scales(item.dst),
        }
    }

    /// Validates all `(offset, dst.len)` via `io_util.checkedOffT`, splits reads > `chunk_bytes`,
    /// coalesces small strided reads into 2 MiB bounce chunks, sorts all chunks by `(fd, offset)`,
    /// and reads aligned windows across persistent workers (with optional in-worker SIMD FP8 validation).
    pub fn readBatch(self: *IoPool, reads: []const ReadOp) !void {
        if (reads.len == 0) return;
        self.chunks.clearRetainingCapacity();
        try self.chunks.ensureTotalCapacity(self.allocator, reads.len);
        var max_span: usize = 0;
        for (reads) |r| {
            if (r.validate == .fp8_scales and r.dst.len % 4 != 0) return error.SafetensorsPayloadMismatch;
            if (r.outer == 0) {
                if (r.dst.len != 0) return error.FillReadFailed;
                continue;
            }
            if (r.outer == 1) {
                try self.appendContiguousChunks(r.fd, r.offset, r.dst, r.validate);
                continue;
            }
            if (r.piece_bytes == 0) {
                if (r.dst.len != 0) return error.FillReadFailed;
                continue;
            }
            if (r.validate == .fp8_scales and r.piece_bytes % 4 != 0) return error.SafetensorsPayloadMismatch;
            if (r.run_bytes < r.piece_bytes) return error.FillReadFailed;
            const expected_dst = std.math.mul(usize, r.outer, r.piece_bytes) catch return error.FillReadFailed;
            if (r.dst.len != expected_dst) return error.FillReadFailed;
            const last_row_off = std.math.mul(u64, @as(u64, r.outer - 1), r.run_bytes) catch return error.FillReadFailed;
            const total_span = std.math.add(u64, last_row_off, @as(u64, r.piece_bytes)) catch return error.FillReadFailed;
            _ = io_util.checkedOffT(r.offset, total_span) orelse return error.FillReadFailed;

            if (r.run_bytes == r.piece_bytes) {
                try self.appendContiguousChunks(r.fd, r.offset, r.dst, r.validate);
                continue;
            }

            const can_coalesce = r.run_bytes <= strided_bounce_bytes and
                r.piece_bytes <= strided_bounce_bytes - r.run_bytes and
                r.piece_bytes < (256 << 10) and
                (r.piece_bytes < (16 << 10) or r.run_bytes <= @as(u64, r.piece_bytes) * 16);
            if (can_coalesce) {
                const rows_per_chunk: usize = @intCast(((strided_bounce_bytes - r.piece_bytes) / r.run_bytes) + 1);
                var row0: usize = 0;
                while (row0 < r.outer) {
                    const count = @min(r.outer - row0, rows_per_chunk);
                    const row_off = r.offset + @as(u64, row0) * r.run_bytes;
                    const row_dst = r.dst[row0 * r.piece_bytes ..][0 .. count * r.piece_bytes];
                    if (count == 1) {
                        try self.chunks.append(self.allocator, .{
                            .fd = r.fd,
                            .offset = row_off,
                            .dst = row_dst,
                            .validate = r.validate,
                        });
                    } else {
                        const span: usize = @intCast(@as(u64, count - 1) * r.run_bytes + @as(u64, r.piece_bytes));
                        max_span = @max(max_span, span);
                        try self.chunks.append(self.allocator, .{
                            .fd = r.fd,
                            .offset = row_off,
                            .dst = row_dst,
                            .validate = r.validate,
                            .outer = count,
                            .run_bytes = r.run_bytes,
                            .piece_bytes = r.piece_bytes,
                        });
                    }
                    row0 += count;
                }
            } else {
                for (0..r.outer) |o| {
                    try self.appendContiguousChunks(
                        r.fd,
                        r.offset + @as(u64, o) * r.run_bytes,
                        r.dst[o * r.piece_bytes ..][0..r.piece_bytes],
                        r.validate,
                    );
                }
            }
        }
        if (self.chunks.items.len == 0) return;
        const need_slots: usize = if (self.chunks.items.len == 1 or self.max_threads == 0)
            1
        else
            @min(self.max_threads, self.chunks.items.len - 1) + 1;
        const need_scratch_bytes = need_slots * uncached_read.scratch_bytes;
        if (self.scratch.len < need_scratch_bytes) {
            const next = try self.allocator.alignedAlloc(u8, .fromByteUnits(align_bytes), need_scratch_bytes);
            if (self.scratch.len > 0) self.allocator.free(self.scratch);
            self.scratch = next;
        }

        if (self.chunks.items.len > 1) {
            std.mem.sort(ReadOp, self.chunks.items, {}, readOpLess);
        }

        if (self.chunks.items.len == 1 or self.max_threads == 0) {
            const bounce: []u8 = if (max_span > 0) try self.allocator.alloc(u8, max_span) else &.{};
            defer if (bounce.len > 0) self.allocator.free(bounce);
            for (self.chunks.items) |item| {
                try executeReadOp(item, bounce, self.scratchFor(0));
            }
            return;
        }

        const want_helpers = @min(self.max_threads, self.chunks.items.len - 1);
        const start_gen = self.generation;
        while (self.spawned < want_helpers) {
            const id = self.spawned;
            self.threads[id] = std.Thread.spawn(.{ .stack_size = 128 * 1024 }, workerMain, .{ self, id, start_gen }) catch break;
            self.spawned += 1;
        }

        const helpers = @min(self.spawned, want_helpers);
        if (helpers == 0) {
            const bounce: []u8 = if (max_span > 0) try self.allocator.alloc(u8, max_span) else &.{};
            defer if (bounce.len > 0) self.allocator.free(bounce);
            for (self.chunks.items) |item| {
                try executeReadOp(item, bounce, self.scratchFor(0));
            }
            return;
        }

        const bounce_pool: []u8 = if (max_span > 0) try self.allocator.alloc(u8, (1 + helpers) * max_span) else &.{};
        defer if (bounce_pool.len > 0) self.allocator.free(bounce_pool);

        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.items = self.chunks.items;
        self.bounce_pool = bounce_pool;
        self.bounce_stride = max_span;
        self.next.store(0, .monotonic);
        self.failed.store(false, .monotonic);
        self.err = error.FillReadFailed;
        self.active_helpers = helpers;
        self.done_helpers = 0;
        self.generation += 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);

        self.claimAndRun(0);

        self.mu.lockUncancelable(io);
        while (self.done_helpers < helpers) {
            self.cv.waitUncancelable(io, &self.mu);
        }
        self.active_helpers = 0;
        self.items = &.{};
        self.bounce_pool = &.{};
        self.bounce_stride = 0;
        const failed = self.failed.load(.acquire);
        const first_err = self.err;
        self.mu.unlock(io);
        if (failed) return first_err;
    }

    fn scratchFor(self: *IoPool, worker_slot: usize) []u8 {
        return self.scratch[worker_slot * uncached_read.scratch_bytes ..][0..uncached_read.scratch_bytes];
    }

    fn claimAndRun(self: *IoPool, worker_slot: usize) void {
        const items = self.items;
        const bounce: []u8 = if (self.bounce_stride > 0)
            self.bounce_pool[worker_slot * self.bounce_stride ..][0..self.bounce_stride]
        else
            &.{};
        while (!self.failed.load(.acquire)) {
            const idx = self.next.fetchAdd(1, .monotonic);
            if (idx >= items.len) return;
            executeReadOp(items[idx], bounce, self.scratchFor(worker_slot)) catch |e| {
                if (self.failed.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) self.err = e;
                return;
            };
        }
    }

    fn workerMain(self: *IoPool, id: usize, start_gen: u64) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen_gen: u64 = start_gen;
        while (true) {
            self.mu.lockUncancelable(io);
            while (!self.quit and (self.generation == seen_gen or id >= self.active_helpers)) {
                self.cv.waitUncancelable(io, &self.mu);
            }
            if (self.quit) {
                self.mu.unlock(io);
                return;
            }
            seen_gen = self.generation;
            self.mu.unlock(io);

            self.claimAndRun(id + 1);

            self.mu.lockUncancelable(io);
            self.done_helpers += 1;
            if (self.done_helpers == self.active_helpers) {
                self.cv.broadcast(io);
            }
            self.mu.unlock(io);
        }
    }
};

/// One-shot convenience wrapper over `IoPool` for callers without a long-lived pool instance.
pub fn preadBatch(allocator: std.mem.Allocator, reads: []const BatchRead, workers_in: usize) !void {
    if (reads.len == 0) return;
    var pool = IoPool.init(allocator, workers_in);
    defer pool.deinit();
    return pool.readBatch(reads);
}

extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;

pub fn processDiskBytesRead() u64 {
    var buf: [1024]u8 align(8) = @splat(0);
    if (proc_pid_rusage(std.c.getpid(), 2, @ptrCast(&buf)) != 0) return 0;
    return std.mem.readInt(u64, buf[144..152], .little);
}

fn benchPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [512]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, fmt, args) catch return;
    _ = std.c.write(2, line.ptr, line.len);
}

test "expert io slab blocks a refill while a reader holds the epoch" {
    const t = std.testing;
    const slab = try PageSlab.create(t.allocator, 4096);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    const w = try slab.writable();
    @memset(w[0..16], 0xAB);
    const epoch = try slab.publish();
    const held = try slab.lease();
    try t.expectEqual(epoch, held.epoch);
    try t.expectEqual(SlabState.leased, slab.stateOf());
    try expectError(error.SlabLeased, slab.tryBeginFill());
    try expectError(error.SlabRefillTimeout, slab.beginFillTimeout(20 * std.time.ns_per_ms));
    try expectError(error.SlabLeased, slab.retire());
    try slab.release(held);
    try t.expectEqual(SlabState.readers_complete, slab.stateOf());
    try slab.retire();
    const next = try slab.beginFillTimeout(20 * std.time.ns_per_ms);
    try t.expectEqual(epoch + 1, next);
}

test "expert io slab releases leases out of order and rejects a double release" {
    const t = std.testing;
    const slab = try PageSlab.create(t.allocator, 4096);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    _ = try slab.publish();
    const a = try slab.lease();
    const b = try slab.lease();
    const c = try slab.lease();
    try t.expectEqual(@as(usize, 3), slab.readerCount());
    try slab.release(b);
    try slab.release(a);
    try t.expectEqual(SlabState.leased, slab.stateOf());
    try expectError(error.SlabLeaseUnknown, slab.release(b));
    try slab.release(c);
    try t.expectEqual(SlabState.readers_complete, slab.stateOf());
    try expectError(error.SlabNotLeased, slab.release(c));
}

test "expert io slab names an error for every illegal transition" {
    const t = std.testing;
    const slab = try PageSlab.create(t.allocator, 4096);
    defer slab.destroy();

    try t.expectEqual(SlabState.free, slab.stateOf());
    try expectError(error.SlabNotFilling, slab.writable());
    try expectError(error.SlabNotFilling, slab.publish());
    try expectError(error.SlabNotReady, slab.lease());
    try slab.retire();

    _ = try slab.tryBeginFill();
    try t.expectEqual(SlabState.filling, slab.stateOf());
    try expectError(error.SlabFilling, slab.tryBeginFill());
    try expectError(error.SlabFilling, slab.lease());
    try expectError(error.SlabFilling, slab.retire());

    _ = try slab.publish();
    try t.expectEqual(SlabState.ready, slab.stateOf());
    try expectError(error.SlabPublished, slab.writable());
    try expectError(error.SlabPublished, slab.publish());
    try expectError(error.SlabPublished, slab.tryBeginFill());

    const held = try slab.lease();
    try expectError(error.SlabPublished, slab.writable());
    try expectError(error.SlabEpochMismatch, slab.release(.{ .epoch = held.epoch + 7, .id = held.id }));
    try slab.release(held);

    try t.expectEqual(SlabState.readers_complete, slab.stateOf());
    try expectError(error.SlabRetired, slab.lease());
    try expectError(error.SlabPublished, slab.tryBeginFill());

    try slab.retire();
    try t.expectEqual(SlabState.reclaimable, slab.stateOf());
    try expectError(error.SlabNotReady, slab.lease());
    try expectError(error.SlabNotFilling, slab.writable());
    _ = try slab.tryBeginFill();
}

test "expert io safetensors header preserves U8 element width and byte span" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        "{\"mxfp4.scales\":{\"dtype\":\"U8\",\"shape\":[2,3,4],\"data_offsets\":[0,24]}}";
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 24);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8..][0..header.len], header);
    for (file_bytes[8 + header.len ..], 0..) |*byte, i| byte.* = @truncate(i);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "u8.safetensors", .data = file_bytes });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    var cat = try catalog_mod.CheckpointCatalog.open(t.allocator, t.io, path_buf[0..path_len]);
    defer cat.deinit();
    const entry = cat.get("mxfp4.scales") orelse return error.MissingSafetensorsTensor;
    const region = try tensorRegionFromEntry(cat.shardOf(entry), entry);
    try t.expectEqual(Dtype.u8, region.dtype);
    try t.expectEqual(@as(u8, 3), region.rank);
    try t.expectEqual(@as(u64, 24), region.tensor_bytes);
    try t.expectEqual(@as(u64, 4), region.shape[2]);
}

test "expert io import aliases a page slab and sees the bytes written while filling" {
    const t = std.testing;
    try mlx.requireGpu();
    const elements: usize = 512;
    const slab = try PageSlab.create(t.allocator, elements * 2);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    const w = try slab.writable();
    const one_bf16: u16 = 0x3F80;
    var i: usize = 0;
    while (i < elements) : (i += 1) std.mem.writeInt(u16, w[i * 2 ..][0..2], one_bf16, .little);
    _ = try slab.publish();

    var payload: ImportPayload = .{};
    const shape = [_]c_int{@intCast(elements)};
    const before = aliased_imports.load(.monotonic);
    const operand = try importSlab(slab, &shape, .bfloat16, &payload, .{});
    defer _ = mlx.mlx_array_free(operand.array);
    if (!operand.aliased) {
        benchPrint("[expert-io] import did not alias: slab {x} mlx {x}\n", .{ @intFromPtr(operand.host_ptr), @intFromPtr(operand.data_ptr orelse @as(*const anyopaque, operand.host_ptr)) });
    }
    try t.expect(operand.aliased);
    try t.expectEqual(before + 1, aliased_imports.load(.monotonic));

    const s = mlx.gpuStream();
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try t.expectEqual(@as(c_int, 0), mlx.mlx_sum(&sum, operand.array, false, s));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try t.expectEqual(@as(c_int, 0), mlx.mlx_astype(&wide, sum, .float32, s));
    var out: f32 = 0;
    _ = mlx.mlx_array_eval(wide);
    _ = mlx.mlx_array_item_float32(&out, wide);
    try t.expectApproxEqAbs(@as(f32, @floatFromInt(elements)), out, 1.0);
}

test "expert io import counts a fallback copy and still yields the bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    const elements: usize = 256;
    const slab = try PageSlab.create(t.allocator, 4096 + elements * 2);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    const w = try slab.writable();
    const unaligned = w[2 .. 2 + elements * 2];
    const one_bf16: u16 = 0x3F80;
    var i: usize = 0;
    while (i < elements) : (i += 1) std.mem.writeInt(u16, unaligned[i * 2 ..][0..2], one_bf16, .little);
    _ = try slab.publish();

    var payload: ImportPayload = .{};
    const shape = [_]c_int{@intCast(elements)};
    const before = fallback_imports.load(.monotonic);
    const operand = try importHostBytes(unaligned, &shape, .bfloat16, &payload, .{ .copy = true });
    defer _ = mlx.mlx_array_free(operand.array);
    try t.expect(!operand.aliased);
    try t.expectEqual(before + 1, fallback_imports.load(.monotonic));
    try t.expectEqual(@as(u32, 1), payload.released.load(.acquire));

    const s = mlx.gpuStream();
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try t.expectEqual(@as(c_int, 0), mlx.mlx_sum(&sum, operand.array, false, s));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try t.expectEqual(@as(c_int, 0), mlx.mlx_astype(&wide, sum, .float32, s));
    var out: f32 = 0;
    _ = mlx.mlx_array_eval(wide);
    _ = mlx.mlx_array_item_float32(&out, wide);
    try t.expectApproxEqAbs(@as(f32, @floatFromInt(elements)), out, 1.0);
}

test "expert io import runs the payload release callback exactly once" {
    const t = std.testing;
    try mlx.requireGpu();
    const elements: usize = 128;
    const slab = try PageSlab.create(t.allocator, elements * 2);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    _ = try slab.publish();
    var payload: ImportPayload = .{};
    const shape = [_]c_int{@intCast(elements)};
    const operand = try importSlab(slab, &shape, .bfloat16, &payload, .{});
    try t.expectEqual(@as(u32, 0), payload.released.load(.acquire));
    _ = mlx.mlx_array_free(operand.array);
    const s = mlx.gpuStream();
    _ = mlx.mlx_synchronize(s);
    try t.expectEqual(@as(u32, 1), payload.released.load(.acquire));
    try t.expectEqual(slab.currentEpoch(), payload.epoch);
}

test "expert io import active memory counts an aliased slab once" {
    const t = std.testing;
    try mlx.requireGpu();
    const bytes: usize = 4 * 1024 * 1024;
    const slab = try PageSlab.create(t.allocator, bytes);
    defer slab.destroy();
    _ = try slab.tryBeginFill();
    _ = try slab.publish();
    var payload: ImportPayload = .{};
    const shape = [_]c_int{@intCast(bytes / 2)};
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    const operand = try importSlab(slab, &shape, .bfloat16, &payload, .{});
    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    defer _ = mlx.mlx_array_free(operand.array);
    const delta = after -| before;
    errdefer benchPrint("[expert-io] aliased import active memory delta {d} for {d} bytes\n", .{ delta, bytes });
    try t.expect(operand.aliased);
    try t.expect(delta < 2 * bytes);
}

test "IoPool reads out-of-order multi-shard jobs, splits large reads across persistent workers, and propagates errors cleanly" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const page = pageSize();
    const size_a = 9 * page + 123;
    const size_b = 5 * page + 77;
    const bytes_a = try t.allocator.alloc(u8, size_a);
    defer t.allocator.free(bytes_a);
    const bytes_b = try t.allocator.alloc(u8, size_b);
    defer t.allocator.free(bytes_b);
    for (bytes_a, 0..) |*byte, i| byte.* = @truncate(i *% 11 +% i / 263);
    for (bytes_b, 0..) |*byte, i| byte.* = @truncate(i *% 29 +% i / 131 +% 7);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.safetensors", .data = bytes_a });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "b.safetensors", .data = bytes_b });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path_a = try std.fmt.allocPrintSentinel(t.allocator, "{s}/a.safetensors", .{path_buf[0..path_len]}, 0);
    defer t.allocator.free(path_a);
    const path_b = try std.fmt.allocPrintSentinel(t.allocator, "{s}/b.safetensors", .{path_buf[0..path_len]}, 0);
    defer t.allocator.free(path_b);
    const fda = try openHinted(path_a, .{ .readahead_off = false });
    defer _ = std.c.close(fda);
    const fdb = try openHinted(path_b, .{ .readahead_off = false });
    defer _ = std.c.close(fdb);

    // One-page chunks force splitting large reads across persistent workers and test reuse across batches.
    for ([_]usize{ 1, 4 }) |workers| {
        var pool = IoPool.initWithChunk(t.allocator, workers, page);
        defer pool.deinit();

        // Single-range reads of various sizes & alignments (including > chunk split reads).
        for ([_][2]usize{ .{ 0, 10 }, .{ 5, page }, .{ page - 4, 20 }, .{ 1, size_a - 1 }, .{ 3 * page + 7, 5 * page }, .{ 9 * page + 50, 73 } }) |case| {
            const dst = try t.allocator.alloc(u8, case[1]);
            defer t.allocator.free(dst);
            try pool.readOne(fda, dst, case[0]);
            try t.expectEqualSlices(u8, bytes_a[case[0]..][0..case[1]], dst);
        }

        // Multi-shard deliberately out-of-order batch (both fds interleaved, descending offsets).
        const d0 = try t.allocator.alloc(u8, 3 * page + 19);
        defer t.allocator.free(d0);
        const d1 = try t.allocator.alloc(u8, 2 * page + 5);
        defer t.allocator.free(d1);
        const d2 = try t.allocator.alloc(u8, 517);
        defer t.allocator.free(d2);
        const d3 = try t.allocator.alloc(u8, page + 33);
        defer t.allocator.free(d3);
        const ops = [_]ReadOp{
            .{ .fd = fdb, .offset = 2 * page + 9, .dst = d1 },
            .{ .fd = fda, .offset = 5 * page + 3, .dst = d0 },
            .{ .fd = fdb, .offset = 17, .dst = d3 },
            .{ .fd = fda, .offset = 0, .dst = d2 },
        };
        try pool.readBatch(&ops);
        try t.expectEqualSlices(u8, bytes_a[5 * page + 3 ..][0..d0.len], d0);
        try t.expectEqualSlices(u8, bytes_b[2 * page + 9 ..][0..d1.len], d1);
        try t.expectEqualSlices(u8, bytes_a[0..d2.len], d2);
        try t.expectEqualSlices(u8, bytes_b[17..][0..d3.len], d3);

        // Verify sorting was applied internally to `pool.chunks`.
        for (1..pool.chunks.items.len) |i| {
            const prev = pool.chunks.items[i - 1];
            const cur = pool.chunks.items[i];
            try t.expect(prev.fd < cur.fd or (prev.fd == cur.fd and prev.offset <= cur.offset));
        }

        // Smaller batch after larger batch (exercises idle persistent workers staying asleep cleanly).
        var tiny: [16]u8 = undefined;
        try pool.readBatch(&.{ .{ .fd = fda, .offset = 0, .dst = tiny[0..8] }, .{ .fd = fdb, .offset = 0, .dst = tiny[8..16] } });
        try t.expectEqualSlices(u8, bytes_a[0..8], tiny[0..8]);
        try t.expectEqualSlices(u8, bytes_b[0..8], tiny[8..16]);

        // Short read / EOF propagates cleanly without leaving the pool poisoned for subsequent reads.
        const past = try t.allocator.alloc(u8, 3 * page);
        defer t.allocator.free(past);
        try expectError(error.FillShortRead, pool.readOne(fda, past, size_a - page));

        // Pool remains healthy after an error.
        try pool.readOne(fdb, tiny[0..16], 10);
        try t.expectEqualSlices(u8, bytes_b[10..26], &tiny);
    }
}

test "IoPool handles zero-length reads, exact chunk boundaries, dynamic worker growth, and safe error unwinding" {
    const t = std.testing;
    const chunk: usize = 4096;
    var file = try TestFile.make(t.allocator, "edge.bin", chunk * 4 + 17, 0x3C);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    var pool = IoPool.initWithChunk(t.allocator, 6, chunk);
    defer pool.deinit();

    // 1. Empty batch and all-zero-length reads spawn 0 workers and succeed.
    var empty: [0]u8 = .{};
    try pool.readBatch(&.{});
    try pool.readBatch(&.{ .{ .fd = fd, .offset = 0, .dst = &empty }, .{ .fd = fd, .offset = 999999999, .dst = &empty } });
    try t.expectEqual(@as(usize, 0), pool.spawned);

    // 2. Exact chunk boundary (== chunk) stays 1 chunk; chunk + 1 splits into 2 chunks and grows helpers incrementally.
    const exact = try t.allocator.alloc(u8, chunk);
    defer t.allocator.free(exact);
    try pool.readOne(fd, exact, 0);
    try t.expectEqual(@as(usize, 1), pool.chunks.items.len);
    try t.expectEqual(@as(usize, 0), pool.spawned);
    try t.expectEqualSlices(u8, file.bytes[0..chunk], exact);

    const plus1 = try t.allocator.alloc(u8, chunk + 1);
    defer t.allocator.free(plus1);
    try pool.readOne(fd, plus1, 5);
    try t.expectEqual(@as(usize, 2), pool.chunks.items.len);
    try t.expectEqual(@as(usize, 1), pool.spawned);
    try t.expectEqualSlices(u8, file.bytes[5..][0 .. chunk + 1], plus1);

    // 3. Grow worker pool to full width (5 helpers) then shrink active helpers then fail mid-batch and free dst immediately.
    var bufs: [8][1024]u8 = undefined;
    var ops: [8]ReadOp = undefined;
    for (0..8) |i| {
        ops[i] = .{ .fd = fd, .offset = i * 1024, .dst = &bufs[i] };
    }
    try pool.readBatch(&ops);
    try t.expectEqual(@as(usize, 5), pool.spawned);
    for (bufs, 0..) |b, i| try t.expectEqualSlices(u8, file.bytes[i * 1024 ..][0..1024], &b);

    // Trigger an error alongside valid reads across all helpers and free destination buffers immediately on return
    // (verifying caller waited for every worker before returning error).
    for (0..16) |_| {
        const scratch = try t.allocator.alloc(u8, chunk * 4);
        defer t.allocator.free(scratch);
        const fail_ops = [_]ReadOp{
            .{ .fd = fd, .offset = 0, .dst = scratch[0..chunk] },
            .{ .fd = fd, .offset = chunk, .dst = scratch[chunk .. 2 * chunk] },
            .{ .fd = fd, .offset = 2 * chunk, .dst = scratch[2 * chunk .. 3 * chunk] },
            .{ .fd = fd, .offset = 4 * chunk, .dst = scratch[3 * chunk .. 4 * chunk] }, // past EOF -> FillShortRead
        };
        try expectError(error.FillShortRead, pool.readBatch(&fail_ops));
    }
}

test "a PageSlab counts its mapped bytes while it lives" {
    const before = slab_bytes.load(.monotonic);
    const slab = try PageSlab.create(std.testing.allocator, 5000);
    try std.testing.expectEqual(before + pageRoundUp(5000), slab_bytes.load(.monotonic));
    slab.destroy();
    try std.testing.expectEqual(before, slab_bytes.load(.monotonic));
}

test "preadBatch reads multiple files and unaligned offsets in parallel and reports short reads" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const a_bytes = try t.allocator.alloc(u8, 65536 + 77);
    defer t.allocator.free(a_bytes);
    const b_bytes = try t.allocator.alloc(u8, 49152 + 13);
    defer t.allocator.free(b_bytes);
    for (a_bytes, 0..) |*v, i| v.* = @truncate(i *% 13 +% 7);
    for (b_bytes, 0..) |*v, i| v.* = @truncate(i *% 29 +% 3);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.bin", .data = a_bytes });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "b.bin", .data = b_bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(t.io, &path_buf);
    const pa = try std.fmt.allocPrintSentinel(t.allocator, "{s}/a.bin", .{path_buf[0..dir_len]}, 0);
    defer t.allocator.free(pa);
    const pb = try std.fmt.allocPrintSentinel(t.allocator, "{s}/b.bin", .{path_buf[0..dir_len]}, 0);
    defer t.allocator.free(pb);
    const fda = try openHinted(pa, .{ .readahead_off = false });
    defer _ = std.c.close(fda);
    const fdb = try openHinted(pb, .{ .readahead_off = false });
    defer _ = std.c.close(fdb);

    var dst0: [17]u8 = undefined;
    var dst1: [19000]u8 = undefined;
    var dst2: [4096]u8 = undefined;
    var dst3: [25000]u8 = undefined;
    const batch = [_]BatchRead{
        .{ .fd = fda, .offset = 3, .dst = &dst0 },
        .{ .fd = fdb, .offset = 1111, .dst = &dst1 },
        .{ .fd = fda, .offset = 40960, .dst = &dst2 },
        .{ .fd = fdb, .offset = 24000, .dst = &dst3 },
    };
    try preadBatch(t.allocator, &batch, 4);
    try t.expectEqualSlices(u8, a_bytes[3..][0..dst0.len], &dst0);
    try t.expectEqualSlices(u8, b_bytes[1111..][0..dst1.len], &dst1);
    try t.expectEqualSlices(u8, a_bytes[40960..][0..dst2.len], &dst2);
    try t.expectEqualSlices(u8, b_bytes[24000..][0..dst3.len], &dst3);

    var past: [64]u8 = undefined;
    try expectError(error.FillShortRead, preadBatch(t.allocator, &.{.{ .fd = fda, .offset = a_bytes.len - 10, .dst = &past }}, 2));
    try expectError(error.FillReadFailed, preadBatch(t.allocator, &.{.{ .fd = fda, .offset = std.math.maxInt(u64) - 4, .dst = &past }}, 2));
    try expectError(error.FillReadFailed, preadBatch(t.allocator, &.{.{ .fd = fda, .offset = @intCast(std.math.maxInt(std.c.off_t)), .dst = &past }}, 2));
}

test "aliased PageSlab does not touch slab_bytes or unmap caller backing" {
    const before = slab_bytes.load(.monotonic);
    const backing = try std.posix.mmap(
        null,
        align_bytes,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(backing);
    const slab = try PageSlab.createAliased(std.testing.allocator, @alignCast(backing));
    try std.testing.expectEqual(before, slab_bytes.load(.monotonic));
    @memset(slab.bytes, 0xA5);
    slab.destroy();
    try std.testing.expectEqual(before, slab_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(u8, 0xA5), backing[0]);
}

test "expert io preadInto, FillPool, and IoPool reject off_t overflows" {
    const t = std.testing;
    var file = try TestFile.make(t.allocator, "bounds.bin", 4096, 0x42);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);

    const max_off: u64 = @intCast(std.math.maxInt(std.c.off_t));
    var dst: [64]u8 = @splat(0);

    // 1. FillPool.preadInto direct bounds checks.
    for ([_]u64{ std.math.maxInt(u64) - 4, max_off, max_off - 4 }) |bad_off| {
        const res = FillPool.preadInto(fd, &dst, bad_off, dst.len);
        try t.expectEqual(@as(?FailureReason, .read_failed), res.reason);
        try t.expectEqual(@as(usize, 0), res.done);
    }

    // 2. FillPool.run rejects overflowing offsets via FillReadFailed (and coalesceSpans does not overflow).
    const pool = try FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    for ([_]u64{ std.math.maxInt(u64) - 4, max_off, max_off - 4 }) |bad_off| {
        const spans = [_]FillSpan{
            .{ .file = 0, .offset = bad_off, .len = dst.len, .dst = &dst },
            .{ .file = 0, .offset = 0, .len = 8, .dst = &dst },
        };
        var plan = try FillPlan.init(t.allocator, &spans, 64 * 1024 * 1024, 1, false);
        defer plan.deinit();
        try expectError(error.FillReadFailed, pool.run(&.{fd}, &plan));
    }

    // 3. IoPool rejects u64 and off_t overflows cleanly (single and batched).
    var io_pool = IoPool.initWithChunk(t.allocator, 2, pageSize());
    defer io_pool.deinit();
    try expectError(error.FillReadFailed, io_pool.readOne(fd, &dst, std.math.maxInt(u64) - 4));
    try expectError(error.FillReadFailed, io_pool.readOne(fd, &dst, max_off));
    try expectError(error.FillReadFailed, io_pool.readOne(fd, &dst, max_off - 4));
    try expectError(error.FillReadFailed, io_pool.readBatch(&.{
        .{ .fd = fd, .offset = 0, .dst = dst[0..8] },
        .{ .fd = fd, .offset = max_off - 4, .dst = &dst },
    }));

    // 4. coalesceSpans directly handles offset+len u64 overflow and next.len overflow without panicking.
    {
        const overflow_off = [_]FillSpan{
            .{ .file = 0, .offset = std.math.maxInt(u64) - 4, .len = 8, .dst = &dst },
            .{ .file = 0, .offset = std.math.maxInt(u64) - 2, .len = 2, .dst = dst[8..].ptr },
        };
        const jobs = try coalesceSpans(t.allocator, &overflow_off, 4096);
        defer t.allocator.free(jobs);
        try t.expectEqual(@as(usize, 2), jobs.len);

        const overflow_len = [_]FillSpan{
            .{ .file = 0, .offset = 0, .len = 8, .dst = &dst },
            .{ .file = 0, .offset = 8, .len = std.math.maxInt(u64), .dst = dst[8..].ptr },
        };
        try expectError(error.InvalidFillSpan, coalesceSpans(t.allocator, &overflow_len, 4096));
    }
}

test "IoPool isolates contended next cursor on its own cache line" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(IoPool) >= cl);
    const next_line = @offsetOf(IoPool, "next") / cl;
    inline for (.{
        "mu",
        "cv",
        "failed",
        "items",
        "generation",
        "active_helpers",
        "done_helpers",
        "quit",
    }) |field_name| {
        try t.expect(next_line != @offsetOf(IoPool, field_name) / cl);
    }
}

test "issue #790: PageSlab pins owned slabs, skips aliased slabs, and retries or destroys failed pins cleanly" {
    const t = std.testing;
    const saved = wired_pin.getMode();
    defer wired_pin.setMode(saved);
    const Hook = struct {
        var fail: bool = false;
        var locks: usize = 0;
        var unlocks: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            locks += 1;
            return if (fail) @intCast(@backingInt(std.c.E.AGAIN)) else 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            unlocks += 1;
        }
    };
    Hook.fail = false;
    Hook.locks = 0;
    Hook.unlocks = 0;
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.auto);

    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    // 1. Owned slab pins on create and unpins on destroy.
    const owned = try PageSlab.create(t.allocator, 4096);
    try t.expectEqual(wired_pin.PinState.pinned, owned.pin_state);
    try t.expectEqual(pin0 + owned.bytes.len, wired_pin.pinnedBytes());

    // 2. Aliased slab over owned backing NEVER calls mlock or munlock.
    const locks_before_alias = Hook.locks;
    const aliased = try PageSlab.createAliased(t.allocator, owned.bytes);
    try t.expectEqual(wired_pin.PinState.none, aliased.pin_state);
    try t.expectEqual(locks_before_alias, Hook.locks);
    aliased.destroy();
    try t.expectEqual(@as(usize, 0), Hook.unlocks);

    owned.destroy();
    try t.expectEqual(@as(usize, 1), Hook.unlocks);
    try t.expectEqual(pin0, wired_pin.pinnedBytes());

    // 3. Failed slab destroyed while still failed removes itself from failed_pin_slabs without calling munlock.
    Hook.fail = true;
    const dropped_failed = try PageSlab.create(t.allocator, 4096);
    try t.expectEqual(wired_pin.PinState.failed, dropped_failed.pin_state);
    try t.expectEqual(unp0 + dropped_failed.bytes.len, wired_pin.unpinnedBytes());
    dropped_failed.destroy();
    try t.expectEqual(@as(usize, 1), Hook.unlocks);
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());

    // 4. Failed slab is tracked and retried once memory opens up.
    const failed_slab = try PageSlab.create(t.allocator, 4096);
    try t.expectEqual(wired_pin.PinState.failed, failed_slab.pin_state);
    try t.expectEqual(unp0 + failed_slab.bytes.len, wired_pin.unpinnedBytes());
    Hook.fail = false;
    retryUnpinned();
    try t.expectEqual(wired_pin.PinState.pinned, failed_slab.pin_state);
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
    try t.expectEqual(pin0 + failed_slab.bytes.len, wired_pin.pinnedBytes());
    failed_slab.destroy();
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
}

test "L2 differential parity: SIMD validateFp8Codes and validateFp8Scales match scalar reference across all lane positions and edge values" {
    const t = std.testing;
    const scalarCodes = struct {
        fn check(codes: []const u8) error{InvalidFp8Value}!void {
            for (codes) |c| if (c & 0x7f == 0x7f) return error.InvalidFp8Value;
        }
    }.check;
    const scalarScales = struct {
        fn check(scales: []const u8) error{ SafetensorsPayloadMismatch, InvalidFp8Scale }!void {
            if (scales.len % 4 != 0) return error.SafetensorsPayloadMismatch;
            const bf16_max: f32 = @bitCast(@as(u32, 0x7f7f0000));
            for (0..scales.len / 4) |i| {
                const scale: f32 = @bitCast(std.mem.readInt(u32, scales[i * 4 ..][0..4], .little));
                if (!std.math.isFinite(scale) or @abs(scale) * 448.0 > bf16_max) return error.InvalidFp8Scale;
            }
        }
    }.check;

    // 1. All 254 valid FP8 code byte values pass at arbitrary lengths and unaligned offsets.
    var valid_codes: [264]u8 = undefined;
    var vc_idx: usize = 0;
    for (0..256) |b| {
        if ((b & 0x7f) == 0x7f) continue;
        valid_codes[vc_idx] = @intCast(b);
        vc_idx += 1;
    }
    for (vc_idx..valid_codes.len) |k| valid_codes[k] = 0x38;
    for (0..8) |off| {
        for ([_]usize{ 0, 1, 15, 31, 32, 33, 63, 64, 65, 97, 254 }) |len| {
            const sl = valid_codes[off .. off + len];
            try scalarCodes(sl);
            try validateFp8Codes(sl);
        }
    }

    // 2. Both +NaN (0x7f) and -NaN (0xff) rejected at every position 0..len-1 across SIMD + tail boundaries.
    var code_buf: [137]u8 = @splat(0x38);
    for ([_]u8{ 0x7f, 0xff }) |bad| {
        for ([_]usize{ 1, 31, 32, 33, 64, 97, 130 }) |len| {
            for (0..len) |pos| {
                const sl = code_buf[3 .. 3 + len]; // intentionally unaligned
                sl[pos] = bad;
                defer sl[pos] = 0x38;
                try t.expectEqual(scalarCodes(sl), validateFp8Codes(sl));
                try expectError(error.InvalidFp8Value, validateFp8Codes(sl));
            }
        }
    }

    // 3. Scale parity: non-multiple-of-4, finite edges, subnormals, overflow boundary, ±Inf, ±NaN at every lane.
    var bad_len_buf: [7]u8 = @splat(0);
    for ([_]usize{ 1, 2, 3, 5, 6, 7 }) |n| {
        try t.expectEqual(scalarScales(bad_len_buf[0..n]), validateFp8Scales(bad_len_buf[0..n]));
        try expectError(error.SafetensorsPayloadMismatch, validateFp8Scales(bad_len_buf[0..n]));
    }

    const bf16_max: f32 = @bitCast(@as(u32, 0x7f7f0000));
    const max_valid_scale: f32 = bf16_max / 448.0;
    const min_invalid_scale: f32 = @bitCast(@as(u32, @bitCast(max_valid_scale)) + 1);
    const edge_bits = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        @bitCast(max_valid_scale),
        @bitCast(-max_valid_scale),
        @bitCast(min_invalid_scale),
        @bitCast(-min_invalid_scale),
        0x7f7f_ffff, // +FLT_MAX
        0xff7f_ffff, // -FLT_MAX
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0000, // +qNaN
        0xffc0_0000, // -qNaN
        0x7f80_0001, // +sNaN
        0xff80_0001, // -sNaN
    };

    var scale_buf: [4 * 35 + 3]u8 = undefined;
    for ([_]usize{ 0, 1, 7, 8, 9, 16, 17, 33 }) |count| {
        const sl = scale_buf[3 .. 3 + count * 4]; // unaligned start
        for (0..count) |i| std.mem.writeInt(u32, sl[i * 4 ..][0..4], 0x3f80_0000, .little);
        try t.expectEqual(scalarScales(sl), validateFp8Scales(sl));
        if (count == 0) continue;
        for (edge_bits) |bits| {
            for (0..count) |pos| {
                std.mem.writeInt(u32, sl[pos * 4 ..][0..4], bits, .little);
                defer std.mem.writeInt(u32, sl[pos * 4 ..][0..4], 0x3f80_0000, .little);
                try t.expectEqual(scalarScales(sl), validateFp8Scales(sl));
            }
        }
    }
}

test "L2+L5 differential parity: IoPool.readBatch coalesced strided reads and in-worker FP8 validation match naive per-row pread" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // 5.2 MiB deterministic pseudo-random file to span multiple 2 MiB bounce windows and tail remainders.
    const file_len: usize = 5_400_000;
    const file_bytes = try a.alloc(u8, file_len);
    defer a.free(file_bytes);
    var rng = std.Random.DefaultPrng.init(0x5eed_cafe);
    rng.random().bytes(file_bytes);
    // Clear 0x7f/0xff so we can also test valid/invalid FP8 validation on the same file.
    for (file_bytes) |*b| if ((b.* & 0x7f) == 0x7f) {
        b.* = 0x38;
    };

    try tmp.dir.writeFile(io, .{ .sub_path = "matrix.bin", .data = file_bytes });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const full_path = try std.fmt.allocPrintSentinel(a, "{s}/matrix.bin", .{dir_path}, 0);
    defer a.free(full_path);

    const fd = std.c.open(full_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);

    const Case = struct { off: u64, outer: usize, piece: usize, run: u64 };
    const cases = [_]Case{
        .{ .off = 13, .outer = 7, .piece = 3, .run = 5 }, // tiny odd unaligned
        .{ .off = 0, .outer = 1, .piece = 17, .run = 31 }, // single row
        .{ .off = 7, .outer = 257, .piece = 4096, .run = 8192 }, // 256-row full 2 MiB bounce + 1-row tail
        .{ .off = 11, .outer = 600, .piece = 4096, .run = 8192 }, // multi-chunk (~4.9 MiB) across workers
        .{ .off = 5, .outer = 33, .piece = 513, .run = 513 }, // contiguous stride == piece fast path
        .{ .off = 19, .outer = 4, .piece = 300 * 1024, .run = 600 * 1024 }, // large piece direct fallback
    };

    for ([_]usize{ 1, 8 }) |workers| {
        var pool = IoPool.initWithChunk(a, workers, 64 << 10);
        defer pool.deinit();
        for (cases) |c| {
            const total = c.outer * c.piece;
            const want = try a.alloc(u8, total);
            defer a.free(want);
            const got = try a.alloc(u8, total);
            defer a.free(got);
            @memset(got, 0xAA);

            for (0..c.outer) |row| {
                try readExact(fd, want[row * c.piece ..][0..c.piece], c.off + @as(u64, row) * c.run);
            }
            try pool.readBatch(&.{.{
                .fd = fd,
                .offset = c.off,
                .dst = got,
                .validate = .fp8_codes,
                .outer = c.outer,
                .run_bytes = c.run,
                .piece_bytes = c.piece,
            }});
            try t.expectEqualSlices(u8, want, got);
        }
    }

    // In-worker FP8 validation catches a single bad code placed deep in a multi-chunk read.
    file_bytes[199_999] = 0xff;
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_fp8.bin", .data = file_bytes[0..256_000] });
    const bad_path = try std.fmt.allocPrintSentinel(a, "{s}/bad_fp8.bin", .{dir_path}, 0);
    defer a.free(bad_path);
    const bad_fd = std.c.open(bad_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(bad_fd >= 0);
    defer _ = std.c.close(bad_fd);
    const dst = try a.alloc(u8, 256_000);
    defer a.free(dst);
    var pool = IoPool.initWithChunk(a, 8, 32 << 10);
    defer pool.deinit();
    try expectError(error.InvalidFp8Value, pool.readBatch(&.{.{
        .fd = bad_fd,
        .offset = 0,
        .dst = dst,
        .validate = .fp8_codes,
    }}));
}

test "expert io coalescing: KV offload clamps merging to the governor cap but never splits or refuses a lone larger span" {
    const t = std.testing;
    const gov = ssd_io_governor.global();
    gov.resetForTest();
    defer gov.resetForTest();
    const piece: usize = 256 * 1024;
    var file = try TestFile.make(t.allocator, "kvcap.bin", piece * 4 + 2 * 1024 * 1024, 0xcafe);
    defer file.deinit(t.allocator);
    const dst = try alignedDest(t.allocator, piece * 4 + 2 * 1024 * 1024);
    defer t.allocator.free(dst);
    var adjacent: [4]FillSpan = undefined;
    for (&adjacent, 0..) |*s, i| {
        s.* = .{ .file = 0, .offset = @intCast(i * piece), .len = @intCast(piece), .dst = dst.ptr + i * piece };
    }
    const default_max: u64 = (FillOptions{}).coalesce_max;

    // KV offload inactive: the default coalesce window merges all four neighbours into one read.
    var plan_off = try FillPlan.init(t.allocator, &adjacent, default_max, 1, false);
    defer plan_off.deinit();
    try t.expectEqual(@as(usize, 1), plan_off.jobs.len);
    try t.expectEqual(@as(u64, piece * 4), plan_off.jobs[0].len);

    // Active: merging stops at the 512 KiB cap, so no read a KV miss queues behind exceeds it.
    gov.setKvOffloadActive(true);
    var plan_on = try FillPlan.init(t.allocator, &adjacent, default_max, 1, false);
    defer plan_on.deinit();
    try t.expectEqual(@as(usize, 2), plan_on.jobs.len);
    for (plan_on.jobs) |j| try t.expect(j.len <= ssd_io_governor.kv_expert_coalesce_cap);

    // A lone span above the cap is one read, not a refusal and not a split.
    const big: usize = 2 * 1024 * 1024;
    const lone = [_]FillSpan{.{ .file = 0, .offset = @intCast(piece * 4), .len = @intCast(big), .dst = dst.ptr + piece * 4 }};
    var plan_big = try FillPlan.init(t.allocator, &lone, default_max, 1, false);
    defer plan_big.deinit();
    try t.expectEqual(@as(usize, 1), plan_big.jobs.len);
    try t.expectEqual(@as(u64, big), plan_big.jobs[0].len);
    // A span above the caller's own bound still refuses exactly as before.
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &lone, @intCast(big - 1), 1, false));

    const pool = try FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    try t.expectEqual(ssd_io_governor.kv_expert_coalesce_cap, pool.effectiveCoalesceMax());
    gov.setKvOffloadActive(false);
    try t.expectEqual(default_max, pool.effectiveCoalesceMax());
}

test "expert io fill brackets every read with the governor's expert_active count" {
    const t = std.testing;
    const gov = ssd_io_governor.global();
    gov.resetForTest();
    defer gov.resetForTest();
    const chunk: usize = 1024 * 1024;
    var file = try TestFile.make(t.allocator, "gov.bin", chunk * 2, 0x60d);
    defer file.deinit(t.allocator);
    const fd = try file.open(t.allocator);
    defer _ = std.c.close(fd);
    const dst = try alignedDest(t.allocator, chunk * 2);
    defer t.allocator.free(dst);
    var spans: [2]FillSpan = undefined;
    for (&spans, 0..) |*s, i| {
        s.* = .{ .file = 0, .offset = @intCast(i * chunk), .len = @intCast(chunk), .dst = dst.ptr + i * chunk };
    }
    var plan = try FillPlan.init(t.allocator, &spans, @intCast(chunk), 2, false);
    defer plan.deinit();
    const pool = try FillPool.create(t.allocator, .{ .workers = 2 });
    defer pool.destroy();
    try t.expect(gov.canIssuePwrite());
    try pool.run(&.{fd}, &plan);
    // Every enter was paired with an exit, so P2 pwrites resume once the reads end.
    try t.expectEqual(@as(u32, 0), gov.expert_active.load(.acquire));
    try t.expect(gov.canIssuePwrite());
    try t.expectEqualSlices(u8, file.bytes[0 .. chunk * 2], dst[0 .. chunk * 2]);
}

test "FillPool skips scratch on aligned direct/bounced jobs and preserves partial EOF attribution on bounce-cap fallback" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const page = pageSize();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // File ends mid-page (2.5 pages) so bounce-cap overflow + EOF attribution can be tested directly.
    const file_len = page * 2 + page / 2;
    const data = try a.alloc(u8, file_len);
    defer a.free(data);
    for (data, 0..) |*b, i| b.* = @truncate((i * 131 + 17) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "fill_scratch.bin", .data = data });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/fill_scratch.bin", .{dir_buf[0..dir_len]}, 0);
    defer a.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);
    applyReadHints(fd, .{});

    // 1. Aligned direct and aligned bounced jobs never allocate worker scratch.
    const aligned_dst = try a.alignedAlloc(u8, .fromByteUnits(align_bytes), page * 2);
    defer a.free(aligned_dst);
    const small_dst = try a.alloc(u8, 128);
    defer a.free(small_dst);
    {
        const pool = try FillPool.create(a, .{ .workers = 1, .bounce_cap = page * 2, .coalesce_max = page * 2 });
        defer pool.destroy();
        const spans = [_]FillSpan{
            .{ .file = 0, .offset = 0, .len = page * 2, .dst = aligned_dst.ptr },
            .{ .file = 0, .offset = page, .len = small_dst.len, .dst = small_dst.ptr },
        };
        var plan = try FillPlan.init(a, &spans, page * 2, 1, false);
        defer plan.deinit();
        try pool.run(&.{fd}, &plan);
        try t.expectEqualSlices(u8, data[0 .. page * 2], aligned_dst);
        try t.expectEqualSlices(u8, data[page..][0..small_dst.len], small_dst);
        try t.expectEqual(@as(usize, 0), pool.workers[0].scratch.len);
    }

    // 2. Bounce-cap overflow (unaligned offset + len == bounce_cap so page-rounded want > bounce_cap)
    //    routes through worker scratch, delivers Span 0 cleanly, and blames Span 1 on .past_eof.
    {
        const pool = try FillPool.create(a, .{ .workers = 1, .bounce_cap = page, .coalesce_max = page });
        defer pool.destroy();
        const s0_len = page / 2;
        const s1_len = page - s0_len;
        const off0: u64 = page * 2 - 64; // unaligned; Span 0 fits before EOF, Span 1 crosses EOF
        const dst0 = try a.alloc(u8, s0_len);
        defer a.free(dst0);
        const dst1 = try a.alloc(u8, s1_len);
        defer a.free(dst1);
        @memset(dst0, 0xCC);
        @memset(dst1, 0xDD);
        const spans = [_]FillSpan{
            .{ .file = 0, .offset = off0, .len = s0_len, .dst = dst0.ptr },
            .{ .file = 0, .offset = off0 + s0_len, .len = s1_len, .dst = dst1.ptr },
        };
        var plan = try FillPlan.init(a, &spans, page, 1, false);
        defer plan.deinit();
        try t.expectEqual(@as(usize, 1), plan.jobs.len);
        try expectError(error.FillSpanPastEof, pool.run(&.{fd}, &plan));
        try t.expect(pool.workers[0].scratch.len >= page);
        try t.expectEqualSlices(u8, data[@intCast(off0)..][0..s0_len], dst0);
        const fail = pool.firstFailure().?;
        try t.expectEqual(FailureReason.past_eof, fail.reason);
        try t.expectEqual(@as(usize, 1), fail.span);
    }

    // 3. preadIntoScratch with required < dst.len succeeds when EOF falls in trailing padding.
    {
        const scratch = try a.alignedAlloc(u8, .fromByteUnits(align_bytes), page * 2);
        defer a.free(scratch);
        const buf = try a.alloc(u8, page);
        defer a.free(buf);
        const req_len: usize = 64;
        const off = file_len - req_len; // unaligned offset, exactly req_len bytes before EOF
        const res = FillPool.preadIntoScratch(fd, buf, off, req_len, scratch);
        try t.expectEqual(@as(?FailureReason, null), res.reason);
        try t.expectEqual(req_len, res.done);
        try t.expectEqualSlices(u8, data[off..][0..req_len], buf[0..req_len]);
    }
}

test "expert io FillPool priority: serving marks P0 and prefetch aborts cleanly when cancelled under P0" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try t.allocator.alloc(u8, 65536);
    defer t.allocator.free(payload);
    @memset(payload, 0x5a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "p.bin", .data = payload });
    const f = try tmp.dir.openFile(t.io, "p.bin", .{});
    defer f.close(t.io);

    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .bounce_cap = 1 << 20, .coalesce_max = 1 << 20, .priority = .prefetch });
    defer pool.destroy();

    const dst = try t.allocator.alloc(u8, payload.len);
    defer t.allocator.free(dst);
    const spans = [_]FillSpan{.{ .file = 0, .offset = 0, .len = payload.len, .dst = dst.ptr }};
    var plan = try FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
    defer plan.deinit();

    // 1. Serving pool runs P0 and leaves inflight_p0 balanced at 0 on exit.
    const gov = ssd_io_governor.global();
    const p0_before = gov.inflight_p0.load(.acquire);
    const serve_pool = try FillPool.create(t.allocator, .{ .workers = 1, .bounce_cap = 1 << 20, .coalesce_max = 1 << 20, .priority = .serving });
    defer serve_pool.destroy();
    const fds = [_]std.c.fd_t{f.handle};
    try serve_pool.run(&fds, &plan);
    try t.expectEqualSlices(u8, payload, dst);
    try t.expectEqual(p0_before, gov.inflight_p0.load(.acquire));

    // 2. Hold P0 and cancel prefetch via job_hook before pread: must deterministically return error.FillCancelled.
    @memset(dst, 0);
    gov.enterP0();
    defer gov.exitP0();
    try t.expect(gov.inflight_p0.load(.acquire) >= p0_before + 1);
    pool.job_hook = struct {
        fn hook(p: *FillPool, _: usize) void {
            p.requestCancel();
        }
    }.hook;
    defer pool.job_hook = null;
    try expectError(error.FillCancelled, pool.run(&fds, &plan));
    try t.expectEqual(@as(u8, 0), dst[0]);
}

test "expert io IoPool.appendContiguousChunks clamps chunk step while kv_offload is active" {
    const t = std.testing;
    const gov = ssd_io_governor.global();
    var pool = IoPool.initWithChunk(t.allocator, 1, 2 << 20);
    defer pool.deinit();
    var buf: [2 << 20]u8 = undefined;
    try pool.appendContiguousChunks(-1, 0, &buf, .none);
    try t.expectEqual(@as(usize, 1), pool.chunks.items.len);

    pool.chunks.clearRetainingCapacity();
    gov.acquireKvOffload();
    defer gov.releaseKvOffload();
    try pool.appendContiguousChunks(-1, 0, &buf, .none);
    const expect_chunks = (buf.len + ssd_io_governor.kv_expert_coalesce_cap - 1) / ssd_io_governor.kv_expert_coalesce_cap;
    try t.expectEqual(expect_chunks, pool.chunks.items.len);
    for (pool.chunks.items) |ch| {
        try t.expect(ch.dst.len <= ssd_io_governor.kv_expert_coalesce_cap);
    }
}

test "expert io FillPool CancelWatch: pre-submit generation bump cancels without lost-cancel window" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try t.allocator.alloc(u8, 65536);
    defer t.allocator.free(payload);
    @memset(payload, 0x3c);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "w.bin", .data = payload });
    const f = try tmp.dir.openFile(t.io, "w.bin", .{});
    defer f.close(t.io);

    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .bounce_cap = 1 << 20, .coalesce_max = 1 << 20, .priority = .prefetch });
    defer pool.destroy();

    const dst = try t.allocator.alloc(u8, payload.len);
    defer t.allocator.free(dst);
    @memset(dst, 0);
    const spans = [_]FillSpan{.{ .file = 0, .offset = 0, .len = payload.len, .dst = dst.ptr }};
    var plan = try FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
    defer plan.deinit();

    var gen = std.atomic.Value(u32).init(7);
    const expected: u32 = 7;
    // Bump generation BEFORE submitWithWatch (simulating detach arriving before pool.submit).
    _ = gen.fetchAdd(1, .release);
    const fds = [_]std.c.fd_t{f.handle};
    try expectError(error.FillCancelled, pool.runWithWatch(&fds, &plan, .{ .ptr = &gen, .expected = expected }));
    // Destination buffer was never overwritten by a cancelled read.
    try t.expectEqual(@as(u8, 0), dst[0]);
}

test "expert io FillPool: P0 yield sleep does not inflate stats pread_ns" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try t.allocator.alloc(u8, 16384);
    defer t.allocator.free(payload);
    @memset(payload, 0x5a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "y.bin", .data = payload });
    const f = try tmp.dir.openFile(t.io, "y.bin", .{});
    defer f.close(t.io);

    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .bounce_cap = 1 << 20, .coalesce_max = 1 << 20, .priority = .prefetch });
    defer pool.destroy();

    const dst = try t.allocator.alloc(u8, payload.len);
    defer t.allocator.free(dst);
    const spans = [_]FillSpan{.{ .file = 0, .offset = 0, .len = payload.len, .dst = dst.ptr }};
    var plan = try FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
    defer plan.deinit();

    // Warm file into OS page cache first so the timed 16 KiB pread is sub-millisecond and flake-free.
    const fds = [_]std.c.fd_t{f.handle};
    try pool.run(&fds, &plan);
    const pread_warm = pool.stats().pread_ns;

    const gov = ssd_io_governor.global();
    gov.enterP0();
    const releaser = try std.Thread.spawn(.{}, struct {
        fn run(g: *ssd_io_governor.Governor) void {
            const req: std.c.timespec = .{ .sec = 0, .nsec = 12_000_000 };
            _ = std.c.nanosleep(&req, null);
            g.exitP0();
        }
    }.run, .{gov});
    defer releaser.join();

    const io_t = std.Io.Threaded.global_single_threaded.io();
    const wall_t0 = std.Io.Timestamp.now(io_t, .boot);
    try pool.run(&fds, &plan);
    const wall_ns: u64 = @intCast(@max(@as(i96, 0), wall_t0.untilNow(io_t, .boot).nanoseconds));
    try t.expectEqualSlices(u8, payload, dst);
    // Worker yielded for the full 8 ms P0 cap (`wall_ns >= 7 ms`), yet measured pread delta excludes that sleep.
    const pread_delta = pool.stats().pread_ns -| pread_warm;
    try t.expect(wall_ns >= 7_000_000);
    try t.expect(pread_delta < 6_000_000);
}

test "expert io FillPlan: rejects malformed strided spans before bounce allocation" {
    const t = std.testing;
    var dst: [256]u8 = undefined;
    // 1. stride < piece with outer > 1 would make spanFileLen < span.len.
    const bad_stride = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 128, .dst = &dst, .strided = .{ .outer = 2, .piece = 64, .stride = 32 } }};
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &bad_stride, 1 << 20, 1, false));
    // 2. outer * piece != len.
    const bad_prod = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 128, .dst = &dst, .strided = .{ .outer = 2, .piece = 32, .stride = 64 } }};
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &bad_prod, 1 << 20, 1, false));
    // 3. outer == 0.
    const bad_outer = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 128, .dst = &dst, .strided = .{ .outer = 0, .piece = 64, .stride = 64 } }};
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &bad_outer, 1 << 20, 1, false));
    // 4. u64 overflow in (outer - 1) * stride + piece must reject with InvalidFillSpan, never wrap or panic.
    const bad_overflow_add = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 128, .dst = &dst, .strided = .{ .outer = 2, .piece = 64, .stride = std.math.maxInt(u64) } }};
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &bad_overflow_add, 1 << 20, 1, false));
    const bad_overflow_mul = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 192, .dst = &dst, .strided = .{ .outer = 3, .piece = 64, .stride = (@as(u64, 1) << 63) + 1 } }};
    try expectError(error.InvalidFillSpan, FillPlan.init(t.allocator, &bad_overflow_mul, 1 << 20, 1, false));
}

test "expert io FillPool CancelWatch: mid-run watch bump + notifyCancelWatch stops remaining jobs without poisoning next run" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const n_jobs: usize = 8;
    const chunk: usize = 16384;
    const payload = try t.allocator.alloc(u8, n_jobs * chunk);
    defer t.allocator.free(payload);
    for (payload, 0..) |*b, i| b.* = @intCast((i * 13 + 7) & 0xff);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "m.bin", .data = payload });
    const f = try tmp.dir.openFile(t.io, "m.bin", .{});
    defer f.close(t.io);

    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 2, .bounce_cap = 1 << 20, .coalesce_max = chunk, .priority = .prefetch });
    defer pool.destroy();

    const dst = try t.allocator.alloc(u8, payload.len);
    defer t.allocator.free(dst);
    @memset(dst, 0);
    var spans: [n_jobs]FillSpan = undefined;
    for (0..n_jobs) |i| {
        spans[i] = .{ .file = 0, .offset = i * chunk, .len = chunk, .dst = dst[i * chunk ..].ptr };
    }
    var plan = try FillPlan.init(t.allocator, &spans, chunk, 1, false);
    defer plan.deinit();

    const Hook = struct {
        var gen: std.atomic.Value(u32) = .init(10);
        var ran: std.atomic.Value(usize) = .init(0);
        fn onJob(p_arg: *FillPool, _: usize) void {
            _ = ran.fetchAdd(1, .monotonic);
            _ = gen.fetchAdd(1, .release);
            p_arg.notifyCancelWatch();
        }
    };
    Hook.gen.store(10, .release);
    Hook.ran.store(0, .release);
    pool.job_hook = Hook.onJob;
    defer pool.job_hook = null;

    const fds = [_]std.c.fd_t{f.handle};
    try expectError(error.FillCancelled, pool.runWithWatch(&fds, &plan, .{ .ptr = &Hook.gen, .expected = 10 }));
    try t.expect(Hook.ran.load(.acquire) <= 2);

    // Subsequent run with matching watch MUST succeed (no poisoned cancel latch).
    pool.job_hook = null;
    @memset(dst, 0);
    const cur = Hook.gen.load(.acquire);
    try pool.runWithWatch(&fds, &plan, .{ .ptr = &Hook.gen, .expected = cur });
    try t.expectEqualSlices(u8, payload, dst);
}

test "expert io FillPool timeline trace emits ssd.pread with layer/dev/batch_id and cpu.bounce_copy with reshuffle_ns" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var path_buf: [std.fs.max_path_bytes:0]u8 = undefined;
    const trace_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/expert_io_trace.jsonl", .{root}, 0);
    try timeline.openPathForTest(trace_path.ptr);
    defer timeline.closeForTest();

    const tile: TileShape = .{ .it = 4, .ot = 4, .n = 32 };
    const tile_bytes: usize = 2 * @as(usize, tile.n);
    const total_bytes: usize = @as(usize, tile.it) * @as(usize, tile.ot) * tile_bytes;
    const payload = try t.allocator.alloc(u8, total_bytes);
    defer t.allocator.free(payload);
    for (payload, 0..) |*b, i| b.* = @intCast((i * 17 + 3) & 0xff);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tiles.bin", .data = payload });
    const f = try tmp.dir.openFile(t.io, "tiles.bin", .{});
    defer f.close(t.io);

    const pool = try FillPool.create(t.allocator, .{ .workers = 1, .queue_capacity = 2, .bounce_cap = 1 << 20, .coalesce_max = 1 << 20 });
    defer pool.destroy();
    const dst = try t.allocator.alloc(u8, total_bytes);
    defer t.allocator.free(dst);
    const spans = [_]FillSpan{.{ .file = 0, .offset = 0, .len = total_bytes, .dst = dst.ptr, .tile = tile }};
    var plan = try FillPlan.init(t.allocator, &spans, 1 << 20, 1, false);
    plan.layer = 7;
    defer plan.deinit();

    const fds = [_]std.c.fd_t{f.handle};
    try pool.run(&fds, &plan);
    timeline.flush();

    try t.expectEqual(@as(u64, 0), timeline.droppedCount());
    const data = try tmp.dir.readFileAlloc(t.io, "expert_io_trace.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        try t.expectEqual(@as(i64, 1), parsed.value.object.get("v").?.integer);
        lines += 1;
    }
    try t.expect(lines >= 1);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.pread\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"layer\":7") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"batch_id\":") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"dev\":\"") != null);
}

// Proof anchor: `proof/expert-stream/ExpertPlacement.lean` (`intermediate_overflow`, `shaped_overflow_witness`),
// `proof/expert-stream/PrefetchGovernor.lean` (`effective_fused`, `large_span_exception`).
test "expert io: checkedRoundUp avoids u64 intermediate overflow and effectiveCoalesceBound matches effective_fused" {
    const t = std.testing;
    const p: u64 = @intCast(pageSize());

    // Exact Lean witness: 2 * 13421773 * 22369621 * 30720 == 2^64 - 4096 (already 4096-aligned).
    const stride = try std.math.mul(u64, 2 * 13421773, 22369621);
    const witness = try std.math.mul(u64, stride, 30720);
    try t.expectEqual(std.math.maxInt(u64) - 4095, witness);
    try t.expectEqual(witness, try checkedRoundUp(witness, 4096));
    try expectError(error.Overflow, checkedRoundUp(witness + 1, 4096));

    // Runtime pageSize() boundary: max aligned multiple succeeds, +1 returns Overflow, pageRoundUp never wraps/panics.
    const max_aligned = std.math.maxInt(u64) - (p - 1);
    try t.expectEqual(max_aligned, try checkedPageRoundUp(max_aligned));
    try t.expectEqual(max_aligned, pageRoundUp(max_aligned));
    try expectError(error.Overflow, checkedPageRoundUp(max_aligned + 1));
    try t.expectEqual(std.math.maxInt(u64), pageRoundUp(max_aligned + 1));
    try expectError(error.Overflow, PageSlab.create(t.allocator, @intCast(max_aligned + 1)));

    // PrefetchGovernor.effective_fused + large_span_exception: @min(requested, @max(window, largest)).
    const gov = ssd_io_governor.global();
    gov.acquireKvOffload();
    defer gov.releaseKvOffload();
    var dummy: [1]u8 = .{0};
    const small = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 256 * 1024, .dst = &dummy }};
    const large = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 1024 * 1024, .dst = &dummy }};
    const huge = [_]FillSpan{.{ .file = 0, .offset = 0, .len = 32 * 1024 * 1024, .dst = &dummy }};
    try t.expectEqual(@as(u64, 512 * 1024), effectiveCoalesceBound(&small, 16 * 1024 * 1024));
    try t.expectEqual(@as(u64, 1024 * 1024), effectiveCoalesceBound(&large, 16 * 1024 * 1024));
    try t.expectEqual(@as(u64, 16 * 1024 * 1024), effectiveCoalesceBound(&huge, 16 * 1024 * 1024));
    // Early return when requested <= window (256 KiB <= 512 KiB).
    try t.expectEqual(@as(u64, 256 * 1024), effectiveCoalesceBound(&huge, 256 * 1024));
}
