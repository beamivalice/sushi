//! Persistent lazily-started worker pool for wide host memcpy and NEON reductions.
const std = @import("std");
const builtin = @import("builtin");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const DType = common.DType;
const WIDE_POOL_MIN_BYTES = common.WIDE_POOL_MIN_BYTES;

const qos_user_interactive: c_uint = 0x21;
extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;

pub fn resolvedWideThreads() usize {
    const cpus = std.Thread.getCpuCount() catch 4;
    return std.math.clamp(cpus / 4, 4, WidePool.MAX_WORKERS);
}

/// Persistent lazily-started worker pool for wide host memcpy and NEON reductions (>= `WIDE_POOL_MIN_BYTES`).
/// Caller participates as worker 0; `max_threads - 1` helper threads are spawned on first parallel dispatch,
/// pinned to `QOS_CLASS_USER_INTERACTIVE` on macOS, sleep on `cv_work` between dispatches, and join cleanly on `destroy`.
pub const WidePool = struct {
    pub const MAX_WORKERS: usize = 12;
    const TaskFn = *const fn (ctx: *const anyopaque, worker_id: usize, num_workers: usize) void;

    // Dedicated cache line for the contended worker-completion atomic written by every helper
    // (`fetchAdd`) and spun on by the dispatching thread, isolated from dispatch/sync traffic.
    done_count: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),

    // Cold lifecycle thread handles on their own cache line.
    threads: [MAX_WORKERS]std.Thread align(std.atomic.cache_line) = undefined,

    // Dispatch/synchronization state grouped on a separate cache line from `done_count` and `threads`.
    mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    cv_work: std.Io.Condition = .init,
    gen: std.atomic.Value(u64) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    task_fn: ?TaskFn = null,
    task_ctx: *const anyopaque = undefined,
    active_workers: usize = 1,
    max_threads: usize,
    num_helpers: usize = 0,
    started: bool = false,

    pub fn create(allocator: std.mem.Allocator, max_threads: usize) !*WidePool {
        const p = try allocator.create(WidePool);
        p.* = .{
            .max_threads = std.math.clamp(max_threads, 1, MAX_WORKERS),
        };
        return p;
    }

    pub fn destroy(self: *WidePool, allocator: std.mem.Allocator) void {
        if (self.num_helpers > 0) {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            self.stop.store(true, .seq_cst);
            self.cv_work.broadcast(io);
            self.mu.unlock(io);
            for (self.threads[0..self.num_helpers]) |thr| thr.join();
            self.num_helpers = 0;
        }
        allocator.destroy(self);
    }

    fn ensureStarted(self: *WidePool) void {
        if (self.started) return;
        self.started = true;
        if (self.max_threads <= 1) return;
        const want = self.max_threads - 1;
        var spawned: usize = 0;
        while (spawned < want) : (spawned += 1) {
            self.threads[spawned] = std.Thread.spawn(.{}, helperMain, .{ self, spawned + 1 }) catch break;
        }
        self.num_helpers = spawned;
    }

    fn helperMain(self: *WidePool, worker_id: usize) void {
        if (builtin.os.tag == .macos) _ = pthread_set_qos_class_self_np(qos_user_interactive, 0);
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen_gen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(io);
            while (self.gen.load(.acquire) == seen_gen and !self.stop.load(.acquire)) {
                self.cv_work.waitUncancelable(io, &self.mu);
            }
            const stop_now = self.stop.load(.acquire);
            const cur_gen = self.gen.load(.acquire);
            self.mu.unlock(io);
            if (stop_now) return;
            seen_gen = cur_gen;
            const func = self.task_fn.?;
            const ctx = self.task_ctx;
            const nw = self.active_workers;
            if (worker_id < nw) func(ctx, worker_id, nw);
            _ = self.done_count.fetchAdd(1, .release);
        }
    }

    fn dispatch(self: ?*WidePool, total_bytes: usize, func: TaskFn, ctx: *const anyopaque) void {
        const pool = self orelse {
            func(ctx, 0, 1);
            return;
        };
        if (pool.max_threads <= 1 or total_bytes < WIDE_POOL_MIN_BYTES) {
            func(ctx, 0, 1);
            return;
        }
        pool.ensureStarted();
        const avail = 1 + pool.num_helpers;
        if (avail <= 1) {
            func(ctx, 0, 1);
            return;
        }
        const chunks_fit = @max(@as(usize, 1), total_bytes / (64 * 1024));
        const nw = @min(avail, chunks_fit);
        if (nw <= 1) {
            func(ctx, 0, 1);
            return;
        }

        const io = std.Io.Threaded.global_single_threaded.io();
        pool.mu.lockUncancelable(io);
        pool.task_fn = func;
        pool.task_ctx = ctx;
        pool.active_workers = nw;
        pool.done_count.store(0, .monotonic);
        pool.gen.store(pool.gen.load(.monotonic) + 1, .release);
        pool.cv_work.broadcast(io);
        pool.mu.unlock(io);

        func(ctx, 0, nw);

        const need = pool.num_helpers;
        var spins: usize = 0;
        while (pool.done_count.load(.acquire) < need) : (spins += 1) {
            if (spins < 100_000) {
                std.atomic.spinLoopHint();
            } else {
                _ = std.c.sched_yield();
            }
        }
    }

    fn workerRange(total_elems: usize, gran: usize, wid: usize, nw: usize) struct { start: usize, end: usize } {
        const groups = (total_elems + gran - 1) / gran;
        const g0 = (groups * wid) / nw;
        const g1 = (groups * (wid + 1)) / nw;
        const start = @min(g0 * gran, total_elems);
        const end = if (wid + 1 == nw) total_elems else @min(g1 * gran, total_elems);
        return .{ .start = start, .end = end };
    }

    pub fn parallelCopy(self: ?*WidePool, dst: []u8, src: []const u8) void {
        if (src.len == 0 or dst.ptr == src.ptr) return;
        std.debug.assert(dst.len >= src.len);
        const Ctx = struct {
            dst: [*]u8,
            src: [*]const u8,
            len: usize,
            fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                const c0: *const @This() = @ptrCast(@alignCast(raw));
                const r = workerRange(c0.len, 64, wid, nw);
                if (r.start < r.end) {
                    @memcpy(c0.dst[r.start..r.end], c0.src[r.start..r.end]);
                }
            }
        };
        const ctx: Ctx = .{ .dst = dst.ptr, .src = src.ptr, .len = src.len };
        dispatch(self, src.len, Ctx.run, @ptrCast(&ctx));
    }

    /// Copies `count` equal-length slices `srcs[0..count]` -> `dsts[0..count]` in one pool barrier.
    pub fn parallelCopyMulti(self: ?*WidePool, dsts: []const [*]u8, srcs: []const [*]const u8, slice_len: usize) void {
        if (slice_len == 0 or dsts.len == 0) return;
        std.debug.assert(dsts.len == srcs.len);
        const Ctx = struct {
            dsts: []const [*]u8,
            srcs: []const [*]const u8,
            slice_len: usize,
            fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                const c0: *const @This() = @ptrCast(@alignCast(raw));
                const r = workerRange(c0.slice_len, 64, wid, nw);
                if (r.start < r.end) {
                    for (c0.dsts, c0.srcs) |d, s| {
                        @memcpy(d[r.start..r.end], s[r.start..r.end]);
                    }
                }
            }
        };
        const ctx: Ctx = .{ .dsts = dsts, .srcs = srcs, .slice_len = slice_len };
        dispatch(self, slice_len * dsts.len, Ctx.run, @ptrCast(&ctx));
    }

    pub fn parallelReduceAdd2(self: ?*WidePool, comptime dt: DType, a: []const u8, b: []const u8, dst: []u8) void {
        const elem_b = comptime dt.elemBytes();
        const total_elems = a.len / elem_b;
        if (total_elems == 0) return;
        const Ctx = struct {
            a: [*]const u8,
            b: [*]const u8,
            dst: [*]u8,
            total_elems: usize,
            fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                const c0: *const @This() = @ptrCast(@alignCast(raw));
                const r = workerRange(c0.total_elems, 32, wid, nw);
                if (r.start < r.end) {
                    const s_off = r.start * elem_b;
                    const len_b = (r.end - r.start) * elem_b;
                    reduce.reduceAddTwoSlice(dt, c0.a[s_off..][0..len_b], c0.b[s_off..][0..len_b], c0.dst[s_off..][0..len_b]);
                }
            }
        };
        const ctx: Ctx = .{ .a = a.ptr, .b = b.ptr, .dst = dst.ptr, .total_elems = total_elems };
        dispatch(self, total_elems * elem_b, Ctx.run, @ptrCast(&ctx));
    }

    pub fn parallelReduceAddInplace(self: ?*WidePool, comptime dt: DType, src: []const u8, dst: []u8) void {
        const elem_b = comptime dt.elemBytes();
        const total_elems = src.len / elem_b;
        if (total_elems == 0) return;
        const Ctx = struct {
            src: [*]const u8,
            dst: [*]u8,
            total_elems: usize,
            fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                const c0: *const @This() = @ptrCast(@alignCast(raw));
                const r = workerRange(c0.total_elems, 32, wid, nw);
                if (r.start < r.end) {
                    const s_off = r.start * elem_b;
                    const len_b = (r.end - r.start) * elem_b;
                    reduce.reduceAddSlice(dt, c0.src[s_off..][0..len_b], c0.dst[s_off..][0..len_b]);
                }
            }
        };
        const ctx: Ctx = .{ .src = src.ptr, .dst = dst.ptr, .total_elems = total_elems };
        dispatch(self, total_elems * elem_b, Ctx.run, @ptrCast(&ctx));
    }

    pub fn parallelReduceSum4(self: ?*WidePool, comptime dt: DType, p0: []const u8, p1: []const u8, p2: []const u8, p3: []const u8, dst: []u8) void {
        const elem_b = comptime dt.elemBytes();
        const total_elems = p0.len / elem_b;
        if (total_elems == 0) return;
        const Ctx = struct {
            p0: [*]const u8,
            p1: [*]const u8,
            p2: [*]const u8,
            p3: [*]const u8,
            dst: [*]u8,
            total_elems: usize,
            fn run(raw: *const anyopaque, wid: usize, nw: usize) void {
                const c0: *const @This() = @ptrCast(@alignCast(raw));
                const r = workerRange(c0.total_elems, 32, wid, nw);
                if (r.start < r.end) {
                    const s_off = r.start * elem_b;
                    const len_b = (r.end - r.start) * elem_b;
                    reduce.reduceSum4Slice(
                        dt,
                        c0.p0[s_off..][0..len_b],
                        c0.p1[s_off..][0..len_b],
                        c0.p2[s_off..][0..len_b],
                        c0.p3[s_off..][0..len_b],
                        c0.dst[s_off..][0..len_b],
                    );
                }
            }
        };
        const ctx: Ctx = .{ .p0 = p0.ptr, .p1 = p1.ptr, .p2 = p2.ptr, .p3 = p3.ptr, .dst = dst.ptr, .total_elems = total_elems };
        dispatch(self, total_elems * elem_b, Ctx.run, @ptrCast(&ctx));
    }
};
