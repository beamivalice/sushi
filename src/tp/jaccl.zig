//! Direct Zig JACCL TB5 RDMA engine (zero MLX, zero C++).
//! Mirrors MLX JACCL MeshGroup, RingGroup, TcpSideChannel, and ibverbs UC transport
//! with native subnet-bound TCP coordinator, EINTR/deadline handling, and JACCL_ORDERED_RS=1.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../log.zig");
const rpc = @import("rpc.zig");

const qos_user_interactive: c_uint = 0x21;
extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;

pub const c = @import("ibv_shim");

pub const MAX_PEERS: usize = 8;
pub const RING_MAX_CONNS: usize = 4;
pub const PIPELINE: usize = 2;
pub const RECV_POOL: usize = 4;
pub const NUM_BUFFERS: usize = 2;
pub const BUFFER_SIZES: usize = 8;
pub const FRAME_SIZE: usize = 4096;
pub const MAX_BUFFER_SIZE: usize = FRAME_SIZE << (BUFFER_SIZES - 1); // 524288
/// Threshold above which MeshGroup switches to the wide sliding-window + multi-threaded reduction path.
pub const WIDE_MIN_BYTES: usize = 1024 * 1024;
pub const WIDE_PIPELINE: usize = 2;
/// Default wide chunk (1920 KiB): 2-deep sliding window keeps 3.75 MiB inflight (< 4 MiB macOS TB5 RX cap)
/// while minimizing per-chunk handshakes and saturating 80 Gbps TB5 links.
pub const WIDE_DEFAULT_CHUNK_BYTES: usize = 1920 * 1024;
pub const WIDE_MAX_CHUNK_BYTES: usize = TB5_MAX_POSTED_RECV_BYTES - FRAME_SIZE;
/// Minimum per-shard bytes for `size > 2` fused RS+AG to fan out across `WidePool` helper threads.
/// Below this (fewer than ~3 full 1920 KiB chunks per shard), helper wakeups hurt more than NEON sum4 gains;
/// 2-rank collectives and unfused gathers always run single-threaded.
pub const WIDE_POOL_SHARD_MIN_BYTES: usize = 4 * 1024 * 1024;
/// Minimum slice size to fan out across `WidePool` helper threads (smaller slices run inline).
pub const WIDE_POOL_MIN_BYTES: usize = 256 * 1024;
/// Apple macOS TB5 `librdma` per-QP posted-recv byte ceiling (`MSV_WINDOW` stays strictly below 4 MiB).
pub const TB5_MAX_POSTED_RECV_BYTES: usize = 4 * 1024 * 1024;

comptime {
    std.debug.assert(WIDE_MAX_CHUNK_BYTES + 2 * Connection.ready_bytes < TB5_MAX_POSTED_RECV_BYTES);
}
pub const MAX_SEND_WR: u32 = 32;
pub const MAX_RECV_WR: u32 = 32;
pub const SEND_WR: u64 = 1;
pub const RECV_WR: u64 = 2;
pub const MESH_RS_MIN_BYTES: usize = 32 * 1024;
pub const MESH_MULTI_WIRE_MIN_BYTES: usize = 512 * 1024;
pub const STALL_CHECK_POLLS: u64 = 1024;
pub const STALL_QUERY_NS: i64 = 100 * std.time.ns_per_ms;
pub const DEFAULT_COLLECTIVE_TIMEOUT_NS: i64 = 30 * std.time.ns_per_s;
pub const DEFAULT_COORD_DEADLINE_MS: i64 = 1_200_000;
pub const DEFAULT_CONNECT_INITIAL_WAIT_MS: i64 = 20;
pub const DEFAULT_CONNECT_MAX_WAIT_MS: i64 = 1000;
/// Budget of a live mode switch's formation; a launch-time formation keeps `DEFAULT_COORD_DEADLINE_MS`.
pub const DEFAULT_FORMATION_DEADLINE_MS: i64 = 1900;
/// An idle wait polls this long before it sleeps, then doubles its sleep from the minimum to the cap.
pub const IDLE_SPIN_NS: i64 = std.time.ns_per_ms;
pub const IDLE_SLEEP_MIN_NS: u32 = 50 * std.time.ns_per_us;
pub const IDLE_SLEEP_MAX_NS: u32 = 2 * std.time.ns_per_ms;

/// ibverbs releases (QP, CQ, PD, MR, device) the kernel refused. A rise across a teardown means leaked RDMA state.
pub var release_failures: std.atomic.Value(u32) = .init(0);

/// Bytes of registered buffers kept allocated because the device refused to release their regions.
pub var pinned_bytes: std.atomic.Value(usize) = .init(0);

fn noteRelease(rc: c_int) void {
    if (rc != 0) _ = release_failures.fetchAdd(1, .monotonic);
}

pub fn resolvedCollectiveTimeoutNs() i64 {
    if (std.c.getenv("SUSHI_TP_COLLECTIVE_TIMEOUT_MS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(i64, s, 10)) |ms| {
            if (ms > 0) return ms *| std.time.ns_per_ms;
        } else |_| {}
    }
    return DEFAULT_COLLECTIVE_TIMEOUT_NS;
}

pub fn resolvedWideThreads() usize {
    const cpus = std.Thread.getCpuCount() catch 4;
    return std.math.clamp(cpus / 4, 4, WidePool.MAX_WORKERS);
}

/// Returns the 64-byte-aligned wire length for `chunk_bytes` if non-zero and strictly below
/// macOS TB5's 4 MiB posted-recv limit (including two 64-byte ready-credit receives); else null.
fn wideChunkWireCap(chunk_bytes: usize) ?usize {
    if (chunk_bytes == 0 or chunk_bytes > TB5_MAX_POSTED_RECV_BYTES) return null;
    const wire = std.mem.alignForward(usize, chunk_bytes, 64);
    if (wire + 2 * Connection.ready_bytes >= TB5_MAX_POSTED_RECV_BYTES) return null;
    return wire;
}

/// Safe sliding-window depth for `chunk_bytes` that stays strictly below macOS TB5's 4 MiB posted-recv limit.
pub fn widePipelineDepth(chunk_bytes: usize) usize {
    const wire = wideChunkWireCap(chunk_bytes) orelse return 1;
    if (chunk_bytes <= WIDE_MAX_CHUNK_BYTES and wire * WIDE_PIPELINE + 2 * Connection.ready_bytes < TB5_MAX_POSTED_RECV_BYTES) {
        return WIDE_PIPELINE;
    }
    return 1;
}

fn validateWideArrived(arr: ArrivedRecv, expected_wire: usize) !u8 {
    if (arr.slot >= WIDE_PIPELINE or arr.byte_len != expected_wire) return error.JacclWcError;
    return arr.slot;
}

/// Exact 64-byte-aligned wire length for chunk `chunk_idx` of a `total_bytes` stream with `chunk_bytes` stride.
pub fn wideChunkWireBytes(chunk_idx: usize, total_bytes: usize, chunk_bytes: usize) usize {
    const off = chunk_idx * chunk_bytes;
    if (off >= total_bytes) return 0;
    const actual = @min(chunk_bytes, total_bytes - off);
    return std.mem.alignForward(usize, actual, 64);
}

pub const DType = enum {
    f32,
    bf16,
    f16,
    u32,
    u8,

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .f32, .u32 => 4,
            .bf16, .f16 => 2,
            .u8 => 1,
        };
    }
};

pub inline fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub inline fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const bias: u32 = 0x7fff +% ((u >> 16) & 1);
    return @truncate((u +% bias) >> 16);
}

pub fn reduceCopySlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    @memcpy(dst_bytes[0..src_bytes.len], src_bytes);
    _ = dt;
}

pub fn reduceAddSlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    if (src_bytes.len < dt.elemBytes()) return;
    std.debug.assert(dst_bytes.len >= src_bytes.len);
    switch (dt) {
        .f32 => {
            const s: [*]const f32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv = @as(*align(1) const Vec8, @ptrCast(d + i)).*;
                const sv = @as(*align(1) const Vec8, @ptrCast(s + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = dv + sv;
            }
            while (i < n) : (i += 1) d[i] += s[i];
        },
        .u32 => {
            const s: [*]const u32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv = @as(*align(1) const Vec8, @ptrCast(d + i)).*;
                const sv = @as(*align(1) const Vec8, @ptrCast(s + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = dv +% sv;
            }
            while (i < n) : (i += 1) d[i] +%= s[i];
        },
        .bf16 => {
            const s: [*]const u16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum_inplace(s, d, src_bytes.len / 2);
        },
        .f16 => {
            const s: [*]const f16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(d + i)).*);
                const sv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(s + i)).*);
                @as(*align(1) V8h, @ptrCast(d + i)).* = @floatCast(dv + sv);
            }
            while (i < n) : (i += 1) d[i] = @floatCast(@as(f32, d[i]) + @as(f32, s[i]));
        },
        .u8 => {
            const n = src_bytes.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const dv = @as(*align(1) const Vec16, @ptrCast(dst_bytes.ptr + i)).*;
                const sv = @as(*align(1) const Vec16, @ptrCast(src_bytes.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = dv +% sv;
            }
            while (i < n) : (i += 1) dst_bytes[i] +%= src_bytes[i];
        },
    }
}

pub fn reduceAddTwoSlice(comptime dt: DType, a_bytes: []const u8, b_bytes: []const u8, dst_bytes: []u8) void {
    if (a_bytes.len < dt.elemBytes()) return;
    std.debug.assert(b_bytes.len >= a_bytes.len and dst_bytes.len >= a_bytes.len);
    switch (dt) {
        .f32 => {
            const a: [*]const f32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = av + bv;
            }
            while (i < n) : (i += 1) d[i] = a[i] + b[i];
        },
        .u32 => {
            const a: [*]const u32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = av +% bv;
            }
            while (i < n) : (i += 1) d[i] = a[i] +% b[i];
        },
        .bf16 => {
            const a: [*]const u16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum2(a, b, d, a_bytes.len / 2);
        },
        .f16 => {
            const a: [*]const f16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(a + i)).*);
                const bv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(b + i)).*);
                @as(*align(1) V8h, @ptrCast(d + i)).* = @floatCast(av + bv);
            }
            while (i < n) : (i += 1) d[i] = @floatCast(@as(f32, a[i]) + @as(f32, b[i]));
        },
        .u8 => {
            const n = a_bytes.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const av = @as(*align(1) const Vec16, @ptrCast(a_bytes.ptr + i)).*;
                const bv = @as(*align(1) const Vec16, @ptrCast(b_bytes.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = av +% bv;
            }
            while (i < n) : (i += 1) dst_bytes[i] = a_bytes[i] +% b_bytes[i];
        },
    }
}

/// Four-rank deterministic rank-ordered sum `(((p0 + p1) + p2) + p3)` in a single pass.
/// Safe when `dst_bytes` aliases any of `p0..p3` (loads all 4 inputs per lane before storing).
pub fn reduceSum4Slice(comptime dt: DType, p0: []const u8, p1: []const u8, p2: []const u8, p3: []const u8, dst_bytes: []u8) void {
    if (p0.len < dt.elemBytes()) return;
    std.debug.assert(p1.len >= p0.len and p2.len >= p0.len and p3.len >= p0.len and dst_bytes.len >= p0.len);
    switch (dt) {
        .bf16 => {
            const a: [*]const u16 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const u16 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const u16 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const u16 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum4(a, b, c0, d0, out, p0.len / 2);
        },
        .f32 => {
            const a: [*]const f32 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const f32 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const f32 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const f32 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                const cv = @as(*align(1) const Vec8, @ptrCast(c0 + i)).*;
                const dv = @as(*align(1) const Vec8, @ptrCast(d0 + i)).*;
                @as(*align(1) Vec8, @ptrCast(out + i)).* = ((av + bv) + cv) + dv;
            }
            while (i < n) : (i += 1) {
                out[i] = ((a[i] + b[i]) + c0[i]) + d0[i];
            }
        },
        .u32 => {
            const a: [*]const u32 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const u32 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const u32 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const u32 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                const cv = @as(*align(1) const Vec8, @ptrCast(c0 + i)).*;
                const dv = @as(*align(1) const Vec8, @ptrCast(d0 + i)).*;
                @as(*align(1) Vec8, @ptrCast(out + i)).* = ((av +% bv) +% cv) +% dv;
            }
            while (i < n) : (i += 1) out[i] = ((a[i] +% b[i]) +% c0[i]) +% d0[i];
        },
        .f16 => {
            const a: [*]const f16 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const f16 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const f16 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const f16 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const ah = @as(*align(1) const V8h, @ptrCast(a + i)).*;
                const bh = @as(*align(1) const V8h, @ptrCast(b + i)).*;
                const ch = @as(*align(1) const V8h, @ptrCast(c0 + i)).*;
                const dh = @as(*align(1) const V8h, @ptrCast(d0 + i)).*;
                const ab: V8h = @floatCast(@as(V8f, @floatCast(ah)) + @as(V8f, @floatCast(bh)));
                const abc: V8h = @floatCast(@as(V8f, @floatCast(ab)) + @as(V8f, @floatCast(ch)));
                const res: V8h = @floatCast(@as(V8f, @floatCast(abc)) + @as(V8f, @floatCast(dh)));
                @as(*align(1) V8h, @ptrCast(out + i)).* = res;
            }
            while (i < n) : (i += 1) {
                const ab: f16 = @floatCast(@as(f32, a[i]) + @as(f32, b[i]));
                const abc: f16 = @floatCast(@as(f32, ab) + @as(f32, c0[i]));
                out[i] = @floatCast(@as(f32, abc) + @as(f32, d0[i]));
            }
        },
        .u8 => {
            const n = p0.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const av = @as(*align(1) const Vec16, @ptrCast(p0.ptr + i)).*;
                const bv = @as(*align(1) const Vec16, @ptrCast(p1.ptr + i)).*;
                const cv = @as(*align(1) const Vec16, @ptrCast(p2.ptr + i)).*;
                const dv = @as(*align(1) const Vec16, @ptrCast(p3.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = ((av +% bv) +% cv) +% dv;
            }
            while (i < n) : (i += 1) {
                dst_bytes[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
            }
        },
    }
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
                    reduceAddTwoSlice(dt, c0.a[s_off..][0..len_b], c0.b[s_off..][0..len_b], c0.dst[s_off..][0..len_b]);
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
                    reduceAddSlice(dt, c0.src[s_off..][0..len_b], c0.dst[s_off..][0..len_b]);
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
                    reduceSum4Slice(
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

/// Result of variable-length byte `allGatherBytes`: concatenated payload buffer + per-rank offsets/lengths.
pub const GatheredBytes = struct {
    data: []u8,
    offsets: [MAX_PEERS]usize = @splat(0),
    lens: [MAX_PEERS]usize = @splat(0),
    size: u32 = 1,

    pub fn slice(self: *const GatheredBytes, r: usize) []const u8 {
        return self.data[self.offsets[r]..][0..self.lens[r]];
    }

    pub fn deinit(self: *GatheredBytes, gpa: std.mem.Allocator) void {
        if (self.data.len > 0) gpa.free(self.data);
        self.* = .{ .data = &.{} };
    }
};

pub fn bufferSizeFromMessage(msg_bytes: usize) struct { sz: usize, bytes: usize } {
    var k: usize = BUFFER_SIZES - 1;
    while (k > 0) : (k -= 1) {
        const bytes = FRAME_SIZE << @intCast(k);
        if (msg_bytes >= bytes) return .{ .sz = k, .bytes = bytes };
    }
    return .{ .sz = 0, .bytes = FRAME_SIZE };
}

const WindowChunkPlan = struct {
    chunk_bytes: usize,
    elems_per_chunk: usize,
    total_chunks: usize,
};

fn windowChunkPlan(count: usize, elem_b: usize) WindowChunkPlan {
    const chunk_bytes = (bufferSizeFromMessage(count * elem_b).bytes / elem_b) * elem_b;
    const elems_per_chunk = chunk_bytes / elem_b;
    const total_chunks = if (count == 0) 0 else (count + elems_per_chunk - 1) / elems_per_chunk;
    return .{
        .chunk_bytes = chunk_bytes,
        .elems_per_chunk = elems_per_chunk,
        .total_chunks = total_chunks,
    };
}

fn twoRankWireBytes(byte_len: usize) usize {
    return std.mem.alignForward(usize, byte_len, 64);
}

fn ringWireBytes(payload_bytes: usize) usize {
    return if (payload_bytes > 0) @max(FRAME_SIZE, std.mem.alignForward(usize, payload_bytes, FRAME_SIZE)) else 0;
}

const RingStepTransfer = struct {
    s_len: usize,
    r_len: usize,
    s_xfer: usize,
    r_xfer: usize,
};

fn ringStepTransfer(
    send_off_elems: usize,
    recv_off_elems: usize,
    chunk_elems: usize,
    total_elems: usize,
    elem_b: usize,
    off_b: usize,
    step_bytes: usize,
) RingStepTransfer {
    const s_elems = if (send_off_elems < total_elems) @min(chunk_elems, total_elems - send_off_elems) else 0;
    const r_elems = if (recv_off_elems < total_elems) @min(chunk_elems, total_elems - recv_off_elems) else 0;
    const s_len = if (off_b < s_elems * elem_b) @min(step_bytes, s_elems * elem_b - off_b) else 0;
    const r_len = if (off_b < r_elems * elem_b) @min(step_bytes, r_elems * elem_b - off_b) else 0;
    return .{
        .s_len = s_len,
        .r_len = r_len,
        .s_xfer = ringWireBytes(s_len),
        .r_xfer = ringWireBytes(r_len),
    };
}

// ── Device Matrix JSON Parsing ─────────────────────────────────────────────

pub const DeviceMatrix = struct {
    allocator: std.mem.Allocator,
    size: usize,
    /// `[src * size + dst]` slice of owned device names (empty for diagonal/null).
    cells: [][]const []const u8,

    pub fn deinit(self: *DeviceMatrix) void {
        for (self.cells) |cell| {
            for (cell) |name| self.allocator.free(name);
            self.allocator.free(cell);
        }
        self.allocator.free(self.cells);
        self.* = undefined;
    }

    pub fn at(self: *const DeviceMatrix, src: usize, dst: usize) []const []const u8 {
        return self.cells[src * self.size + dst];
    }

    pub fn isValidMesh(self: *const DeviceMatrix) bool {
        if (self.size < 2 or self.size > MAX_PEERS) return false;
        var min_wires: usize = std.math.maxInt(usize);
        var max_wires: usize = 0;
        for (0..self.size) |i| {
            for (0..self.size) |j| {
                const c_len = self.at(i, j).len;
                if (i == j) {
                    if (c_len != 0) return false;
                } else {
                    if (c_len == 0) return false;
                    min_wires = @min(min_wires, c_len);
                    max_wires = @max(max_wires, c_len);
                }
            }
        }
        return min_wires >= 1 and min_wires != std.math.maxInt(usize) and max_wires <= RING_MAX_CONNS;
    }

    pub fn meshWires(self: *const DeviceMatrix) usize {
        var min_wires: usize = std.math.maxInt(usize);
        for (0..self.size) |i| {
            for (0..self.size) |j| {
                if (i != j) min_wires = @min(min_wires, self.at(i, j).len);
            }
        }
        return if (min_wires == std.math.maxInt(usize)) 0 else min_wires;
    }

    pub fn isValidRing(self: *const DeviceMatrix, rank: usize) bool {
        if (self.size < 2 or self.size > MAX_PEERS or rank >= self.size) return false;
        const left = (rank + self.size - 1) % self.size;
        const right = (rank + 1) % self.size;
        const nl = self.at(rank, left).len;
        const nr = self.at(rank, right).len;
        if (nl == 0 or nl != nr or nl > RING_MAX_CONNS) return false;
        for (0..self.size) |r| {
            const l = (r + self.size - 1) % self.size;
            const rt = (r + 1) % self.size;
            if (self.at(r, l).len != nl or self.at(r, rt).len != nl) return false;
        }
        return true;
    }
};

pub fn parseDevicesJson(allocator: std.mem.Allocator, raw: []const u8) !DeviceMatrix {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return error.JacclInvalidDevicesJson;
    defer parsed.deinit();
    if (parsed.value != .array) return error.JacclInvalidDevicesJson;
    const rows = parsed.value.array.items;
    const n = rows.len;
    if (n < 2 or n > MAX_PEERS) return error.JacclInvalidDevicesJson;

    const cells = try allocator.alloc([]const []const u8, n * n);
    var filled: usize = 0;
    errdefer {
        for (cells[0..filled]) |cell| {
            for (cell) |name| allocator.free(name);
            allocator.free(cell);
        }
        allocator.free(cells);
    }

    for (rows, 0..) |row_val, i| {
        if (row_val != .array or row_val.array.items.len != n) return error.JacclInvalidDevicesJson;
        for (row_val.array.items, 0..) |entry, j| {
            const idx = i * n + j;
            switch (entry) {
                .null => {
                    if (i != j) {
                        // Off-diagonal null is allowed for ring topologies.
                    }
                    cells[idx] = try allocator.alloc([]const u8, 0);
                    filled += 1;
                },
                .string => |s| {
                    if (i == j or s.len == 0) return error.JacclInvalidDevicesJson;
                    const arr = try allocator.alloc([]const u8, 1);
                    errdefer allocator.free(arr);
                    arr[0] = try allocator.dupe(u8, s);
                    cells[idx] = arr;
                    filled += 1;
                },
                .array => |arr_val| {
                    if (i == j or arr_val.items.len == 0) return error.JacclInvalidDevicesJson;
                    const arr = try allocator.alloc([]const u8, arr_val.items.len);
                    var made: usize = 0;
                    errdefer {
                        for (arr[0..made]) |s| allocator.free(s);
                        allocator.free(arr);
                    }
                    for (arr_val.items, 0..) |elem, k| {
                        if (elem != .string or elem.string.len == 0) return error.JacclInvalidDevicesJson;
                        arr[k] = try allocator.dupe(u8, elem.string);
                        made += 1;
                    }
                    cells[idx] = arr;
                    filled += 1;
                },
                else => return error.JacclInvalidDevicesJson,
            }
        }
    }

    return .{ .allocator = allocator, .size = n, .cells = cells };
}

fn readRegularDevicesFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len) return error.JacclDevicesFileError;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.JacclDevicesFileError;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.JacclDevicesFileError;
    if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.JacclDevicesFileError;
    const limit: usize = 1 << 20;
    if (st.size < 0 or @as(u64, @intCast(st.size)) > limit) return error.JacclDevicesFileError;
    const buf = try allocator.alloc(u8, @intCast(st.size));
    errdefer allocator.free(buf);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.JacclDevicesFileError;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return buf;
    const shrunk = try allocator.realloc(buf, len);
    return shrunk;
}

pub fn loadDevicesJson(allocator: std.mem.Allocator, spec: []const u8) !DeviceMatrix {
    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len > 0 and trimmed[0] == '[') {
        return parseDevicesJson(allocator, trimmed);
    }
    const raw = try readRegularDevicesFile(allocator, trimmed);
    defer allocator.free(raw);
    return parseDevicesJson(allocator, raw);
}

// ── TCP Coordinator (SideChannel) ──────────────────────────────────────────

/// The clock every formation deadline is an instant on.
pub fn monotonicMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

fn sleepMs(ms: i64) void {
    if (ms <= 0) return;
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.sleep(io, .fromMilliseconds(ms), .real) catch {};
}

fn parseHostPort(allocator: std.mem.Allocator, addr: []const u8) !struct { ip_z: [:0]u8, port: u16 } {
    const colon = std.mem.lastIndexOfScalar(u8, addr, ':') orelse return error.JacclInvalidCoordinator;
    const host = std.mem.trim(u8, addr[0..colon], "[] \t");
    const port_str = std.mem.trim(u8, addr[colon + 1 ..], " \t\r\n");
    const port = std.fmt.parseInt(u16, port_str, 10) catch return error.JacclInvalidCoordinator;
    const ip_z = try allocator.allocSentinel(u8, host.len, 0);
    @memcpy(ip_z, host);
    return .{ .ip_z = ip_z, .port = port };
}

fn bindToSubnet(sock: c_int, dst: *const c.struct_sockaddr_in) void {
    var ifap: ?*c.struct_ifaddrs = null;
    if (c.getifaddrs(&ifap) != 0) return;
    defer if (ifap) |p| c.freeifaddrs(p);

    const dst_ip: u32 = dst.sin_addr.s_addr;
    var cur = ifap;
    while (cur) |ifa| : (cur = ifa.ifa_next) {
        const addr = ifa.ifa_addr orelse continue;
        const mask = ifa.ifa_netmask orelse continue;
        if (addr.*.sa_family != c.AF_INET or mask.*.sa_family != c.AF_INET) continue;
        const sin: *const c.struct_sockaddr_in = @ptrCast(@alignCast(addr));
        const smask: *const c.struct_sockaddr_in = @ptrCast(@alignCast(mask));
        if (smask.sin_addr.s_addr == 0) continue;
        if ((sin.sin_addr.s_addr & smask.sin_addr.s_addr) == (dst_ip & smask.sin_addr.s_addr)) {
            var local: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            local.sin_len = @sizeOf(c.struct_sockaddr_in);
            local.sin_family = c.AF_INET;
            local.sin_port = 0;
            local.sin_addr = sin.sin_addr;
            _ = c.bind(sock, @ptrCast(&local), @sizeOf(c.struct_sockaddr_in));
            return;
        }
    }
}

fn setNonBlocking(sock: c_int) !void {
    const flags = std.c.fcntl(sock, std.c.F.GETFL);
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    if (flags < 0 or std.c.fcntl(sock, std.c.F.SETFL, flags | nonblock) < 0) return error.JacclTcpError;
}

fn pollFd(sock: c_int, events: c_short, deadline_ms: i64, cap_ms: ?i64, cancel: ?*const std.atomic.Value(bool)) !void {
    const cap_deadline_ms: i64 = if (cap_ms) |cm| monotonicMs() + cm else 0;
    while (true) {
        if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
        var timeout: c_int = -1;
        const now = monotonicMs();
        if (deadline_ms > 0) {
            const left = deadline_ms - now;
            if (left <= 0) return error.JacclCoordinatorTimeout;
            timeout = @intCast(@min(left, std.math.maxInt(c_int)));
        }
        if (cap_ms != null) {
            const left = cap_deadline_ms - now;
            if (left <= 0) return error.JacclTcpTimeout;
            const capped: c_int = @intCast(@min(left, std.math.maxInt(c_int)));
            timeout = if (timeout < 0) capped else @min(timeout, capped);
        }
        if (cancel != null) {
            timeout = if (timeout < 0) 50 else @min(timeout, 50);
        }
        var pfd = [_]c.struct_pollfd{.{ .fd = sock, .events = events, .revents = 0 }};
        const rc = c.poll(&pfd, 1, timeout);
        if (rc < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.JacclTcpError;
        }
        if (rc == 0) {
            if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
            const after = monotonicMs();
            if (deadline_ms > 0 and after >= deadline_ms) return error.JacclCoordinatorTimeout;
            if (cap_ms != null and after >= cap_deadline_ms) return error.JacclTcpTimeout;
            continue;
        }
        return;
    }
}

fn finishConnect(sock: c_int, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    try pollFd(sock, c.POLLOUT, deadline_ms, 10_000, cancel);
    var err_code: c_int = 0;
    var err_len: c.socklen_t = @sizeOf(c_int);
    if (c.getsockopt(sock, c.SOL_SOCKET, c.SO_ERROR, &err_code, &err_len) != 0) {
        return error.JacclTcpError;
    }
    if (err_code != 0) return error.JacclTcpConnectFailed;
}

/// One non-blocking connect attempt: the connected socket, or null when the peer is not there yet or the wait
/// for it ended (the caller's retry loop then reads the cancel and the deadline).
fn connectOnce(dst: *const c.struct_sockaddr_in, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !?c_int {
    const s = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (s < 0) return error.JacclTcpError;
    errdefer _ = c.close(s);
    // Never a blocking connect: a peer that drops the SYN would hold it past the deadline and a cancel.
    try setNonBlocking(s);
    bindToSubnet(s, dst);
    if (c.connect(s, @ptrCast(dst), @sizeOf(c.struct_sockaddr_in)) == 0) return s;
    const e = std.c._errno().*;
    if (e == @backingInt(std.c.E.INPROGRESS) or e == @backingInt(std.c.E.INTR)) {
        if (finishConnect(s, deadline_ms, cancel)) |_| return s else |_| {}
    }
    _ = c.close(s);
    return null;
}

/// The next connection on a non-blocking listener; one that went away between the poll and the accept is skipped.
fn acceptPeer(listen_sock: c_int, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !c_int {
    while (true) {
        try pollFd(listen_sock, c.POLLIN, deadline_ms, null, cancel);
        const peer_sock = c.accept(listen_sock, null, null);
        if (peer_sock >= 0) return peer_sock;
        const e = std.c._errno().*;
        if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN) or e == @backingInt(std.c.E.CONNABORTED)) continue;
        return error.JacclTcpAcceptFailed;
    }
}

fn tcpSendAll(sock: c_int, buf: []const u8, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    var sent: usize = 0;
    while (sent < buf.len) {
        try pollFd(sock, c.POLLOUT, deadline_ms, null, cancel);
        const n = c.send(sock, buf[sent..].ptr, buf.len - sent, 0);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        sent += @intCast(n);
    }
}

fn tcpRecvAll(sock: c_int, buf: []u8, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    var got: usize = 0;
    while (got < buf.len) {
        try pollFd(sock, c.POLLIN, deadline_ms, null, cancel);
        const n = c.recv(sock, buf[got..].ptr, buf.len - got, 0);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        got += @intCast(n);
    }
}

fn sleepCancelableMs(ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    var rem = ms;
    while (rem > 0) {
        if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
        const step = if (cancel != null) @min(rem, 50) else rem;
        sleepMs(step);
        rem -= step;
    }
    if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
}

/// `JacclCancelled` once the cancel is latched, `JacclCoordinatorTimeout` from `deadline_ms` on (0: no deadline).
fn formationLive(deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
    if (deadline_ms > 0 and monotonicMs() >= deadline_ms) return error.JacclCoordinatorTimeout;
}

/// Rank 0 calls `ready` once its listener is open and before it waits for any other rank, on the forming
/// thread, and never for a formation that is already cancelled or out of time.
pub const Listening = struct {
    ctx: *anyopaque,
    ready: *const fn (ctx: *anyopaque) void,
};

pub const ConnectOptions = struct {
    initial_wait_ms: i64 = DEFAULT_CONNECT_INITIAL_WAIT_MS,
    max_wait_ms: i64 = DEFAULT_CONNECT_MAX_WAIT_MS,
    cancel: ?*const std.atomic.Value(bool) = null,
    listening: ?Listening = null,
    /// `monotonicMs` instant the connect or accept ends at, taken as given in place of a `timeout_ms` window.
    deadline_at_ms: ?i64 = null,
};

fn reportListening(opts: ConnectOptions, deadline_ms: i64) !void {
    try formationLive(deadline_ms, opts.cancel);
    if (opts.listening) |l| l.ready(l.ctx);
}

pub const TcpSideChannel = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    sockets: []c_int,
    timeout_ms: i64,
    io_timeout_ms: i64 = 0,
    /// Monotonic instant every exchange ends at while a formation is in flight; 0 once the group is formed.
    form_deadline_ms: i64 = 0,
    cancel: ?*const std.atomic.Value(bool) = null,

    pub fn init(allocator: std.mem.Allocator, rank: usize, size: usize, coord_addr: []const u8, timeout_ms: i64) !TcpSideChannel {
        return initWithOptions(allocator, rank, size, coord_addr, timeout_ms, .{});
    }

    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        rank: usize,
        size: usize,
        coord_addr: []const u8,
        timeout_ms: i64,
        opts: ConnectOptions,
    ) !TcpSideChannel {
        if (size < 2 or size > MAX_PEERS or rank >= size) return error.JacclInvalidRank;
        const hp = try parseHostPort(allocator, coord_addr);
        defer allocator.free(hp.ip_z);

        const deadline_ms: i64 = if (opts.deadline_at_ms) |d|
            @max(d, 1)
        else if (timeout_ms > 0)
            monotonicMs() +| timeout_ms
        else
            0;
        try formationLive(deadline_ms, opts.cancel);
        const sockets = try allocator.alloc(c_int, size - 1);
        @memset(sockets, -1);
        errdefer {
            for (sockets) |s| if (s >= 0) {
                _ = c.close(s);
            };
            allocator.free(sockets);
        }

        const one: c_int = 1;
        if (rank == 0) {
            const listen_sock = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            if (listen_sock < 0) return error.JacclTcpError;
            defer _ = c.close(listen_sock);

            // Accepted sockets inherit this: no exchange with a peer ever blocks past its deadline.
            try setNonBlocking(listen_sock);
            _ = c.setsockopt(listen_sock, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
            _ = c.setsockopt(listen_sock, c.SOL_SOCKET, c.SO_REUSEPORT, &one, @sizeOf(c_int));

            var addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            addr.sin_len = @sizeOf(c.struct_sockaddr_in);
            addr.sin_family = c.AF_INET;
            addr.sin_port = std.mem.nativeToBig(u16, hp.port);
            if (std.mem.eql(u8, hp.ip_z, "0.0.0.0") or hp.ip_z.len == 0) {
                addr.sin_addr.s_addr = 0;
            } else if (c.inet_pton(c.AF_INET, hp.ip_z.ptr, &addr.sin_addr) != 1) {
                return error.JacclInvalidCoordinator;
            }
            if (c.bind(listen_sock, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) != 0) {
                return error.JacclTcpBindFailed;
            }
            if (c.listen(listen_sock, 16) != 0) {
                return error.JacclTcpListenFailed;
            }
            try reportListening(opts, deadline_ms);

            for (0..size - 1) |_| {
                const peer_sock = try acceptPeer(listen_sock, deadline_ms, opts.cancel);
                errdefer _ = c.close(peer_sock);
                _ = c.setsockopt(peer_sock, c.SOL_SOCKET, c.SO_KEEPALIVE, &one, @sizeOf(c_int));
                var peer_rank_i32: i32 = -1;
                try tcpRecvAll(peer_sock, std.mem.asBytes(&peer_rank_i32), deadline_ms, opts.cancel);
                if (peer_rank_i32 <= 0 or peer_rank_i32 >= @as(i32, @intCast(size))) return error.JacclInvalidRank;
                const idx: usize = @intCast(peer_rank_i32 - 1);
                if (sockets[idx] >= 0) return error.JacclDuplicateRank;
                sockets[idx] = peer_sock;
            }
        } else {
            var dst: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            dst.sin_len = @sizeOf(c.struct_sockaddr_in);
            dst.sin_family = c.AF_INET;
            dst.sin_port = std.mem.nativeToBig(u16, hp.port);
            if (c.inet_pton(c.AF_INET, hp.ip_z.ptr, &dst.sin_addr) != 1) {
                return error.JacclInvalidCoordinator;
            }

            const max_wait = @max(@as(i64, 1), opts.max_wait_ms);
            var wait_ms: i64 = @min(@max(@as(i64, 1), opts.initial_wait_ms), max_wait);
            // Retry across the full coordinator deadline window (aligned with rank 0's accept window).
            const connected_sock = while (true) {
                if (try connectOnce(&dst, deadline_ms, opts.cancel)) |s| break s;
                if (deadline_ms > 0) {
                    const rem = deadline_ms - monotonicMs();
                    if (rem <= 0) return error.JacclCoordinatorTimeout;
                    try sleepCancelableMs(@min(wait_ms, rem), opts.cancel);
                } else {
                    try sleepCancelableMs(wait_ms, opts.cancel);
                }
                wait_ms = @min(wait_ms * 2, max_wait);
            };
            _ = c.setsockopt(connected_sock, c.SOL_SOCKET, c.SO_KEEPALIVE, &one, @sizeOf(c_int));
            sockets[0] = connected_sock;
            const my_rank: i32 = @intCast(rank);
            try tcpSendAll(connected_sock, std.mem.asBytes(&my_rank), deadline_ms, opts.cancel);
        }

        return .{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .sockets = sockets,
            .timeout_ms = timeout_ms,
            .cancel = opts.cancel,
        };
    }

    pub fn deinit(self: *TcpSideChannel) void {
        for (self.sockets) |s| if (s >= 0) {
            _ = c.close(s);
        };
        self.allocator.free(self.sockets);
        self.* = undefined;
    }

    /// Non-blocking check whether any peer TCP side-channel socket has closed or errored.
    pub fn isPeerClosed(self: *const TcpSideChannel) bool {
        for (self.sockets) |sock| {
            if (sock < 0) continue;
            var pfd = [_]c.struct_pollfd{.{ .fd = sock, .events = c.POLLIN, .revents = 0 }};
            const rc = c.poll(&pfd, 1, 0);
            if (rc < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return true;
            }
            if (rc > 0) {
                if ((pfd[0].revents & (c.POLLERR | c.POLLHUP | c.POLLNVAL)) != 0) return true;
                if ((pfd[0].revents & c.POLLIN) != 0) {
                    var b: u8 = 0;
                    const n = c.recv(sock, &b, 1, c.MSG_PEEK | c.MSG_DONTWAIT);
                    if (n == 0) return true;
                    if (n < 0) {
                        const e = std.c._errno().*;
                        if (e != @backingInt(std.c.E.INTR) and e != @backingInt(std.c.E.AGAIN)) return true;
                    }
                }
            }
        }
        return false;
    }

    /// Gathers `src[0..n_bytes]` from every rank into `dst[0 .. size * n_bytes]`.
    pub fn allGather(self: *TcpSideChannel, src: []const u8, dst: []u8) !void {
        const n = src.len;
        if (dst.len < self.size * n) return error.JacclBufferTooSmall;
        const eff_timeout = if (self.io_timeout_ms > 0) self.io_timeout_ms else self.timeout_ms;
        const own_ms: i64 = if (eff_timeout > 0) monotonicMs() + eff_timeout else 0;
        const forming = self.form_deadline_ms > 0 and (own_ms == 0 or self.form_deadline_ms < own_ms);
        const deadline_ms = if (forming) self.form_deadline_ms else own_ms;
        if (self.rank == 0) {
            @memcpy(dst[0..n], src);
            for (1..self.size) |r| {
                try tcpRecvAll(self.sockets[r - 1], dst[r * n ..][0..n], deadline_ms, self.cancel);
            }
            for (1..self.size) |r| {
                try tcpSendAll(self.sockets[r - 1], dst[0 .. self.size * n], deadline_ms, self.cancel);
            }
        } else {
            try tcpSendAll(self.sockets[0], src, deadline_ms, self.cancel);
            try tcpRecvAll(self.sockets[0], dst[0 .. self.size * n], deadline_ms, self.cancel);
        }
    }

    /// Ends the formation window. An exchange that finished after a cancel or past the deadline formed nothing.
    fn endFormation(self: *TcpSideChannel) !void {
        try formationLive(self.form_deadline_ms, self.cancel);
        self.form_deadline_ms = 0;
    }

    pub fn barrier(self: *TcpSideChannel) !void {
        var in_v: u32 = 0;
        var out_buf: [MAX_PEERS * 4]u8 = undefined;
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
    }
};

// ── RDMA SharedBuffer & Connection ─────────────────────────────────────────

const MrSlot = struct {
    pd: *c.ibv_shim_pd,
    mr: ?*c.ibv_shim_mr,
    lkey: u32,
};

pub const SharedBuffer = struct {
    data: [*]u8,
    num_bytes: usize,
    mrs: [MAX_PEERS]MrSlot = undefined,
    mr_count: usize = 0,

    pub fn init(num_bytes: usize) !SharedBuffer {
        const ps_raw = c.sysconf(c._SC_PAGESIZE);
        const page_size: usize = if (ps_raw > 0) @intCast(ps_raw) else 16384;
        var raw: ?*anyopaque = null;
        if (std.c.posix_memalign(&raw, page_size, @max(num_bytes, 1)) != 0 or raw == null) {
            return error.OutOfMemory;
        }
        const ptr: [*]u8 = @ptrCast(raw.?);
        @memset(ptr[0..@max(num_bytes, 1)], 0);
        return .{ .data = ptr, .num_bytes = num_bytes };
    }

    pub fn deinit(self: *SharedBuffer) void {
        var refused = false;
        for (self.mrs[0..self.mr_count]) |slot| {
            const rc = c.ibv_shim_dereg_mr(slot.mr);
            noteRelease(rc);
            refused = refused or rc != 0;
        }
        // The device may still write into a region it did not release: those pages are kept, never reused.
        if (refused) _ = pinned_bytes.fetchAdd(self.num_bytes, .monotonic) else std.c.free(self.data);
        self.* = undefined;
    }

    pub fn registerPd(self: *SharedBuffer, pd: *c.ibv_shim_pd) !void {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return;
        }
        if (self.mr_count >= MAX_PEERS) return error.JacclTooManyPds;
        var info: c.ibv_shim_mr_info = undefined;
        const mr = c.ibv_shim_reg_mr(pd, self.data, self.num_bytes, &info) orelse return error.JacclRegMrFailed;
        self.mrs[self.mr_count] = .{ .pd = pd, .mr = mr, .lkey = info.lkey };
        self.mr_count += 1;
    }

    pub fn lkeyFor(self: *const SharedBuffer, pd: *const c.ibv_shim_pd) u32 {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return slot.lkey;
        }
        unreachable;
    }
};

pub const FailureState = struct {
    failed: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),
    timed_out: std.atomic.Value(bool) = .init(false),

    pub fn isFailed(self: *const FailureState) bool {
        return self.failed.load(.acquire);
    }

    pub fn isCancelled(self: *const FailureState) bool {
        return self.cancelled.load(.acquire);
    }

    pub fn cancel(self: *FailureState) void {
        self.cancelled.store(true, .seq_cst);
    }

    pub fn markFailed(self: *FailureState) void {
        self.failed.store(true, .release);
    }

    pub fn markTimedOut(self: *FailureState) void {
        self.timed_out.store(true, .release);
        self.failed.store(true, .release);
    }

    /// Drops a failure latched by an earlier group and keeps a pending cancel.
    pub fn clearFailure(self: *FailureState) void {
        self.failed.store(false, .release);
        self.timed_out.store(false, .release);
    }

    /// For a caller-owned state between groups: also drops the cancel latch.
    pub fn reset(self: *FailureState) void {
        self.clearFailure();
        self.cancelled.store(false, .seq_cst);
    }
};

pub const FormOptions = struct {
    /// Budget for the whole formation, counted from its start: connect or accept, the destination exchange
    /// and the barriers.
    deadline_ms: i64 = DEFAULT_FORMATION_DEADLINE_MS,
    /// `monotonicMs` instant the formation ends at, in place of `deadline_ms`: a caller that spent part of its
    /// own budget before forming hands over what is left and no new window.
    deadline_at_ms: ?i64 = null,
    /// Caller-owned, so another thread can `cancel()` the formation and later the group's waits.
    /// A cancel pending at entry refuses the formation; the group never frees it.
    failure: ?*FailureState = null,
    listening: ?Listening = null,
    /// The caller has exchanges of its own to fit inside the same deadline and ends the formation with
    /// `JacclGroup.commit`; until then every side-channel exchange ends at that deadline.
    commit_later: bool = false,
};

const Formation = struct {
    failure: *FailureState,
    owns_failure: bool,
    deadline_ms: i64,
    connect: ConnectOptions,

    fn begin(allocator: std.mem.Allocator, opts: FormOptions) !Formation {
        const failure = opts.failure orelse try allocator.create(FailureState);
        if (opts.failure) |f| f.clearFailure() else failure.* = .{};
        // A follower retries often enough to meet a leader that starts listening late in a short budget.
        const now_ms = monotonicMs();
        // Never 0 or less, which the waits read as no deadline at all.
        const end_ms = @max(opts.deadline_at_ms orelse now_ms +| opts.deadline_ms, 1);
        const max_wait = std.math.clamp(@divTrunc(end_ms - now_ms, 32), 5, DEFAULT_CONNECT_MAX_WAIT_MS);
        return .{
            .failure = failure,
            .owns_failure = opts.failure == null,
            .deadline_ms = end_ms,
            .connect = .{
                .initial_wait_ms = @min(DEFAULT_CONNECT_INITIAL_WAIT_MS, max_wait),
                .max_wait_ms = max_wait,
                .cancel = &failure.cancelled,
                .listening = opts.listening,
                .deadline_at_ms = end_ms,
            },
        };
    }

    fn abandon(self: Formation, allocator: std.mem.Allocator) void {
        if (self.owns_failure) allocator.destroy(self.failure);
    }

    fn sideChannel(self: Formation, allocator: std.mem.Allocator, rank: usize, size: usize, coord_addr: []const u8) !TcpSideChannel {
        var sc = try TcpSideChannel.initWithOptions(allocator, rank, size, coord_addr, 0, self.connect);
        sc.form_deadline_ms = self.deadline_ms;
        return sc;
    }
};

pub const ArrivedRecv = struct {
    slot: u8,
    byte_len: u32,
};

pub const Connection = struct {
    ready_received: usize = 0,
    next_ready_offset: usize = 0,
    ctx: ?*c.ibv_shim_context = null,
    pd: ?*c.ibv_shim_pd = null,
    cq: ?*c.ibv_shim_cq = null,
    qp: ?*c.ibv_shim_qp = null,
    src: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest),
    has_src: bool = false,
    failure: ?*FailureState = null,
    timeout_ns: i64 = DEFAULT_COLLECTIVE_TIMEOUT_NS,
    allow_idle_wait: bool = false,
    peer_closed_fn: ?*const fn (ctx: *const anyopaque) bool = null,
    peer_closed_ctx: ?*const anyopaque = null,
    empty_polls: u64 = 0,
    stall_start_ns: i64 = 0,
    last_query_ns: i64 = 0,
    /// Current sleep of an idle wait; 0 while it still polls without sleeping.
    idle_sleep_ns: u32 = 0,
    recv_pool: [RECV_POOL]SharedBuffer = undefined,
    recv_pool_len: usize = 0,
    wide_recv_pool: [WIDE_PIPELINE]SharedBuffer = undefined,
    wide_recv_pool_len: usize = 0,
    wide_recv_buf_bytes: usize = 0,
    arrived: [RECV_POOL]ArrivedRecv = undefined,
    arrived_head: usize = 0,
    arrived_len: usize = 0,
    pending_sends: usize = 0,

    pub fn openDeviceByName(name: []const u8) !Connection {
        if (c.ibv_shim_init() != 0) return error.JacclRdmaUnavailable;
        var num_devs: c_int = 0;
        const list = c.ibv_shim_get_device_list(&num_devs) orelse return error.JacclRdmaUnavailable;
        defer c.ibv_shim_free_device_list(list);

        var i: usize = 0;
        const n: usize = @intCast(@max(num_devs, 0));
        while (i < n) : (i += 1) {
            const dev = list[i] orelse continue;
            const dname_c = c.ibv_shim_get_device_name(dev) orelse continue;
            const dname = std.mem.span(dname_c);
            if (std.mem.eql(u8, dname, name)) {
                const ctx = c.ibv_shim_open_device(dev) orelse return error.JacclDeviceOpenFailed;
                return .{ .ctx = ctx };
            }
        }
        return error.JacclDeviceNotFound;
    }

    fn releaseQueue(self: *Connection) void {
        if (self.qp) |qp| {
            noteRelease(c.ibv_shim_destroy_qp(qp));
            self.qp = null;
        }
        if (self.cq) |cq| {
            noteRelease(c.ibv_shim_destroy_cq(cq));
            self.cq = null;
        }
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
        for (self.recv_pool[0..self.recv_pool_len]) |*b| b.deinit();
        self.recv_pool_len = 0;
    }

    pub fn deinit(self: *Connection) void {
        self.releaseQueue();
        if (self.pd) |pd| noteRelease(c.ibv_shim_dealloc_pd(pd));
        if (self.ctx) |ctx| noteRelease(c.ibv_shim_close_device(ctx));
        self.* = .{};
    }

    pub fn allocPdCqQp(self: *Connection) !void {
        const ctx = self.ctx orelse return;
        self.pd = c.ibv_shim_alloc_pd(ctx) orelse return error.JacclAllocPdFailed;
        try self.allocCqQp();
    }

    fn allocCqQp(self: *Connection) !void {
        const ctx = self.ctx.?;
        self.cq = c.ibv_shim_create_cq(ctx, @intCast(MAX_SEND_WR + MAX_RECV_WR)) orelse return error.JacclCreateCqFailed;
        self.qp = c.ibv_shim_create_qp(ctx, self.pd.?, self.cq.?, MAX_SEND_WR, MAX_RECV_WR) orelse return error.JacclCreateQpFailed;
    }

    pub fn allocRecvPool(self: *Connection) !void {
        const pd = self.pd orelse return;
        if (self.recv_pool_len == RECV_POOL) return;
        for (self.recv_pool_len..RECV_POOL) |i| {
            self.recv_pool[i] = try SharedBuffer.init(MAX_BUFFER_SIZE);
            errdefer self.recv_pool[i].deinit();
            try self.recv_pool[i].registerPd(pd);
            self.recv_pool_len += 1;
        }
    }

    pub fn ensureWideRecvPool(self: *Connection, buf_bytes: usize) !void {
        const pd = self.pd orelse return;
        if (self.wide_recv_pool_len == WIDE_PIPELINE and self.wide_recv_buf_bytes >= buf_bytes) return;
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
        errdefer {
            for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
            self.wide_recv_pool_len = 0;
            self.wide_recv_buf_bytes = 0;
        }
        for (0..WIDE_PIPELINE) |i| {
            self.wide_recv_pool[i] = try SharedBuffer.init(buf_bytes);
            errdefer self.wide_recv_pool[i].deinit();
            try self.wide_recv_pool[i].registerPd(pd);
            self.wide_recv_pool_len += 1;
        }
        self.wide_recv_buf_bytes = buf_bytes;
    }

    pub fn releaseWideRecvPool(self: *Connection) void {
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
    }

    pub fn qpInit(self: *Connection) !void {
        const qp = self.qp orelse return;
        if (c.ibv_shim_qp_init(qp, 1) != 0) return error.JacclQpInitFailed;
    }

    pub fn resetStall(self: *Connection) void {
        self.empty_polls = 0;
        self.stall_start_ns = 0;
        self.idle_sleep_ns = 0;
    }

    fn checkFailureState(self: *const Connection) !void {
        if (self.failure) |f| {
            if (f.isCancelled()) return error.JacclCancelled;
            if (f.isFailed()) return error.JacclPeerFailed;
        }
    }

    pub fn postRecvBytes(self: *Connection, slot: usize, byte_len: usize) !void {
        try self.checkFailureState();
        self.resetStall();
        const buf = &self.recv_pool[slot];
        if (byte_len > buf.num_bytes) return error.JacclRecvTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        if (c.ibv_shim_post_recv(self.qp.?, (RECV_WR << 16) | slot, @intFromPtr(buf.data), @intCast(byte_len), lkey) != 0) {
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
    }

    pub fn postWideRecvBytes(self: *Connection, slot: usize, byte_len: usize) !void {
        try self.checkFailureState();
        self.resetStall();
        if (slot >= self.wide_recv_pool_len) return error.JacclRecvTooLarge;
        const buf = &self.wide_recv_pool[slot];
        if (byte_len > buf.num_bytes) return error.JacclRecvTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        if (c.ibv_shim_post_recv(self.qp.?, (RECV_WR << 16) | slot, @intFromPtr(buf.data), @intCast(byte_len), lkey) != 0) {
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
    }

    pub fn openReady(name: []const u8) !Connection {
        var cn = try Connection.openDeviceByName(name);
        errdefer cn.deinit();
        try cn.allocPdCqQp();
        try cn.allocRecvPool();
        try cn.qpInit();
        return cn;
    }

    comptime {
        std.debug.assert(PIPELINE + 2 <= RECV_POOL and RECV_POOL <= 4);
    }

    const ready_bytes = 64;
    const ready_recv_wr = 3;
    const ready_send_wr = 4;

    fn nextReadyRecvOffset(offset: usize) usize {
        return offset ^ ready_bytes;
    }

    // FIFO on the UC queue: credit, up to PIPELINE payloads, next credit. The two credit receives and
    // the immutable credit send have disjoint regions in the last registered buffer.
    fn postReadyRecv(self: *Connection) !void {
        try self.checkFailureState();
        self.resetStall();
        const buf = &self.recv_pool[RECV_POOL - 1];
        if (c.ibv_shim_post_recv(self.qp.?, ready_recv_wr << 16, @intFromPtr(buf.data + self.next_ready_offset), ready_bytes, buf.lkeyFor(self.pd.?)) != 0) {
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
        self.next_ready_offset = nextReadyRecvOffset(self.next_ready_offset);
    }

    fn announceReady(self: *Connection) !void {
        try self.checkFailureState();
        try self.postReadyRecv();
        try self.checkFailureState();
        const buf = &self.recv_pool[RECV_POOL - 1];
        if (c.ibv_shim_post_send(self.qp.?, ready_send_wr << 16, @intFromPtr(buf.data + 2 * ready_bytes), ready_bytes, buf.lkeyFor(self.pd.?)) != 0) {
            if (self.failure) |f| f.markFailed();
            return error.JacclPostSendFailed;
        }
    }

    pub fn awaitReady(self: *Connection, done: ?*[PIPELINE]usize) !void {
        if (self.ready_received == 0) self.resetStall();
        while (self.ready_received == 0) _ = try self.pollEvents(done);
        self.ready_received -= 1;
    }

    pub fn queryDest(self: *Connection) !c.ibv_shim_dest {
        const ctx = self.ctx orelse return std.mem.zeroes(c.ibv_shim_dest);
        const qp = self.qp orelse return std.mem.zeroes(c.ibv_shim_dest);
        if (!self.has_src) {
            if (c.ibv_shim_query_dest(ctx, qp, 1, 7, &self.src) != 0) return error.JacclQueryDestFailed;
            self.has_src = true;
        }
        return self.src;
    }

    pub fn qpRtrRts(self: *Connection, dst: *const c.ibv_shim_dest) !void {
        const qp = self.qp orelse return;
        if (!self.has_src) _ = try self.queryDest();
        if (c.ibv_shim_qp_rtr(qp, dst, 1, self.src.sgid_index) != 0) return error.JacclQpRtrFailed;
        if (c.ibv_shim_qp_rts(qp, self.src.psn) != 0) return error.JacclQpRtsFailed;
    }

    pub fn postSendBytes(self: *Connection, buf: *const SharedBuffer, byte_len: usize, wr_id: u64) !void {
        try self.checkFailureState();
        self.resetStall();
        if (byte_len > buf.num_bytes) return error.JacclSendTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        if (c.ibv_shim_post_send(self.qp.?, wr_id, @intFromPtr(buf.data), @intCast(byte_len), lkey) != 0) {
            if (self.failure) |f| f.markFailed();
            return error.JacclPostSendFailed;
        }
        self.pending_sends += 1;
    }

    pub fn postSend(self: *Connection, buf: *const SharedBuffer, wr_id: u64) !void {
        return self.postSendBytes(buf, buf.num_bytes, wr_id);
    }

    fn nowNs() i64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
    }

    fn applyWc(self: *Connection, wc: c.ibv_shim_wc, send_buf_done: ?*[PIPELINE]usize) !void {
        if (wc.status != 0) {
            log.warn("[jaccl] wc error status={d} opcode={d} wr_id=0x{x} byte_len={d} qp_num={d} pending_sends={d} arrived_len={d}\n", .{
                wc.status, wc.opcode, wc.wr_id, wc.byte_len, wc.qp_num, self.pending_sends, self.arrived_len,
            });
            if (self.failure) |f| f.failed.store(true, .release);
            return error.JacclWcError;
        }
        const work_type = wc.wr_id >> 16;
        if (work_type == ready_recv_wr) {
            self.ready_received += 1;
        } else if (work_type == ready_send_wr) {} else if (work_type == SEND_WR) {
            if (self.pending_sends == 0) return error.JacclUnexpectedSendWc;
            if (send_buf_done) |done| {
                const b: usize = @intCast((wc.wr_id >> 8) & 0xff);
                if (b >= PIPELINE) return error.JacclUnexpectedSendWc;
                self.pending_sends -= 1;
                done[b] += 1;
            } else {
                self.pending_sends -= 1;
            }
        } else if (work_type == RECV_WR) {
            if (self.arrived_len >= RECV_POOL) return error.JacclRecvQueueOverflow;
            const tail = (self.arrived_head + self.arrived_len) % RECV_POOL;
            self.arrived[tail] = .{
                .slot = @intCast(wc.wr_id & 0xff),
                .byte_len = wc.byte_len,
            };
            self.arrived_len += 1;
        }
    }

    pub fn pollEvents(self: *Connection, send_buf_done: ?*[PIPELINE]usize) !usize {
        try self.checkFailureState();
        if (self.cq) |cq| {
            var wcs: [64]c.ibv_shim_wc = undefined;
            const n_raw = c.ibv_shim_poll_cq(cq, @intCast(wcs.len), &wcs);
            if (n_raw > 0) {
                const n: usize = @intCast(n_raw);
                for (wcs[0..n]) |wc| try self.applyWc(wc, send_buf_done);
                self.resetStall();
                return n;
            } else if (n_raw < 0) {
                if (self.failure) |f| f.markFailed();
                return error.JacclPollFailed;
            }
        }
        try self.stalled(self.cq != null);
        return 0;
    }

    fn drainPendingSends(self: *Connection) !void {
        self.resetStall();
        while (self.pending_sends > 0) {
            _ = try self.pollEvents(null);
        }
    }

    /// One empty poll of a wait: its deadline, the peer checks and the pause before the next poll.
    fn stalled(self: *Connection, has_cq: bool) !void {
        self.empty_polls += 1;
        const short_timeout = self.timeout_ns > 0 and self.timeout_ns < STALL_QUERY_NS;
        const idle_sleeping = self.allow_idle_wait and self.idle_sleep_ns != 0;
        const check_every: u64 = if (!has_cq or short_timeout or idle_sleeping) 1 else STALL_CHECK_POLLS;
        if (self.empty_polls == check_every or (self.empty_polls > check_every and (self.empty_polls & (check_every - 1)) == 0)) {
            const now = nowNs();
            if (self.stall_start_ns == 0) {
                self.stall_start_ns = now;
                self.last_query_ns = now;
            } else {
                if (!self.allow_idle_wait and self.timeout_ns > 0 and now - self.stall_start_ns >= self.timeout_ns) {
                    if (self.failure) |f| f.markTimedOut();
                    return error.JacclCollectiveTimeout;
                }
                if (now - self.last_query_ns >= STALL_QUERY_NS) {
                    self.last_query_ns = now;
                    if (self.qp) |qp| {
                        if (c.ibv_shim_qp_in_error(qp) == 1) {
                            if (self.failure) |f| f.markFailed();
                            return error.JacclQpErrorState;
                        }
                    }
                    if (self.peer_closed_fn) |closed_fn| {
                        if (closed_fn(self.peer_closed_ctx.?)) {
                            if (self.failure) |f| f.markFailed();
                            return error.JacclTcpClosed;
                        }
                    }
                }
            }
            if (self.allow_idle_wait) {
                // The shim has no completion channel to block on: an idle follower sleeps between polls instead,
                // so a cancel or the leader's next message waits at most one sleep.
                if (now - self.stall_start_ns >= IDLE_SPIN_NS) {
                    self.idle_sleep_ns = if (self.idle_sleep_ns == 0) IDLE_SLEEP_MIN_NS else @min(self.idle_sleep_ns * 2, IDLE_SLEEP_MAX_NS);
                    var req: std.c.timespec = .{ .sec = 0, .nsec = self.idle_sleep_ns };
                    _ = std.c.nanosleep(&req, null);
                }
            } else if (!has_cq or self.empty_polls >= STALL_CHECK_POLLS * 16) {
                var req: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
                _ = std.c.nanosleep(&req, null);
            }
        }
    }

    pub fn popArrived(self: *Connection) ?ArrivedRecv {
        if (self.arrived_len == 0) return null;
        const item = self.arrived[self.arrived_head];
        self.arrived_head = (self.arrived_head + 1) % RECV_POOL;
        self.arrived_len -= 1;
        return item;
    }
};

// ── MeshGroup ──────────────────────────────────────────────────────────────

const four_exchange_alignment = 64;

fn fitsFourExchange(payload: usize, capacity: usize) bool {
    // Rounding the capacity down also handles payloads too large to round up.
    return payload <= std.mem.alignBackward(usize, capacity, four_exchange_alignment);
}

const MeshPeer = struct {
    ctx: *anyopaque,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    announce_ready_fn: *const fn (*anyopaque) anyerror!void,
    await_ready_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,

    fn from(comptime T: type, ptr: *T) MeshPeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.recv_pool[slot].data;
            }
            fn arrivedLen(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.arrived_len;
            }
            fn pendingSends(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pending_sends;
            }
            fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postRecvBytes(slot, bytes);
            }
            fn announceReady(ctx: *anyopaque) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.announceReady();
            }
            fn awaitReady(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.awaitReady(done);
            }
            fn pollEvents(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pollEvents(done);
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.popArrived();
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .recv_data_fn = Adapter.recvData,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .announce_ready_fn = Adapter.announceReady,
            .await_ready_fn = Adapter.awaitReady,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
        };
    }

    fn postRecvBytes(self: MeshPeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    fn announceReady(self: MeshPeer) !void {
        return self.announce_ready_fn(self.ctx);
    }
    fn awaitReady(self: MeshPeer, done: ?*[PIPELINE]usize) !void {
        return self.await_ready_fn(self.ctx, done);
    }
    fn pollEvents(self: MeshPeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    fn popArrived(self: MeshPeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
};

const FourExchangeHost = struct {
    ctx: *anyopaque,
    rank: usize,
    peers: []const MeshPeer,
    drain_wire_sends_fn: *const fn (*anyopaque, usize) anyerror!void,
    send_buf_slice_fn: *const fn (*anyopaque, usize, usize) []u8,
    post_send_all_bytes_fn: *const fn (*anyopaque, usize, usize, usize) anyerror!void,

    fn from(comptime T: type, ptr: *T, peers: []const MeshPeer) FourExchangeHost {
        const Adapter = struct {
            fn drainWireSends(ctx: *anyopaque, w: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.drainWireSends(w);
            }
            fn sendBufSlice(ctx: *anyopaque, w: usize, slot: usize) []u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                const b = self.sendBuf(w, slot);
                return b.data[0..b.num_bytes];
            }
            fn postSendAllBytes(ctx: *anyopaque, w: usize, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postSendAllBytes(w, slot, bytes);
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .rank = ptr.rank,
            .peers = peers,
            .drain_wire_sends_fn = Adapter.drainWireSends,
            .send_buf_slice_fn = Adapter.sendBufSlice,
            .post_send_all_bytes_fn = Adapter.postSendAllBytes,
        };
    }
};

const FixedPeer = struct {
    ctx: *anyopaque,
    failure: ?*FailureState,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    post_send_bytes_fn: *const fn (*anyopaque, *const SharedBuffer, usize, u64) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,

    fn from(comptime T: type, ptr: *T) FixedPeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.recv_pool[slot].data;
            }
            fn arrivedLen(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.arrived_len;
            }
            fn pendingSends(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pending_sends;
            }
            fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postRecvBytes(slot, bytes);
            }
            fn postSendBytes(ctx: *anyopaque, tx: *const SharedBuffer, bytes: usize, wr_id: u64) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postSendBytes(tx, bytes, wr_id);
            }
            fn pollEvents(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pollEvents(done);
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.popArrived();
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .failure = if (comptime @hasField(T, "failure")) ptr.failure else null,
            .recv_data_fn = Adapter.recvData,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .post_send_bytes_fn = Adapter.postSendBytes,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
        };
    }

    fn postRecvBytes(self: FixedPeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    fn postSendBytes(self: FixedPeer, tx: *const SharedBuffer, bytes: usize, wr_id: u64) !void {
        return self.post_send_bytes_fn(self.ctx, tx, bytes, wr_id);
    }
    fn pollEvents(self: FixedPeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    fn popArrived(self: FixedPeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
};

/// Peer vtable for the sliding-window wide RDMA engine (used over `Connection` in production
/// and over a strict TB5-invariant loopback simulator in unit tests).
pub const WidePeer = struct {
    ctx: *anyopaque,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    ready_received_fn: *const fn (*anyopaque) usize,
    consume_ready_fn: *const fn (*anyopaque) void,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    announce_ready_fn: *const fn (*anyopaque) anyerror!void,
    await_ready_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,
    reset_stall_fn: *const fn (*anyopaque) void,

    pub fn from(comptime T: type, ptr: *T, comptime use_wide_recv: bool) WidePeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return if (use_wide_recv) self.wide_recv_pool[slot].data else self.recv_pool[slot].data;
            }
            fn readyReceived(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.ready_received;
            }
            fn consumeReady(ctx: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ctx));
                self.ready_received -= 1;
            }
            fn arrivedLen(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.arrived_len;
            }
            fn pendingSends(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pending_sends;
            }
            fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return if (use_wide_recv) self.postWideRecvBytes(slot, bytes) else self.postRecvBytes(slot, bytes);
            }
            fn announceReady(ctx: *anyopaque) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.announceReady();
            }
            fn awaitReady(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.awaitReady(done);
            }
            fn pollEvents(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pollEvents(done);
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.popArrived();
            }
            fn resetStall(ctx: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ctx));
                self.resetStall();
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .recv_data_fn = Adapter.recvData,
            .ready_received_fn = Adapter.readyReceived,
            .consume_ready_fn = Adapter.consumeReady,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .announce_ready_fn = Adapter.announceReady,
            .await_ready_fn = Adapter.awaitReady,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
            .reset_stall_fn = Adapter.resetStall,
        };
    }

    pub fn recvData(self: WidePeer, slot: u8) [*]const u8 {
        return self.recv_data_fn(self.ctx, slot);
    }
    pub fn readyReceived(self: WidePeer) usize {
        return self.ready_received_fn(self.ctx);
    }
    pub fn consumeReady(self: WidePeer) void {
        self.consume_ready_fn(self.ctx);
    }
    pub fn pendingSends(self: WidePeer) usize {
        return self.pending_sends_fn(self.ctx);
    }
    pub fn postRecvBytes(self: WidePeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    pub fn announceReady(self: WidePeer) !void {
        return self.announce_ready_fn(self.ctx);
    }
    pub fn awaitReady(self: WidePeer, done: ?*[PIPELINE]usize) !void {
        return self.await_ready_fn(self.ctx, done);
    }
    pub fn pollEvents(self: WidePeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    pub fn popArrived(self: WidePeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
    pub fn resetStall(self: WidePeer) void {
        self.reset_stall_fn(self.ctx);
    }
};

pub const WideHost = struct {
    ctx: *anyopaque,
    rank: usize,
    peers: []const WidePeer,
    send_buf_fn: *const fn (*anyopaque, usize, usize) [*]u8,
    post_send_peer_fn: *const fn (*anyopaque, usize, usize, usize) anyerror!void,

    pub fn sendBuf(self: WideHost, slot: usize, peer: usize) [*]u8 {
        return self.send_buf_fn(self.ctx, slot, peer);
    }
    pub fn postSendToPeer(self: WideHost, peer: usize, slot: usize, byte_len: usize) !void {
        return self.post_send_peer_fn(self.ctx, peer, slot, byte_len);
    }
};

fn drainWideSends(host: WideHost, send_inflight: *[WIDE_PIPELINE]usize) !void {
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        peer.resetStall();
    }
    while (true) {
        var any = false;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            if (peer.pendingSends() > 0) {
                any = true;
                var done: [PIPELINE]usize = @splat(0);
                _ = try peer.pollEvents(&done);
                for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
            }
        }
        if (!any) break;
    }
}

/// Sliding-window wide direct allReduce (used for TP2 >= 1 MiB, and valid for any mesh size 2..8).
/// Overlaps chunk `r + 1` wire transmission with multi-threaded NEON reduction of chunk `r`.
/// Safe for in-place (`in_ptr == out_ptr`): own rank reads from `sendBuf(r % WIDE_PIPELINE)`.
pub fn wideAllReduceDirectWith(
    comptime dt: DType,
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    count: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    if (count == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = count * elem_b;
    const total_chunks = (count + chunk_elems - 1) / chunk_elems;
    const size = host.peers.len;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));

    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    // Prime chunk 0 recv + credit before waiting for any peer.
    const wire0 = wideChunkWireBytes(0, total_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    const sbuf0 = host.sendBuf(0, 0);
    WidePool.parallelCopy(pool, sbuf0[0..len0], in_ptr[0..len0]);
    if (wire0 > len0) @memset(sbuf0[len0..wire0], 0);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    // Pipeline chunk 1 recv + credit while chunk 0 flies on the wire.
    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, total_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], in_ptr[next_off..][0..next_len]);
                if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        // Chunk `r + 1` (if `pipeline_next`) is now in flight on the wire while we reduce chunk `r`.
        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, total_bytes - r_off);
        const dst_slice = out_ptr[r_off..][0..r_len];
        const own_slice = host.sendBuf(r_slot, 0)[0..r_len];
        if (size == 2) {
            const peer_rank: usize = 1 - host.rank;
            const peer_slice = host.peers[peer_rank].recvData(recv_slots[peer_rank])[0..r_len];
            if (host.rank == 0) {
                WidePool.parallelReduceAdd2(pool, dt, own_slice, peer_slice, dst_slice);
            } else {
                WidePool.parallelReduceAdd2(pool, dt, peer_slice, own_slice, dst_slice);
            }
        } else if (size == 4) {
            var slices: [4][]const u8 = undefined;
            for (0..4) |p| {
                slices[p] = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
            }
            WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
        } else {
            for (0..size) |p| {
                const s = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
                if (p == 0) {
                    WidePool.parallelCopy(pool, dst_slice, s);
                } else {
                    WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                }
            }
        }

        // Slot `r_slot` is consumed; re-post recv + credit for `r + 2` (or run chunk `r + 1` when depth == 1).
        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, total_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            const sbuf = host.sendBuf(0, 0);
            WidePool.parallelCopy(pool, sbuf[0..next_len], in_ptr[next_off..][0..next_len]);
            if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Sliding-window wide sumScatter for TP4 / size > 2: drives all `size - 1` peer TB5 links in parallel,
/// overlapping chunk `r + 1` transfers with multi-threaded 4-way rank-ordered NEON reduction of chunk `r`.
pub fn wideSumScatterWith(
    comptime dt: DType,
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    shard_elems: usize,
    stride_elems: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    staging: []u8,
    pool: ?*WidePool,
) !void {
    if (shard_elems == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = shard_elems * elem_b;
    const total_chunks = (shard_elems + chunk_elems - 1) / chunk_elems;
    const size = host.peers.len;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));
    const our_in = in_ptr + host.rank * stride_elems * elem_b;

    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const stagePeerChunks = struct {
        fn copy(
            h: WideHost,
            slot: usize,
            in_base: [*]const u8,
            stride_b: usize,
            off_b: usize,
            actual_b: usize,
            wire_b: usize,
            wp: ?*WidePool,
        ) void {
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n: usize = 0;
            for (0..h.peers.len) |p| {
                if (p == h.rank) continue;
                dsts[n] = h.sendBuf(slot, p);
                srcs[n] = in_base + p * stride_b + off_b;
                n += 1;
            }
            WidePool.parallelCopyMulti(wp, dsts[0..n], srcs[0..n], actual_b);
            if (wire_b > actual_b) {
                for (dsts[0..n]) |d| @memset(d[actual_b..wire_b], 0);
            }
        }
    }.copy;

    const stride_bytes = stride_elems * elem_b;

    const wire0 = wideChunkWireBytes(0, total_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    stagePeerChunks(host, 0, in_ptr, stride_bytes, 0, len0, wire0, pool);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, total_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                stagePeerChunks(host, next_slot, in_ptr, stride_bytes, next_off, next_len, next_wire, pool);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, total_bytes - r_off);
        const dst_slice = out_ptr[r_off..][0..r_len];
        const own_slice = our_in[r_off..][0..r_len];
        if (size == 4) {
            var slices: [4][]const u8 = undefined;
            for (0..4) |p| {
                slices[p] = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
            }
            WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
        } else {
            const need_stage = (our_in == out_ptr) and (host.rank > 0);
            const own_src: []const u8 = if (need_stage) blk: {
                WidePool.parallelCopy(pool, staging[0..r_len], own_slice);
                break :blk staging[0..r_len];
            } else own_slice;
            for (0..size) |p| {
                const s = if (p == host.rank) own_src else host.peers[p].recvData(recv_slots[p])[0..r_len];
                if (p == 0) {
                    if (s.ptr != dst_slice.ptr) WidePool.parallelCopy(pool, dst_slice, s);
                } else {
                    WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                }
            }
        }

        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, total_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            stagePeerChunks(host, 0, in_ptr, stride_bytes, next_off, next_len, next_wire, pool);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Fused continuous 2-deep sliding-window reduce-scatter + all-gather for TP4 / `size > 2` (`total_chunks >= 2`).
/// Eliminates the inter-phase wire drain and cold allGather handshake while keeping exact rank-ordered parity.
pub fn wideAllSumMeshWith(
    comptime dt: DType,
    sc_host: WideHost,
    ag_host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    shard_elems: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    staging: []u8,
    pool: ?*WidePool,
) !void {
    if (shard_elems == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = shard_elems * elem_b;
    const total_chunks = (shard_elems + chunk_elems - 1) / chunk_elems;
    const size = sc_host.peers.len;
    const shard_out = out_ptr + sc_host.rank * total_bytes;
    if (total_chunks < 2 or depth_in < 2 or widePipelineDepth(chunk_bytes) < 2) {
        try wideSumScatterWith(dt, sc_host, in_ptr, shard_out, shard_elems, shard_elems, chunk_bytes_in, depth_in, staging, pool);
        return wideAllGatherWith(ag_host, shard_out, out_ptr, total_bytes, total_bytes, chunk_bytes, depth_in, pool);
    }

    const total_rounds = 2 * total_chunks;
    const our_in = in_ptr + sc_host.rank * total_bytes;
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const stageRs = struct {
        fn copy(h: WideHost, slot: usize, in_base: [*]const u8, stride_b: usize, off_b: usize, actual_b: usize, wire_b: usize, wp: ?*WidePool) void {
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n: usize = 0;
            for (0..h.peers.len) |p| {
                if (p == h.rank) continue;
                dsts[n] = h.sendBuf(slot, p);
                srcs[n] = in_base + p * stride_b + off_b;
                n += 1;
            }
            WidePool.parallelCopyMulti(wp, dsts[0..n], srcs[0..n], actual_b);
            if (wire_b > actual_b) {
                for (dsts[0..n]) |d| @memset(d[actual_b..wire_b], 0);
            }
        }
    }.copy;

    const roundWire = struct {
        fn get(k: usize, n_chunks: usize, total_b: usize, chunk_b: usize) usize {
            const ci = if (k < n_chunks) k else k - n_chunks;
            return wideChunkWireBytes(ci, total_b, chunk_b);
        }
    }.get;

    const wire0 = roundWire(0, total_chunks, total_bytes, chunk_bytes);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    stageRs(sc_host, 0, in_ptr, total_bytes, 0, len0, wire0, pool);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.awaitReady(null);
    }
    for (sc_host.peers, 0..) |_, p| {
        if (p == sc_host.rank) continue;
        try sc_host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    const wire1 = roundWire(1, total_chunks, total_bytes, chunk_bytes);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.postRecvBytes(1, wire1);
        try peer.announceReady();
    }

    for (0..total_rounds) |r| {
        const r_slot = r % WIDE_PIPELINE;
        const next_c = r + 1;
        const has_next = next_c < total_rounds;
        const next_slot = next_c % WIDE_PIPELINE;
        const next_is_ag = next_c >= total_chunks;
        const next_ci = if (next_is_ag) next_c - total_chunks else next_c;
        const next_off = next_ci * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_ci, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!has_next);
        var next_buf_prepared = !has_next;
        got_data[sc_host.rank] = true;
        sent_next[sc_host.rank] = true;

        for (sc_host.peers, 0..) |peer, p| {
            if (p != sc_host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                if (next_is_ag) {
                    const sbuf = ag_host.sendBuf(next_slot, 0);
                    WidePool.parallelCopy(pool, sbuf[0..next_len], shard_out[next_off..][0..next_len]);
                    if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                } else {
                    stageRs(sc_host, next_slot, in_ptr, total_bytes, next_off, next_len, next_wire, pool);
                }
                next_buf_prepared = true;
            }
            var all_done = true;
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, roundWire(r, total_chunks, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    if (next_is_ag) {
                        try ag_host.postSendToPeer(p, next_slot, next_wire);
                    } else {
                        try sc_host.postSendToPeer(p, next_slot, next_wire);
                    }
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        if (r < total_chunks) {
            const r_off = r * chunk_bytes;
            const r_len = @min(chunk_bytes, total_bytes - r_off);
            const dst_slice = shard_out[r_off..][0..r_len];
            const own_slice = our_in[r_off..][0..r_len];
            if (size == 4) {
                var slices: [4][]const u8 = undefined;
                for (0..4) |p| {
                    slices[p] = if (p == sc_host.rank) own_slice else sc_host.peers[p].recvData(recv_slots[p])[0..r_len];
                }
                WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
            } else {
                const need_stage = (our_in == shard_out) and (sc_host.rank > 0);
                const own_src: []const u8 = if (need_stage) blk: {
                    WidePool.parallelCopy(pool, staging[0..r_len], own_slice);
                    break :blk staging[0..r_len];
                } else own_slice;
                for (0..size) |p| {
                    const s = if (p == sc_host.rank) own_src else sc_host.peers[p].recvData(recv_slots[p])[0..r_len];
                    if (p == 0) {
                        if (s.ptr != dst_slice.ptr) WidePool.parallelCopy(pool, dst_slice, s);
                    } else {
                        WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                    }
                }
            }
        } else {
            const ar = r - total_chunks;
            const r_off = ar * chunk_bytes;
            const r_len = @min(chunk_bytes, total_bytes - r_off);
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n_cp: usize = 0;
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                dsts[n_cp] = out_ptr + p * total_bytes + r_off;
                srcs[n_cp] = peer.recvData(recv_slots[p]);
                n_cp += 1;
            }
            WidePool.parallelCopyMulti(pool, dsts[0..n_cp], srcs[0..n_cp], r_len);
        }

        if (r + 2 < total_rounds) {
            const wire_fut = roundWire(r + 2, total_chunks, total_bytes, chunk_bytes);
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        }
    }

    try drainWideSends(sc_host, &send_inflight);
}

/// Sliding-window wide allGather (fixed equal length `n_bytes` per rank, placed at `out_ptr + p * stride`).
pub fn wideAllGatherWith(
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    n_bytes: usize,
    stride: usize,
    chunk_bytes: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    if (n_bytes == 0) return;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const our_data = out_ptr + host.rank * stride;
    if (in_ptr != our_data) {
        WidePool.parallelCopy(pool, our_data[0..n_bytes], in_ptr[0..n_bytes]);
    }
    const total_chunks = (n_bytes + chunk_bytes - 1) / chunk_bytes;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const wire0 = wideChunkWireBytes(0, n_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, n_bytes);
    const sbuf0 = host.sendBuf(0, 0);
    WidePool.parallelCopy(pool, sbuf0[0..len0], our_data[0..len0]);
    if (wire0 > len0) @memset(sbuf0[len0..wire0], 0);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, n_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, n_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, n_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], our_data[next_off..][0..next_len]);
                if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, n_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, n_bytes - r_off);
        var dsts: [MAX_PEERS][*]u8 = undefined;
        var srcs: [MAX_PEERS][*]const u8 = undefined;
        var n_cp: usize = 0;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            dsts[n_cp] = out_ptr + p * stride + r_off;
            srcs[n_cp] = peer.recvData(recv_slots[p]);
            n_cp += 1;
        }
        WidePool.parallelCopyMulti(pool, dsts[0..n_cp], srcs[0..n_cp], r_len);

        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, n_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            const sbuf = host.sendBuf(0, 0);
            WidePool.parallelCopy(pool, sbuf[0..next_len], our_data[next_off..][0..next_len]);
            if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Sliding-window variable-length byte `allGather` across a full mesh (supports 0-byte ranks and multi-MB ranks
/// with zero wasted zero-padding on asymmetric transfers).
pub fn wideAllGatherVarWith(
    host: WideHost,
    local: []const u8,
    out_data: []u8,
    offsets: []const usize,
    lens: []const usize,
    chunk_bytes: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    const size = host.peers.len;
    std.debug.assert(offsets.len == size and lens.len == size and local.len == lens[host.rank]);
    if (local.len > 0 and local.ptr != out_data.ptr + offsets[host.rank]) {
        WidePool.parallelCopy(pool, out_data[offsets[host.rank]..][0..local.len], local);
    }

    var any_bytes = local.len > 0;
    for (0..size) |p| {
        if (p != host.rank and lens[p] > 0) any_bytes = true;
    }
    if (!any_bytes) return;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;

    const tx_chunks: usize = if (local.len == 0) 0 else (local.len + chunk_bytes - 1) / chunk_bytes;
    var rx_chunks: [MAX_PEERS]usize = @splat(0);
    var rounds: [MAX_PEERS]usize = @splat(0);
    var max_rounds: usize = 0;
    for (0..size) |p| {
        if (p == host.rank) continue;
        rx_chunks[p] = if (lens[p] == 0) 0 else (lens[p] + chunk_bytes - 1) / chunk_bytes;
        rounds[p] = @max(tx_chunks, rx_chunks[p]);
        max_rounds = @max(max_rounds, rounds[p]);
    }
    if (max_rounds == 0) return;

    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), max_rounds));
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    // Round 0 prime on every peer with rounds[p] > 0.
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank or rounds[p] == 0) continue;
        if (0 < rx_chunks[p]) {
            try peer.postRecvBytes(0, wideChunkWireBytes(0, lens[p], chunk_bytes));
        }
        try peer.announceReady();
    }
    const wire0_tx = if (0 < tx_chunks) wideChunkWireBytes(0, local.len, chunk_bytes) else 0;
    if (0 < tx_chunks) {
        const len0 = @min(chunk_bytes, local.len);
        const sbuf0 = host.sendBuf(0, 0);
        WidePool.parallelCopy(pool, sbuf0[0..len0], local[0..len0]);
        if (wire0_tx > len0) @memset(sbuf0[len0..wire0_tx], 0);
    }
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank or rounds[p] == 0) continue;
        try peer.awaitReady(null);
    }
    if (0 < tx_chunks) {
        for (host.peers, 0..) |_, p| {
            if (p == host.rank or rounds[p] == 0) continue;
            try host.postSendToPeer(p, 0, wire0_tx);
            send_inflight[0] += 1;
        }
    }

    // Pipeline round 1 recv + credit on every peer with rounds[p] >= 2.
    if (active_depth == 2) {
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank or rounds[p] < 2) continue;
            if (1 < rx_chunks[p]) {
                try peer.postRecvBytes(1, wideChunkWireBytes(1, lens[p], chunk_bytes));
            }
            try peer.announceReady();
        }
    }

    for (0..max_rounds) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const next_slot = next_c % active_depth;
        const has_next_tx = next_c < tx_chunks;
        const pipeline_any_next = (active_depth == 2) and (next_c < max_rounds);
        const need_tx_buf = pipeline_any_next and has_next_tx;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next_tx) @min(chunk_bytes, local.len - next_off) else 0;
        const next_wire_tx = if (has_next_tx) wideChunkWireBytes(next_c, local.len, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(true);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(true);
        var next_buf_prepared = !need_tx_buf;
        for (0..size) |p| {
            if (p == host.rank) continue;
            if (r < rx_chunks[p]) got_data[p] = false;
            if (active_depth == 2 and next_c < rounds[p]) sent_next[p] = false;
            if (r < rounds[p]) host.peers[p].resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], local[next_off..][0..next_len]);
                if (next_wire_tx > next_len) @memset(sbuf[next_len..next_wire_tx], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, lens[p], chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    if (has_next_tx) {
                        try host.postSendToPeer(p, next_slot, next_wire_tx);
                        send_inflight[next_slot] += 1;
                    }
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank or r >= rx_chunks[p]) continue;
            const r_len = @min(chunk_bytes, lens[p] - r_off);
            WidePool.parallelCopy(pool, out_data[offsets[p] + r_off ..][0..r_len], peer.recvData(recv_slots[p])[0..r_len]);
        }

        if (active_depth == 2) {
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or r + 2 >= rounds[p]) continue;
                if (r + 2 < rx_chunks[p]) {
                    try peer.postRecvBytes(r_slot, wideChunkWireBytes(r + 2, lens[p], chunk_bytes));
                }
                try peer.announceReady();
            }
        } else if (next_c < max_rounds) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or next_c >= rounds[p]) continue;
                if (next_c < rx_chunks[p]) {
                    try peer.postRecvBytes(0, wideChunkWireBytes(next_c, lens[p], chunk_bytes));
                }
                try peer.announceReady();
            }
            if (has_next_tx) {
                const sbuf = host.sendBuf(0, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], local[next_off..][0..next_len]);
                if (next_wire_tx > next_len) @memset(sbuf[next_len..next_wire_tx], 0);
            }
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or next_c >= rounds[p]) continue;
                try peer.awaitReady(null);
            }
            if (has_next_tx) {
                for (host.peers, 0..) |_, p| {
                    if (p == host.rank or next_c >= rounds[p]) continue;
                    try host.postSendToPeer(p, 0, next_wire_tx);
                    send_inflight[0] += 1;
                }
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Every peer posts its receives and announces them before any rank waits for readiness or sends.
fn prepareMeshReceives(peers: []const MeshPeer, rank: usize, chunks: usize, bytes: usize) !void {
    std.debug.assert(chunks <= PIPELINE);
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        for (0..chunks) |slot| try conn.postRecvBytes(slot, bytes);
        try conn.announceReady();
    }
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.awaitReady(null);
    }
}

/// One padded payload to each of three peers, then a rank-ordered BF16 sum or a gather.
fn exchangeFour(comptime op: enum { bf16_sum, gather }, host: FourExchangeHost, w: usize, input: []const u8, out: [*]u8) !void {
    try host.drain_wire_sends_fn(host.ctx, w);
    const local = host.send_buf_slice_fn(host.ctx, w, 0);
    if (!fitsFourExchange(input.len, local.len)) return error.JacclSendTooLarge;
    const bytes = std.mem.alignForward(usize, input.len, four_exchange_alignment);
    @memcpy(local[0..input.len], input);
    @memset(local[input.len..bytes], 0);
    var parts: [4][*]const u8 = undefined;
    parts[host.rank] = local.ptr;
    try prepareMeshReceives(host.peers, host.rank, 1, bytes);
    try host.post_send_all_bytes_fn(host.ctx, w, 0, bytes);
    for (host.peers, 0..) |conn, p| {
        if (p == host.rank) continue;
        while (conn.arrived_len_fn(conn.ctx) == 0 or conn.pending_sends_fn(conn.ctx) != 0) _ = try conn.pollEvents(null);
        parts[p] = conn.recv_data_fn(conn.ctx, conn.popArrived().?.slot);
    }
    switch (op) {
        .bf16_sum => c.ibv_shim_bf16_sum4(@ptrCast(@alignCast(parts[0])), @ptrCast(@alignCast(parts[1])), @ptrCast(@alignCast(parts[2])), @ptrCast(@alignCast(parts[3])), @ptrCast(@alignCast(out)), input.len / 2),
        .gather => for (parts, 0..) |part, rank| @memcpy(out[rank * input.len ..][0..input.len], part[0..input.len]),
    }
}

/// One BF16 hidden row (5,120 elements): the size every decode layer sum carries.
const fixed_sum_bytes = 10240;

fn allFixedQueuesReady(channel: rpc.Channel, local_error: ?anyerror) !bool {
    const ready = [1]u8{@intFromBool(local_error == null)};
    var peers: [4]u8 = undefined;
    try channel.allGather(&ready, &peers);
    if (local_error) |err| log.warn("[jaccl] fixed BF16 queue unavailable: {s}\n", .{@errorName(err)});
    return std.mem.indexOfScalar(u8, &peers, 0) == null;
}

fn primeFixedReceives(conn: FixedPeer) !void {
    for (0..2) |slot| try conn.postRecvBytes(slot, fixed_sum_bytes);
}

fn fixedFailureLatched(peers: []const FixedPeer, rank: usize) bool {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        if (conn.failure) |f| if (f.isFailed() or f.isCancelled()) return true;
    }
    return false;
}

fn latchFixedFailure(peers: []const FixedPeer, rank: usize) void {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        if (conn.failure) |f| f.failed.store(true, .release);
    }
}

fn drainFixedSends(peers: []const FixedPeer, rank: usize) void {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        while (conn.pending_sends_fn(conn.ctx) > 0) {
            _ = conn.pollEvents(null) catch break;
        }
    }
}

/// Sends with no readiness credit: each peer keeps two receives posted, and a slot is re-posted after its
/// reduction and before this rank's next send, which is what lets a peer advance one more sum.
fn sumFourFixed(peers: []const FixedPeer, rank: usize, tx: *SharedBuffer, input: []const u8, out: [*]u8) !void {
    std.debug.assert(input.len == fixed_sum_bytes);
    if (fixedFailureLatched(peers, rank)) return error.JacclPeerFailed;
    @memcpy(tx.data[0..fixed_sum_bytes], input);
    var parts: [4][*]const u16 = undefined;
    var slots: [4]u8 = undefined;
    parts[rank] = @ptrCast(@alignCast(tx.data));
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.postSendBytes(tx, fixed_sum_bytes, SEND_WR << 16);
    }
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        while (conn.arrived_len_fn(conn.ctx) == 0 or conn.pending_sends_fn(conn.ctx) != 0) _ = try conn.pollEvents(null);
        const msg = conn.popArrived().?;
        if (msg.byte_len != fixed_sum_bytes or msg.slot >= 2) {
            // Drain subsequent peers' in-flight sends referencing `tx` before latching failure.
            drainFixedSends(peers, rank);
            latchFixedFailure(peers, rank);
            return error.JacclUnexpectedFixedSum;
        }
        parts[peer] = @ptrCast(@alignCast(conn.recv_data_fn(conn.ctx, msg.slot)));
        slots[peer] = msg.slot;
    }
    c.ibv_shim_bf16_sum4(parts[0], parts[1], parts[2], parts[3], @ptrCast(@alignCast(out)), fixed_sum_bytes / 2);
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.postRecvBytes(slots[peer], fixed_sum_bytes);
    }
}

pub const MeshGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_wires: usize,
    ordered_rs: bool,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    owns_failure: bool = true,
    /// `[wire][peer]` (peer == rank has ctx == null).
    conns: [][]Connection,
    /// Four ranks only: a second queue per peer for fixed-size BF16 sums (`sumFourFixed`).
    fixed_sum_peers: ?[]Connection = null,
    /// `[wire][PIPELINE]` each `MAX_BUFFER_SIZE`, registered to all peer PDs on `wire`.
    send_buffers: [][]SharedBuffer,
    /// `[wire][PIPELINE * size]` (empty when size == 2), `[b * size + peer]` registered to `conns[wire][peer].pd`.
    scatter_send_buffers: [][]SharedBuffer,
    /// `[wire]` each `PIPELINE * MAX_BUFFER_SIZE`.
    staging_mem: [][]u8,
    /// Per-wire 2-slot send rotation for `allReduceTwoRankSingleChunk` so local SEND completion overlaps with next op.
    two_rank_send_slot: [RING_MAX_CONNS]usize = @splat(0),
    two_rank_slot_busy: [RING_MAX_CONNS][PIPELINE]bool = @splat(@splat(false)),
    /// Wide RDMA path (`>= WIDE_MIN_BYTES`): lazily initialized on first wide collective so decode-only
    /// groups pay 0 bytes and 0 extra threads.
    wide_rdma_enabled: bool = true,
    wide_chunk_bytes: usize = WIDE_DEFAULT_CHUNK_BYTES,
    wide_depth: usize = WIDE_PIPELINE,
    wide_ready: bool = false,
    wide_send_buffers: ?[][]SharedBuffer = null,
    wide_scatter_send_buffers: ?[][]SharedBuffer = null,
    wide_staging: ?[][]u8 = null,
    wide_pool: ?*WidePool = null,

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8, ordered_rs: bool, opts: FormOptions) !MeshGroup {
        if (!matrix.isValidMesh()) return error.JacclInvalidMesh;
        const size = matrix.size;
        const n_wires = matrix.meshWires();

        const formation = try Formation.begin(allocator, opts);
        errdefer formation.abandon(allocator);
        const failure_state = formation.failure;
        var sc = try formation.sideChannel(allocator, rank, size, coord_addr);
        errdefer sc.deinit();

        const conns = try allocator.alloc([]Connection, n_wires);
        var conns_made: usize = 0;
        errdefer {
            for (conns[0..conns_made]) |wire| {
                for (wire) |*cn| cn.deinit();
                allocator.free(wire);
            }
            allocator.free(conns);
        }

        const send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var bufs_made: usize = 0;
        errdefer {
            for (send_buffers[0..bufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(send_buffers);
        }

        const scatter_send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var sbufs_made: usize = 0;
        errdefer {
            for (scatter_send_buffers[0..sbufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(scatter_send_buffers);
        }

        const staging_mem = try allocator.alloc([]u8, n_wires);
        var stage_made: usize = 0;
        errdefer {
            for (staging_mem[0..stage_made]) |sm| allocator.free(sm);
            allocator.free(staging_mem);
        }

        for (0..n_wires) |w| {
            const wire = try allocator.alloc(Connection, size);
            @memset(wire, .{});
            conns[w] = wire;
            conns_made += 1;
            for (0..size) |p| {
                if (p == rank) continue;
                wire[p] = try Connection.openReady(matrix.at(rank, p)[w]);
            }

            send_buffers[w] = blk: {
                const mbufs = try allocator.alloc(SharedBuffer, PIPELINE);
                var mb_made: usize = 0;
                errdefer {
                    for (mbufs[0..mb_made]) |*b| b.deinit();
                    allocator.free(mbufs);
                }
                for (mbufs) |*buf| {
                    buf.* = try SharedBuffer.init(MAX_BUFFER_SIZE);
                    mb_made += 1;
                    for (wire) |*cn| if (cn.pd) |pd| try buf.registerPd(pd);
                }
                break :blk mbufs;
            };
            bufs_made += 1;

            if (size > 2) {
                const n_sc_bufs = PIPELINE * size;
                const sbufs = try allocator.alloc(SharedBuffer, n_sc_bufs);
                var sb_made: usize = 0;
                errdefer {
                    for (sbufs[0..sb_made]) |*b| b.deinit();
                    allocator.free(sbufs);
                }
                for (0..PIPELINE) |b| {
                    for (0..size) |p| {
                        const idx = b * size + p;
                        sbufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                        sb_made += 1;
                        if (p != rank) {
                            try sbufs[idx].registerPd(wire[p].pd.?);
                        }
                    }
                }
                scatter_send_buffers[w] = sbufs;
            } else {
                scatter_send_buffers[w] = try allocator.alloc(SharedBuffer, 0);
            }
            sbufs_made += 1;

            staging_mem[w] = try allocator.alloc(u8, PIPELINE * MAX_BUFFER_SIZE);
            stage_made += 1;
        }

        // Exchange destinations across all ranks via coordinator.
        const dest_count = n_wires * size;
        const local_dests = try allocator.alloc(c.ibv_shim_dest, dest_count);
        defer allocator.free(local_dests);
        for (0..n_wires) |w| {
            for (0..size) |p| {
                local_dests[w * size + p] = try conns[w][p].queryDest();
            }
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * dest_count);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_wires) |w| {
            for (0..size) |p| {
                if (p == rank) continue;
                const peer_dest = &all_dests[p * dest_count + w * size + rank];
                try conns[w][p].qpRtrRts(peer_dest);
                try conns[w][p].postReadyRecv();
            }
        }

        try sc.barrier();

        const timeout_ns = resolvedCollectiveTimeoutNs();
        const wide_chunk = WIDE_DEFAULT_CHUNK_BYTES;
        const wide_depth = widePipelineDepth(wide_chunk);

        var self = MeshGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_wires = n_wires,
            .ordered_rs = ordered_rs,
            .side_channel = sc,
            .failure = failure_state,
            .owns_failure = formation.owns_failure,
            .conns = conns,
            .send_buffers = send_buffers,
            .scatter_send_buffers = scatter_send_buffers,
            .staging_mem = staging_mem,
            .wide_rdma_enabled = true,
            .wide_chunk_bytes = wide_chunk,
            .wide_depth = wide_depth,
        };
        for (self.conns) |wire| {
            for (wire) |*cn| {
                cn.failure = failure_state;
                cn.timeout_ns = timeout_ns;
            }
        }
        if (size == 4) try self.openFixedSum();
        errdefer if (self.fixed_sum_peers) |peers| self.closeFixedPeers(peers);
        if (!opts.commit_later) try self.side_channel.endFormation();
        self.side_channel.io_timeout_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);
        return self;
    }

    fn closeFixedPeers(self: *MeshGroup, peers: []Connection) void {
        for (peers) |*conn| conn.releaseQueue();
        self.allocator.free(peers);
    }

    fn makeFixedPeers(self: *MeshGroup, local: *[4]c.ibv_shim_dest) ![]Connection {
        const peers = try self.allocator.alloc(Connection, 4);
        @memset(peers, .{});
        errdefer self.closeFixedPeers(peers);
        for (peers, self.conns[0], 0..) |*conn, *base, peer| {
            if (peer == self.rank) continue;
            // Each extra QP borrows the original PD. Its tentative setup must not mark the live mesh failed.
            conn.* = .{ .ctx = base.ctx, .pd = base.pd };
            try conn.allocCqQp();
            for (0..2) |slot| {
                conn.recv_pool[slot] = try SharedBuffer.init(fixed_sum_bytes);
                conn.recv_pool_len += 1;
                try conn.recv_pool[slot].registerPd(conn.pd.?);
            }
            try conn.qpInit();
            local[peer] = try conn.queryDest();
        }
        return peers;
    }

    fn connectFixedPeers(self: *MeshGroup, peers: []Connection, all: *const [4][4]c.ibv_shim_dest) !void {
        for (peers, 0..) |*conn, peer| {
            if (peer == self.rank) continue;
            try conn.qpRtrRts(&all[peer][self.rank]);
            try primeFixedReceives(FixedPeer.from(Connection, conn));
        }
    }

    /// Opens a dedicated queue per peer for `sumFourFixed`; any rank's failure keeps all four on the credit mesh.
    fn openFixedSum(self: *MeshGroup) !void {
        var local = std.mem.zeroes([4]c.ibv_shim_dest);
        var local_error: ?anyerror = null;
        const peers: ?[]Connection = self.makeFixedPeers(&local) catch |err| blk: {
            local_error = err;
            break :blk null;
        };
        defer if (self.fixed_sum_peers == null) {
            if (peers) |p| self.closeFixedPeers(p);
        };
        const side_ch = rpc.Channel.from(TcpSideChannel, &self.side_channel);
        if (try allFixedQueuesReady(side_ch, local_error)) {
            var all: [4][4]c.ibv_shim_dest = undefined;
            try self.side_channel.allGather(std.mem.asBytes(&local), std.mem.asBytes(&all));
            self.connectFixedPeers(peers.?, &all) catch |err| {
                local_error = err;
            };
            if (try allFixedQueuesReady(side_ch, local_error)) {
                const timeout_ns = self.conns[0][if (self.rank == 0) 1 else 0].timeout_ns;
                for (peers.?) |*conn| {
                    conn.failure = self.failure;
                    conn.timeout_ns = timeout_ns;
                }
                self.fixed_sum_peers = peers;
                log.info("[jaccl] rank {d}: TP4 fixed BF16 sum ready, bytes={d} receive_depth=2\n", .{ self.rank, fixed_sum_bytes });
                return;
            }
        }
        log.warn("[jaccl] rank {d}: TP4 fixed BF16 sum unavailable, using mesh readiness credits\n", .{self.rank});
    }

    pub fn releaseWideBuffers(self: *MeshGroup) void {
        if (self.wide_pool) |p| {
            p.destroy(self.allocator);
            self.wide_pool = null;
        }
        if (self.wide_staging) |ws| {
            for (ws) |sm| self.allocator.free(sm);
            self.allocator.free(ws);
            self.wide_staging = null;
        }
        if (self.wide_scatter_send_buffers) |wsb| {
            for (wsb) |wire| {
                for (wire) |*b| b.deinit();
                self.allocator.free(wire);
            }
            self.allocator.free(wsb);
            self.wide_scatter_send_buffers = null;
        }
        if (self.wide_send_buffers) |wb| {
            for (wb) |wire| {
                for (wire) |*b| b.deinit();
                self.allocator.free(wire);
            }
            self.allocator.free(wb);
            self.wide_send_buffers = null;
        }
        for (self.conns) |wire| {
            for (wire) |*cn| cn.releaseWideRecvPool();
        }
        self.wide_ready = false;
    }

    pub fn ensureWideBuffers(self: *MeshGroup) !void {
        if (self.wide_ready) return;
        const buf_bytes = self.wide_chunk_bytes;
        errdefer self.releaseWideBuffers();

        for (self.conns) |wire| {
            for (wire, 0..) |*cn, p| {
                if (p == self.rank) continue;
                try cn.ensureWideRecvPool(buf_bytes);
            }
        }

        self.wide_send_buffers = blk: {
            const w_send = try self.allocator.alloc([]SharedBuffer, self.n_wires);
            var ws_made: usize = 0;
            errdefer {
                for (w_send[0..ws_made]) |wire| {
                    for (wire) |*b| b.deinit();
                    self.allocator.free(wire);
                }
                self.allocator.free(w_send);
            }
            for (0..self.n_wires) |w| {
                const mbufs = try self.allocator.alloc(SharedBuffer, WIDE_PIPELINE);
                var mb_made: usize = 0;
                errdefer {
                    for (mbufs[0..mb_made]) |*b| b.deinit();
                    self.allocator.free(mbufs);
                }
                for (mbufs) |*buf| {
                    buf.* = try SharedBuffer.init(buf_bytes);
                    mb_made += 1;
                    for (self.conns[w]) |*cn| if (cn.pd) |pd| try buf.registerPd(pd);
                }
                w_send[w] = mbufs;
                ws_made += 1;
            }
            break :blk w_send;
        };

        self.wide_scatter_send_buffers = blk: {
            const w_scatter = try self.allocator.alloc([]SharedBuffer, self.n_wires);
            var wsc_made: usize = 0;
            errdefer {
                for (w_scatter[0..wsc_made]) |wire| {
                    for (wire) |*b| b.deinit();
                    self.allocator.free(wire);
                }
                self.allocator.free(w_scatter);
            }
            for (0..self.n_wires) |w| {
                if (self.size > 2) {
                    const n_sc = WIDE_PIPELINE * self.size;
                    const sbufs = try self.allocator.alloc(SharedBuffer, n_sc);
                    var sb_made: usize = 0;
                    errdefer {
                        for (sbufs[0..sb_made]) |*b| b.deinit();
                        self.allocator.free(sbufs);
                    }
                    for (0..WIDE_PIPELINE) |b| {
                        for (0..self.size) |p| {
                            const idx = b * self.size + p;
                            if (p == self.rank) {
                                sbufs[idx] = try SharedBuffer.init(64);
                                sb_made += 1;
                            } else {
                                sbufs[idx] = try SharedBuffer.init(buf_bytes);
                                sb_made += 1;
                                if (self.conns[w][p].pd) |pd| try sbufs[idx].registerPd(pd);
                            }
                        }
                    }
                    w_scatter[w] = sbufs;
                } else {
                    w_scatter[w] = try self.allocator.alloc(SharedBuffer, 0);
                }
                wsc_made += 1;
            }
            break :blk w_scatter;
        };

        self.wide_staging = blk: {
            const w_stage = try self.allocator.alloc([]u8, self.n_wires);
            var st_made: usize = 0;
            errdefer {
                for (w_stage[0..st_made]) |sm| self.allocator.free(sm);
                self.allocator.free(w_stage);
            }
            for (0..self.n_wires) |w| {
                w_stage[w] = if (self.size > 2 and self.size != 4)
                    try self.allocator.alloc(u8, buf_bytes)
                else
                    try self.allocator.alloc(u8, 0);
                st_made += 1;
            }
            break :blk w_stage;
        };

        if (self.size > 2 and self.n_wires == 1) {
            self.wide_pool = try WidePool.create(self.allocator, resolvedWideThreads());
        }
        self.wide_ready = true;
    }

    pub fn deinit(self: *MeshGroup) void {
        const skip_drain = self.failure.isFailed() or self.failure.isCancelled();
        if (self.fixed_sum_peers) |peers| {
            if (!skip_drain) {
                var fixed_peers: [4]FixedPeer = undefined;
                for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                drainFixedSends(&fixed_peers, self.rank);
            }
            self.closeFixedPeers(peers);
        }
        if (!skip_drain) {
            for (0..self.n_wires) |w| self.drainWireSends(w) catch {};
        }
        // Destroy QPs and CQs before deregistering send/scatter/wide MRs so cancelling mid-collective never
        // leaves active WRs referencing those MRs (which makes `ibv_dereg_mr` fail and leaks pinned pages).
        for (self.conns) |wire| {
            for (wire) |*cn| cn.releaseQueue();
        }
        self.releaseWideBuffers();
        for (self.staging_mem) |sm| self.allocator.free(sm);
        self.allocator.free(self.staging_mem);
        for (self.scatter_send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.scatter_send_buffers);
        for (self.send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.send_buffers);
        for (self.conns) |wire| {
            for (wire) |*cn| cn.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.conns);
        if (self.owns_failure) self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    fn sendBuf(self: *MeshGroup, w: usize, buff: usize) *SharedBuffer {
        return &self.send_buffers[w][buff];
    }

    fn scatterSendBuf(self: *MeshGroup, w: usize, buff: usize, peer: usize) *SharedBuffer {
        return &self.scatter_send_buffers[w][buff * self.size + peer];
    }

    fn postSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        const b = self.sendBuf(w, buff);
        const wr_id = (SEND_WR << 16) | (@as(u64, buff) << 8);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(b, byte_len, wr_id | p);
        }
    }

    fn scatterPostSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        const wr_id = (SEND_WR << 16) | (@as(u64, buff) << 8);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(self.scatterSendBuf(w, buff, p), byte_len, wr_id | p);
        }
    }

    fn pollAll(self: *MeshGroup, w: usize, send_buf_done: ?*[PIPELINE]usize) !void {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            _ = try self.conns[w][p].pollEvents(send_buf_done);
        }
    }

    fn anyPendingSends(self: *MeshGroup, w: usize) bool {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            if (self.conns[w][p].pending_sends > 0) return true;
        }
        return false;
    }

    fn drainWireSends(self: *MeshGroup, w: usize) !void {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            self.conns[w][p].resetStall();
        }
        while (self.anyPendingSends(w)) {
            var done: [PIPELINE]usize = @splat(0);
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (self.conns[w][p].pending_sends == 0) continue;
                _ = try self.conns[w][p].pollEvents(&done);
            }
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }
    }

    pub fn allSum(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const total_bytes = count * elem_b;
        if (dt == .bf16 and total_bytes == fixed_sum_bytes) {
            if (self.fixed_sum_peers) |peers| {
                try self.drainWireSends(0);
                var fixed_peers: [4]FixedPeer = undefined;
                for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                return sumFourFixed(&fixed_peers, self.rank, self.sendBuf(0, 0), in_ptr[0..total_bytes], out_ptr);
            }
        }
        if (self.wide_rdma_enabled and total_bytes >= WIDE_MIN_BYTES) {
            try self.ensureWideBuffers();
        }
        if (self.n_wires > 1 and total_bytes >= MESH_MULTI_WIRE_MIN_BYTES) {
            try self.allSumMultiWire(dt, in_ptr, out_ptr, count);
            return;
        }
        try self.allSumWire(dt, 0, in_ptr, out_ptr, count);
    }

    fn allSumMultiWire(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const per_wire = (count + self.n_wires - 1) / self.n_wires;
        var threads: [RING_MAX_CONNS]std.Thread = undefined;
        var errs: [RING_MAX_CONNS]?anyerror = @splat(null);
        var launched: usize = 0;

        for (1..self.n_wires) |w| {
            const start = w * per_wire;
            if (start >= count) break;
            const c_w = @min(per_wire, count - start);
            const Ctx = struct {
                grp: *MeshGroup,
                wire: usize,
                ip: [*]const u8,
                op: [*]u8,
                cnt: usize,
                err_out: *?anyerror,
                fn run(ctx: @This()) void {
                    ctx.grp.allSumWire(dt, ctx.wire, ctx.ip, ctx.op, ctx.cnt) catch |e| {
                        ctx.err_out.* = e;
                        ctx.grp.failure.failed.store(true, .release);
                    };
                }
            };
            threads[launched] = std.Thread.spawn(.{}, Ctx.run, .{Ctx{
                .grp = self,
                .wire = w,
                .ip = in_ptr + start * elem_b,
                .op = out_ptr + start * elem_b,
                .cnt = c_w,
                .err_out = &errs[launched],
            }}) catch |err| {
                self.failure.failed.store(true, .release);
                for (threads[0..launched]) |thread| thread.join();
                return err;
            };
            launched += 1;
        }
        const c0 = @min(per_wire, count);
        var main_err: ?anyerror = null;
        self.allSumWire(dt, 0, in_ptr, out_ptr, c0) catch |e| {
            main_err = e;
            self.failure.failed.store(true, .release);
        };
        for (0..launched) |i| threads[i].join();
        if (main_err) |e| return e;
        for (errs[0..launched]) |maybe_e| if (maybe_e) |e| return e;
    }

    fn allSumWire(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const n_bytes = count * elem_b;
        if (self.size == 2 and n_bytes <= MAX_BUFFER_SIZE) return self.allReduceTwoRankSingleChunk(dt, w, in_ptr, out_ptr, count);
        if (dt == .bf16 and self.size == 4 and n_bytes <= MESH_RS_MIN_BYTES) {
            var mesh_peers: [4]MeshPeer = undefined;
            for (self.conns[w], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
            return exchangeFour(.bf16_sum, FourExchangeHost.from(MeshGroup, self, &mesh_peers), w, in_ptr[0..n_bytes], out_ptr);
        }
        if (self.wide_rdma_enabled and self.wide_ready and n_bytes >= WIDE_MIN_BYTES) {
            return self.allSumWireWide(dt, w, in_ptr, out_ptr, count);
        }
        const scatter = self.size > 2 and n_bytes > MESH_RS_MIN_BYTES;
        const window = PIPELINE * MAX_BUFFER_SIZE / elem_b;
        var off: usize = 0;
        while (off < count) : (off += window) {
            const len = @min(window, count - off);
            const src = in_ptr + off * elem_b;
            const dst = out_ptr + off * elem_b;
            if (scatter) try self.allReduceScatterGather(dt, w, src, dst, len) else try self.allReduceDirect(dt, w, src, dst, len);
        }
    }

    fn allReduceTwoRankSingleChunk(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const byte_len = count * elem_b;
        const xfer_bytes = twoRankWireBytes(byte_len);
        const peer: usize = 1 - self.rank;
        const conn = &self.conns[w][peer];

        const b = self.two_rank_send_slot[w];
        if (self.two_rank_slot_busy[w][b]) conn.resetStall();
        while (self.two_rank_slot_busy[w][b]) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }

        try conn.postRecvBytes(0, xfer_bytes);
        try conn.announceReady();
        var completed: [PIPELINE]usize = @splat(0);
        try conn.awaitReady(&completed);
        for (completed, 0..) |n, i| if (n != 0) {
            self.two_rank_slot_busy[w][i] = false;
        };
        const send_buf = self.sendBuf(w, b);
        @memcpy(send_buf.data[0..byte_len], in_ptr[0..byte_len]);
        try conn.postSendBytes(send_buf, xfer_bytes, (SEND_WR << 16) | (@as(u64, b) << 8) | peer);
        self.two_rank_slot_busy[w][b] = true;
        self.two_rank_send_slot[w] = (b + 1) % PIPELINE;

        var arrived = false;
        while (!arrived) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
            if (conn.popArrived()) |arr| {
                arrived = true;
                const recv_slice = conn.recv_pool[arr.slot].data[0..byte_len];
                const send_slice = send_buf.data[0..byte_len];
                const dst_slice = out_ptr[0..byte_len];
                if (self.rank == 0) {
                    reduceAddTwoSlice(dt, send_slice, recv_slice, dst_slice);
                } else {
                    reduceAddTwoSlice(dt, recv_slice, send_slice, dst_slice);
                }
            }
        }
    }

    fn prepareReceives(self: *MeshGroup, w: usize, chunks: usize, bytes: usize) !void {
        std.debug.assert(self.conns[w].len <= MAX_PEERS);
        var mesh_peers: [MAX_PEERS]MeshPeer = undefined;
        for (self.conns[w], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
        try prepareMeshReceives(mesh_peers[0..self.conns[w].len], self.rank, chunks, bytes);
    }

    fn allReduceDirect(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        try self.drainWireSends(w);
        const elem_b = dt.elemBytes();
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            const src_slice = in_ptr[off * elem_b ..][0..byte_len];
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], src_slice);
            @memcpy(self.sendBuf(w, buff).data[0..byte_len], src_slice);
            try self.postSendAllBytes(w, buff, chunk_bytes);
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, null);

            while (reduce_chunk < total_chunks) {
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][reduce_chunk * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }
        }
    }

    fn sumScatter(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        if (self.ordered_rs) {
            try self.sumScatterOrdered(dt, w, in_ptr, out_ptr, count, stride_elems);
        } else {
            try self.sumScatterUnordered(dt, w, in_ptr, out_ptr, count, stride_elems);
        }
    }

    fn sumScatterOrdered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], our_chunk[off * elem_b ..][0..byte_len]);
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, null);

            while (reduce_chunk < total_chunks) {
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][reduce_chunk * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }
        }
    }

    fn sumScatterUnordered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var write_off: [MAX_PEERS]usize = @splat(0);

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
        }

        if (out_ptr != our_chunk) {
            @memcpy(out_ptr[0 .. count * elem_b], our_chunk[0 .. count * elem_b]);
        }

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < count) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, null);

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < count) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const elems = @min(n_per_chunk, count - write_off[p]);
                    const byte_len = elems * elem_b;
                    reduceAddSlice(dt, self.conns[w][p].recv_pool[arr.slot].data[0..byte_len], out_ptr[write_off[p] * elem_b ..][0..byte_len]);
                    write_off[p] += elems;
                }
            }
        }
    }

    fn allReduceScatterGather(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const chunk = count / self.size;
        const base = chunk * self.size;
        if (chunk > 0) {
            const shard = out_ptr + self.rank * chunk * elem_b;
            try self.sumScatter(dt, w, in_ptr, shard, chunk, chunk);
            try self.allGatherWire(w, shard, out_ptr, chunk * elem_b, chunk * elem_b);
        }
        if (base < count) {
            try self.allReduceDirect(dt, w, in_ptr + base * elem_b, out_ptr + base * elem_b, count - base);
        }
    }

    const MeshWideCtx = struct {
        grp: *MeshGroup,
        wire: usize,
        use_wide: bool,
        use_scatter: bool,

        fn sendBuf(raw: *anyopaque, slot: usize, peer: usize) [*]u8 {
            const c0: *MeshWideCtx = @ptrCast(@alignCast(raw));
            if (c0.use_wide) {
                if (c0.use_scatter) return c0.grp.wide_scatter_send_buffers.?[c0.wire][slot * c0.grp.size + peer].data;
                return c0.grp.wide_send_buffers.?[c0.wire][slot].data;
            }
            if (c0.use_scatter) return c0.grp.scatterSendBuf(c0.wire, slot, peer).data;
            return c0.grp.sendBuf(c0.wire, slot).data;
        }

        fn postSendPeer(raw: *anyopaque, peer: usize, slot: usize, byte_len: usize) !void {
            const c0: *MeshWideCtx = @ptrCast(@alignCast(raw));
            const buf: *const SharedBuffer = if (c0.use_wide)
                (if (c0.use_scatter) &c0.grp.wide_scatter_send_buffers.?[c0.wire][slot * c0.grp.size + peer] else &c0.grp.wide_send_buffers.?[c0.wire][slot])
            else
                (if (c0.use_scatter) c0.grp.scatterSendBuf(c0.wire, slot, peer) else c0.grp.sendBuf(c0.wire, slot));
            const wr_id = (SEND_WR << 16) | (@as(u64, slot) << 8) | peer;
            try c0.grp.conns[c0.wire][peer].postSendBytes(buf, byte_len, wr_id);
        }
    };

    fn allSumWireWide(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        try self.drainWireSends(w);
        const elem_b = dt.elemBytes();
        var peers_buf: [MAX_PEERS]WidePeer = undefined;
        for (self.conns[w], 0..) |*cn, i| peers_buf[i] = WidePeer.from(Connection, cn, true);
        const peers = peers_buf[0..self.size];

        if (self.size == 2) {
            var wctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = false };
            const host: WideHost = .{
                .ctx = @ptrCast(&wctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            // Single-threaded 1920 KiB saturates 2-rank TB5; WidePool only adds helper wakeup overhead.
            return wideAllReduceDirectWith(dt, host, in_ptr, out_ptr, count, self.wide_chunk_bytes, self.wide_depth, null);
        }

        // TP4 / size > 2: ONE outer reduce-scatter + ONE outer all-gather across the entire wide tensor,
        // driving all `size - 1` TB5 links simultaneously with sliding-window pipelining.
        const chunk = count / self.size;
        const base = chunk * self.size;
        const pool: ?*WidePool = if (self.n_wires == 1 and chunk * elem_b >= WIDE_POOL_SHARD_MIN_BYTES) self.wide_pool else null;
        if (chunk > 0) {
            var sc_ctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = true };
            const sc_host: WideHost = .{
                .ctx = @ptrCast(&sc_ctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = false };
            const ag_host: WideHost = .{
                .ctx = @ptrCast(&ag_ctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            var empty_stg: [0]u8 = .{};
            const stg: []u8 = if (self.wide_staging) |ws| ws[w] else &empty_stg;
            try wideAllSumMeshWith(dt, sc_host, ag_host, in_ptr, out_ptr, chunk, self.wide_chunk_bytes, self.wide_depth, stg, pool);
        }
        if (base < count) {
            try self.allReduceDirect(dt, w, in_ptr + base * elem_b, out_ptr + base * elem_b, count - base);
        }
    }

    pub fn allGather(self: *MeshGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        if (n_bytes == 0) return;
        if (self.size == 4 and fitsFourExchange(n_bytes, MAX_BUFFER_SIZE)) {
            var mesh_peers: [4]MeshPeer = undefined;
            for (self.conns[0], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
            return exchangeFour(.gather, FourExchangeHost.from(MeshGroup, self, &mesh_peers), 0, in_ptr[0..n_bytes], out_ptr);
        }
        if (self.wide_rdma_enabled and n_bytes >= WIDE_MIN_BYTES) {
            try self.ensureWideBuffers();
            try self.drainWireSends(0);
            var peers_buf: [MAX_PEERS]WidePeer = undefined;
            for (self.conns[0], 0..) |*cn, i| peers_buf[i] = WidePeer.from(Connection, cn, true);
            var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = 0, .use_wide = true, .use_scatter = false };
            const host: WideHost = .{
                .ctx = @ptrCast(&ag_ctx),
                .rank = self.rank,
                .peers = peers_buf[0..self.size],
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            return wideAllGatherWith(host, in_ptr, out_ptr, n_bytes, n_bytes, self.wide_chunk_bytes, self.wide_depth, null);
        }
        const window = PIPELINE * MAX_BUFFER_SIZE;
        var off: usize = 0;
        while (off < n_bytes) : (off += window) {
            try self.allGatherWire(0, in_ptr + off, out_ptr + off, @min(window, n_bytes - off), n_bytes);
        }
    }

    pub fn allGatherVar(self: *MeshGroup, local: []const u8, out_data: []u8, offsets: []const usize, lens: []const usize) !void {
        var max_len: usize = 0;
        for (lens) |l| max_len = @max(max_len, l);
        if (max_len == 0) return;
        try self.drainWireSends(0);
        const use_wide = self.wide_rdma_enabled and max_len >= WIDE_MIN_BYTES;
        if (use_wide) try self.ensureWideBuffers();
        var peers_buf: [MAX_PEERS]WidePeer = undefined;
        for (self.conns[0], 0..) |*cn, i| {
            peers_buf[i] = if (use_wide) WidePeer.from(Connection, cn, true) else WidePeer.from(Connection, cn, false);
        }
        var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = 0, .use_wide = use_wide, .use_scatter = false };
        const host: WideHost = .{
            .ctx = @ptrCast(&ag_ctx),
            .rank = self.rank,
            .peers = peers_buf[0..self.size],
            .send_buf_fn = MeshWideCtx.sendBuf,
            .post_send_peer_fn = MeshWideCtx.postSendPeer,
        };
        const chunk_b = if (use_wide) self.wide_chunk_bytes else MAX_BUFFER_SIZE;
        const depth = if (use_wide) self.wide_depth else PIPELINE;
        try wideAllGatherVarWith(host, local, out_data, offsets, lens, chunk_b, depth, null);
    }

    fn allGatherWire(self: *MeshGroup, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize, stride: usize) !void {
        try self.drainWireSends(w);
        const our_data = out_ptr + self.rank * stride;
        if (in_ptr != our_data) {
            @memcpy(our_data[0..n_bytes], in_ptr[0..n_bytes]);
        }

        const plan = windowChunkPlan(n_bytes, 1);
        const n_chunk = plan.chunk_bytes;
        const total_chunks = plan.total_chunks;

        var write_off: [MAX_PEERS]usize = @splat(0);

        try self.prepareReceives(w, total_chunks, n_chunk);

        for (0..total_chunks) |buff| {
            const off = buff * n_chunk;
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(self.sendBuf(w, buff).data[0..len], our_data[off..][0..len]);
            try self.postSendAllBytes(w, buff, n_chunk);
        }

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < n_bytes) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, null);

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < n_bytes) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const len = @min(n_chunk, n_bytes - write_off[p]);
                    @memcpy(out_ptr[p * stride + write_off[p] ..][0..len], self.conns[w][p].recv_pool[arr.slot].data[0..len]);
                    write_off[p] += len;
                }
            }
        }
    }
};

// ── RingGroup ──────────────────────────────────────────────────────────────

pub const RingGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_conns: usize,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    owns_failure: bool = true,
    left: []Connection,
    right: []Connection,
    /// `[buff * 2 * n_conns + dir * n_conns + wire]` (dir: 0=right/send_to_right, 1=left/send_to_left), each `MAX_BUFFER_SIZE`.
    send_buffers: []SharedBuffer,

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8, opts: FormOptions) !RingGroup {
        if (!matrix.isValidRing(rank)) return error.JacclInvalidRing;
        const size = matrix.size;
        const left_rank = (rank + size - 1) % size;
        const right_rank = (rank + 1) % size;
        const n_conns = matrix.at(rank, right_rank).len;

        const formation = try Formation.begin(allocator, opts);
        errdefer formation.abandon(allocator);
        const failure_state = formation.failure;
        var sc = try formation.sideChannel(allocator, rank, size, coord_addr);
        errdefer sc.deinit();

        const left = try allocator.alloc(Connection, n_conns);
        var l_made: usize = 0;
        errdefer {
            for (left[0..l_made]) |*cn| cn.deinit();
            allocator.free(left);
        }
        const right = try allocator.alloc(Connection, n_conns);
        var r_made: usize = 0;
        errdefer {
            for (right[0..r_made]) |*cn| cn.deinit();
            allocator.free(right);
        }

        for (0..n_conns) |w| {
            left[w] = try Connection.openReady(matrix.at(rank, left_rank)[w]);
            l_made += 1;
            right[w] = try Connection.openReady(matrix.at(rank, right_rank)[w]);
            r_made += 1;
        }

        const total_bufs = NUM_BUFFERS * 2 * n_conns;
        const send_bufs = try allocator.alloc(SharedBuffer, total_bufs);
        var sb_made: usize = 0;
        errdefer {
            for (send_bufs[0..sb_made]) |*b| b.deinit();
            allocator.free(send_bufs);
        }

        for (0..NUM_BUFFERS) |b| {
            for (0..2) |dir| {
                for (0..n_conns) |w| {
                    const idx = b * 2 * n_conns + dir * n_conns + w;
                    const send_pd = if (dir == 0) right[w].pd.? else left[w].pd.?;
                    send_bufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                    sb_made += 1;
                    try send_bufs[idx].registerPd(send_pd);
                }
            }
        }

        const local_dests = try allocator.alloc(c.ibv_shim_dest, 2 * n_conns);
        defer allocator.free(local_dests);
        for (0..n_conns) |w| {
            local_dests[w] = try left[w].queryDest();
            local_dests[n_conns + w] = try right[w].queryDest();
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * 2 * n_conns);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_conns) |w| {
            const peer_right_for_our_left = &all_dests[left_rank * 2 * n_conns + n_conns + w];
            const peer_left_for_our_right = &all_dests[right_rank * 2 * n_conns + w];
            try left[w].qpRtrRts(peer_right_for_our_left);
            try right[w].qpRtrRts(peer_left_for_our_right);
            try left[w].postReadyRecv();
            try right[w].postReadyRecv();
        }
        try sc.barrier();

        const timeout_ns = resolvedCollectiveTimeoutNs();
        if (!opts.commit_later) try sc.endFormation();
        sc.io_timeout_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);

        const self = RingGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_conns = n_conns,
            .side_channel = sc,
            .failure = failure_state,
            .owns_failure = formation.owns_failure,
            .left = left,
            .right = right,
            .send_buffers = send_bufs,
        };
        for (self.left) |*cn| {
            cn.failure = failure_state;
            cn.timeout_ns = timeout_ns;
        }
        for (self.right) |*cn| {
            cn.failure = failure_state;
            cn.timeout_ns = timeout_ns;
        }
        return self;
    }

    fn teardownRingResources(
        comptime ConnT: type,
        comptime BufT: type,
        right: []ConnT,
        left: []ConnT,
        send_buffers: []BufT,
        skip_drain: bool,
    ) void {
        if (!skip_drain) {
            for (right) |*cn| cn.drainPendingSends() catch {};
            for (left) |*cn| cn.drainPendingSends() catch {};
        }
        // Destroy QPs and CQs before deregistering send MRs so cancelling mid-collective never
        // leaves active WRs referencing those MRs (which makes `ibv_dereg_mr` fail and leaks pinned pages).
        for (right) |*cn| cn.releaseQueue();
        for (left) |*cn| cn.releaseQueue();
        for (send_buffers) |*b| b.deinit();
        for (right) |*cn| cn.deinit();
        for (left) |*cn| cn.deinit();
    }

    pub fn deinit(self: *RingGroup) void {
        const skip_drain = self.failure.isFailed() or self.failure.isCancelled();
        teardownRingResources(Connection, SharedBuffer, self.right, self.left, self.send_buffers, skip_drain);
        self.allocator.free(self.send_buffers);
        self.allocator.free(self.right);
        self.allocator.free(self.left);
        if (self.owns_failure) self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    fn sBuf(self: *RingGroup, buff: usize, dir: usize, w: usize) *SharedBuffer {
        return &self.send_buffers[buff * 2 * self.n_conns + dir * self.n_conns + w];
    }

    /// Ring step-by-step reduce-scatter + all-gather over wire 0 (left/right).
    pub fn allSum(self: *RingGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const chunk_elems = (count + self.size - 1) / self.size;
        const total_padded = chunk_elems * self.size;
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;

        if (in_ptr != out_ptr) {
            @memcpy(out_ptr[0 .. count * elem_b], in_ptr[0 .. count * elem_b]);
        }

        // Phase 1: Reduce-scatter (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, true);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }

        // Phase 2: All-gather (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    fn ringExchange(
        self: *RingGroup,
        send_off_elems: usize,
        recv_off_elems: usize,
        chunk_elems: usize,
        total_elems: usize,
        _: usize,
        elem_b: usize,
        src_ptr: [*]const u8,
        dst_ptr: [*]u8,
        comptime dt: DType,
        comptime reduce: bool,
    ) !void {
        const max_bytes = chunk_elems * elem_b;
        if (max_bytes == 0) return;

        const step_bytes = (bufferSizeFromMessage(chunk_elems * elem_b).bytes / elem_b) * elem_b;
        var off_b: usize = 0;
        while (off_b < max_bytes) : (off_b += step_bytes) {
            const xfer = ringStepTransfer(send_off_elems, recv_off_elems, chunk_elems, total_elems, elem_b, off_b, step_bytes);
            const s_len = xfer.s_len;
            const r_len = xfer.r_len;
            const s_xfer = xfer.s_xfer;
            const r_xfer = xfer.r_xfer;
            if (r_len > 0) {
                try self.left[0].postRecvBytes(0, r_xfer);
            }
            try self.left[0].announceReady();
            try self.right[0].announceReady();
            try self.left[0].awaitReady(null);
            try self.right[0].awaitReady(null);
            if (s_len > 0) {
                @memcpy(self.sBuf(0, 0, 0).data[0..s_len], src_ptr[send_off_elems * elem_b + off_b ..][0..s_len]);
                try self.right[0].postSendBytes(self.sBuf(0, 0, 0), s_xfer, (SEND_WR << 16) | 2);
            }
            var recv_done = r_len == 0;
            while (!recv_done or self.right[0].pending_sends > 0) {
                if (!recv_done) {
                    _ = try self.left[0].pollEvents(null);
                    if (self.left[0].popArrived()) |arr| {
                        const dst_slice = dst_ptr[recv_off_elems * elem_b + off_b ..][0..r_len];
                        const rec_slice = self.left[0].recv_pool[arr.slot].data[0..r_len];
                        if (reduce) reduceAddSlice(dt, rec_slice, dst_slice) else @memcpy(dst_slice, rec_slice);
                        recv_done = true;
                    }
                }
                if (self.right[0].pending_sends > 0) {
                    _ = try self.right[0].pollEvents(null);
                }
            }
        }
    }

    pub fn allGather(self: *RingGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        if (n_bytes == 0) return;
        const our = out_ptr + self.rank * n_bytes;
        if (in_ptr != our) @memcpy(our[0..n_bytes], in_ptr[0..n_bytes]);
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * n_bytes, recv_chunk * n_bytes, n_bytes, self.size * n_bytes, self.size * n_bytes, 1, out_ptr, out_ptr, .u8, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    pub fn allGatherVar(self: *RingGroup, local: []const u8, out_data: []u8, offsets: []const usize, lens: []const usize) !void {
        std.debug.assert(offsets.len == self.size and lens.len == self.size and local.len == lens[self.rank]);
        if (local.len > 0 and local.ptr != out_data.ptr + offsets[self.rank]) @memcpy(out_data[offsets[self.rank]..][0..local.len], local);
        var send_rank: usize = self.rank;
        var recv_rank: usize = (self.rank + self.size - 1) % self.size;
        const step_bytes = MAX_BUFFER_SIZE;
        for (0..self.size - 1) |_| {
            const s_total = lens[send_rank];
            const r_total = lens[recv_rank];
            const tx_chunks: usize = if (s_total == 0) 0 else (s_total + step_bytes - 1) / step_bytes;
            const rx_chunks: usize = if (r_total == 0) 0 else (r_total + step_bytes - 1) / step_bytes;
            const n_rounds = @max(tx_chunks, rx_chunks);
            for (0..n_rounds) |c_idx| {
                const off_b = c_idx * step_bytes;
                const has_rx = c_idx < rx_chunks;
                const has_tx = c_idx < tx_chunks;
                const r_len = if (has_rx) @min(step_bytes, r_total - off_b) else 0;
                const s_len = if (has_tx) @min(step_bytes, s_total - off_b) else 0;
                const r_xfer = ringWireBytes(r_len);
                const s_xfer = ringWireBytes(s_len);
                if (has_rx) {
                    try self.left[0].postRecvBytes(0, r_xfer);
                    try self.left[0].announceReady();
                }
                if (has_tx) try self.right[0].announceReady();
                if (has_rx) try self.left[0].awaitReady(null);
                if (has_tx) try self.right[0].awaitReady(null);
                if (has_tx) {
                    @memcpy(self.sBuf(0, 0, 0).data[0..s_len], out_data[offsets[send_rank] + off_b ..][0..s_len]);
                    if (s_xfer > s_len) @memset(self.sBuf(0, 0, 0).data[s_len..s_xfer], 0);
                    try self.right[0].postSendBytes(self.sBuf(0, 0, 0), s_xfer, (SEND_WR << 16) | 2);
                }
                var recv_done = !has_rx;
                while (!recv_done or self.right[0].pending_sends > 0) {
                    if (!recv_done) {
                        _ = try self.left[0].pollEvents(null);
                        if (self.left[0].popArrived()) |arr| {
                            @memcpy(out_data[offsets[recv_rank] + off_b ..][0..r_len], self.left[0].recv_pool[arr.slot].data[0..r_len]);
                            recv_done = true;
                        }
                    }
                    if (self.right[0].pending_sends > 0) {
                        _ = try self.right[0].pollEvents(null);
                    }
                }
            }
            send_rank = recv_rank;
            recv_rank = (recv_rank + self.size - 1) % self.size;
        }
    }
};

// ── Unified JacclGroup Public API ──────────────────────────────────────────

pub const JacclGroup = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    world_size: u32,
    backend: union(enum) {
        mesh: MeshGroup,
        ring: RingGroup,
    },

    /// Launch-time formation: waits `DEFAULT_COORD_DEADLINE_MS` for ranks that are still loading.
    pub fn init(
        allocator: std.mem.Allocator,
        rank: u32,
        world_size: u32,
        ibv_devices_json: []const u8,
        coord_addr: []const u8,
        ordered_rs: bool,
    ) !JacclGroup {
        return initWithOptions(allocator, rank, world_size, ibv_devices_json, coord_addr, ordered_rs, .{ .deadline_ms = DEFAULT_COORD_DEADLINE_MS });
    }

    /// Forms a group by `opts.deadline_at_ms`, else inside `opts.deadline_ms`, or fails with every socket,
    /// queue and buffer released. `JacclCoordinatorTimeout` is the deadline, `JacclCancelled` a cancel
    /// through `opts.failure`.
    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        rank: u32,
        world_size: u32,
        ibv_devices_json: []const u8,
        coord_addr: []const u8,
        ordered_rs: bool,
        opts: FormOptions,
    ) !JacclGroup {
        var matrix = try loadDevicesJson(allocator, ibv_devices_json);
        defer matrix.deinit();

        if (world_size > 0 and matrix.size != world_size) return error.JacclWorldSizeMismatch;
        if (rank >= matrix.size) return error.JacclInvalidRank;

        const force_ring = blk: {
            if (std.c.getenv("JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            if (std.c.getenv("MLX_JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            break :blk false;
        };

        if (!force_ring and matrix.isValidMesh()) {
            const m = try MeshGroup.init(allocator, rank, &matrix, coord_addr, ordered_rs, opts);
            log.info("[jaccl] direct Zig mesh initialized: rank {d}/{d}, wires={d}, ordered_rs={}\n", .{ rank, matrix.size, m.n_wires, ordered_rs });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .mesh = m },
            };
        }
        if (matrix.isValidRing(rank)) {
            const r = try RingGroup.init(allocator, rank, &matrix, coord_addr, opts);
            log.info("[jaccl] direct Zig ring initialized: rank {d}/{d}, conns={d}\n", .{ rank, matrix.size, r.n_conns });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .ring = r },
            };
        }
        return error.JacclNoValidTopology;
    }

    pub fn deinit(self: *JacclGroup) void {
        switch (self.backend) {
            .mesh => |*m| m.deinit(),
            .ring => |*r| r.deinit(),
        }
        self.* = undefined;
    }

    pub fn cancel(self: *JacclGroup) void {
        switch (self.backend) {
            .mesh => |*m| m.failure.cancel(),
            .ring => |*r| r.failure.cancel(),
        }
    }

    pub fn isFailedOrCancelled(self: *const JacclGroup) bool {
        return switch (self.backend) {
            .mesh => |*m| m.failure.isFailed() or m.failure.isCancelled(),
            .ring => |*r| r.failure.isFailed() or r.failure.isCancelled(),
        };
    }

    pub fn setCollectiveTimeoutNs(self: *JacclGroup, timeout_ns: i64) void {
        const io_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);
        switch (self.backend) {
            .mesh => |*m| {
                m.side_channel.io_timeout_ms = io_ms;
                for (m.conns) |wire| for (wire) |*cn| {
                    cn.timeout_ns = timeout_ns;
                };
                if (m.fixed_sum_peers) |peers| for (peers) |*cn| {
                    cn.timeout_ns = timeout_ns;
                };
            },
            .ring => |*r| {
                r.side_channel.io_timeout_ms = io_ms;
                for (r.left) |*cn| cn.timeout_ns = timeout_ns;
                for (r.right) |*cn| cn.timeout_ns = timeout_ns;
            },
        }
    }

    fn sideChannelClosed(ctx: *const anyopaque) bool {
        const sc: *const TcpSideChannel = @ptrCast(@alignCast(ctx));
        return sc.isPeerClosed();
    }

    fn setIdleWaitHooks(self: *JacclGroup, enable: bool) void {
        switch (self.backend) {
            .mesh => |*m| {
                const closed_fn: ?*const fn (*const anyopaque) bool = if (enable) sideChannelClosed else null;
                const closed_ctx: ?*const anyopaque = if (enable) &m.side_channel else null;
                for (m.conns) |wire| for (wire) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                };
            },
            .ring => |*r| {
                const closed_fn: ?*const fn (*const anyopaque) bool = if (enable) sideChannelClosed else null;
                const closed_ctx: ?*const anyopaque = if (enable) &r.side_channel else null;
                for (r.left) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                }
                for (r.right) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                }
            },
        }
    }

    /// Broadcast used by followers waiting idle between requests: honors shutdown cancellation,
    /// QP error checks, and leader TCP side-channel close without spuriously timing out an idle server.
    pub fn broadcastIdleWait(self: *JacclGroup, buf: [*]u8, bytes: usize, root: u32) !void {
        self.setIdleWaitHooks(true);
        defer self.setIdleWaitHooks(false);
        return self.broadcast(buf, bytes, root);
    }

    fn sideChannel(self: *JacclGroup) *TcpSideChannel {
        return switch (self.backend) {
            .mesh => |*m| &m.side_channel,
            .ring => |*r| &r.side_channel,
        };
    }

    /// Ends a formation begun with `commit_later`, after the caller's own exchanges. Refused when the formation
    /// was cancelled or ran past its deadline meanwhile: the caller then tears the group down.
    pub fn commit(self: *JacclGroup) !void {
        try self.sideChannel().endFormation();
    }

    pub fn sideAllGather(self: *JacclGroup, src: []const u8, dst: []u8) !void {
        try self.sideChannel().allGather(src, dst);
    }

    pub fn allSum(self: *JacclGroup, dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        switch (dt) {
            inline else => |c_dt| switch (self.backend) {
                .mesh => |*m| try m.allSum(c_dt, in_ptr, out_ptr, count),
                .ring => |*r| try r.allSum(c_dt, in_ptr, out_ptr, count),
            },
        }
    }

    pub fn allSumBF16(self: *JacclGroup, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.bf16, ip, op, count),
            .ring => |*r| try r.allSum(.bf16, ip, op, count),
        }
    }

    pub fn allSumU32(self: *JacclGroup, in_ptr: [*]const u32, out_ptr: [*]u32, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.u32, ip, op, count),
            .ring => |*r| try r.allSum(.u32, ip, op, count),
        }
    }

    pub fn allGather(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        switch (self.backend) {
            .mesh => |*m| try m.allGather(in_ptr, out_ptr, elem_bytes),
            .ring => |*r| try r.allGather(in_ptr, out_ptr, elem_bytes),
        }
    }

    /// Two-phase variable-length byte `allGather` with an allocation-free 1-byte readiness vote so a
    /// 1-rank oversize rejection, output OOM, or lazy wide-buffer setup failure aborts every peer
    /// cleanly with zero timeout while keeping the wire synchronized across all ranks.
    pub fn allGatherBytesWith(
        comptime Channel: type,
        ch: *Channel,
        world_size: u32,
        gpa: std.mem.Allocator,
        local: []const u8,
        max_peer_bytes: usize,
        voted_abort: ?*bool,
    ) !GatheredBytes {
        if (voted_abort) |va| va.* = false;
        const n_ranks: usize = @intCast(world_size);
        const local_oversize = local.len > max_peer_bytes;
        const my_len: u64 = if (local_oversize) std.math.maxInt(u64) else @intCast(local.len);
        var all_lens_u64: [MAX_PEERS]u64 = @splat(0);
        try ch.allGatherFixed(std.mem.asBytes(&my_len).ptr, std.mem.sliceAsBytes(all_lens_u64[0..n_ranks]).ptr, @sizeOf(u64));

        var offsets: [MAX_PEERS]usize = @splat(0);
        var lens: [MAX_PEERS]usize = @splat(0);
        var total: usize = 0;
        var max_len: usize = 0;
        var local_err: ?anyerror = if (local_oversize) error.JacclSendTooLarge else null;
        for (0..n_ranks) |r| {
            const raw_l = all_lens_u64[r];
            if (raw_l == std.math.maxInt(u64)) {
                if (local_err == null) local_err = error.JacclGatherAborted;
                continue;
            }
            const l = std.math.cast(usize, raw_l) orelse {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            };
            if (l > max_peer_bytes) {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            }
            offsets[r] = total;
            lens[r] = l;
            max_len = @max(max_len, l);
            total = std.math.add(usize, total, l) catch {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            };
        }

        const data: []u8 = if (local_err == null and total > 0)
            gpa.alloc(u8, total) catch blk: {
                local_err = error.OutOfMemory;
                break :blk &.{};
            }
        else
            &.{};
        errdefer if (data.len > 0) gpa.free(data);

        // Include lazy wide transport preparation before the readiness vote so a 1-rank buffer/MR
        // allocation failure aborts every rank cleanly before entering `allGatherVar`.
        if (local_err == null and max_len > 0) {
            ch.prepareAllGatherVar(max_len) catch |e| {
                local_err = e;
            };
        }

        const my_ready = [1]u8{@intFromBool(local_err == null)};
        var all_ready: [MAX_PEERS]u8 = @splat(0);
        try ch.allGatherFixed(&my_ready, &all_ready, 1);
        for (all_ready[0..n_ranks]) |ok| {
            if (ok == 0) {
                if (voted_abort) |va| va.* = true;
                return local_err orelse error.JacclGatherAborted;
            }
        }

        if (total > 0) {
            try ch.allGatherVar(local, data, offsets[0..n_ranks], lens[0..n_ranks]);
        }
        return .{
            .data = data,
            .offsets = offsets,
            .lens = lens,
            .size = world_size,
        };
    }

    fn allGatherFixed(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        return self.allGather(in_ptr, out_ptr, elem_bytes);
    }

    fn prepareAllGatherVar(self: *JacclGroup, max_len: usize) !void {
        switch (self.backend) {
            .mesh => |*m| {
                if (m.wide_rdma_enabled and max_len >= WIDE_MIN_BYTES) try m.ensureWideBuffers();
            },
            .ring => {},
        }
    }

    fn allGatherVar(self: *JacclGroup, local: []const u8, data: []u8, offsets: []const usize, lens: []const usize) !void {
        switch (self.backend) {
            .mesh => |*m| try m.allGatherVar(local, data, offsets, lens),
            .ring => |*r| try r.allGatherVar(local, data, offsets, lens),
        }
    }

    /// Variable-length byte `allGather` across all ranks in the group, setting `voted_abort` when
    /// every rank aborted cleanly during the pre-transfer readiness vote (leaving the wire intact).
    pub fn allGatherBytesChecked(
        self: *JacclGroup,
        gpa: std.mem.Allocator,
        local: []const u8,
        max_peer_bytes: usize,
        voted_abort: *bool,
    ) !GatheredBytes {
        return allGatherBytesWith(JacclGroup, self, self.world_size, gpa, local, max_peer_bytes, voted_abort);
    }

    /// Variable-length byte `allGather` across all ranks in the group.
    pub fn allGatherBytes(self: *JacclGroup, gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize) !GatheredBytes {
        return allGatherBytesWith(JacclGroup, self, self.world_size, gpa, local, max_peer_bytes, null);
    }

    /// Broadcasts `buf[0..bytes]` from `root` to every rank in place.
    /// Uses zero-and-allSumU32 (in-place when 4-byte aligned & multiple of 4; chunked stack-aligned otherwise)
    /// so every rank/topology (`mesh` and `ring`, `world_size` 2..8, any byte count) stays symmetric and drop-free.
    pub fn broadcast(self: *JacclGroup, buf: [*]u8, bytes: usize, root: u32) !void {
        if (bytes == 0) return;
        if (bytes % 4 == 0 and (@intFromPtr(buf) & 3) == 0) {
            const words: [*]u32 = @ptrCast(@alignCast(buf));
            const count = bytes / 4;
            if (self.rank != root) @memset(words[0..count], 0);
            try self.allSumU32(words, words, count);
            return;
        }
        var off: usize = 0;
        var tmp: [1024]u32 = undefined;
        while (off < bytes) {
            const chunk_bytes = @min(tmp.len * 4, bytes - off);
            const n_words = (chunk_bytes + 3) / 4;
            @memset(tmp[0..n_words], 0);
            if (self.rank == root) {
                @memcpy(std.mem.sliceAsBytes(tmp[0..n_words])[0..chunk_bytes], buf[off..][0..chunk_bytes]);
            }
            try self.allSumU32(&tmp, &tmp, n_words);
            if (self.rank != root) {
                @memcpy(buf[off..][0..chunk_bytes], std.mem.sliceAsBytes(tmp[0..n_words])[0..chunk_bytes]);
            }
            off += chunk_bytes;
        }
    }
};

// ── Tests ──────────────────────────────────────────────────────────────────

test "jaccl: two TB5 ranks reduce short and pipelined messages" {
    const world = std.c.getenv("MLX_WORLD_SIZE") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(world), "2")) return error.SkipZigTest;
    const rank = try std.fmt.parseInt(u32, std.mem.span(std.c.getenv("MLX_RANK") orelse return error.SkipZigTest), 10);
    const devices = std.mem.span(std.c.getenv("MLX_IBV_DEVICES") orelse return error.SkipZigTest);
    const coord = std.mem.span(std.c.getenv("MLX_JACCL_COORDINATOR") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    var group = try JacclGroup.init(a, rank, 2, devices, coord, true);
    defer group.deinit();

    for ([_]usize{ 2, 5120, MAX_BUFFER_SIZE + 1 }) |count| {
        const data = try a.alloc(u16, count);
        defer a.free(data);
        for (data, 0..) |*value, i| value.* = f32ToBf16(@floatFromInt(i % 17 + rank));
        try group.allSumBF16(data.ptr, data.ptr, count);
        for (data, 0..) |value, i| try std.testing.expectEqual(f32ToBf16(@floatFromInt(2 * (i % 17) + 1)), value);
    }

    for ([_]usize{ 16, 5120, MAX_BUFFER_SIZE + 17, PIPELINE * MAX_BUFFER_SIZE + 17 }) |n_bytes| {
        const send_buf = try a.alloc(u8, n_bytes);
        defer a.free(send_buf);
        const gathered = try a.alloc(u8, 2 * n_bytes);
        defer a.free(gathered);
        @memset(gathered, 0);
        for (send_buf, 0..) |*b, i| b.* = @truncate((i * 31 + rank * 97 + 1) & 0xff);
        try group.allGather(send_buf.ptr, gathered.ptr, n_bytes);
        for (0..2) |r| {
            for (0..n_bytes) |i| {
                const want: u8 = @truncate((i * 31 + r * 97 + 1) & 0xff);
                try std.testing.expectEqual(want, gathered[r * n_bytes + i]);
            }
        }
    }

    for ([_]u32{ 0, 1 }) |root| {
        for ([_]usize{ 13, 16, 5123, MAX_BUFFER_SIZE + 16 }) |n_bytes| {
            const buf = try a.alignedAlloc(u8, .@"4", n_bytes);
            defer a.free(buf);
            for (buf, 0..) |*b, i| {
                b.* = if (rank == root)
                    @truncate((i * 17 + root * 53 + 7) & 0xff)
                else
                    0xaa;
            }
            try group.broadcast(buf.ptr, n_bytes, root);
            for (buf, 0..) |b, i| {
                const want: u8 = @truncate((i * 17 + root * 53 + 7) & 0xff);
                try std.testing.expectEqual(want, b);
            }
        }
    }
}

test "jaccl: parses TP2, TP4, multi-wire mesh and ring-only JSON topologies" {
    const t = std.testing;
    const a = t.allocator;

    // TP2 mesh
    var m2 = try parseDevicesJson(a, "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]");
    defer m2.deinit();
    try t.expectEqual(@as(usize, 2), m2.size);
    try t.expect(m2.isValidMesh());
    try t.expectEqual(@as(usize, 1), m2.meshWires());
    try t.expectEqualStrings("rdma_en4", m2.at(0, 1)[0]);

    // TP4 multi-wire mesh
    var m4 = try parseDevicesJson(a,
        \\[
        \\  [null, ["rdma_en2", "rdma_en3"], "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", null, "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", "rdma_en4", null]
        \\]
    );
    defer m4.deinit();
    try t.expectEqual(@as(usize, 4), m4.size);
    try t.expect(m4.isValidMesh());
    try t.expectEqual(@as(usize, 1), m4.meshWires());
    try t.expect(!m4.isValidRing(0));

    // Ring-only TP4 (corners null)
    var r4 = try parseDevicesJson(a,
        \\[
        \\  [null, "rdma_en2", null, "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en3", null],
        \\  [null, "rdma_en3", null, "rdma_en4"],
        \\  ["rdma_en5", null, "rdma_en4", null]
        \\]
    );
    defer r4.deinit();
    try t.expect(!r4.isValidMesh());
    try t.expect(r4.isValidRing(0));
    try t.expect(r4.isValidRing(2));

    // Invalid diagonal non-null
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[\"rdma_en4\", \"rdma_en4\"], [\"rdma_en4\", null]]"));
    // Non-square
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[null, \"rdma_en4\"]]"));

    // Multi-wire mesh exceeding RING_MAX_CONNS must be rejected so allSumMultiWire cannot overflow stack arrays.
    var over_wired = try parseDevicesJson(a,
        \\[
        \\  [null, ["rdma_en2", "rdma_en3", "rdma_en4", "rdma_en5", "rdma_en6"]],
        \\  [["rdma_en2", "rdma_en3", "rdma_en4", "rdma_en5", "rdma_en6"], null]
        \\]
    );
    defer over_wired.deinit();
    try t.expect(!over_wired.isValidMesh());
}

test "jaccl: bufferSizeFromMessage and bf16 round-trip / sum match MLX bfloat16_t" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), bufferSizeFromMessage(512).sz);
    try t.expectEqual(@as(usize, 4096), bufferSizeFromMessage(512).bytes);
    try t.expectEqual(@as(usize, 1), bufferSizeFromMessage(8192).sz);
    try t.expectEqual(@as(usize, 7), bufferSizeFromMessage(1024 * 1024).sz);
    try t.expectEqual(@as(usize, 524288), bufferSizeFromMessage(1024 * 1024).bytes);

    // 1.0 + 2.5 = 3.5 in bf16
    const a_bits = f32ToBf16(1.0);
    const b_bits = f32ToBf16(2.5);
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(f32ToBf16(bf16ToF32(a_bits) + bf16ToF32(b_bits))), 1e-6);

    var src = [_]u16{ a_bits, f32ToBf16(-1.25) };
    var dst = [_]u16{ b_bits, f32ToBf16(0.5) };
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst));
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(dst[0]), 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.75), bf16ToF32(dst[1]), 1e-6);

    var va: [17]u16 = undefined;
    var vb: [17]u16 = undefined;
    var vo1: [17]u16 = undefined;
    var vo2: [17]u16 = undefined;
    for (0..17) |i| {
        va[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * 1.375 - 5.0);
        vb[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * -0.625 + 2.25);
        vo1[i] = va[i];
    }
    va[16] = 0x7fc1; // NaN
    vo1[16] = 0x7fc1;
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo1));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&va), std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo2));
    for (0..17) |i| {
        const want = f32ToBf16(bf16ToF32(va[i]) + bf16ToF32(vb[i]));
        try t.expectEqual(want, vo1[i]);
        try t.expectEqual(want, vo2[i]);
    }
}

test "jaccl: bf16 software fallback matches Zig IEEE reference and dispatched reductions across edge cases" {
    const t = std.testing;

    const Case = struct { a: u16, b: u16, want: ?u16 = null };
    const cases = [_]Case{
        // Normal values (positive, negative, cancellation, mixed magnitudes)
        .{ .a = f32ToBf16(1.0), .b = f32ToBf16(2.5), .want = f32ToBf16(3.5) },
        .{ .a = f32ToBf16(-1.25), .b = f32ToBf16(0.5), .want = f32ToBf16(-0.75) },
        .{ .a = f32ToBf16(42.0), .b = f32ToBf16(-42.0), .want = 0x0000 },
        .{ .a = f32ToBf16(1024.0), .b = f32ToBf16(0.125) },
        // Exact halfway round-to-nearest-even ties (even LSB stays, odd LSB rounds up)
        .{ .a = 0x3f80, .b = 0x3b80, .want = 0x3f80 }, // 1.0 (even) + 2^-8 -> 1.0
        .{ .a = 0x3f81, .b = 0x3b80, .want = 0x3f82 }, // (1.0 + 2^-7) (odd) + 2^-8 -> 1.0 + 2^-6
        .{ .a = 0xbf80, .b = 0xbb80, .want = 0xbf80 }, // -1.0 (even) + -2^-8 -> -1.0
        .{ .a = 0xbf81, .b = 0xbb80, .want = 0xbf82 }, // -(1.0 + 2^-7) (odd) + -2^-8 -> -(1.0 + 2^-6)
        .{ .a = 0x3f80, .b = 0x3b81, .want = 0x3f81 }, // just above halfway -> rounds up despite even LSB
        // Signed zeros
        .{ .a = 0x0000, .b = 0x0000, .want = 0x0000 }, // +0 + +0 = +0
        .{ .a = 0x8000, .b = 0x8000, .want = 0x8000 }, // -0 + -0 = -0
        .{ .a = 0x0000, .b = 0x8000, .want = 0x0000 }, // +0 + -0 = +0
        .{ .a = 0x8000, .b = 0x0000, .want = 0x0000 }, // -0 + +0 = +0
        // Infinities
        .{ .a = 0x7f80, .b = f32ToBf16(1.0), .want = 0x7f80 }, // +Inf + 1 = +Inf
        .{ .a = 0xff80, .b = f32ToBf16(-1.0), .want = 0xff80 }, // -Inf + -1 = -Inf
        .{ .a = 0x7f80, .b = 0x7f80, .want = 0x7f80 }, // +Inf + +Inf = +Inf
        .{ .a = 0x7f80, .b = 0xff80, .want = 0x7fc0 }, // +Inf + -Inf = qNaN
        // qNaN and sNaN preservation/quietening (including operand-order and -sNaN)
        .{ .a = 0x7fc1, .b = f32ToBf16(1.0), .want = 0x7fc1 }, // qNaN + 1
        .{ .a = 0xffc5, .b = f32ToBf16(1.0), .want = 0xffc5 }, // -qNaN + 1
        .{ .a = 0x7fc1, .b = 0x7fc2, .want = 0x7fc1 }, // qNaN + qNaN -> first operand (a/dst)
        .{ .a = 0x7fc2, .b = 0x7fc1, .want = 0x7fc2 }, // qNaN + qNaN reversed operand order
        .{ .a = 0x7f81, .b = f32ToBf16(1.0), .want = 0x7fc1 }, // sNaN + 1 -> quietened
        .{ .a = f32ToBf16(1.0), .b = 0x7f81, .want = 0x7fc1 }, // 1 + sNaN -> quietened
        .{ .a = 0xff81, .b = f32ToBf16(1.0), .want = 0xffc1 }, // -sNaN + 1 -> quietened, sign preserved
        .{ .a = f32ToBf16(1.0), .b = 0xff81, .want = 0xffc1 }, // 1 + -sNaN -> quietened, sign preserved
        // Subnormals (staying subnormal, crossing into normal, negative, cancellation)
        .{ .a = 0x0001, .b = 0x0001, .want = 0x0002 },
        .{ .a = 0x007f, .b = 0x0001, .want = 0x0080 },
        .{ .a = 0x8001, .b = 0x8001, .want = 0x8002 },
        .{ .a = 0x807f, .b = 0x8001, .want = 0x8080 },
        .{ .a = 0x0040, .b = 0x8040, .want = 0x0000 },
        // Overflow to Inf (direct sum and halfway-tie rounding overflow)
        .{ .a = 0x7f7f, .b = 0x7f7f, .want = 0x7f80 },
        .{ .a = 0xff7f, .b = 0xff7f, .want = 0xff80 },
        .{ .a = 0x7f7f, .b = 0x7b00, .want = 0x7f80 },
        .{ .a = 0xff7f, .b = 0xfb00, .want = 0xff80 },
        // Extra lanes so cases.len > 32 exercises the 32-elem vector loop and scalar tail
        .{ .a = f32ToBf16(-3.75), .b = f32ToBf16(1.5), .want = f32ToBf16(-2.25) },
        .{ .a = 0x0080, .b = 0x0001, .want = 0x0081 },
        .{ .a = f32ToBf16(65536.0), .b = f32ToBf16(1.0), .want = f32ToBf16(65536.0) },
    };

    var a_buf: [cases.len]u16 = undefined;
    var b_buf: [cases.len]u16 = undefined;
    var sw_inplace: [cases.len]u16 = undefined;
    var sw_sum2: [cases.len]u16 = undefined;
    var pub_inplace: [cases.len]u16 = undefined;
    var pub_sum2: [cases.len]u16 = undefined;
    for (cases, 0..) |cs, i| {
        a_buf[i] = cs.a;
        b_buf[i] = cs.b;
        sw_inplace[i] = cs.a;
        pub_inplace[i] = cs.a;
    }

    c.ibv_shim_bf16_sum_inplace_sw(&b_buf, &sw_inplace, cases.len);
    c.ibv_shim_bf16_sum2_sw(&a_buf, &b_buf, &sw_sum2, cases.len);
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&b_buf), std.mem.sliceAsBytes(&pub_inplace));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&a_buf), std.mem.sliceAsBytes(&b_buf), std.mem.sliceAsBytes(&pub_sum2));

    for (cases, 0..) |cs, i| {
        const ref = f32ToBf16(bf16ToF32(a_buf[i]) + bf16ToF32(b_buf[i]));
        if (cs.want) |w| try t.expectEqual(w, ref);
        try t.expectEqual(ref, sw_inplace[i]);
        try t.expectEqual(ref, sw_sum2[i]);
        try t.expectEqual(ref, pub_inplace[i]);
        try t.expectEqual(ref, pub_sum2[i]);

        // Also exercise the scalar tail (n = 1) for every edge case.
        var s_in = [_]u16{cs.a};
        var s_out = [_]u16{0};
        const s_b = [_]u16{cs.b};
        c.ibv_shim_bf16_sum_inplace_sw(&s_b, &s_in, 1);
        c.ibv_shim_bf16_sum2_sw(&[_]u16{cs.a}, &s_b, &s_out, 1);
        try t.expectEqual(ref, s_in[0]);
        try t.expectEqual(ref, s_out[0]);
    }

    // n = 0 must be a no-op on both software and dispatched paths.
    var sentinel_a = [_]u16{0xbeef};
    var sentinel_b = [_]u16{0xdead};
    var sentinel_out = [_]u16{0x1234};
    c.ibv_shim_bf16_sum_inplace_sw(&sentinel_b, &sentinel_a, 0);
    c.ibv_shim_bf16_sum2_sw(&sentinel_a, &sentinel_b, &sentinel_out, 0);
    c.ibv_shim_bf16_sum_inplace(&sentinel_b, &sentinel_a, 0);
    c.ibv_shim_bf16_sum2(&sentinel_a, &sentinel_b, &sentinel_out, 0);
    reduceAddSlice(.bf16, &.{}, &.{});
    reduceAddTwoSlice(.bf16, &.{}, &.{}, &.{});
    try t.expectEqual(@as(u16, 0xbeef), sentinel_a[0]);
    try t.expectEqual(@as(u16, 0x1234), sentinel_out[0]);

    // Sub-element unaligned slices (< dt.elemBytes()) must return early before @alignCast.
    var raw_a: [8]u8 align(4) = .{ 0xaa, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77 };
    var raw_b: [8]u8 align(4) = .{ 0xbb, 0x12, 0x23, 0x34, 0x45, 0x56, 0x67, 0x78 };
    var raw_dst: [8]u8 align(4) = .{ 0xcc, 0x99, 0xab, 0xcd, 0xef, 0x01, 0x02, 0x03 };
    const raw_dst_orig = raw_dst;
    reduceAddSlice(.bf16, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.bf16, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f16, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.f16, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f32, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.f32, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f32, raw_a[1..4], raw_dst[1..4]);
    reduceAddTwoSlice(.f32, raw_a[1..4], raw_b[1..4], raw_dst[1..4]);
    reduceAddSlice(.u32, raw_a[1..4], raw_dst[1..4]);
    reduceAddTwoSlice(.u32, raw_a[1..4], raw_b[1..4], raw_dst[1..4]);
    reduceAddSlice(.u8, raw_a[1..1], raw_dst[1..1]);
    reduceAddTwoSlice(.u8, raw_a[1..1], raw_b[1..1], raw_dst[1..1]);
    try t.expectEqualSlices(u8, &raw_dst_orig, &raw_dst);

    // Odd length (n = 17) covering vector + scalar tails on both paths.
    var odd_a: [17]u16 = undefined;
    var odd_b: [17]u16 = undefined;
    var odd_sw_in: [17]u16 = undefined;
    var odd_sw_2: [17]u16 = undefined;
    var odd_pub_in: [17]u16 = undefined;
    var odd_pub_2: [17]u16 = undefined;
    for (0..17) |i| {
        odd_a[i] = cases[i].a;
        odd_b[i] = cases[i].b;
        odd_sw_in[i] = odd_a[i];
        odd_pub_in[i] = odd_a[i];
    }
    c.ibv_shim_bf16_sum_inplace_sw(&odd_b, &odd_sw_in, 17);
    c.ibv_shim_bf16_sum2_sw(&odd_a, &odd_b, &odd_sw_2, 17);
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&odd_b), std.mem.sliceAsBytes(&odd_pub_in));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&odd_a), std.mem.sliceAsBytes(&odd_b), std.mem.sliceAsBytes(&odd_pub_2));
    for (0..17) |i| {
        const ref = f32ToBf16(bf16ToF32(odd_a[i]) + bf16ToF32(odd_b[i]));
        try t.expectEqual(ref, odd_sw_in[i]);
        try t.expectEqual(ref, odd_sw_2[i]);
        try t.expectEqual(ref, odd_pub_in[i]);
        try t.expectEqual(ref, odd_pub_2[i]);
    }
}

test "jaccl: TcpSideChannel allGather and barrier over loopback" {
    const t = std.testing;
    const a = t.allocator;
    // Pick an ephemeral port by binding then closing, or fixed high port with retry.
    const probe = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try t.expect(probe >= 0);
    const one: c_int = 1;
    _ = c.setsockopt(probe, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa.sin_family = c.AF_INET;
    sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa.sin_port = 0;
    try t.expectEqual(@as(c_int, 0), c.bind(probe, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)));
    var slen: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe, @ptrCast(&sa), &slen));
    const port: u16 = std.mem.bigToNative(u16, sa.sin_port);
    _ = c.close(probe);

    const addr_str = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr_str);

    const PeerCtx = struct {
        addr: []const u8,
        out: [8]u8 = undefined,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            const val: u32 = 0x2222_3333;
            sc.allGather(std.mem.asBytes(&val), &ctx.out) catch |e| {
                ctx.err = e;
                return;
            };
            sc.barrier() catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    var pctx: PeerCtx = .{ .addr = addr_str };
    const th = try std.Thread.spawn(.{}, PeerCtx.run, .{&pctx});
    var sc0 = try TcpSideChannel.init(a, 0, 2, addr_str, 10_000);
    defer sc0.deinit();
    const val0: u32 = 0x1111_4444;
    var out0: [8]u8 = undefined;
    try sc0.allGather(std.mem.asBytes(&val0), &out0);
    try sc0.barrier();
    th.join();
    try t.expect(pctx.err == null);
    try t.expectEqualSlices(u8, &out0, &pctx.out);
    const words0 = std.mem.bytesAsSlice(u32, &out0);
    try t.expectEqual(@as(u32, 0x1111_4444), words0[0]);
    try t.expectEqual(@as(u32, 0x2222_3333), words0[1]);

    // Per-call deadline: sleeping past timeout_ms after init must not expire the next allGather/barrier.
    const probe2 = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try t.expect(probe2 >= 0);
    _ = c.setsockopt(probe2, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa2: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa2.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa2.sin_family = c.AF_INET;
    sa2.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa2.sin_port = 0;
    try t.expectEqual(@as(c_int, 0), c.bind(probe2, @ptrCast(&sa2), @sizeOf(c.struct_sockaddr_in)));
    var slen2: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe2, @ptrCast(&sa2), &slen2));
    const port2: u16 = std.mem.bigToNative(u16, sa2.sin_port);
    _ = c.close(probe2);
    const addr2 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port2});
    defer a.free(addr2);

    const DelayedCtx = struct {
        addr: []const u8,
        out: [8]u8 = undefined,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 120) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            var slp = std.c.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            const v: u32 = 0x5555_6666;
            sc.allGather(std.mem.asBytes(&v), &ctx.out) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };
    var dctx: DelayedCtx = .{ .addr = addr2 };
    const th2 = try std.Thread.spawn(.{}, DelayedCtx.run, .{&dctx});
    var sc_d = try TcpSideChannel.init(a, 0, 2, addr2, 120);
    defer sc_d.deinit();
    var slp0 = std.c.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&slp0, null);
    const vd0: u32 = 0x7777_8888;
    var out_d: [8]u8 = undefined;
    try sc_d.allGather(std.mem.asBytes(&vd0), &out_d);
    th2.join();
    try t.expect(dctx.err == null);
    try t.expectEqualSlices(u8, &out_d, &dctx.out);
}

test "jaccl: Connection arrived FIFO wraps across RECV_POOL and ibv_shim_dest exposes sgid_index" {
    const t = std.testing;
    var d: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest);
    d.sgid_index = 2;
    try t.expectEqual(@as(u8, 2), d.sgid_index);

    const half = RECV_POOL / 2;
    var cn: Connection = .{};
    for (0..RECV_POOL) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(64 + i) };
        cn.arrived_len += 1;
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(64 + i)), item.byte_len);
    }
    for (0..half) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(128 + i) };
        cn.arrived_len += 1;
    }
    for (half..RECV_POOL) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(128 + i)), item.byte_len);
    }
    try t.expect(cn.popArrived() == null);
}

test "jaccl: Connection postReadyRecv and announceReady fail fast when peer failure is set" {
    var fail: FailureState = .{};
    fail.failed.store(true, .release);
    var cn: Connection = .{ .failure = &fail };
    try std.testing.expectError(error.JacclPeerFailed, cn.postReadyRecv());
    try std.testing.expectEqual(@as(usize, 0), cn.next_ready_offset);
    try std.testing.expectError(error.JacclPeerFailed, cn.announceReady());
    try std.testing.expectEqual(@as(usize, 0), cn.next_ready_offset);
}

test "jaccl: window sizing keeps total_chunks <= PIPELINE and send/recv wire lengths matched" {
    const t = std.testing;
    const boundary_bytes = [_]usize{
        1,
        4095,
        4096,
        4097,
        8191,
        8192,
        524287,
        524288,
        524289,
        1048576,
    };

    for (boundary_bytes) |n_bytes| {
        const byte_plan = windowChunkPlan(n_bytes, 1);
        try t.expect(byte_plan.total_chunks >= 1 and byte_plan.total_chunks <= PIPELINE);
        try t.expect(byte_plan.chunk_bytes >= FRAME_SIZE and byte_plan.chunk_bytes <= MAX_BUFFER_SIZE);
        try t.expect(byte_plan.total_chunks * byte_plan.chunk_bytes >= n_bytes);
        try t.expect((byte_plan.total_chunks - 1) * byte_plan.chunk_bytes < n_bytes);

        if (n_bytes <= MAX_BUFFER_SIZE) {
            const xfer = twoRankWireBytes(n_bytes);
            try t.expect(xfer >= n_bytes and xfer <= MAX_BUFFER_SIZE);
            try t.expectEqual(@as(usize, 0), xfer % 64);
        }

        for ([_]DType{ .u8, .bf16, .f16, .f32, .u32 }) |dt| {
            const elem_b = dt.elemBytes();
            const counts = [_]usize{
                @max(@as(usize, 1), n_bytes / elem_b),
                @min(PIPELINE * MAX_BUFFER_SIZE / elem_b, (n_bytes + elem_b - 1) / elem_b),
            };
            for (counts) |count| {
                const plan = windowChunkPlan(count, elem_b);
                try t.expect(plan.total_chunks >= 1 and plan.total_chunks <= PIPELINE);
                try t.expect(plan.chunk_bytes >= FRAME_SIZE and plan.chunk_bytes <= MAX_BUFFER_SIZE);
                try t.expectEqual(@as(usize, 0), plan.chunk_bytes % elem_b);
                try t.expectEqual(plan.chunk_bytes, plan.elems_per_chunk * elem_b);
                try t.expect(plan.total_chunks * plan.elems_per_chunk >= count);
                try t.expect((plan.total_chunks - 1) * plan.elems_per_chunk < count);

                // Both prepareReceives and postSendAllBytes post `plan.chunk_bytes` for every chunk in `0..plan.total_chunks`.
                var covered_elems: usize = 0;
                for (0..plan.total_chunks) |chunk_idx| {
                    const off = chunk_idx * plan.elems_per_chunk;
                    const elems = @min(plan.elems_per_chunk, count - off);
                    try t.expect(elems > 0);
                    try t.expect(elems * elem_b <= plan.chunk_bytes);
                    covered_elems += elems;
                }
                try t.expectEqual(count, covered_elems);
            }
        }
    }
}

test "jaccl: RingGroup transfer sizing matches s_xfer and r_xfer across uneven counts" {
    const t = std.testing;
    var saw_zero_tail = false;
    var saw_partial_chunk = false;

    for ([_]usize{ 2, 3, 4, 8 }) |size| {
        for ([_]DType{ .u8, .bf16, .f32 }) |dt| {
            const elem_b = dt.elemBytes();
            for ([_]usize{ 1, 3, 5, 7, 13, 2049, 4097, 524289 }) |count| {
                const chunk_elems = (count + size - 1) / size;
                const max_bytes = chunk_elems * elem_b;
                const step_bytes = (bufferSizeFromMessage(chunk_elems * elem_b).bytes / elem_b) * elem_b;

                var send_chunk: [MAX_PEERS]usize = undefined;
                var recv_chunk: [MAX_PEERS]usize = undefined;
                for (0..size) |r| {
                    send_chunk[r] = r;
                    recv_chunk[r] = (r + size - 1) % size;
                }

                // Both reduce-scatter (size - 1 steps) and all-gather (size - 1 steps).
                for (0..2 * (size - 1)) |_| {
                    var off_b: usize = 0;
                    while (off_b < max_bytes) : (off_b += step_bytes) {
                        for (0..size) |r| {
                            const right = (r + 1) % size;
                            const tx = ringStepTransfer(
                                send_chunk[r] * chunk_elems,
                                recv_chunk[r] * chunk_elems,
                                chunk_elems,
                                count,
                                elem_b,
                                off_b,
                                step_bytes,
                            );
                            const rx = ringStepTransfer(
                                send_chunk[right] * chunk_elems,
                                recv_chunk[right] * chunk_elems,
                                chunk_elems,
                                count,
                                elem_b,
                                off_b,
                                step_bytes,
                            );
                            try t.expectEqual(tx.s_len, rx.r_len);
                            try t.expectEqual(tx.s_xfer, rx.r_xfer);
                            try t.expect(tx.s_xfer <= MAX_BUFFER_SIZE);
                            if (tx.s_len == 0) {
                                try t.expectEqual(@as(usize, 0), tx.s_xfer);
                                saw_zero_tail = true;
                            } else {
                                try t.expect(tx.s_xfer >= FRAME_SIZE);
                                try t.expectEqual(@as(usize, 0), tx.s_xfer % FRAME_SIZE);
                                try t.expect(tx.s_xfer >= tx.s_len);
                                if (tx.s_len < step_bytes) saw_partial_chunk = true;
                            }
                        }
                    }
                    for (0..size) |r| {
                        send_chunk[r] = recv_chunk[r];
                        recv_chunk[r] = (recv_chunk[r] + size - 1) % size;
                    }
                }
            }
        }
    }
    try t.expect(saw_zero_tail);
    try t.expect(saw_partial_chunk);
}

test "jaccl: Connection ready credit offset alternation and CQE accounting" {
    const t = std.testing;

    // Credit buffer regions in recv_pool[RECV_POOL - 1] are disjoint and alternate 0 <-> 64.
    var off: usize = 0;
    try t.expectEqual(@as(usize, 0), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 64), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 0), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 64), off);
    try t.expectEqual(@as(usize, 64), Connection.ready_bytes);
    try t.expect(3 * Connection.ready_bytes <= MAX_BUFFER_SIZE);

    var cn: Connection = .{};
    var done: [PIPELINE]usize = @splat(0);

    // Ready receive completions accumulate credit; awaitReady consumes one at a time without polling CQ.
    const ready_recv_wc: c.ibv_shim_wc = .{
        .wr_id = Connection.ready_recv_wr << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = Connection.ready_bytes,
        .qp_num = 1,
    };
    try cn.applyWc(ready_recv_wc, &done);
    try cn.applyWc(ready_recv_wc, &done);
    try t.expectEqual(@as(usize, 2), cn.ready_received);
    try cn.awaitReady(&done);
    try t.expectEqual(@as(usize, 1), cn.ready_received);
    try cn.awaitReady(&done);
    try t.expectEqual(@as(usize, 0), cn.ready_received);

    // Ready send completion is explicitly handled without altering data send/recv accounting.
    cn.pending_sends = 1;
    const ready_send_wc: c.ibv_shim_wc = .{
        .wr_id = Connection.ready_send_wr << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = Connection.ready_bytes,
        .qp_num = 1,
    };
    try cn.applyWc(ready_send_wc, &done);
    try t.expectEqual(@as(usize, 0), cn.ready_received);
    try t.expectEqual(@as(usize, 1), cn.pending_sends);
    try t.expectEqual(@as(usize, 0), cn.arrived_len);
    try t.expectEqual(@as(usize, 0), done[0]);
    try t.expectEqual(@as(usize, 0), done[1]);

    // Data send completion decrements pending_sends and updates send_buf_done slot.
    const data_send_wc: c.ibv_shim_wc = .{
        .wr_id = (SEND_WR << 16) | (1 << 8) | 0,
        .status = 0,
        .opcode = 0,
        .byte_len = FRAME_SIZE,
        .qp_num = 1,
    };
    try cn.applyWc(data_send_wc, &done);
    try t.expectEqual(@as(usize, 0), cn.pending_sends);
    try t.expectEqual(@as(usize, 0), done[0]);
    try t.expectEqual(@as(usize, 1), done[1]);
    try t.expectError(error.JacclUnexpectedSendWc, cn.applyWc(data_send_wc, &done));

    // Data recv completions enqueue into arrived FIFO and guard against overflow.
    for (0..RECV_POOL) |slot| {
        try cn.applyWc(.{
            .wr_id = (RECV_WR << 16) | slot,
            .status = 0,
            .opcode = 0,
            .byte_len = @intCast(FRAME_SIZE + slot),
            .qp_num = 1,
        }, &done);
    }
    try t.expectEqual(RECV_POOL, cn.arrived_len);
    try t.expectError(error.JacclRecvQueueOverflow, cn.applyWc(.{
        .wr_id = RECV_WR << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = FRAME_SIZE,
        .qp_num = 1,
    }, &done));
    const first = cn.popArrived().?;
    try t.expectEqual(@as(u8, 0), first.slot);
    try t.expectEqual(@as(u32, FRAME_SIZE), first.byte_len);
}

test "jaccl: TP4 single exchange fits the padded SGE in the registered buffer" {
    const expect = std.testing.expect;
    for (MAX_BUFFER_SIZE - 63..MAX_BUFFER_SIZE + 1) |len| {
        try expect(fitsFourExchange(len, MAX_BUFFER_SIZE));
        try expect(!fitsFourExchange(len, MAX_BUFFER_SIZE - 1));
    }
    try expect(fitsFourExchange(MAX_BUFFER_SIZE - 64, MAX_BUFFER_SIZE - 1));
    try expect(!fitsFourExchange(MAX_BUFFER_SIZE + 1, MAX_BUFFER_SIZE));
    try expect(!fitsFourExchange(std.math.maxInt(usize), MAX_BUFFER_SIZE));
}

test "jaccl: TP4 fused bf16 sum rounds in rank order through the vector tail" {
    const a: [17]u16 = @splat(f32ToBf16(256.0));
    const b: [17]u16 = @splat(f32ToBf16(1.0));
    const c0: [17]u16 = @splat(f32ToBf16(-256.0));
    var d: [17]u16 = undefined;
    for (&d, 0..) |*x, i| x.* = f32ToBf16(@floatFromInt(i + 1));
    var out: [17]u16 = undefined;
    c.ibv_shim_bf16_sum4(&a, &b, &c0, &d, &out, out.len);
    try std.testing.expectEqualSlices(u16, &d, &out);
    c.ibv_shim_bf16_sum4_sw(&a, &b, &c0, &d, &out, out.len);
    try std.testing.expectEqualSlices(u16, &d, &out);
}

test "jaccl: TP4 bf16 sum equals three rounded two-rank sums on both dispatch paths" {
    const edge = [_]u16{
        f32ToBf16(1.0), f32ToBf16(-1.25), 0x3f81, 0x3b80, 0xbf81,             0xbb80,           0x0000,         0x8000, 0x7f80, 0xff80,
        0x7fc1,         0xffc5,           0x7f81, 0xff81, 0x0001,             0x007f,           0x8001,         0x0040, 0x8040, 0x7f7f,
        0xff7f,         0x7b00,           0xfb00, 0x0080, f32ToBf16(65536.0), f32ToBf16(-3.75), f32ToBf16(1.5),
    };
    const n = edge.len * edge.len;
    var lanes: [4][n]u16 = undefined;
    for (0..n) |i| {
        lanes[0][i] = edge[i % edge.len];
        lanes[1][i] = edge[(i / edge.len) % edge.len];
        lanes[2][i] = edge[(i * 7 + 3) % edge.len];
        lanes[3][i] = edge[(i * 13 + 5) % edge.len];
    }
    var ab: [n]u16 = undefined;
    var abc: [n]u16 = undefined;
    var want: [n]u16 = undefined;
    c.ibv_shim_bf16_sum2_sw(&lanes[0], &lanes[1], &ab, n);
    c.ibv_shim_bf16_sum2_sw(&ab, &lanes[2], &abc, n);
    c.ibv_shim_bf16_sum2_sw(&abc, &lanes[3], &want, n);
    var got: [n]u16 = undefined;
    c.ibv_shim_bf16_sum4_sw(&lanes[0], &lanes[1], &lanes[2], &lanes[3], &got, n);
    try std.testing.expectEqualSlices(u16, &want, &got);
    // The vector path may keep either payload when two NaNs meet; every other result is bit-exact.
    c.ibv_shim_bf16_sum4(&lanes[0], &lanes[1], &lanes[2], &lanes[3], &got, n);
    for (want, got) |w, g| {
        if (w & 0x7fff > 0x7f80) try std.testing.expect(g & 0x7fff > 0x7f80) else try std.testing.expectEqual(w, g);
    }
}

test "jaccl: four TB5 ranks gather and reduce across fixed, direct and windowed mesh paths" {
    const world = std.c.getenv("MLX_WORLD_SIZE") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(world), "4")) return error.SkipZigTest;
    const rank = try std.fmt.parseInt(u32, std.mem.span(std.c.getenv("MLX_RANK") orelse return error.MissingMeshRank), 10);
    const devices = std.mem.span(std.c.getenv("MLX_IBV_DEVICES") orelse return error.MissingMeshDevices);
    const coord = std.mem.span(std.c.getenv("MLX_JACCL_COORDINATOR") orelse return error.MissingMeshCoordinator);
    const a = std.testing.allocator;
    var group = try JacclGroup.init(a, rank, 4, devices, coord, true);
    defer group.deinit();
    try std.testing.expect(group.backend == .mesh);
    if (group.backend.mesh.fixed_sum_peers == null) return error.JacclFixedSumUnavailable;

    // Hidden-row sums (5,120) alternate with every other path; each rank in turn lags 2 ms behind the rest.
    for ([_]usize{ 5120, 2, 5120, MESH_RS_MIN_BYTES / 2 + 1, 5120, PIPELINE * MAX_BUFFER_SIZE / 2 + 3, 5120 }, 0..) |count, round| {
        const values = try a.alloc(u16, count);
        defer a.free(values);
        const gathered = try a.alloc(u16, count * 4);
        defer a.free(gathered);
        for (values, 0..) |*v, i| v.* = f32ToBf16(@floatFromInt(i % 17 + round + rank));
        try group.allGather(@ptrCast(values.ptr), @ptrCast(gathered.ptr), count * @sizeOf(u16));
        for (0..4) |peer| {
            for (gathered[peer * count ..][0..count], 0..) |v, i| {
                try std.testing.expectEqual(f32ToBf16(@floatFromInt(i % 17 + round + peer)), v);
            }
        }
        const repeats: usize = if (count == 5120) 3 else 1;
        for (0..repeats) |pass| {
            for (values, 0..) |*v, i| v.* = f32ToBf16(@floatFromInt(i % 17 + round + pass + rank));
            if (repeats > 1 and (round + pass) % 4 == rank) {
                var delay = std.c.timespec{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&delay, null);
            }
            try group.allSumBF16(values.ptr, values.ptr, count);
            for (values, 0..) |v, i| try std.testing.expectEqual(f32ToBf16(@floatFromInt(4 * (i % 17 + round + pass) + 6)), v);
        }
    }
}

test "jaccl: TP4 peers announce posted receives before waiting or sending payloads" {
    const t = std.testing;
    const Buf = struct { data: [*]u8, num_bytes: usize };
    const Peer = struct {
        recv_pool: [1]Buf,
        announcements: *usize,
        announced: bool = false,
        ready: bool = false,
        posted: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,

        fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            try t.expectEqual(@as(usize, 0), slot);
            try t.expectEqual(@as(usize, 0), self.posted);
            self.posted = bytes;
        }
        fn announceReady(self: *@This()) !void {
            try t.expect(self.posted > 0 and !self.announced);
            self.announcements.* += 1;
            self.announced = true;
        }
        fn awaitReady(self: *@This(), _: ?*[PIPELINE]usize) !void {
            try t.expectEqual(@as(usize, 3), self.announcements.*);
            try t.expect(self.announced and !self.ready);
            self.ready = true;
        }
        fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            const bytes = self.posted;
            self.posted = 0;
            self.announced = false;
            self.ready = false;
            self.announcements.* -= 1;
            return .{ .slot = 0, .byte_len = @intCast(bytes) };
        }
        fn pollEvents(_: *@This(), _: ?*[PIPELINE]usize) !usize {
            return error.UnexpectedPoll;
        }
    };
    const Mesh = struct {
        rank: usize,
        conns: [1][]Peer,
        tx: Buf,
        expected: usize = 0,
        drained: usize = 0,

        fn drainWireSends(self: *@This(), _: usize) !void {
            self.drained += 1;
        }
        fn sendBuf(self: *@This(), _: usize, _: usize) *Buf {
            return &self.tx;
        }
        fn postSendAllBytes(self: *@This(), _: usize, _: usize, bytes: usize) !void {
            try t.expectEqual(self.expected, bytes);
            for (self.conns[0], 0..) |*peer, rank| {
                if (rank == self.rank) {
                    try t.expectEqual(@as(usize, 0), peer.posted);
                    continue;
                }
                try t.expect(peer.ready);
                try t.expectEqual(bytes, peer.posted);
                @memset(std.mem.bytesAsSlice(u16, peer.recv_pool[0].data[0..bytes]), f32ToBf16(@floatFromInt(rank + 1)));
                peer.arrived_len = 1;
            }
        }
    };

    for (0..4) |rank| {
        var tx: [10240]u8 align(16) = undefined;
        var rx: [4][10240]u8 align(16) = undefined;
        var peers: [4]Peer = undefined;
        var announcements: usize = 0;
        for (&peers, &rx) |*peer, *buf| peer.* = .{ .announcements = &announcements, .recv_pool = .{.{ .data = buf, .num_bytes = buf.len }} };
        var mesh = Mesh{ .rank = rank, .conns = .{&peers}, .tx = .{ .data = &tx, .num_bytes = tx.len } };
        var mesh_peers: [4]MeshPeer = undefined;
        for (&peers, 0..) |*peer, i| mesh_peers[i] = MeshPeer.from(Peer, peer);
        const host = FourExchangeHost.from(Mesh, &mesh, &mesh_peers);
        const input: [5120]u16 = @splat(f32ToBf16(@floatFromInt(rank + 1)));
        for ([_]usize{ 2, 33, 5120 }, [_]usize{ 64, 128, 10240 }) |count, expected| {
            mesh.expected = expected;
            const bytes = std.mem.sliceAsBytes(input[0..count]);
            var gathered: [4 * input.len]u16 = undefined;
            try exchangeFour(.gather, host, 0, bytes, @ptrCast(&gathered));
            for (0..4) |p| {
                const value = f32ToBf16(@floatFromInt(p + 1));
                for (gathered[p * count ..][0..count]) |v| try t.expectEqual(value, v);
            }
            var sum: [input.len]u16 = undefined;
            try exchangeFour(.bf16_sum, host, 0, bytes, @ptrCast(&sum));
            for (sum[0..count]) |v| try t.expectEqual(f32ToBf16(10), v);
            for (peers) |peer| try t.expectEqual(@as(usize, 0), peer.posted);
        }
        try t.expectEqual(@as(usize, 6), mesh.drained);
    }
}

test "jaccl: fixed TP4 receives tolerate peers one sum ahead without credits" {
    const Peer = struct {
        recv_pool: [2]SharedBuffer,
        rq: [2]usize = undefined,
        rq_head: usize = 0,
        posted: usize = 0,
        cq: [2]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        sent: usize = 0,
        received: usize = 0,
        rank: usize,

        fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (self.posted == 2 or bytes != 10240) return error.InvalidReceive;
            self.rq[(self.rq_head + self.posted) % 2] = slot;
            self.posted += 1;
        }
        fn postSendBytes(self: *@This(), tx: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != 10240 or self.pending_sends != 0) return error.InvalidSend;
            try std.testing.expectEqual(f32ToBf16(@floatFromInt(self.sent)), std.mem.bytesToValue(u16, tx.data[0..2]));
            self.pending_sends = 1;
            self.sent += 1;
            // A fast peer may send its next sum as soon as it sees the current local payload.
            while (self.received < self.sent + 1) {
                if (self.posted == 0 or self.arrived_len == 2) return error.DroppedPacket;
                const slot = self.rq[self.rq_head % 2];
                self.rq_head += 1;
                self.posted -= 1;
                @memset(std.mem.bytesAsSlice(u16, self.recv_pool[slot].data[0..bytes]), f32ToBf16(@floatFromInt(self.received + self.rank)));
                self.cq[(self.cq_head + self.arrived_len) % 2] = .{ .slot = @intCast(slot), .byte_len = @intCast(bytes) };
                self.received += 1;
                self.arrived_len += 1;
            }
        }
        fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends != 1) return error.UnexpectedPoll;
            self.pending_sends = 0;
            return 1;
        }
        fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            const item = self.cq[self.cq_head % 2];
            self.cq_head += 1;
            self.arrived_len -= 1;
            return item;
        }
    };
    var rx: [4][2][10240]u8 align(16) = undefined;
    var buf: [10240]u8 align(16) = undefined;
    var tx = SharedBuffer{ .data = &buf, .num_bytes = buf.len };
    var peers: [4]Peer = undefined;
    var fixed_peers: [4]FixedPeer = undefined;
    for (&peers, &rx, 0..) |*peer, *buffers, rank| {
        peer.* = .{ .rank = rank, .recv_pool = .{
            .{ .data = &buffers[0], .num_bytes = buf.len }, .{ .data = &buffers[1], .num_bytes = buf.len },
        } };
        fixed_peers[rank] = FixedPeer.from(Peer, peer);
        if (rank != 0) try primeFixedReceives(fixed_peers[rank]);
    }
    var row: [5120]u16 = undefined;
    for (0..8) |step| {
        @memset(&row, f32ToBf16(@floatFromInt(step)));
        try sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row));
        for (row) |value| try std.testing.expectEqual(f32ToBf16(@floatFromInt(4 * step + 6)), value);
    }
}

test "jaccl: fixed TP4 setup requires every rank to have a working queue" {
    const Votes = struct {
        remote: [3]u8,
        pub fn allGather(self: *@This(), own: []const u8, result: []u8) !void {
            result[0] = own[0];
            @memcpy(result[1..], &self.remote);
        }
    };
    for (0..4) |failed| {
        var peers = Votes{ .remote = @splat(1) };
        if (failed != 0) peers.remote[failed - 1] = 0;
        const local_error: ?anyerror = if (failed == 0) error.JacclCreateQpFailed else null;
        try std.testing.expect(!try allFixedQueuesReady(rpc.Channel.from(Votes, &peers), local_error));
    }
    var all_ok = Votes{ .remote = @splat(1) };
    try std.testing.expect(try allFixedQueuesReady(rpc.Channel.from(Votes, &all_ok), null));
}

test "jaccl: sumFourFixed latches failure and drains peer sends on unexpected fixed sum" {
    const t = std.testing;
    const BadPeer = struct {
        recv_pool: [2]SharedBuffer,
        failure: ?*FailureState = null,
        arrived: ArrivedRecv = .{ .slot = 0, .byte_len = fixed_sum_bytes },
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        posts: usize = 0,

        fn postSendBytes(self: *@This(), _: *const SharedBuffer, _: usize, _: u64) !void {
            if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
            self.pending_sends += 1;
            self.posts += 1;
            self.arrived_len = 1;
        }
        fn postRecvBytes(_: *@This(), _: usize, _: usize) !void {
            return error.UnexpectedRecvPost;
        }
        fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
            if (self.pending_sends == 0) return error.UnexpectedPoll;
            self.pending_sends -= 1;
            return 1;
        }
        fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return self.arrived;
        }
    };

    const cases = [_]ArrivedRecv{
        .{ .slot = 0, .byte_len = fixed_sum_bytes - 64 },
        .{ .slot = 2, .byte_len = fixed_sum_bytes },
    };
    for (cases) |bad| {
        var rx: [4][2][fixed_sum_bytes]u8 align(16) = undefined;
        var tx_mem: [fixed_sum_bytes]u8 align(16) = @splat(0);
        var tx = SharedBuffer{ .data = &tx_mem, .num_bytes = tx_mem.len };
        var failure: FailureState = .{};
        var peers: [4]BadPeer = undefined;
        var fixed_peers: [4]FixedPeer = undefined;
        for (&peers, &rx, 0..) |*peer, *bufs, p| {
            peer.* = .{
                .failure = &failure,
                .arrived = if (p == 1) bad else .{ .slot = 0, .byte_len = fixed_sum_bytes },
                .recv_pool = .{
                    .{ .data = &bufs[0], .num_bytes = fixed_sum_bytes },
                    .{ .data = &bufs[1], .num_bytes = fixed_sum_bytes },
                },
            };
            fixed_peers[p] = FixedPeer.from(BadPeer, peer);
        }
        var row: [5120]u16 = @splat(f32ToBf16(1.0));
        try t.expectError(error.JacclUnexpectedFixedSum, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expect(failure.failed.load(.acquire));
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 0), peer.pending_sends);
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
        // Subsequent calls fail immediately without overwriting tx or posting sends.
        @memset(&tx_mem, 0xaa);
        @memset(&row, f32ToBf16(2.0));
        try t.expectError(error.JacclPeerFailed, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expectEqual(@as(u8, 0xaa), tx_mem[0]);
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
    }
}

test "jaccl: M-27 stalled awaitReady/pollEvents hits monotonic deadline and honors cancel and peer close" {
    const t = std.testing;

    // 1. Monotonic deadline on stalled awaitReady/pollEvents transitions cleanly to JacclCollectiveTimeout.
    var fail: FailureState = .{};
    var cn: Connection = .{ .failure = &fail, .timeout_ns = 5 * std.time.ns_per_ms };
    const t0 = Connection.nowNs();
    try t.expectError(error.JacclCollectiveTimeout, cn.awaitReady(null));
    const elapsed_ms = @divTrunc(Connection.nowNs() - t0, std.time.ns_per_ms);
    try t.expect(elapsed_ms >= 4 and elapsed_ms < 500);
    try t.expect(fail.isFailed());
    try t.expect(fail.timed_out.load(.acquire));
    // Subsequent waits fail immediately with JacclPeerFailed.
    try t.expectError(error.JacclPeerFailed, cn.pollEvents(null));

    // 2. External shutdown cancellation aborts a long-deadline awaitReady immediately.
    var cancel_fail: FailureState = .{};
    var cancel_cn: Connection = .{ .failure = &cancel_fail, .timeout_ns = DEFAULT_COLLECTIVE_TIMEOUT_NS };
    const Canceller = struct {
        f: *FailureState,
        fn run(ctx: @This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            ctx.f.cancel();
        }
    };
    const ct0 = Connection.nowNs();
    const thr = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .f = &cancel_fail }});
    try t.expectError(error.JacclCancelled, cancel_cn.awaitReady(null));
    thr.join();
    try t.expect(@divTrunc(Connection.nowNs() - ct0, std.time.ns_per_ms) < 500);

    // 3. Idle-wait mode does not spuriously time out on timeout_ns, yet exits promptly on closed peer.
    var idle_fail: FailureState = .{};
    var closed_flag = std.atomic.Value(bool).init(false);
    const ClosedProbe = struct {
        fn check(ctx: *const anyopaque) bool {
            const flag: *const std.atomic.Value(bool) = @ptrCast(@alignCast(ctx));
            return flag.load(.acquire);
        }
        fn trip(flag: *std.atomic.Value(bool)) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 25 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            flag.store(true, .release);
        }
    };
    var idle_cn: Connection = .{
        .failure = &idle_fail,
        .timeout_ns = 5 * std.time.ns_per_ms,
        .allow_idle_wait = true,
        .peer_closed_fn = ClosedProbe.check,
        .peer_closed_ctx = &closed_flag,
    };
    const trip_thr = try std.Thread.spawn(.{}, ClosedProbe.trip, .{&closed_flag});
    try t.expectError(error.JacclTcpClosed, idle_cn.awaitReady(null));
    trip_thr.join();
    try t.expect(idle_fail.isFailed());

    // 4. resetStall() clears prior stall_start_ns so an idle gap longer than timeout_ns never causes a false timeout.
    var fresh_fail: FailureState = .{};
    var fresh_cn: Connection = .{ .failure = &fresh_fail, .timeout_ns = 10 * std.time.ns_per_ms };
    _ = try fresh_cn.pollEvents(null); // records stall_start_ns
    try t.expect(fresh_cn.stall_start_ns != 0);
    var gap = std.c.timespec{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&gap, null);
    fresh_cn.resetStall();
    try t.expectEqual(@as(usize, 0), try fresh_cn.pollEvents(null));
    try t.expect(!fresh_fail.isFailed());
}

test "jaccl: M-29 follower connect retries across full coordinator deadline past 20 attempts" {
    const t = std.testing;
    const a = t.allocator;

    // 1. Delayed leader (80ms) with 1..2ms backoff forces >30 retries (> old 20-attempt cap) and must succeed.
    const port = try testFreePort();
    const addr = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr);

    const DelayedLeader = struct {
        addr: []const u8,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 80 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            var sc = TcpSideChannel.init(std.heap.c_allocator, 0, 2, ctx.addr, 2_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            sc.barrier() catch |e| {
                ctx.err = e;
                return;
            };
        }
    };
    var lctx: DelayedLeader = .{ .addr = addr };
    const th = try std.Thread.spawn(.{}, DelayedLeader.run, .{&lctx});
    var sc1 = try TcpSideChannel.initWithOptions(a, 1, 2, addr, 1_500, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
    });
    defer sc1.deinit();
    try sc1.barrier();
    th.join();
    try t.expect(lctx.err == null);

    // 2. When leader never listens, follower retries until timeout_ms and returns JacclCoordinatorTimeout.
    const dead_port = try testFreePort();
    const dead_addr = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{dead_port});
    defer a.free(dead_addr);
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 60, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
    }));
    try t.expect(monotonicMs() - t0 >= 50);

    // 3. Cancellation aborts follower connect immediately without waiting for timeout_ms.
    var cancel = std.atomic.Value(bool).init(false);
    const CancelSoon = struct {
        flag: *std.atomic.Value(bool),
        fn run(ctx: @This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            ctx.flag.store(true, .seq_cst);
        }
    };
    const cth = try std.Thread.spawn(.{}, CancelSoon.run, .{CancelSoon{ .flag = &cancel }});
    const ct0 = monotonicMs();
    try t.expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 5_000, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 5,
        .cancel = &cancel,
    }));
    cth.join();
    try t.expect(monotonicMs() - ct0 < 500);
}

test "jaccl: M-30 loopback TcpSideChannel startup Handshake passes on match and rejects config mismatch" {
    const t = std.testing;
    const a = t.allocator;

    const cfg_a: [16]u8 = @splat(0x11);
    const cfg_b: [16]u8 = @splat(0x22);

    const Peer = struct {
        addr: []const u8,
        digest: [16]u8,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 2_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc), rpc.Handshake.init(1, 2, ctx.digest)) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    // Matching configs succeed.
    const port1 = try testFreePort();
    const addr1 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port1});
    defer a.free(addr1);
    var p1: Peer = .{ .addr = addr1, .digest = cfg_a };
    const th1 = try std.Thread.spawn(.{}, Peer.run, .{&p1});
    var sc0_ok = try TcpSideChannel.init(a, 0, 2, addr1, 2_000);
    defer sc0_ok.deinit();
    try rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc0_ok), rpc.Handshake.init(0, 2, cfg_a));
    th1.join();
    try t.expect(p1.err == null);

    // Mismatched configs fail loudly on both ranks at connect time.
    const port2 = try testFreePort();
    const addr2 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port2});
    defer a.free(addr2);
    var p2: Peer = .{ .addr = addr2, .digest = cfg_b };
    const th2 = try std.Thread.spawn(.{}, Peer.run, .{&p2});
    var sc0_bad = try TcpSideChannel.init(a, 0, 2, addr2, 2_000);
    defer sc0_bad.deinit();
    try t.expectError(error.SushiTpConfigMismatch, rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc0_bad), rpc.Handshake.init(0, 2, cfg_a)));
    th2.join();
    try t.expectEqual(@as(?anyerror, error.SushiTpConfigMismatch), p2.err);
}

test "jaccl: R3W-12 TcpSideChannel validates rank/size and u8 reduce slices accept larger dst" {
    const t = std.testing;
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 0, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 1, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, MAX_PEERS + 1, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 2, 2, "127.0.0.1:0", 100, .{}));

    const src = [_]u8{ 1, 2, 3, 4 };
    var dst = [_]u8{ 10, 20, 30, 40, 50, 60, 70, 80 };
    reduceAddSlice(.u8, &src, &dst);
    try t.expectEqualSlices(u8, &.{ 11, 22, 33, 44, 50, 60, 70, 80 }, &dst);

    const a = [_]u8{ 1, 2, 3, 4 };
    const b = [_]u8{ 5, 6, 7, 8 };
    var dst2 = [_]u8{ 0, 0, 0, 0, 99, 99, 99, 99 };
    reduceAddTwoSlice(.u8, &a, &b, &dst2);
    try t.expectEqualSlices(u8, &.{ 6, 8, 10, 12, 99, 99, 99, 99 }, &dst2);
}

fn testFreePort() !u16 {
    const probe = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (probe < 0) return error.JacclTcpError;
    defer _ = c.close(probe);
    const one: c_int = 1;
    _ = c.setsockopt(probe, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa.sin_family = c.AF_INET;
    sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa.sin_port = 0;
    if (c.bind(probe, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)) != 0) return error.JacclTcpBindFailed;
    var slen: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    if (c.getsockname(probe, @ptrCast(&sa), &slen) != 0) return error.JacclTcpError;
    return std.mem.bigToNative(u16, sa.sin_port);
}

fn testLoopbackAddr(allocator: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(allocator, "127.0.0.1:{d}", .{try testFreePort()});
}

fn testOpenFds() usize {
    var open: usize = 0;
    var fd: c_int = 0;
    while (fd < 1024) : (fd += 1) {
        if (std.c.fcntl(fd, std.c.F.GETFD) != -1) open += 1;
    }
    return open;
}

fn testThreadCpuNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

const TestCancelLater = struct {
    failure: *FailureState,
    after_ms: i64,
    cancelled_at_ns: i64 = 0,

    fn run(self: *TestCancelLater) void {
        sleepMs(self.after_ms);
        self.cancelled_at_ns = Connection.nowNs();
        self.failure.cancel();
    }
};

// The side channel comes up before any device opens, so a host with no RDMA reaches every formation wait.
const test_two_rank_mesh = "[[null, \"rdma_none\"], [\"rdma_none\", null]]";

test "jaccl: a formation ends at its deadline on either rank and leaves no socket open" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const fds = testOpenFds();
    // Rank 0 listens on the same port every round: a port a failed formation still held would refuse the bind.
    for ([_]u32{ 1, 0, 0, 1, 0 }) |rank| {
        const t0 = monotonicMs();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60 }));
        const took_ms = monotonicMs() - t0;
        try t.expect(took_ms >= 50 and took_ms < 1500);
    }
    // No budget, a negative one, an instant from before the clock started: each ends at once, none waits forever.
    for ([_]FormOptions{ .{ .deadline_ms = 0 }, .{ .deadline_ms = std.math.minInt(i64) }, .{ .deadline_at_ms = 0 }, .{ .deadline_at_ms = -1 } }) |spent| {
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, spent));
    }
    try t.expectEqual(fds, testOpenFds());

    // A follower that starts before its leader listens still gets many tries inside a switch budget.
    const live = try Formation.begin(a, .{});
    defer live.abandon(a);
    try t.expect(live.connect.max_wait_ms * 16 <= DEFAULT_FORMATION_DEADLINE_MS);
    const launch = try Formation.begin(a, .{ .deadline_ms = DEFAULT_COORD_DEADLINE_MS });
    defer launch.abandon(a);
    try t.expectEqual(DEFAULT_CONNECT_MAX_WAIT_MS, launch.connect.max_wait_ms);
}

test "jaccl: cancel ends a formation in flight and stays latched until the owner resets it" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const fds = testOpenFds();
    for ([_]u32{ 1, 0 }) |rank| {
        var failure: FailureState = .{};
        failure.markTimedOut(); // left by an earlier group
        var later: TestCancelLater = .{ .failure = &failure, .after_ms = 15 };
        const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
        const t0 = monotonicMs();
        const formed = JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 20_000, .failure = &failure });
        const took_ms = monotonicMs() - t0;
        thread.join();
        try t.expectError(error.JacclCancelled, formed);
        try t.expect(took_ms < 2_000);
        try t.expect(!failure.isFailed() and !failure.timed_out.load(.acquire));

        try t.expectError(error.JacclCancelled, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 20_000, .failure = &failure }));
        failure.reset();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 40, .failure = &failure }));
    }
    try t.expectEqual(fds, testOpenFds());
}

test "jaccl: side-channel exchanges share one formation deadline" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const SilentPeer = struct {
        addr: []const u8,
        release: std.atomic.Value(bool) = .init(false),
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            sc.barrier() catch |e| {
                ctx.err = e;
            };
            while (!ctx.release.load(.acquire)) sleepMs(1);
        }
    };
    var peer: SilentPeer = .{ .addr = addr };
    const thread = try std.Thread.spawn(.{}, SilentPeer.run, .{&peer});
    defer thread.join();
    defer peer.release.store(true, .release);

    var sc0 = try TcpSideChannel.init(a, 0, 2, addr, 10_000);
    defer sc0.deinit();
    sc0.form_deadline_ms = monotonicMs() + 300;
    try sc0.barrier();
    // The peer answers nothing more: this exchange ends at the formation deadline, far inside its own 10 s.
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc0.barrier());
    try t.expect(monotonicMs() - t0 < 3_000);
    // A formation with a long budget never stretches an exchange past the channel's own timeout.
    sc0.form_deadline_ms = monotonicMs() + 60_000;
    sc0.io_timeout_ms = 100;
    const t1 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc0.barrier());
    try t.expect(monotonicMs() - t1 < 3_000);
    try t.expect(peer.err == null);
}

test "jaccl: an idle wait settles into sleeps under 1% CPU and ends on cancel" {
    const t = std.testing;
    var failure: FailureState = .{};
    var cn: Connection = .{ .failure = &failure, .allow_idle_wait = true };

    // With a completion queue the wait reads the clock once per STALL_CHECK_POLLS until it starts to sleep.
    for ([_]bool{ true, false }) |has_cq| {
        const settle_by_ns = Connection.nowNs() + std.time.ns_per_s;
        while (cn.idle_sleep_ns < IDLE_SLEEP_MAX_NS) {
            try t.expect(Connection.nowNs() < settle_by_ns);
            try cn.stalled(has_cq);
        }
        const polls = 40;
        const cpu0 = testThreadCpuNs();
        const wall0 = Connection.nowNs();
        for (0..polls) |_| try cn.stalled(has_cq);
        const cpu_ns = testThreadCpuNs() - cpu0;
        const wall_ns = Connection.nowNs() - wall0;
        try t.expect(wall_ns >= polls * @as(i64, IDLE_SLEEP_MAX_NS));
        try t.expect(cpu_ns * 100 < wall_ns);
        try t.expect(!failure.isFailed());

        // Activity restarts the wait without sleeps, so a busy exchange never pays the idle cap.
        cn.resetStall();
        try cn.stalled(has_cq);
        try t.expectEqual(@as(u32, 0), cn.idle_sleep_ns);
    }

    var later: TestCancelLater = .{ .failure = &failure, .after_ms = 20 };
    const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
    const waited = cn.awaitReady(null);
    const woke_ns = Connection.nowNs();
    thread.join();
    try t.expectError(error.JacclCancelled, waited);
    try t.expect(woke_ns - later.cancelled_at_ns < 100 * std.time.ns_per_ms);
}

test "jaccl: only a refused release counts as a teardown failure" {
    const before = release_failures.load(.monotonic);
    noteRelease(0);
    try std.testing.expectEqual(before, release_failures.load(.monotonic));
    noteRelease(-1);
    try std.testing.expectEqual(before + 1, release_failures.load(.monotonic));
}

test "jaccl: repeated connection setup and teardown releases every queue, region and descriptor" {
    var count: c_int = 0;
    const list = c.ibv_shim_get_device_list(&count) orelse return error.SkipZigTest;
    defer c.ibv_shim_free_device_list(list);
    if (count < 1) return error.SkipZigTest;
    const name = std.mem.span(c.ibv_shim_get_device_name(list[0] orelse return error.SkipZigTest) orelse return error.SkipZigTest);

    const refused = release_failures.load(.monotonic);
    var first = try Connection.openReady(name);
    first.deinit();
    const fds = testOpenFds();
    for (0..3) |_| {
        var cn = try Connection.openReady(name);
        cn.deinit();
    }
    try std.testing.expectEqual(fds, testOpenFds());
    try std.testing.expectEqual(refused, release_failures.load(.monotonic));
}

/// A loopback port another socket already listens on, so a leader's bind to it fails.
const TestTakenPort = struct {
    sock: c_int,
    addr: []u8,

    fn open(allocator: std.mem.Allocator) !TestTakenPort {
        const addr = try testLoopbackAddr(allocator);
        errdefer allocator.free(addr);
        const hp = try parseHostPort(allocator, addr);
        defer allocator.free(hp.ip_z);
        const sock = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
        if (sock < 0) return error.JacclTcpError;
        errdefer _ = c.close(sock);
        var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
        sa.sin_len = @sizeOf(c.struct_sockaddr_in);
        sa.sin_family = c.AF_INET;
        sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
        sa.sin_port = std.mem.nativeToBig(u16, hp.port);
        if (c.bind(sock, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)) != 0) return error.JacclTcpBindFailed;
        if (c.listen(sock, 1) != 0) return error.JacclTcpListenFailed;
        return .{ .sock = sock, .addr = addr };
    }

    fn close(self: TestTakenPort, allocator: std.mem.Allocator) void {
        _ = c.close(self.sock);
        allocator.free(self.addr);
    }
};

const TestListenCount = struct {
    n: std.atomic.Value(u32) = .init(0),

    fn ready(ctx: *anyopaque) void {
        const self: *TestListenCount = @ptrCast(@alignCast(ctx));
        _ = self.n.fetchAdd(1, .acq_rel);
    }

    fn hook(self: *TestListenCount) Listening {
        return .{ .ctx = self, .ready = ready };
    }
};

fn testIsNonBlocking(sock: c_int) bool {
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    return std.c.fcntl(sock, std.c.F.GETFL) & nonblock != 0;
}

/// A rank that connects its side channel and then neither reads nor writes until released.
const TestSilentRank = struct {
    rank: usize,
    addr: []const u8,
    up: std.atomic.Value(bool) = .init(false),
    nonblocking: bool = false,
    release: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,

    fn run(self: *TestSilentRank) void {
        var sc = TcpSideChannel.init(std.heap.c_allocator, self.rank, 2, self.addr, 10_000) catch |e| {
            self.err = e;
            return;
        };
        defer sc.deinit();
        self.nonblocking = testIsNonBlocking(sc.sockets[0]);
        self.up.store(true, .release);
        while (!self.release.load(.acquire)) sleepMs(1);
    }
};

test "jaccl: side-channel sockets never block, and a peer that stopped reading ends an exchange at the deadline" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    var leader: TestSilentRank = .{ .rank = 0, .addr = addr };
    const thread = try std.Thread.spawn(.{}, TestSilentRank.run, .{&leader});
    defer thread.join();
    defer leader.release.store(true, .release);

    var sc1 = try TcpSideChannel.init(a, 1, 2, addr, 10_000);
    defer sc1.deinit();
    try t.expect(testIsNonBlocking(sc1.sockets[0]));
    for (0..5000) |_| {
        if (leader.up.load(.acquire)) break;
        sleepMs(1);
    }
    try t.expect(leader.up.load(.acquire));
    try t.expect(leader.nonblocking);

    // More than the socket buffers hold: a blocking send would wait on the silent peer forever.
    const big = try a.alloc(u8, 8 << 20);
    defer a.free(big);
    @memset(big, 0x5a);
    const all = try a.alloc(u8, 2 * big.len);
    defer a.free(all);
    sc1.form_deadline_ms = monotonicMs() + 200;
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc1.allGather(big, all));
    try t.expect(monotonicMs() - t0 < 3_000);
    try t.expect(leader.err == null);
}

test "jaccl: a connect still pending ends at the deadline or on cancel, and completes once the peer is there" {
    const t = std.testing;
    // A stream socket whose send buffer is full is not writable, which is how a pending connect looks to poll.
    var pair: [2]c_int = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = c.close(pair[0]);
    defer _ = c.close(pair[1]);
    try setNonBlocking(pair[0]);
    var chunk: [4096]u8 = @splat(0);
    while (c.send(pair[0], &chunk, chunk.len, 0) > 0) {}

    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, finishConnect(pair[0], t0 + 60, null));
    const took_ms = monotonicMs() - t0;
    try t.expect(took_ms >= 50 and took_ms < 1500);

    var failure: FailureState = .{};
    var later: TestCancelLater = .{ .failure = &failure, .after_ms = 15 };
    const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
    const t1 = monotonicMs();
    const cancelled = finishConnect(pair[0], t1 + 20_000, &failure.cancelled);
    thread.join();
    try t.expectError(error.JacclCancelled, cancelled);
    try t.expect(monotonicMs() - t1 < 1500);

    try setNonBlocking(pair[1]);
    while (c.recv(pair[1], &chunk, chunk.len, 0) > 0) {}
    try finishConnect(pair[0], monotonicMs() + 5_000, null);
}

test "jaccl: rank 0 reports its listener before any follower connects, and a failed bind reports none" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const Leader = struct {
        addr: []const u8,
        listening: std.atomic.Value(u32) = .init(0),
        err: ?anyerror = null,
        done: std.atomic.Value(bool) = .init(false),

        fn ready(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.listening.fetchAdd(1, .acq_rel);
        }

        fn form(self: *@This(), allocator: std.mem.Allocator, timeout_ms: i64) !void {
            var sc = try TcpSideChannel.initWithOptions(allocator, 0, 2, self.addr, timeout_ms, .{ .listening = .{ .ctx = self, .ready = ready } });
            sc.deinit();
        }

        fn run(self: *@This()) void {
            self.form(std.heap.c_allocator, 10_000) catch |e| {
                self.err = e;
            };
            self.done.store(true, .release);
        }
    };
    var leader: Leader = .{ .addr = addr };
    {
        const thread = try std.Thread.spawn(.{}, Leader.run, .{&leader});
        defer thread.join();
        for (0..5000) |_| {
            if (leader.listening.load(.acquire) != 0 or leader.done.load(.acquire)) break;
            sleepMs(1);
        }
        // The leader ended before it listened: its own error is the finding, not a follower's timeout.
        if (leader.done.load(.acquire)) return leader.err orelse error.TestUnexpectedResult;
        // A follower that starts only now connects on its first try: a refused try would cost the 5 s retry wait.
        const t0 = monotonicMs();
        var sc1 = try TcpSideChannel.initWithOptions(a, 1, 2, addr, 10_000, .{ .initial_wait_ms = 5_000, .max_wait_ms = 5_000 });
        sc1.deinit();
        try t.expect(monotonicMs() - t0 < 2_000);
    }
    try t.expect(leader.err == null);
    try t.expectEqual(@as(u32, 1), leader.listening.load(.acquire));

    // Another process holds the port: the bind fails and the leader never claims to listen.
    const taken = try TestTakenPort.open(a);
    defer taken.close(a);
    var blocked: Leader = .{ .addr = taken.addr };
    try t.expectError(error.JacclTcpBindFailed, blocked.form(a, 200));
    try t.expectEqual(@as(u32, 0), blocked.listening.load(.acquire));

    // A group formation hands the same report through, once, even when no follower ever arrives.
    var alone: Leader = .{ .addr = addr };
    const listening: Listening = .{ .ctx = &alone, .ready = Leader.ready };
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
    try t.expectEqual(@as(u32, 1), alone.listening.load(.acquire));
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 1, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
    try t.expectEqual(@as(u32, 1), alone.listening.load(.acquire));
}

test "jaccl: a leader cancelled or out of time before it listens opens no listener and reports none" {
    const t = std.testing;
    const a = t.allocator;
    const taken = try TestTakenPort.open(a);
    defer taken.close(a);
    var count: TestListenCount = .{};

    // This port refuses a bind, so an attempt that got as far as its listener would answer with the bind error.
    var cancelled: std.atomic.Value(bool) = .init(true);
    try t.expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .cancel = &cancelled, .listening = count.hook() }));
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .deadline_at_ms = monotonicMs(), .listening = count.hook() }));
    try t.expectError(error.JacclTcpBindFailed, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 200, .{ .listening = count.hook() }));
    try t.expectEqual(@as(u32, 0), count.n.load(.acquire));

    // The listener is open and the cancel or the deadline lands before the report: still no report.
    try t.expectError(error.JacclCancelled, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs() + 10_000));
    cancelled.store(false, .release);
    try t.expectError(error.JacclCoordinatorTimeout, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs()));
    try t.expectEqual(@as(u32, 0), count.n.load(.acquire));
    try reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs() + 10_000);
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));
}

test "jaccl: a formation given its end instant gets no new window after earlier work spent the budget" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);
    const fds = testOpenFds();

    // 400 of 600 ms went before the formation began: it gets the 200 ms left, not its default window.
    var count: TestListenCount = .{};
    const end_ms = monotonicMs() + 600;
    sleepMs(400);
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = end_ms, .listening = count.hook() }));
    try t.expect(monotonicMs() - t0 < 900);
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));

    // Nothing left at entry: either rank ends at once, and the leader never claims to listen.
    for ([_]u32{ 0, 1 }) |rank| {
        const t1 = monotonicMs();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = t1, .listening = count.hook() }));
        try t.expect(monotonicMs() - t1 < 900);
    }
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));
    try t.expectEqual(fds, testOpenFds());

    // The side channel takes the instant as given: its longer per-call timeout does not extend it.
    const t2 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, addr, 60_000, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
        .deadline_at_ms = t2 + 60,
    }));
    try t.expect(monotonicMs() - t2 < 1500);

    // A short budget still gets many connect tries.
    const brief = try Formation.begin(a, .{ .deadline_at_ms = monotonicMs() + 320 });
    defer brief.abandon(a);
    try t.expect(brief.connect.max_wait_ms <= 10);
}

test "jaccl: a formation that was cancelled or ran out is refused at its end" {
    const t = std.testing;
    var cancelled: std.atomic.Value(bool) = .init(false);
    var sc: TcpSideChannel = .{ .allocator = t.allocator, .rank = 0, .size = 2, .sockets = &.{}, .timeout_ms = 0, .cancel = &cancelled };

    sc.form_deadline_ms = monotonicMs() + 10_000;
    try sc.endFormation();
    try t.expectEqual(@as(i64, 0), sc.form_deadline_ms);
    // No window open: nothing to refuse.
    try sc.endFormation();

    sc.form_deadline_ms = monotonicMs();
    sleepMs(2);
    try t.expectError(error.JacclCoordinatorTimeout, sc.endFormation());

    sc.form_deadline_ms = monotonicMs() + 10_000;
    cancelled.store(true, .release);
    try t.expectError(error.JacclCancelled, sc.endFormation());
    try t.expect(sc.form_deadline_ms != 0);
}

test "jaccl: a buffer whose region the device will not release keeps its memory" {
    const t = std.testing;
    const pinned = pinned_bytes.load(.monotonic);
    const refused = release_failures.load(.monotonic);

    var clean = try SharedBuffer.init(4096);
    clean.deinit();
    try t.expectEqual(pinned, pinned_bytes.load(.monotonic));

    var held = try SharedBuffer.init(8192);
    const pages = held.data;
    // The shim refuses a region it does not know, as the kernel does for one still in use.
    held.mrs[0] = .{ .pd = undefined, .mr = null, .lkey = 0 };
    held.mr_count = 1;
    held.deinit();
    try t.expectEqual(pinned + 8192, pinned_bytes.load(.monotonic));
    try t.expectEqual(refused + 1, release_failures.load(.monotonic));
    std.c.free(pages);
}

test "jaccl: wide multi-threaded bf16 and f32 reductions match scalar reference across odd and 41MB sizes" {
    try @import("jaccl_wide_test.zig").runWidePoolReductionParity();
}

test "jaccl: wide sliding-window TP2 and TP4 allSum enforce TB5 invariants and rank-ordered parity" {
    try @import("jaccl_wide_test.zig").runWideSlidingWindowTp2AndTp4();
}

test "jaccl: wide sumScatter and allGather match allSum bit for bit on TP2 and TP4" {
    try @import("jaccl_wide_test.zig").runWideSumScatterAllGatherParity();
}

test "jaccl: wide allGatherVar transfers asymmetric 0-byte and multi-MB ranks without padding waste" {
    try @import("jaccl_wide_test.zig").runWideAllGatherVarAsymmetric();
}

test "jaccl: wide buffer sizing, lazy init OOM rollback, and MR teardown leave zero leaks or release failures" {
    try @import("jaccl_wide_test.zig").runWideTeardownAndSizingInvariants();
}

test "jaccl: wide adversarial TB5 wire alignment, zero-chunk, and in-place aliasing" {
    try @import("jaccl_wide_test.zig").runWideAdversarialEdgeCases();
}

test "jaccl: vectorized f16, f32, u32, and u8 reductions are bit-exact across sizes, edge values, and exact aliasing" {
    const t = std.testing;
    const counts = [_]usize{ 0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 131 };
    const max_n: usize = 131;

    const Ref = struct {
        fn addF16(a: f16, b: f16) f16 {
            return @floatCast(@as(f32, a) + @as(f32, b));
        }

        fn sum4F16(a: f16, b: f16, c0: f16, d0: f16) f16 {
            const ab = addF16(a, b);
            const abc = addF16(ab, c0);
            return addF16(abc, d0);
        }

        fn f16FromBits(bits: u16) f16 {
            return @bitCast(bits);
        }

        fn f32FromBits(bits: u32) f32 {
            return @bitCast(bits);
        }
    };

    // 1. .f16: signed zero, subnormals, halfway ties, overflow to +-Inf, qNaN/sNaN, and rank-ordered intermediate rounding.
    {
        const edge_f16 = [_]u16{
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // min positive subnormal
            0x03ff, // max positive subnormal
            0x8001, // min negative subnormal
            0x83ff, // max negative subnormal
            0x3c00, // 1.0 (even LSB)
            0x3c01, // 1.0 + ulp (odd LSB)
            0x1400, // 2^-11 (half-ulp at 1.0)
            0xbc00, // -1.0
            0x7bff, // max finite f16 (65504.0)
            0xfbff, // min finite f16 (-65504.0)
            0x5640, // 100.0
            0x6800, // 2048.0 (ulp = 2.0)
            0x3800, // 0.5
            0x7c00, // +Inf
            0xfc00, // -Inf
            0x7e01, // +qNaN
            0xfe05, // -qNaN
            0x7c01, // +sNaN
            0xfc01, // -sNaN
        };
        // Off-by-1 base buffer exercises element-aligned (2-byte, non-16-byte) vector loads/stores.
        var p0_buf: [max_n + 2]f16 = undefined;
        var p1_buf: [max_n + 2]f16 = undefined;
        var p2_buf: [max_n + 2]f16 = undefined;
        var p3_buf: [max_n + 2]f16 = undefined;
        var dst_buf: [max_n + 2]f16 = undefined;
        var ref_buf: [max_n + 2]f16 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = Ref.f16FromBits(edge_f16[(i * 3 + 0) % edge_f16.len]);
                    p1[i] = Ref.f16FromBits(edge_f16[(i * 5 + 7) % edge_f16.len]);
                    p2[i] = Ref.f16FromBits(edge_f16[(i * 7 + 11) % edge_f16.len]);
                    p3[i] = Ref.f16FromBits(edge_f16[(i * 11 + 13) % edge_f16.len]);
                }

                // reduceAddSlice: disjoint + exact alias (dst == src)
                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p1[i]);
                reduceAddSlice(.f16, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p0[i]);
                reduceAddSlice(.f16, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceAddTwoSlice: disjoint + dst == a + dst == b
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p1[i]);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceSum4Slice: disjoint + dst == p0, p1, p2, p3
                for (0..n) |i| ref[i] = Ref.sum4F16(p0[i], p1[i], p2[i], p3[i]);
                reduceSum4Slice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .f16,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }

        // Explicit intermediate f16 rounding & overflow parity on reduceSum4Slice (vector lanes 0..7 AND scalar tail 8..10):
        // Case A: 2048.0 + 0.5 + 0.5 + 0.5 -> sequential f16 stays 2048.0, whereas single-step f32 yields 2050.0.
        // Case B: 65504.0 + 100.0 + (-65504.0) + 0.0 -> sequential f16 overflows to +Inf, whereas single-step f32 yields 100.0.
        var r0: [11]f16 = undefined;
        var r1: [11]f16 = undefined;
        var r2: [11]f16 = undefined;
        var r3: [11]f16 = undefined;
        var out_r: [11]f16 = undefined;
        for (0..11) |i| {
            if (i % 2 == 0) {
                r0[i] = 2048.0;
                r1[i] = 0.5;
                r2[i] = 0.5;
                r3[i] = 0.5;
            } else {
                r0[i] = 65504.0;
                r1[i] = 100.0;
                r2[i] = -65504.0;
                r3[i] = 0.0;
            }
        }
        reduceSum4Slice(.f16, std.mem.sliceAsBytes(&r0), std.mem.sliceAsBytes(&r1), std.mem.sliceAsBytes(&r2), std.mem.sliceAsBytes(&r3), std.mem.sliceAsBytes(&out_r));
        for (0..11) |i| {
            const want_bits: u16 = if (i % 2 == 0) @bitCast(@as(f16, 2048.0)) else 0x7c00;
            try t.expectEqual(want_bits, @as(u16, @bitCast(out_r[i])));
        }
    }

    // 2. .f32: signed zero, subnormals, overflow to +-Inf, qNaN/sNaN, and rank-order associativity.
    {
        const edge_f32 = [_]u32{
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // min positive subnormal
            0x007f_ffff, // max positive subnormal
            0x8000_0001, // min negative subnormal
            0x3f80_0000, // 1.0
            0xbf80_0000, // -1.0
            0x4b80_0000, // 16777216.0 (2^24, ulp = 2.0)
            0x7f7f_ffff, // max finite f32
            0xff7f_ffff, // min finite f32
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0001, // +qNaN
            0xffc0_0005, // -qNaN
            0x7f80_0001, // +sNaN
            0xff80_0001, // -sNaN
        };
        var p0_buf: [max_n + 2]f32 = undefined;
        var p1_buf: [max_n + 2]f32 = undefined;
        var p2_buf: [max_n + 2]f32 = undefined;
        var p3_buf: [max_n + 2]f32 = undefined;
        var dst_buf: [max_n + 2]f32 = undefined;
        var ref_buf: [max_n + 2]f32 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = Ref.f32FromBits(edge_f32[(i * 3 + 0) % edge_f32.len]);
                    p1[i] = Ref.f32FromBits(edge_f32[(i * 5 + 3) % edge_f32.len]);
                    p2[i] = Ref.f32FromBits(edge_f32[(i * 7 + 5) % edge_f32.len]);
                    p3[i] = Ref.f32FromBits(edge_f32[(i * 11 + 9) % edge_f32.len]);
                }

                // reduceAddSlice: disjoint + exact alias
                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] + p1[i];
                reduceAddSlice(.f32, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] + p0[i];
                reduceAddSlice(.f32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceAddTwoSlice: disjoint + dst == a + dst == b
                for (0..n) |i| ref[i] = p0[i] + p1[i];
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceSum4Slice: disjoint + dst == p0, p1, p2, p3
                for (0..n) |i| ref[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
                reduceSum4Slice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .f32,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }

        // Verify left-to-right rank-ordered associativity: (((2^24 + 1) + 1) + 1) == 2^24 (not 2^24 + 2).
        var r0: [11]f32 = @splat(16_777_216.0);
        var r1: [11]f32 = @splat(1.0);
        var r2: [11]f32 = @splat(1.0);
        var r3: [11]f32 = @splat(1.0);
        var out_r: [11]f32 = undefined;
        reduceSum4Slice(.f32, std.mem.sliceAsBytes(&r0), std.mem.sliceAsBytes(&r1), std.mem.sliceAsBytes(&r2), std.mem.sliceAsBytes(&r3), std.mem.sliceAsBytes(&out_r));
        for (out_r) |v| try t.expectEqual(@as(u32, @bitCast(@as(f32, 16_777_216.0))), @as(u32, @bitCast(v)));
    }

    // 3. .u32: wrapping overflow across sizes, alignments, and exact aliasing.
    {
        const edge_u32 = [_]u32{
            0, 1, 7, 0x7fff_ffff, 0x8000_0000, 0xdead_beef, 0xffff_fffe, 0xffff_ffff,
        };
        var p0_buf: [max_n + 2]u32 = undefined;
        var p1_buf: [max_n + 2]u32 = undefined;
        var p2_buf: [max_n + 2]u32 = undefined;
        var p3_buf: [max_n + 2]u32 = undefined;
        var dst_buf: [max_n + 2]u32 = undefined;
        var ref_buf: [max_n + 2]u32 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = edge_u32[(i * 3 + 0) % edge_u32.len] +% @as(u32, @intCast(i));
                    p1[i] = edge_u32[(i * 5 + 1) % edge_u32.len] +% @as(u32, @intCast(i * 17));
                    p2[i] = edge_u32[(i * 7 + 2) % edge_u32.len] +% @as(u32, @intCast(i * 31));
                    p3[i] = edge_u32[(i * 11 + 3) % edge_u32.len] +% @as(u32, @intCast(i * 61));
                }

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddSlice(.u32, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p0[i];
                reduceAddSlice(.u32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..n) |i| ref[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
                reduceSum4Slice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .u32,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }
    }

    // 4. .u8: wrapping overflow across sizes, odd byte offsets, trailing canary, and exact aliasing.
    {
        const edge_u8 = [_]u8{ 0, 1, 63, 127, 128, 200, 254, 255 };
        var p0_buf: [max_n + 3]u8 = undefined;
        var p1_buf: [max_n + 3]u8 = undefined;
        var p2_buf: [max_n + 3]u8 = undefined;
        var p3_buf: [max_n + 3]u8 = undefined;
        var dst_buf: [max_n + 3]u8 = undefined;
        var ref_buf: [max_n + 3]u8 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];
                dst_buf[off + n] = 0x5a; // trailing canary must remain untouched

                for (0..n) |i| {
                    p0[i] = edge_u8[(i * 3 + 0) % edge_u8.len] +% @as(u8, @truncate(i));
                    p1[i] = edge_u8[(i * 5 + 1) % edge_u8.len] +% @as(u8, @truncate(i * 7));
                    p2[i] = edge_u8[(i * 7 + 2) % edge_u8.len] +% @as(u8, @truncate(i * 13));
                    p3[i] = edge_u8[(i * 11 + 3) % edge_u8.len] +% @as(u8, @truncate(i * 29));
                }

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddSlice(.u8, p1, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p0[i];
                reduceAddSlice(.u8, dst, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddTwoSlice(.u8, p0, p1, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                @memcpy(dst, p0);
                reduceAddTwoSlice(.u8, dst, p1, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.u8, p0, dst, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                for (0..n) |i| ref[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
                reduceSum4Slice(.u8, p0, p1, p2, p3, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .u8,
                        if (alias_idx == 0) dst else p0,
                        if (alias_idx == 1) dst else p1,
                        if (alias_idx == 2) dst else p2,
                        if (alias_idx == 3) dst else p3,
                        dst,
                    );
                    try t.expect(std.mem.eql(u8, ref, dst));
                }
            }
        }
    }
}

test "jaccl: WidePool isolates done_count on its own cache line" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(WidePool) >= cl);
    const done_line = @offsetOf(WidePool, "done_count") / cl;
    inline for (.{
        "mu",
        "cv_work",
        "gen",
        "stop",
        "task_fn",
        "task_ctx",
        "active_workers",
        "max_threads",
        "threads",
        "num_helpers",
        "started",
    }) |field_name| {
        try t.expect(done_line != @offsetOf(WidePool, field_name) / cl);
    }

    const pool = try WidePool.create(t.allocator, 4);
    defer pool.destroy(t.allocator);
    try t.expectEqual(@as(usize, 0), @intFromPtr(pool) % cl);
}

test "jaccl: Connection.applyWc rejects out-of-range SEND_WR buffer index and TcpSideChannel.initWithOptions honors non-positive deadline_at_ms" {
    const t = std.testing;
    var conn: Connection = .{ .pending_sends = 2 };
    var done: [PIPELINE]usize = @splat(0);
    // Out-of-bounds buffer index (>= PIPELINE) must return JacclUnexpectedSendWc instead of panicking or corrupting stack.
    for ([_]u64{ PIPELINE, 255 }) |bad_b| {
        const wc: c.ibv_shim_wc = .{
            .wr_id = (SEND_WR << 16) | (bad_b << 8),
            .status = 0,
            .opcode = 0,
            .byte_len = 64,
            .qp_num = 1,
        };
        try t.expectError(error.JacclUnexpectedSendWc, conn.applyWc(wc, &done));
    }
    try t.expectEqual(@as(usize, 2), conn.pending_sends);
    for (done) |d| try t.expectEqual(@as(usize, 0), d);

    // Explicit non-positive deadline_at_ms must expire immediately rather than disabling deadlines.
    const taken = try TestTakenPort.open(t.allocator);
    defer taken.close(t.allocator);
    for ([_]i64{ 0, -1, std.math.minInt(i64) }) |expired| {
        try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(
            t.allocator,
            0,
            2,
            taken.addr,
            10_000,
            .{ .deadline_at_ms = expired },
        ));
    }
}

test "jaccl: RingGroup teardown drains sends and destroys QPs/CQs before deregistering send MRs" {
    const t = std.testing;
    const State = struct {
        queues_alive: usize = 0,
        drained: usize = 0,
        dereg_while_queue_alive: usize = 0,
        dereg_after_pd_freed: usize = 0,
        pds_freed: usize = 0,
        dereg_count: usize = 0,
    };
    const MockConn = struct {
        st: *State,
        queue_alive: bool = true,
        pd_alive: bool = true,
        fn drainPendingSends(self: *@This()) !void {
            if (!self.queue_alive) return error.QueueDestroyedEarly;
            self.st.drained += 1;
        }
        fn releaseQueue(self: *@This()) void {
            if (self.queue_alive) {
                self.queue_alive = false;
                self.st.queues_alive -= 1;
            }
        }
        fn deinit(self: *@This()) void {
            self.releaseQueue();
            if (self.pd_alive) {
                self.pd_alive = false;
                self.st.pds_freed += 1;
            }
        }
    };
    const MockBuf = struct {
        st: *State,
        fn deinit(self: *@This()) void {
            if (self.st.queues_alive > 0) self.st.dereg_while_queue_alive += 1;
            if (self.st.pds_freed > 0) self.st.dereg_after_pd_freed += 1;
            self.st.dereg_count += 1;
        }
    };

    // Normal teardown: drain -> releaseQueue -> send MR deinit -> conn PD deinit.
    {
        var st: State = .{ .queues_alive = 2 };
        var right = [_]MockConn{.{ .st = &st }};
        var left = [_]MockConn{.{ .st = &st }};
        var bufs = [_]MockBuf{ .{ .st = &st }, .{ .st = &st } };
        RingGroup.teardownRingResources(MockConn, MockBuf, &right, &left, &bufs, false);
        try t.expectEqual(@as(usize, 2), st.drained);
        try t.expectEqual(@as(usize, 0), st.queues_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_while_queue_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_after_pd_freed);
        try t.expectEqual(@as(usize, 2), st.dereg_count);
        try t.expectEqual(@as(usize, 2), st.pds_freed);
    }

    // Cancelled/failed teardown: skips drain, still destroys QPs/CQs before send MR deinit.
    {
        var st: State = .{ .queues_alive = 2 };
        var right = [_]MockConn{.{ .st = &st }};
        var left = [_]MockConn{.{ .st = &st }};
        var bufs = [_]MockBuf{ .{ .st = &st }, .{ .st = &st } };
        RingGroup.teardownRingResources(MockConn, MockBuf, &right, &left, &bufs, true);
        try t.expectEqual(@as(usize, 0), st.drained);
        try t.expectEqual(@as(usize, 0), st.queues_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_while_queue_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_after_pd_freed);
        try t.expectEqual(@as(usize, 2), st.dereg_count);
        try t.expectEqual(@as(usize, 2), st.pds_freed);
    }
}
