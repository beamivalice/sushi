//! Cooler-native Tensor Parallel runtime (zero MLX distributed symbols).
//! Bridges `src/tensor/route.zig` & `src/tensor/core.zig` to `src/tp/jaccl.zig` TB5 RDMA
//! via two `coherent(system)` Metal fence buffers and a dedicated SPSC RDMA worker thread (zero mid-token host drains),
//! recording cleanly under `core.dryOn()`.
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const metal = @import("metal.zig");
const core = @import("tensor/core.zig");
const stock = @import("tensor/stock.zig");
const route = @import("tensor/route.zig");
const log = @import("log.zig");

pub const jaccl = @import("tp/jaccl.zig");
pub const slice_plan = @import("tp/slice_plan.zig");
pub const rpc = @import("tp/rpc.zig");

pub const SlicePlan = slice_plan.SlicePlan;
pub const AxisSlice = slice_plan.AxisSlice;
pub const Rule = slice_plan.Rule;
pub const grainRange = slice_plan.grainRange;
pub const validateGrain = slice_plan.validateGrain;
pub const Op = rpc.Op;
pub const Book = rpc.Book;
pub const Header = rpc.Header;

pub const ConfigOverrides = struct {
    rank: ?u32 = null,
    world_size: ?u32 = null,
    coordinator: ?[]const u8 = null,
    ibv_devices: ?[]const u8 = null,
};

pub var rank: u32 = 0;
pub var size: u32 = 1;
pub var planned_size: u32 = 1;
pub var suppress_lead: bool = false;
pub var sums: std.atomic.Value(u64) = .init(0);
pub var sum_bytes: std.atomic.Value(u64) = .init(0);
pub var lost: bool = false;
var tp_sum_off: bool = false;
var shutting_down: bool = false;
var lead_tid: ?std.Thread.Id = null;

var grp: ?jaccl.JacclGroup = null;
var grp_alloc: ?std.mem.Allocator = null;
var stream_state: rpc.StreamState = .{};

const queue_cap: usize = 256;
const qos_user_interactive: c_uint = 0x21;

extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;

const RdmaOp = enum(u8) { sum, all_gather };

const RdmaJob = struct {
    seq: u64 = 0,
    wait_gpu: bool = true,
    op: RdmaOp = .sum,
    dtype: jaccl.DType = .bf16,
    src_ptr: [*]const u8 = undefined,
    dst_ptr: [*]u8 = undefined,
    count: usize = 0,
};

const RdmaQueue = struct {
    ring: [queue_cap]RdmaJob = @splat(.{}),
    head: std.atomic.Value(u64) align(64) = .init(0),
    tail: std.atomic.Value(u64) align(64) = .init(0),
    parked: std.atomic.Value(u32) align(64) = .init(0),
    err_seq: std.atomic.Value(u64) align(64) = .init(0),
    err_code: ?anyerror = null,
    stop: std.atomic.Value(bool) = .init(false),
    park_mu: std.Io.Mutex = .init,
    park_cv: std.Io.Condition = .init,
};

var gpu_done_buf: ?metal.Buffer = null;
var rdma_done_buf: ?metal.Buffer = null;
var worker_thread: ?std.Thread = null;
var rdma_seq: u64 = 0;
var rdma_queue: RdmaQueue = .{};

var cfg_alloc: ?std.mem.Allocator = null;
var cfg_rank: ?u32 = null;
var cfg_size: ?u32 = null;
var cfg_coord: ?[]u8 = null;
var cfg_ibv: ?[]u8 = null;

pub fn setConfig(allocator: std.mem.Allocator, ov: ConfigOverrides) !void {
    clearConfig();
    cfg_alloc = allocator;
    cfg_rank = ov.rank;
    cfg_size = ov.world_size;
    if (ov.coordinator) |coord| cfg_coord = try allocator.dupe(u8, coord);
    if (ov.ibv_devices) |ibv| cfg_ibv = try allocator.dupe(u8, ibv);
}

pub fn clearConfig() void {
    if (cfg_alloc) |a| {
        if (cfg_coord) |c| a.free(c);
        if (cfg_ibv) |i| a.free(i);
    }
    cfg_alloc = null;
    cfg_rank = null;
    cfg_size = null;
    cfg_coord = null;
    cfg_ibv = null;
}

pub fn setPlannedSize(world_size: u32) void {
    planned_size = @max(world_size, 1);
}

fn envStr(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn envU32(name: [*:0]const u8) ?u32 {
    const s = envStr(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch null;
}

fn resolvedCoord() ?[]const u8 {
    if (cfg_coord) |c| return c;
    return envStr("MLX_JACCL_COORDINATOR") orelse envStr("JACCL_COORDINATOR");
}

fn resolvedIbv() ?[]const u8 {
    if (cfg_ibv) |i| return i;
    return envStr("MLX_IBV_DEVICES") orelse envStr("JACCL_IBV_DEVICES");
}

pub fn peekRankSize() struct { rank: u32, size: u32 } {
    const rk = cfg_rank orelse
        envU32("MLX_RANK") orelse
        envU32("OMPI_COMM_WORLD_RANK") orelse
        envU32("RANK") orelse
        0;
    const explicit_sz = cfg_size orelse
        envU32("MLX_WORLD_SIZE") orelse
        envU32("WORLD_SIZE") orelse
        envU32("SLURM_NTASKS");
    if (explicit_sz) |s| return .{ .rank = rk, .size = @max(s, 1) };
    if (resolvedIbv()) |ibv| {
        var mat = jaccl.loadDevicesJson(std.heap.c_allocator, ibv) catch return .{ .rank = rk, .size = 1 };
        defer mat.deinit();
        return .{ .rank = rk, .size = @intCast(@max(mat.size, 1)) };
    }
    return .{ .rank = rk, .size = 1 };
}

pub fn effSize() u32 {
    if (size > 1) return size;
    return planned_size;
}

pub fn on() bool {
    return (size > 1 and grp != null and !lost) or (core.dryOn() and planned_size > 1);
}

pub fn isLead() bool {
    return rank == 0;
}

pub fn isFollower() bool {
    return size > 1 and rank > 0;
}

pub fn setSuppressLead(on_val: bool) void {
    suppress_lead = on_val;
}

pub fn leadSuppressed() bool {
    return suppress_lead;
}

pub fn init(allocator: std.mem.Allocator) !void {
    const rs = peekRankSize();
    if (rs.size <= 1) {
        rank = 0;
        size = 1;
        planned_size = 1;
        grp = null;
        lost = false;
        return;
    }
    if (grp != null and size == rs.size and rank == rs.rank) {
        planned_size = rs.size;
        return;
    }
    if (grp != null) deinit();
    const coord = resolvedCoord() orelse {
        log.err("[tp] world_size={d} requires coordinator (--tp-coord / MLX_JACCL_COORDINATOR)\n", .{rs.size});
        return error.TpMissingCoordinator;
    };
    const ibv = resolvedIbv() orelse {
        log.err("[tp] world_size={d} requires IBV devices JSON (--ibv-devices / MLX_IBV_DEVICES)\n", .{rs.size});
        return error.TpMissingIbvDevices;
    };
    const ordered_rs = blk: {
        if (envStr("JACCL_ORDERED_RS")) |v| {
            if (std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "false")) break :blk false;
        }
        break :blk true;
    };
    tp_sum_off = blk: {
        if (envStr("SUSHI_TP_SUM")) |v| {
            if (std.ascii.eqlIgnoreCase(v, "off")) {
                log.warn("[tp] SUSHI_TP_SUM=off: skipping layer sums (timing only, output wrong)\n", .{});
                break :blk true;
            }
        }
        break :blk false;
    };
    grp = try jaccl.JacclGroup.init(allocator, rs.rank, rs.size, ibv, coord, ordered_rs);
    errdefer {
        if (grp) |*g| {
            g.deinit();
            grp = null;
        }
    }
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    @memset(gbuf.bytes(), 0);
    gpu_done_buf = gbuf;
    errdefer {
        gbuf.release();
        gpu_done_buf = null;
    }
    const rbuf = try dev.alloc(64);
    @memset(rbuf.bytes(), 0);
    rdma_done_buf = rbuf;
    errdefer {
        rbuf.release();
        rdma_done_buf = null;
    }
    const fence_wait_pipe = try stock.kernel("fence_wait");
    const input_coherent_pipe = try stock.kernel("input_coherent");
    const fence_update_pipe = try stock.kernel("fence_update");
    rdma_seq = 0;
    rdma_queue = .{};
    worker_thread = try std.Thread.spawn(.{}, workerMain, .{});
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = @ptrCast(@alignCast(gbuf.bytes().ptr)),
        .rdma_done_ptr = @ptrCast(@alignCast(rbuf.bytes().ptr)),
        .fence_wait = fence_wait_pipe,
        .input_coherent = input_coherent_pipe,
        .fence_update = fence_update_pipe,
        .wait_fn = waitRdmaSeq,
        .ctx = &rdma_queue,
    });
    if (std.c.getenv("SUSHI_RDMA_CB_STRIDE")) |s| {
        if (std.fmt.parseInt(u32, std.mem.span(s), 10)) |v| {
            core.rdma_cb_stride = @max(v, 1);
        } else |_| {}
    }
    if (envStr("SUSHI_INPUT_COHERENT")) |v| {
        core.use_input_coherent = !(std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "false"));
    } else {
        core.use_input_coherent = false;
    }
    grp_alloc = allocator;
    rank = rs.rank;
    size = rs.size;
    planned_size = rs.size;
    lost = false;
    shutting_down = false;
    lead_tid = std.Thread.getCurrentId();
    log.info("[tp] initialized rank {d}/{d} via direct Zig JACCL (ordered_rs={}, coherent_fence_worker=true, cb_stride={d}, input_coherent={})\n", .{ rank, size, ordered_rs, core.rdma_cb_stride, core.use_input_coherent });
}

pub fn deinit() void {
    if (worker_thread) |thr| {
        if (!lost and rdma_queue.err_seq.load(.acquire) == 0 and rdma_seq > 0) {
            const deadline_ns: u64 = 5 * std.time.ns_per_s;
            const t0 = core.nowNs();
            while (rdma_queue.tail.load(.acquire) < rdma_seq) {
                if (rdma_queue.err_seq.load(.acquire) != 0) break;
                if (core.nowNs() -| t0 >= deadline_ns) {
                    lost = true;
                    break;
                }
                var req: std.c.timespec = .{ .sec = 0, .nsec = 1_000 };
                _ = std.c.nanosleep(&req, null);
            }
        }
        rdma_queue.stop.store(true, .seq_cst);
        if (rdma_queue.parked.load(.seq_cst) == 1) {
            const io = std.Io.Threaded.global_single_threaded.io();
            rdma_queue.park_mu.lockUncancelable(io);
            rdma_queue.parked.store(0, .release);
            rdma_queue.park_cv.broadcast(io);
            rdma_queue.park_mu.unlock(io);
        }
        thr.join();
        worker_thread = null;
    }
    core.setRdmaSync(null);
    if (gpu_done_buf) |b| {
        b.release();
        gpu_done_buf = null;
    }
    if (rdma_done_buf) |b| {
        b.release();
        rdma_done_buf = null;
    }
    rdma_seq = 0;
    rdma_queue = .{};
    if (grp) |*g| {
        g.deinit();
        grp = null;
    }
    grp_alloc = null;
    stream_state.book.deinit(std.heap.c_allocator);
    stream_state.book = .empty;
    stream_state.seq = 0;
    rank = 0;
    size = 1;
    planned_size = 1;
    lost = false;
    tp_sum_off = false;
    shutting_down = false;
    lead_tid = null;
}

pub fn markShutdown() void {
    shutting_down = true;
}

pub fn canLeadLive() bool {
    return size > 1 and grp != null and !lost and !shutting_down and !core.dryOn() and isLead() and !leadSuppressed() and lead_tid == std.Thread.getCurrentId();
}

fn workerMain() void {
    if (comptime builtin.os.tag == .macos) {
        _ = pthread_set_qos_class_self_np(qos_user_interactive, 0);
    }
    const q = &rdma_queue;
    const gpu_buf = gpu_done_buf orelse return;
    const rdma_buf = rdma_done_buf orelse return;
    const gpu_ptr: *const std.atomic.Value(u32) = @ptrCast(@alignCast(gpu_buf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rdma_buf.bytes().ptr));
    var local_tail: u64 = 0;
    while (true) {
        if (q.head.load(.seq_cst) == local_tail) {
            var spins: usize = 0;
            while (spins < 4000) : (spins += 1) {
                if (q.head.load(.acquire) != local_tail or q.stop.load(.acquire)) break;
                std.atomic.spinLoopHint();
            }
            if (q.head.load(.acquire) == local_tail and !q.stop.load(.acquire)) {
                const io = std.Io.Threaded.global_single_threaded.io();
                q.park_mu.lockUncancelable(io);
                q.parked.store(1, .seq_cst);
                while (q.head.load(.seq_cst) == local_tail and !q.stop.load(.acquire)) {
                    q.park_cv.waitUncancelable(io, &q.park_mu);
                }
                q.parked.store(0, .release);
                q.park_mu.unlock(io);
            }
        }
        if (q.stop.load(.acquire) and q.head.load(.acquire) == local_tail) break;
        const job = q.ring[local_tail % queue_cap];
        var gpu_ready = true;
        if (job.wait_gpu) {
            const target: u32 = @truncate(job.seq);
            var gspins: usize = 0;
            while (gpu_ptr.load(.acquire) < target) {
                if (q.stop.load(.acquire)) {
                    gpu_ready = false;
                    break;
                }
                gspins += 1;
                if (gspins < 200_000) {
                    std.atomic.spinLoopHint();
                } else {
                    var req: std.c.timespec = .{ .sec = 0, .nsec = 1_000 };
                    _ = std.c.nanosleep(&req, null);
                }
            }
        }
        if (gpu_ready and q.err_seq.load(.acquire) == 0 and !q.stop.load(.acquire)) {
            if (grp) |*g| {
                const res = switch (job.op) {
                    .sum => g.allSum(job.dtype, job.src_ptr, job.dst_ptr, job.count),
                    .all_gather => g.allGather(job.src_ptr, job.dst_ptr, job.count),
                };
                res catch |e| {
                    q.err_code = e;
                    q.err_seq.store(job.seq, .release);
                };
            } else {
                q.err_code = error.TpNotInitialized;
                q.err_seq.store(job.seq, .release);
            }
        }
        if (gpu_ready) rdma_ptr.store(@truncate(job.seq), .release);
        local_tail += 1;
        q.tail.store(local_tail, .release);
    }
}

fn waitRdmaSeq(ctx: *anyopaque, target_seq: u64) core.Error!void {
    const q: *RdmaQueue = @ptrCast(@alignCast(ctx));
    var spins: usize = 0;
    while (q.tail.load(.acquire) < target_seq) {
        spins += 1;
        if (spins < 10_000) {
            std.atomic.spinLoopHint();
        } else {
            var req: std.c.timespec = .{ .sec = 0, .nsec = 1_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }
    if (q.err_seq.load(.acquire) != 0) {
        lost = true;
        return error.MetalCommand;
    }
}

pub fn waitWorkerIdle() !void {
    if (rdma_seq == 0 or worker_thread == null) return;
    // Flush any uncommitted pass holding deferred GPU->RDMA fence updates before draining worker progress.
    if (rdma_queue.tail.load(.acquire) < rdma_seq) {
        core.submit() catch |e| return e;
    }
    waitRdmaSeq(&rdma_queue, rdma_seq) catch |e| return e;
}

pub fn resetStats() void {
    sums.store(0, .monotonic);
    sum_bytes.store(0, .monotonic);
}

pub fn bytes() u64 {
    return sum_bytes.load(.monotonic);
}

fn toJacclDtype(dt: mlx.mlx_dtype) !jaccl.DType {
    return switch (dt) {
        .float32 => .f32,
        .bfloat16 => .bf16,
        .float16 => .f16,
        .uint32 => .u32,
        .uint8 => .u8,
        else => error.TpUnsupportedDtype,
    };
}

fn collective(comptime is_sum: bool, sc: anytype, x: mlx.mlx_array) !mlx.mlx_array {
    if (!on()) return x;
    if (is_sum and tp_sum_off and !core.dryOn()) return x;
    if (size > 1 and lost) return error.TpLost;
    const esz = effSize();
    if (esz <= 1) return x;

    const xc = try sc.contiguous(x);
    const dt = mlx.mlx_array_dtype(xc);
    const jd = try toJacclDtype(dt);
    const ndim = mlx.mlx_array_ndim(xc);
    if (!is_sum and ndim == 0) return error.TpShape;
    if (ndim > 16) return error.TpShape;
    const sh = mlx.mlx_array_shape(xc);
    var out_dims: [16]c_int = undefined;
    for (0..ndim) |i| out_dims[i] = sh[i];
    if (!is_sum) out_dims[0] = sh[0] * @as(c_int, @intCast(esz));

    if (core.dryOn()) {
        try route.submit();
        var dst_bytes: []u8 = undefined;
        const y = route.hostFilled(dt, out_dims[0..ndim], &dst_bytes) orelse return error.OutOfMemory;
        var y_owned = true;
        errdefer if (y_owned) {
            _ = mlx.mlx_array_free(y);
        };
        @memset(dst_bytes, 0);
        const kept = try sc.keep(y);
        y_owned = false;
        return kept;
    }

    var dst_bytes: []u8 = undefined;
    const y = route.hostFilled(dt, out_dims[0..ndim], &dst_bytes) orelse return error.OutOfMemory;
    var y_owned = true;
    errdefer if (y_owned) {
        _ = mlx.mlx_array_free(y);
    };

    if (dst_bytes.len > 0) {
        const t_src = try core.ready(xc);
        const t_dst = core.of(y);
        if (!t_src.rowContiguous()) return error.NotRowContiguous;
        if (worker_thread == null) {
            try route.submit();
            const src_bytes = try core.hostRead(t_src);
            const g = &(grp orelse return error.TpNotInitialized);
            if (is_sum) {
                try g.allSum(jd, src_bytes.ptr, dst_bytes.ptr, mlx.mlx_array_size(xc));
            } else {
                try g.allGather(src_bytes.ptr, dst_bytes.ptr, src_bytes.len);
            }
        } else {
            const h = rdma_queue.head.load(.monotonic);
            while (h - rdma_queue.tail.load(.acquire) >= queue_cap) std.atomic.spinLoopHint();
            const seq = rdma_seq + 1;
            try route.submitForRdma(t_src, t_dst, seq);
            rdma_seq = seq;
            rdma_queue.ring[h % queue_cap] = .{
                .seq = seq,
                .wait_gpu = true,
                .op = if (is_sum) .sum else .all_gather,
                .dtype = jd,
                .src_ptr = t_src.store.ptr + t_src.offset,
                .dst_ptr = dst_bytes.ptr,
                .count = if (is_sum) mlx.mlx_array_size(xc) else t_src.nbytes(),
            };
            rdma_queue.head.store(h + 1, .seq_cst);
            if (rdma_queue.parked.load(.seq_cst) == 1) {
                const io = std.Io.Threaded.global_single_threaded.io();
                rdma_queue.park_mu.lockUncancelable(io);
                rdma_queue.parked.store(0, .release);
                rdma_queue.park_cv.signal(io);
                rdma_queue.park_mu.unlock(io);
            }
        }
    } else {
        try route.submit();
    }

    _ = sums.fetchAdd(1, .monotonic);
    _ = sum_bytes.fetchAdd(dst_bytes.len, .monotonic);
    const kept = try sc.keep(y);
    y_owned = false;
    return kept;
}

/// Exact Cooler RDMA `allSum`: forces row-contiguous, splits Metal pass, allocates host-ring output,
/// waits only `xc`'s writer pass, runs zero-MLX JACCL `allSum`, and hands output back to Metal.
pub fn sum(sc: anytype, x: mlx.mlx_array) !mlx.mlx_array {
    return collective(true, sc, x);
}

/// Exact Cooler RDMA `allGather` along axis 0 (`[size * dim0, ...]`).
pub fn allGather(sc: anytype, x: mlx.mlx_array) !mlx.mlx_array {
    return collective(false, sc, x);
}

pub fn bcastBytes(buf: []u8) !void {
    if (!on() or buf.len == 0) return;
    if (lost) return error.TpLost;
    try waitWorkerIdle();
    const g = &(grp orelse return error.TpNotInitialized);
    try g.broadcast(buf.ptr, buf.len, 0);
}

pub fn barrier() !void {
    if (!on()) return;
    if (lost) return error.TpLost;
    var dummy: [4]u8 = .{ 0, 0, 0, 0 };
    try bcastBytes(&dummy);
}

pub fn minU32(val: u32) !u32 {
    if (!on() or size <= 1 or grp == null) return val;
    if (lost) return error.TpLost;
    try waitWorkerIdle();
    var g = &(grp orelse return val);
    var out_vals: [jaccl.MAX_PEERS]u32 = undefined;
    const n_ranks = @min(@as(usize, size), jaccl.MAX_PEERS);
    try g.sideAllGather(std.mem.asBytes(&val), std.mem.sliceAsBytes(out_vals[0..n_ranks]));
    var best = out_vals[0];
    for (out_vals[1..n_ranks]) |v| best = @min(best, v);
    return best;
}

pub fn minUsize(val: usize) !usize {
    if (!on() or size <= 1 or grp == null) return val;
    if (lost) return error.TpLost;
    try waitWorkerIdle();
    var g = &(grp orelse return val);
    var v64: u64 = @intCast(val);
    var out_vals: [jaccl.MAX_PEERS]u64 = undefined;
    const n_ranks = @min(@as(usize, size), jaccl.MAX_PEERS);
    try g.sideAllGather(std.mem.asBytes(&v64), std.mem.sliceAsBytes(out_vals[0..n_ranks]));
    var best = out_vals[0];
    for (out_vals[1..n_ranks]) |v| best = @min(best, v);
    return @intCast(best);
}

pub fn queue(kind: Book, args: [4]u32) !void {
    if (!on() or rank != 0) return;
    try stream_state.queue(kind, args);
}

fn sendWords(words: []const u32) !void {
    const g = &(grp orelse return error.TpNotInitialized);
    const raw_bytes = std.mem.sliceAsBytes(words);
    try g.broadcast(@constCast(raw_bytes.ptr), raw_bytes.len, 0);
}

fn recvWords(words: []u32) !void {
    const g = &(grp orelse return error.TpNotInitialized);
    const raw_bytes = std.mem.sliceAsBytes(words);
    try g.broadcast(raw_bytes.ptr, raw_bytes.len, 0);
}

pub fn lead(op: Op, hdr_in: Header, payload: []const u32) !void {
    if (!on() or rank != 0) return;
    if (lost) return error.TpLost;
    if (grp == null) return error.TpNotInitialized;
    try waitWorkerIdle();
    var hdr = hdr_in;
    hdr.op = @intFromEnum(op);
    try stream_state.leadWith(hdr, payload, sendWords);
}

pub fn follow(allocator: std.mem.Allocator, out_body: *std.ArrayList(u32)) !Header {
    if (size <= 1 or grp == null) return error.TpNotInitialized;
    if (lost) return error.TpLost;
    try waitWorkerIdle();
    const call = try stream_state.followWith(recvWords);
    defer std.heap.c_allocator.free(call.body);
    out_body.clearRetainingCapacity();
    try out_body.appendSlice(allocator, call.body);
    return call.h;
}

test "tp: dryOn sum and allGather record host asks and split passes without hardware" {
    const t = std.testing;
    const plan_api = @import("tensor/plan/plan_api.zig");
    try mlx.requireGpu();
    const was_enabled = route.enabled;
    route.enabled = true;
    defer route.enabled = was_enabled;

    planned_size = 2;
    defer planned_size = 1;

    var rec = plan_api.Recorder.begin(t.allocator);
    defer rec.deinit();
    var driver: plan_api.Driver = .{ .gpa = t.allocator };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
    var ended_rec = false;
    defer if (!ended_rec) {
        core.endRecording() catch {};
    };

    const s = mlx.engine.stream();
    const Scope = @import("dsv41/dsv41_scope.zig").Scope;
    {
        var sc = Scope.plain(t.allocator, s);
        defer sc.deinit();

        const x = try sc.zeros(&.{ 2, 128 }, .bfloat16);
        const summed = try sum(&sc, x);
        const s_sh = mlx.getShape(summed);
        try t.expectEqual(@as(usize, 2), s_sh.len);
        try t.expectEqual(@as(c_int, 2), s_sh[0]);
        try t.expectEqual(@as(c_int, 128), s_sh[1]);
        const gathered = try allGather(&sc, summed);
        const g_sh = mlx.getShape(gathered);
        try t.expectEqual(@as(usize, 2), g_sh.len);
        try t.expectEqual(@as(c_int, 4), g_sh[0]);
        try t.expectEqual(@as(c_int, 128), g_sh[1]);
    }
    try core.endRecording();
    ended_rec = true;
    var trace = try rec.end();
    defer trace.deinit();
}

test "tp: canLeadLive and markShutdown guard drop_req lifecycle" {
    const t = std.testing;
    try t.expect(!canLeadLive());
    markShutdown();
    try t.expect(!canLeadLive());
    shutting_down = false;
    try t.expect(!canLeadLive());
}
