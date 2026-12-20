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
const expectError = @import("test_expect.zig").expectError;

pub const jaccl = @import("tp/jaccl.zig");
pub const slice_plan = @import("tp/slice_plan.zig");
pub const rpc = @import("tp/rpc.zig");

pub const SlicePlan = slice_plan.SlicePlan;
pub const AxisSlice = slice_plan.AxisSlice;
pub const Rule = slice_plan.Rule;
pub const grainRange = slice_plan.grainRange;
pub const validateGrain = slice_plan.validateGrain;
pub const GatheredBytes = jaccl.GatheredBytes;
pub const Op = rpc.Op;
pub const Book = rpc.Book;
pub const Header = rpc.Header;

comptime {
    std.debug.assert(slice_plan.max_peers == jaccl.MAX_PEERS);
    std.debug.assert(slice_plan.max_wires == jaccl.RING_MAX_CONNS);
}

pub const ConfigOverrides = struct {
    rank: ?u32 = null,
    world_size: ?u32 = null,
    coordinator: ?[]const u8 = null,
    ibv_devices: ?[]const u8 = null,
    config_digest: [16]u8 = @splat(0),
};

/// One group of a live mode switch. Rank, size, coordinator and devices are all explicit, so a rank changes
/// role (a pair's leader, then rank 2 of four) with no launch setting read and nothing written to the environment.
pub const FormSpec = struct {
    rank: u32,
    world_size: u32,
    coordinator: []const u8,
    ibv_devices: []const u8,
    config_digest: [16]u8 = @splat(0),
    deadline_ms: i64 = jaccl.DEFAULT_FORMATION_DEADLINE_MS,
    /// Rank 0 only: called on the forming thread once the listener is open and before any other rank is
    /// awaited, so the caller can let the followers start. An error before it means nobody was told to join.
    listening: ?jaccl.Listening = null,
};

pub var rank: u32 = 0;
pub var size: u32 = 1;
pub var planned_size: u32 = 1;
pub var suppress_lead: bool = false;
pub var sums: std.atomic.Value(u64) = .init(0);
pub var sum_bytes: std.atomic.Value(u64) = .init(0);
var lost_flag: std.atomic.Value(bool) = .init(false);
var lost_err_code: std.atomic.Value(QueueErrorInt) = .init(0);
var lost_logged: std.atomic.Value(bool) = .init(false);
var lost_log_count: std.atomic.Value(u32) = .init(0);
pub const OnLostFn = *const fn () void;
var on_lost_hook: std.atomic.Value(?OnLostFn) = .init(null);
var tp_sum_off: bool = false;
var shutting_down: std.atomic.Value(bool) = .init(false);
var lead_tid: ?std.Thread.Id = null;

var grp: ?jaccl.JacclGroup = null;
/// Outlives every group, so `cancelLink` from another thread never reads a group being formed or freed.
var link_failure: jaccl.FailureState = .{};
/// Set by `cancelLink`, cleared by the teardown that ends the attempt it was meant for.
var cancel_asked: std.atomic.Value(bool) = .init(false);
/// Holds `cancel_asked` and the cancel latch of `link_failure` together: a teardown never sees or drops half
/// of a cancel that another thread is publishing.
var cancel_mu: std.Io.Mutex = .init;
var grp_alloc: ?std.mem.Allocator = null;
var live_digest: [16]u8 = @splat(0);
var live_coord: ?[]u8 = null;
var live_ibv: ?[]u8 = null;
var stream_state: rpc.StreamState = .{};

const queue_cap: usize = 256;
const rdma_stage_slots: usize = core.RdmaSync.max_stage_slots;
const rdma_stage_slot_bytes: usize = 2 * 1024 * 1024;
const qos_user_interactive: c_uint = 0x21;
const default_deinit_drain_ns: u64 = 5 * std.time.ns_per_s;
/// Maximum hardware 32-bit fence token per epoch before quiescing GPU+RDMA and zeroing the
/// 32-bit fence buffers, ensuring hardware `fence_wait`/`fence_update` tokens never wrap past 2^32.
const default_fence_epoch_limit: u32 = 0xFFFF_F000;
const QueueErrorInt = @TypeOf(@intFromError(error.TpLost));

extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;

const RdmaOp = enum(u8) { sum, all_gather };

const RdmaJob = struct {
    seq: u64 = 0,
    fence_val: u32 = 0,
    wait_gpu: bool = true,
    op: RdmaOp = .sum,
    dtype: jaccl.DType = .bf16,
    src_ptr: [*]const u8 = undefined,
    dst_ptr: [*]u8 = undefined,
    count: usize = 0,
};

const WorkerExecFn = *const fn (ctx: ?*anyopaque, job: RdmaJob, stop: *const std.atomic.Value(bool), ready: *jaccl.ReadySignal) anyerror!void;

const RdmaQueue = struct {
    // Producer/consumer ring indices, fence, park, error, and stop atomics each isolated at
    // `2 * cache_line` ahead of the `cache_line`-aligned `ring` sentinel so Zig's unstable
    // alignment sort can never pack unaligned config fields onto these lines.
    head: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    tail: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    fence_epoch_base: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    parked: std.atomic.Value(u32) align(2 * std.atomic.cache_line) = .init(0),
    err_seq: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(0),
    err_code: std.atomic.Value(QueueErrorInt) align(2 * std.atomic.cache_line) = .init(0),
    stop: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
    park_mu: std.Io.Mutex align(2 * std.atomic.cache_line) = .init,
    // Ring storage and read-mostly queue config placed after all isolated atomics.
    ring: [queue_cap]RdmaJob align(std.atomic.cache_line) = @splat(.{}),
    wait_timeout_ns: std.atomic.Value(u64) = .init(@intCast(jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS)),
    deinit_drain_ns: u64 = default_deinit_drain_ns,
    fence_epoch_limit: u32 = default_fence_epoch_limit,
    cancel_state: ?*jaccl.FailureState = null,
    rdma_done_override: ?*std.atomic.Value(u32) = null,
    exec_fn: ?WorkerExecFn = null,
    exec_ctx: ?*anyopaque = null,
    park_cv: std.Io.Condition = .init,

    fn firstError(self: *const RdmaQueue) ?anyerror {
        const raw = self.err_code.load(.acquire);
        return if (raw == 0) null else @errorFromInt(raw);
    }

    /// Resets all atomic and config fields safely without a non-atomic struct overwrite while
    /// concurrent HTTP threads may poll `tp.isLost()` -> `rdma_queue.err_seq.load(.acquire)`.
    fn reset(self: *RdmaQueue, timeout_ns: u64) void {
        self.head.store(0, .release);
        self.tail.store(0, .release);
        self.fence_epoch_base.store(0, .release);
        self.parked.store(0, .release);
        self.err_code.store(0, .release);
        self.err_seq.store(0, .release);
        self.stop.store(false, .release);
        self.wait_timeout_ns.store(timeout_ns, .release);
        self.deinit_drain_ns = default_deinit_drain_ns;
        self.fence_epoch_limit = default_fence_epoch_limit;
        self.cancel_state = null;
        self.rdma_done_override = null;
        self.exec_fn = null;
        self.exec_ctx = null;
    }
};

/// `SUSHI_TP_OVERLAP_STATS=1`: the RDMA worker times each job's wait for its GPU signal and its wire time, and the
/// encoder logs them per prefill chunk; read once when the group forms.
var overlap_stats_on: bool = false;
const OverlapStats = struct {
    ops: std.atomic.Value(u64) = .init(0),
    wait_gpu_ns: std.atomic.Value(u64) = .init(0),
    exec_ns: std.atomic.Value(u64) = .init(0),
    max_inflight: std.atomic.Value(u64) = .init(0),
};
var overlap: OverlapStats = .{};

/// Logs and resets the worker's overlap counters since the last call (no-op unless `SUSHI_TP_OVERLAP_STATS=1`).
pub fn logOverlapStats(rows: usize) void {
    if (!overlap_stats_on) return;
    const ops = overlap.ops.swap(0, .monotonic);
    const wait_ns = overlap.wait_gpu_ns.swap(0, .monotonic);
    const exec_ns = overlap.exec_ns.swap(0, .monotonic);
    const inflight = overlap.max_inflight.swap(0, .monotonic);
    const ms = 1e-6;
    log.info("[tp-overlap] rows={d} n_ops={d} wait_gpu_ms={d:.2} rdma_exec_ms={d:.2} max_inflight={d}\n", .{
        rows, ops, @as(f64, @floatFromInt(wait_ns)) * ms, @as(f64, @floatFromInt(exec_ns)) * ms, inflight,
    });
}

var gpu_done_buf: ?metal.Buffer = null;
var rdma_done_buf: ?metal.Buffer = null;
var rdma_stage_buf: ?metal.Buffer = null;
var rdma_sync_installed: bool = false;
var worker_thread: ?std.Thread = null;
var rdma_seq: u64 = 0;
var rdma_queue: RdmaQueue = .{};

var cfg_alloc: ?std.mem.Allocator = null;
var cfg_rank: ?u32 = null;
var cfg_size: ?u32 = null;
var cfg_coord: ?[]u8 = null;
var cfg_ibv: ?[]u8 = null;
var cfg_digest: [16]u8 = @splat(0);

fn latchLostError(err: anyerror) void {
    const code = @intFromError(err);
    if (code != 0) _ = lost_err_code.cmpxchgStrong(0, code, .acq_rel, .acquire);
}

fn resetLostState() void {
    lost_flag.store(false, .release);
    lost_err_code.store(0, .release);
    lost_logged.store(false, .release);
    lost_log_count.store(0, .release);
}

fn recordQueueError(q: *RdmaQueue, seq: u64, err: anyerror) void {
    _ = q.err_code.cmpxchgStrong(0, @intFromError(err), .release, .monotonic);
    _ = q.err_seq.cmpxchgStrong(0, @max(seq, 1), .acq_rel, .acquire);
    if (q == &rdma_queue) latchLostError(err);
}

fn cancelAndWakeQueue(q: *RdmaQueue) void {
    q.stop.store(true, .seq_cst);
    link_failure.cancel();
    if (q.cancel_state) |cs| cs.cancel();
    const base = q.fence_epoch_base.load(.acquire);
    if (rdma_seq > base) {
        const cur_token: u32 = @truncate(rdma_seq - base);
        if (rdma_done_buf) |rb| {
            const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rb.bytes().ptr));
            rdma_ptr.store(cur_token, .release);
        }
        if (q.rdma_done_override) |rp| {
            rp.store(cur_token, .release);
        }
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    q.park_mu.lockUncancelable(io);
    q.parked.store(0, .release);
    q.park_cv.broadcast(io);
    q.park_mu.unlock(io);
}

fn maybeRolloverFenceEpoch(
    q: *RdmaQueue,
    next_seq: u64,
    gpu_ptr: ?*std.atomic.Value(u32),
    rdma_ptr: ?*std.atomic.Value(u32),
    quiesce_gpu: bool,
) !u32 {
    var base = q.fence_epoch_base.load(.acquire);
    const limit = @max(q.fence_epoch_limit, 2);
    if (next_seq - base >= limit) {
        // Quiesce every in-flight RDMA job and GPU command buffer before resetting the 32-bit
        // hardware fence buffers so no GPU fence_wait/fence_update observes a zeroing mid-flight.
        try waitWorkerIdle();
        if (quiesce_gpu) try core.sync();
        if (gpu_ptr) |gp| gp.store(0, .release);
        if (rdma_ptr) |rp| rp.store(0, .release);
        q.fence_epoch_base.store(rdma_seq, .release);
        base = rdma_seq;
    }
    const delta = next_seq - base;
    std.debug.assert(delta >= 1 and delta < limit);
    return @intCast(delta);
}

pub fn setConfig(allocator: std.mem.Allocator, ov: ConfigOverrides) !void {
    clearConfig();
    cfg_alloc = allocator;
    errdefer clearConfig();
    cfg_rank = ov.rank;
    cfg_size = ov.world_size;
    cfg_digest = ov.config_digest;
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
    cfg_digest = @splat(0);
}

pub fn setPlannedSize(world_size: u32) void {
    planned_size = @max(world_size, 1);
}

fn envStr(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn resolvedCoordWith(ov: ?[]const u8) ?[]const u8 {
    if (ov) |c| return c;
    return envStr("MLX_JACCL_COORDINATOR") orelse envStr("JACCL_COORDINATOR");
}

fn resolvedIbvWith(ov: ?[]const u8) ?[]const u8 {
    if (ov) |i| return i;
    return envStr("MLX_IBV_DEVICES") orelse envStr("JACCL_IBV_DEVICES");
}

fn resolvedCoord() ?[]const u8 {
    return resolvedCoordWith(cfg_coord);
}

fn resolvedIbv() ?[]const u8 {
    return resolvedIbvWith(cfg_ibv);
}

pub fn peekRankSize() !slice_plan.RankSize {
    return slice_plan.resolveRankSize(cfg_rank, cfg_size, cfg_ibv);
}

/// Validates TP configuration (rank, world_size, `--ibv-devices`, coordinator, and device topology)
/// up front before any model weights are loaded or sliced so weights and transport never disagree.
pub fn validateConfig(ov: ConfigOverrides) !slice_plan.RankSize {
    const rs = try slice_plan.resolveRankSize(ov.rank, ov.world_size, ov.ibv_devices);
    if (rs.size <= 1) return rs;
    if (resolvedCoordWith(ov.coordinator) == null) {
        log.err("[tp] world_size={d} requires coordinator (--tp-coord / MLX_JACCL_COORDINATOR)\n", .{rs.size});
        return error.TpMissingCoordinator;
    }
    const ibv = resolvedIbvWith(ov.ibv_devices) orelse {
        log.err("[tp] world_size={d} requires IBV devices JSON (--ibv-devices / MLX_IBV_DEVICES)\n", .{rs.size});
        return error.TpMissingIbvDevices;
    };
    var mat = try jaccl.loadDevicesJson(std.heap.c_allocator, ibv);
    defer mat.deinit();
    if (mat.size != rs.size) return error.JacclWorldSizeMismatch;
    if (rs.rank >= mat.size) return error.JacclInvalidRank;
    const force_ring = blk: {
        if (envStr("JACCL_RING")) |v| if (std.mem.eql(u8, v, "1")) break :blk true;
        if (envStr("MLX_JACCL_RING")) |v| if (std.mem.eql(u8, v, "1")) break :blk true;
        break :blk false;
    };
    if ((force_ring or !mat.isValidMesh()) and !mat.isValidRing(rs.rank)) return error.JacclNoValidTopology;
    return rs;
}

threadlocal var local_forward = false;

pub fn setLocalForward(value: bool) bool {
    const previous = local_forward;
    local_forward = value;
    return previous;
}

pub fn effSize() u32 {
    if (local_forward) return 1;
    if (size > 1) return size;
    return planned_size;
}

/// True when live TP transport is configured (regardless of whether the link has subsequently died).
pub fn configured() bool {
    return size > 1 and grp != null;
}

/// Registers an optional callback invoked when a live TP rank latches link loss (`size > 1`).
/// Owned by the HTTP server across `serve()` so unit tests calling `markLost()` stay isolated.
pub fn setOnLostHook(hook: ?OnLostFn) void {
    on_lost_hook.store(hook, .release);
}

/// Atomically replaces the on-lost callback and returns the previous one (for scoped overrides in tests/serve).
pub fn swapOnLostHook(hook: ?OnLostFn) ?OnLostFn {
    return on_lost_hook.swap(hook, .acq_rel);
}

/// First underlying transport/queue error recorded when this rank lost its TP link, or null.
pub fn firstLostError() ?anyerror {
    const raw = lost_err_code.load(.acquire);
    if (raw != 0) return @errorFromInt(raw);
    return rdma_queue.firstError();
}

/// Name of `firstLostError()`, or null when no root error has been recorded.
pub fn firstLostErrorName() ?[]const u8 {
    return if (firstLostError()) |e| @errorName(e) else null;
}

/// True when a configured TP rank has lost its peer link or hit a fatal RDMA error/timeout.
pub fn isLost() bool {
    return size > 1 and (lost_flag.load(.acquire) or rdma_queue.err_seq.load(.acquire) != 0);
}

pub fn markLostWith(err: ?anyerror, context: []const u8) void {
    if (size <= 1) return;
    if (err) |e| latchLostError(e) else if (rdma_queue.firstError()) |qe| latchLostError(qe);
    lost_flag.store(true, .release);
    if (lost_logged.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) {
        _ = lost_log_count.fetchAdd(1, .monotonic);
        const cause = firstLostErrorName() orelse "unknown";
        if (leaving()) {
            log.info("[tp] transport closed while leaving (rank {d}/{d}, {s}): {s}\n", .{ rank, size, context, cause });
        } else {
            log.err("[tp] transport lost (rank {d}/{d}, {s}): {s}\n", .{ rank, size, context, cause });
        }
    }
    if (on_lost_hook.load(.acquire)) |hook| hook();
}

pub fn markLost() void {
    markLostWith(null, "mark_lost");
}

/// True when TP collectives should execute on a healthy live link (or during dry-plan recording).
pub fn on() bool {
    if (local_forward) return false;
    return (configured() and !isLost()) or (core.dryOn() and planned_size > 1);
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

const LiveSession = struct {
    rank: u32,
    size: u32,
    digest: [16]u8,
    coord: ?[]const u8,
    ibv: ?[]const u8,
};

fn optStrEql(a: ?[]const u8, b: ?[]const u8) bool {
    const sa = a orelse return false;
    const sb = b orelse return false;
    return std.mem.eql(u8, sa, sb);
}

fn liveSessionMatches(cur: LiveSession, want: LiveSession) bool {
    return cur.size == want.size and
        cur.rank == want.rank and
        std.mem.eql(u8, &cur.digest, &want.digest) and
        optStrEql(cur.coord, want.coord) and
        optStrEql(cur.ibv, want.ibv);
}

/// Launch-time bring-up from the configured or environment settings; waits out ranks that still load.
pub fn init(allocator: std.mem.Allocator) !void {
    errdefer dropCancel();
    _ = try bringUp(allocator, jaccl.monotonicMs() + jaccl.DEFAULT_COORD_DEADLINE_MS, null);
}

/// Live switch into `spec`'s group on the inference thread: replaces any group in place and is formed, handshake
/// included, inside `spec.deadline_ms` of this call; taking the old group down spends the same budget. A live
/// group that already is `spec`'s is kept, under the same deadline and cancel. On any error the rank is back in
/// TP1 with nothing left open, and `error.TpTeardownFailed` outranks every other error: the old group or the
/// failed formation left link state.
pub fn form(allocator: std.mem.Allocator, spec: FormSpec) !void {
    const end_ms = jaccl.monotonicMs() +| spec.deadline_ms;
    const refused = jaccl.release_failures.load(.monotonic);
    const attempt = formAttempt(allocator, spec, end_ms);
    if (attempt) |_| {
        if (jaccl.release_failures.load(.monotonic) == refused) return;
    } else |_| {}
    toTp1();
    if (jaccl.release_failures.load(.monotonic) != refused) {
        log.err("[tp] formation left RDMA state behind ({d} bytes still pinned)\n", .{jaccl.pinned_bytes.load(.monotonic)});
        return error.TpTeardownFailed;
    }
    return attempt;
}

fn formAttempt(allocator: std.mem.Allocator, spec: FormSpec, end_ms: i64) !void {
    try setConfig(allocator, .{
        .rank = spec.rank,
        .world_size = spec.world_size,
        .coordinator = spec.coordinator,
        .ibv_devices = spec.ibv_devices,
        .config_digest = spec.config_digest,
    });
    const brought = try bringUp(allocator, end_ms, spec.listening);
    // A cancel that landed after the last exchange, or on a group that was already live, still ends the attempt.
    if (cancel_asked.load(.seq_cst)) return error.JacclCancelled;
    // A formed group met the deadline at its commit; a kept one has met none yet.
    if (brought == .kept and jaccl.monotonicMs() >= end_ms) return error.JacclCoordinatorTimeout;
}

/// Live switch back to TP1. A leader first sends its followers the shutdown header, so each leaves its wait as
/// a planned exit and not a lost link. Pins rank 0 of 1 so a later load never re-forms the group that was left.
/// `error.TpTeardownFailed`: the kernel refused an RDMA release, so this process still holds link state.
pub fn release() error{TpTeardownFailed}!void {
    const refused = jaccl.release_failures.load(.monotonic);
    lead(.shutdown, .{}, &.{}) catch {};
    toTp1();
    if (jaccl.release_failures.load(.monotonic) != refused) return error.TpTeardownFailed;
}

fn toTp1() void {
    deinit();
    clearConfig();
    cfg_rank = 0;
    cfg_size = 1;
}

/// Any thread: ends the formation in flight and every wait on the live group (a follower's idle wait, a
/// collective) with `error.JacclCancelled` or `error.TpLost`. Latches until the next `deinit`, `release` or
/// failed `form`, through the teardown of a group that formation replaces, so a cancel that arrives with
/// nothing live stops the next formation once.
pub fn cancelLink() void {
    const io = std.Io.Threaded.global_single_threaded.io();
    cancel_mu.lockUncancelable(io);
    defer cancel_mu.unlock(io);
    cancel_asked.store(true, .seq_cst);
    link_failure.cancel();
}

/// True from `cancelLink` until the rank is torn down: a wait that ended meanwhile with `error.TpLost` was
/// this rank leaving its group, not a lost peer.
pub fn leaving() bool {
    return cancel_asked.load(.seq_cst);
}

const Brought = enum {
    formed,
    /// A live group already matched the settings: nothing was torn down, formed or held to `end_ms`.
    kept,
};

/// `end_ms` is the `jaccl.monotonicMs` instant the group must be formed and ready by.
fn bringUp(allocator: std.mem.Allocator, end_ms: i64, listening: ?jaccl.Listening) !Brought {
    const rs = try peekRankSize();
    if (rs.size <= 1) {
        if (grp != null or worker_thread != null or isLost() or size > 1) deinit();
        rank = 0;
        size = 1;
        planned_size = 1;
        resetLostState();
        return .formed;
    }
    const cur_coord = resolvedCoord();
    const cur_ibv = resolvedIbv();
    if (grp != null and !isLost() and liveSessionMatches(
        .{ .rank = rank, .size = size, .digest = live_digest, .coord = live_coord, .ibv = live_ibv },
        .{ .rank = rs.rank, .size = rs.size, .digest = cfg_digest, .coord = cur_coord, .ibv = cur_ibv },
    )) {
        planned_size = rs.size;
        return .kept;
    }
    if (grp != null or worker_thread != null or isLost() or size > 1) takeDown();
    const coord = cur_coord orelse {
        log.err("[tp] world_size={d} requires coordinator (--tp-coord / MLX_JACCL_COORDINATOR)\n", .{rs.size});
        return error.TpMissingCoordinator;
    };
    const ibv = cur_ibv orelse {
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
    grp = try jaccl.JacclGroup.initWithOptions(allocator, rs.rank, rs.size, ibv, coord, ordered_rs, .{
        .deadline_at_ms = end_ms,
        .failure = &link_failure,
        .listening = listening,
        .commit_later = true,
    });
    errdefer {
        if (grp) |*g| {
            g.cancel();
            g.deinit();
            grp = null;
        }
    }
    // Verify protocol version, wire ABI, rank/world_size, and model/config digest at connect time.
    {
        const hs = rpc.Handshake.init(rs.rank, rs.size, cfg_digest);
        const SideAdapter = struct {
            g: *jaccl.JacclGroup,
            pub fn allGather(self: *@This(), src: []const u8, dst: []u8) !void {
                return self.g.sideAllGather(src, dst);
            }
        };
        var side = SideAdapter{ .g = &grp.? };
        // Still inside the formation: the handshake ends at the same deadline as the exchanges before it.
        rpc.exchangeHandshake(rpc.Channel.from(SideAdapter, &side), hs) catch |err| {
            if (err == error.SushiTpConfigMismatch) {
                log.err("[tp] startup handshake failed (rank {d}/{d}): SushiTpConfigMismatch — verify checkpoint, flags, and sysctl iogpu.wired_limit_mb match across all ranks\n", .{ rs.rank, rs.size });
            } else {
                log.err("[tp] startup handshake failed (rank {d}/{d}): {s}\n", .{ rs.rank, rs.size, @errorName(err) });
            }
            return err;
        };
    }
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    // Registered first, so it runs after any of `gbuf`/`rbuf`/`sbuf` is released (LIFO), as `takeDown` does.
    errdefer metal.commitResident();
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
    const sbuf = try dev.alloc(rdma_stage_slots * rdma_stage_slot_bytes);
    rdma_stage_buf = sbuf;
    errdefer {
        sbuf.release();
        rdma_stage_buf = null;
    }
    const coord_copy = try allocator.dupe(u8, coord);
    errdefer allocator.free(coord_copy);
    const ibv_copy = try allocator.dupe(u8, ibv);
    errdefer allocator.free(ibv_copy);
    const fence_wait_pipe = try stock.kernel("fence_wait");
    const input_coherent_pipe = try stock.kernel("input_coherent");
    const fence_update_pipe = try stock.kernel("sushi_rdma_fence_update");
    const stage_copy_pipe = try stock.kernel("sushi_rdma_stage_copy");
    rdma_seq = 0;
    rdma_queue.reset(@intCast(@max(jaccl.resolvedCollectiveTimeoutNs(), 1)));
    overlap_stats_on = @import("io_util.zig").diagEnvOn("SUSHI_TP_OVERLAP_STATS");
    overlap = .{};
    worker_thread = try std.Thread.spawn(.{}, workerMain, .{});
    errdefer {
        stopWorker();
        rdma_queue.reset(@intCast(jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS));
    }
    // Nothing after this can fail: a group that got here cancelled or past its deadline is never published.
    try grp.?.commit();
    core.setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = @ptrCast(@alignCast(gbuf.bytes().ptr)),
        .rdma_done_ptr = @ptrCast(@alignCast(rbuf.bytes().ptr)),
        .rdma_done_seq = &rdma_queue.tail,
        .fence_epoch_base = &rdma_queue.fence_epoch_base,
        .fence_wait = fence_wait_pipe,
        .input_coherent = input_coherent_pipe,
        .fence_update = fence_update_pipe,
        .stage_copy = stage_copy_pipe,
        .stage_buf = sbuf,
        .stage_ptr = sbuf.bytes().ptr,
        .stage_slots = rdma_stage_slots,
        .stage_slot_bytes = rdma_stage_slot_bytes,
        .wait_fn = waitRdmaSeq,
        .discard_fn = discardRdmaPass,
        .ctx = &rdma_queue,
    });
    rdma_sync_installed = true;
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
    resetLostState();
    shutting_down.store(false, .seq_cst);
    grp_alloc = allocator;
    live_coord = coord_copy;
    live_ibv = ibv_copy;
    live_digest = cfg_digest;
    rank = rs.rank;
    size = rs.size;
    planned_size = rs.size;
    lead_tid = std.Thread.getCurrentId();
    log.info("[tp] initialized rank {d}/{d} via direct Zig JACCL (ordered_rs={}, coherent_fence_worker=true, cb_stride={d}, stage={d}x{d}KB, input_coherent={})\n", .{ rank, size, ordered_rs, core.rdma_cb_stride, rdma_stage_slots, rdma_stage_slot_bytes / 1024, core.use_input_coherent });
    return .formed;
}

/// Cancels any active or wedged TP collective, unblocks GPU fences, and joins the RDMA worker
/// BEFORE model teardown frees Cooler tensors/pools so shutdown neither stalls on a dead peer
/// nor frees Metal buffers while the worker thread still reads them.
pub fn cancelForShutdown() void {
    shutting_down.store(true, .seq_cst);
    if (worker_thread != null or grp != null or rdma_queue.cancel_state != null) {
        cancelAndWakeQueue(&rdma_queue);
    }
    if (worker_thread) |thr| {
        thr.join();
        worker_thread = null;
    }
}

/// Unconditional, idempotent teardown of TP worker thread, Metal fences, RDMA QPs/MRs, and state.
/// Cancels active worker poll loops before joining so shutdown never hangs on a lost peer, and
/// resets lost/configured state cleanly so subsequent reloads recover without process restart.
pub fn deinit() void {
    takeDown();
    dropCancel();
}

fn dropCancel() void {
    const io = std.Io.Threaded.global_single_threaded.io();
    cancel_mu.lockUncancelable(io);
    defer cancel_mu.unlock(io);
    link_failure.reset();
    cancel_asked.store(false, .seq_cst);
}

fn stopWorker() void {
    const thr = worker_thread orelse return;
    cancelAndWakeQueue(&rdma_queue);
    thr.join();
    worker_thread = null;
}

/// Drops what a group's own teardown latched and keeps a cancel asked for from outside.
fn dropGroupFailure() void {
    const io = std.Io.Threaded.global_single_threaded.io();
    cancel_mu.lockUncancelable(io);
    defer cancel_mu.unlock(io);
    link_failure.reset();
    if (cancel_asked.load(.seq_cst)) link_failure.cancel();
}

/// `deinit` for the group a formation replaces: a `cancelLink` meant for that formation stays latched.
fn takeDown() void {
    if (worker_thread != null and !isLost() and !shutting_down.load(.acquire) and rdma_queue.err_seq.load(.acquire) == 0 and rdma_seq > 0) {
        if (rdma_sync_installed and rdma_queue.tail.load(.acquire) < rdma_seq) {
            core.submit() catch {};
        }
        const deadline_ns: u64 = rdma_queue.deinit_drain_ns;
        const t0 = core.nowNs();
        while (rdma_queue.tail.load(.acquire) < rdma_seq) {
            if (rdma_queue.err_seq.load(.acquire) != 0 or rdma_queue.stop.load(.acquire)) break;
            if (core.nowNs() -| t0 >= deadline_ns) {
                markLostWith(error.JacclCollectiveTimeout, "deinit_drain");
                break;
            }
            var req: std.c.timespec = .{ .sec = 0, .nsec = 1_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }
    stopWorker();
    if (rdma_sync_installed) {
        // Ensure any RDMA wait hook cannot stall after worker join and unblock any
        // flying or open GPU `fence_wait` spin-loop before draining Cooler's GPU passes,
        // so `gpu_done_buf` / `rdma_done_buf` are never released while bound on GPU
        // (Metal 3 unretained CBs and Metal 4 raw gpuAddress residency).
        rdma_queue.stop.store(true, .seq_cst);
        if (rdma_done_buf) |rb| {
            // `stopWorker()` has already joined the RDMA worker and `rb` is released immediately after
            // `core.sync()`: unconditionally publish `maxInt(u32)` so any spinning GPU `fence_wait`
            // releases immediately even if a pass waited on `seq > rdma_seq` or `rdma_seq <= base`.
            const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rb.bytes().ptr));
            rdma_ptr.store(std.math.maxInt(u32), .release);
        }
        core.sync() catch {};
        core.setRdmaSync(null);
        rdma_sync_installed = false;
    }
    var released_buf = false;
    if (gpu_done_buf) |b| {
        b.release();
        gpu_done_buf = null;
        released_buf = true;
    }
    if (rdma_done_buf) |b| {
        b.release();
        rdma_done_buf = null;
        released_buf = true;
    }
    if (rdma_stage_buf) |b| {
        b.release();
        rdma_stage_buf = null;
        released_buf = true;
    }
    if (released_buf) metal.commitResident();
    rdma_seq = 0;
    rdma_queue.reset(@intCast(jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS));
    if (grp) |*g| {
        g.cancel();
        g.deinit();
        grp = null;
    }
    dropGroupFailure();
    if (grp_alloc) |a| {
        if (live_coord) |c| a.free(c);
        if (live_ibv) |i| a.free(i);
    }
    live_coord = null;
    live_ibv = null;
    live_digest = @splat(0);
    grp_alloc = null;
    stream_state.book.deinit(std.heap.c_allocator);
    stream_state.book = .empty;
    stream_state.seq = 0;
    rank = 0;
    size = 1;
    planned_size = 1;
    resetLostState();
    tp_sum_off = false;
    shutting_down.store(false, .seq_cst);
    lead_tid = null;
}

pub fn markShutdown() void {
    shutting_down.store(true, .seq_cst);
}

pub fn isShuttingDown() bool {
    return shutting_down.load(.acquire);
}

pub fn canLeadLive() bool {
    return configured() and !isLost() and !shutting_down.load(.acquire) and !core.dryOn() and isLead() and !leadSuppressed() and lead_tid == std.Thread.getCurrentId();
}

fn workerMain() void {
    if (comptime builtin.os.tag == .macos) {
        _ = pthread_set_qos_class_self_np(qos_user_interactive, 0);
    }
    const gpu_buf = gpu_done_buf orelse return;
    const rdma_buf = rdma_done_buf orelse return;
    const gpu_ptr: *const std.atomic.Value(u32) = @ptrCast(@alignCast(gpu_buf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rdma_buf.bytes().ptr));
    workerLoop(&rdma_queue, gpu_ptr, rdma_ptr);
}

fn workerLoop(q: *RdmaQueue, gpu_ptr: *const std.atomic.Value(u32), rdma_ptr: *std.atomic.Value(u32)) void {
    var local_tail: u64 = q.tail.load(.acquire);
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
        if (q.stop.load(.acquire)) {
            const job = q.ring[local_tail % queue_cap];
            const tok: u32 = if (job.fence_val != 0) job.fence_val else @truncate(job.seq -| q.fence_epoch_base.load(.acquire));
            rdma_ptr.store(tok, .release);
            local_tail += 1;
            q.tail.store(local_tail, .release);
            continue;
        }
        const job = q.ring[local_tail % queue_cap];
        const target: u32 = if (job.fence_val != 0) job.fence_val else @truncate(job.seq -| q.fence_epoch_base.load(.acquire));
        var gpu_ready = true;
        const t_pick = if (overlap_stats_on) core.nowNs() else 0;
        if (job.wait_gpu) {
            const t0 = core.nowNs();
            var gspins: usize = 0;
            while (gpu_ptr.load(.acquire) < target) {
                if (q.stop.load(.acquire)) {
                    gpu_ready = false;
                    break;
                }
                const wait_ns = q.wait_timeout_ns.load(.acquire);
                if (wait_ns > 0 and (gspins & 1023) == 1023 and core.nowNs() -| t0 >= wait_ns) {
                    recordQueueError(q, job.seq, error.JacclCollectiveTimeout);
                    markLostWith(error.JacclCollectiveTimeout, "worker_gpu_wait");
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
        const t_gpu = if (overlap_stats_on) core.nowNs() else 0;
        defer if (overlap_stats_on) {
            const t_end = core.nowNs();
            _ = overlap.ops.fetchAdd(1, .monotonic);
            _ = overlap.wait_gpu_ns.fetchAdd(t_gpu -| t_pick, .monotonic);
            _ = overlap.exec_ns.fetchAdd(t_end -| t_gpu, .monotonic);
        };
        var ready: jaccl.ReadySignal = .{ .ptr = rdma_ptr, .value = target };
        if (gpu_ready and q.err_seq.load(.acquire) == 0 and !q.stop.load(.acquire)) {
            const res = if (q.exec_fn) |efn|
                efn(q.exec_ctx, job, &q.stop, &ready)
            else if (grp) |*g| switch (job.op) {
                .sum => g.allSumWithSignal(job.dtype, job.src_ptr, job.dst_ptr, job.count, &ready),
                .all_gather => g.allGatherWithSignal(job.src_ptr, job.dst_ptr, job.count, &ready),
            } else error.TpNotInitialized;
            res catch |e| {
                recordQueueError(q, job.seq, e);
                markLostWith(e, if (job.op == .sum) "worker_all_sum" else "worker_all_gather");
            };
        }
        if (gpu_ready or q.err_seq.load(.acquire) != 0 or q.stop.load(.acquire)) {
            ready.fire();
        }
        local_tail += 1;
        q.tail.store(local_tail, .release);
    }
}

fn discardRdmaPass(ctx: *anyopaque, up_to_seq: u64) void {
    const q: *RdmaQueue = @ptrCast(@alignCast(ctx));
    recordQueueError(q, up_to_seq, error.MetalCommand);
    cancelAndWakeQueue(q);
    markLostWith(error.MetalCommand, "discard_rdma_pass");
}

fn waitRdmaSeq(ctx: *anyopaque, target_seq: u64) core.Error!void {
    const q: *RdmaQueue = @ptrCast(@alignCast(ctx));
    const t0 = core.nowNs();
    const timeout_ns = q.wait_timeout_ns.load(.acquire);
    var spins: usize = 0;
    while (q.tail.load(.acquire) < target_seq) {
        if (q.err_seq.load(.acquire) != 0) {
            markLostWith(q.firstError(), "wait_rdma_seq");
            return error.MetalCommand;
        }
        if (q.stop.load(.acquire)) {
            markLostWith(q.firstError() orelse error.JacclCancelled, "wait_rdma_seq_stopped");
            return error.MetalCommand;
        }
        if (timeout_ns > 0 and core.nowNs() -| t0 >= timeout_ns) {
            recordQueueError(q, target_seq, error.JacclCollectiveTimeout);
            cancelAndWakeQueue(q);
            markLostWith(error.JacclCollectiveTimeout, "wait_rdma_seq_timeout");
            return error.MetalCommand;
        }
        spins += 1;
        if (spins < 10_000) {
            std.atomic.spinLoopHint();
        } else {
            var req: std.c.timespec = .{ .sec = 0, .nsec = 10_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }
    if (q.err_seq.load(.acquire) != 0) {
        markLostWith(q.firstError(), "wait_rdma_seq");
        return error.MetalCommand;
    }
}

pub fn waitWorkerIdle() !void {
    if (isLost()) return error.TpLost;
    if (rdma_seq == 0 or worker_thread == null) return;
    // Flush any uncommitted pass holding deferred GPU->RDMA fence updates before draining worker progress.
    if (rdma_queue.tail.load(.acquire) < rdma_seq) {
        core.submit() catch |e| return e;
    }
    waitRdmaSeq(&rdma_queue, rdma_seq) catch |e| {
        if (isLost()) return error.TpLost;
        return e;
    };
}

pub fn resetStats() void {
    sums.store(0, .monotonic);
    sum_bytes.store(0, .monotonic);
}

pub fn bytes() u64 {
    return sum_bytes.load(.monotonic);
}

fn isTransportError(err: anyerror) bool {
    return switch (err) {
        error.JacclCollectiveTimeout,
        error.JacclPeerFailed,
        error.JacclCancelled,
        error.JacclWcError,
        error.JacclRecvTooLarge,
        error.JacclSendTooLarge,
        error.JacclPollFailed,
        error.JacclQpErrorState,
        error.JacclPostSendFailed,
        error.JacclPostRecvFailed,
        error.JacclTcpClosed,
        error.JacclTcpError,
        error.JacclTcpTimeout,
        error.JacclCoordinatorTimeout,
        => true,
        else => false,
    };
}

fn failTransportAt(err: anyerror, context: []const u8) anyerror {
    if (isTransportError(err)) {
        markLostWith(err, context);
        return error.TpLost;
    }
    return err;
}

fn failTransport(err: anyerror) anyerror {
    return failTransportAt(err, "transport");
}

fn toJacclDtype(dt: mlx.mlx_dtype) !jaccl.DType {
    return switch (dt) {
        .float32 => .f32,
        .bfloat16 => .bf16,
        .float16 => .f16,
        .uint32, .int32 => .u32,
        .uint8, .bool_ => .u8,
        else => error.TpUnsupportedDtype,
    };
}

fn enqueueWorkerJob(
    op: RdmaOp,
    jd: jaccl.DType,
    t_src: *const core.Tensor,
    t_dst: *core.Tensor,
    count: usize,
    force_commit: bool,
) !u64 {
    const h = rdma_queue.head.load(.monotonic);
    const t0 = core.nowNs();
    const wait_ns = rdma_queue.wait_timeout_ns.load(.acquire);
    var spins: usize = 0;
    while (h - rdma_queue.tail.load(.acquire) >= queue_cap) {
        if (isLost() or rdma_queue.stop.load(.acquire)) {
            markLostWith(rdma_queue.firstError(), "enqueue_stopped");
            return error.TpLost;
        }
        if (wait_ns > 0 and core.nowNs() -| t0 >= wait_ns) {
            recordQueueError(&rdma_queue, rdma_seq + 1, error.JacclCollectiveTimeout);
            cancelAndWakeQueue(&rdma_queue);
            markLostWith(error.JacclCollectiveTimeout, "enqueue_timeout");
            return error.TpLost;
        }
        spins += 1;
        if (spins < 10_000) {
            std.atomic.spinLoopHint();
        } else {
            var req: std.c.timespec = .{ .sec = 0, .nsec = 10_000 };
            _ = std.c.nanosleep(&req, null);
        }
    }
    if (isLost()) return error.TpLost;
    const seq = rdma_seq + 1;
    const gpu_ptr: ?*std.atomic.Value(u32) = if (gpu_done_buf) |gb| @ptrCast(@alignCast(gb.bytes().ptr)) else null;
    const rdma_ptr: ?*std.atomic.Value(u32) = if (rdma_done_buf) |rb| @ptrCast(@alignCast(rb.bytes().ptr)) else null;
    const fence_val = try maybeRolloverFenceEpoch(&rdma_queue, seq, gpu_ptr, rdma_ptr, true);
    const staged_ptr = core.rdmaStagePtr(t_src, seq);
    const host_synced = staged_ptr == null and rdma_stage_buf != null;
    if (host_synced) {
        // Large (> 2 MiB) or unaligned tensor: wait for Metal CB completion to flush GPU L2
        // to SLC/CPU before handing `t_src` to the RDMA worker, while keeping RDMA async.
        route.submit() catch |e| {
            recordQueueError(&rdma_queue, seq, e);
            cancelAndWakeQueue(&rdma_queue);
            markLostWith(e, "enqueue_submit");
            return error.TpLost;
        };
        _ = core.hostRead(t_src) catch |e| {
            recordQueueError(&rdma_queue, seq, e);
            cancelAndWakeQueue(&rdma_queue);
            markLostWith(e, "enqueue_host_read");
            return error.TpLost;
        };
        route.recordHostSyncedRdma(t_src, t_dst, seq);
    } else {
        route.submitForRdma(t_src, t_dst, seq) catch |e| {
            recordQueueError(&rdma_queue, seq, e);
            cancelAndWakeQueue(&rdma_queue);
            markLostWith(e, "enqueue_submit_rdma");
            return error.TpLost;
        };
        // Commit BEFORE publishing `head` so a failed forced submit never lets the worker send unwritten
        // bytes, while recording the queue error + cancelling + latching TpLost retires `seq` immediately.
        if (force_commit and core.rdma_cb_stride > 1) {
            core.submit() catch |e| {
                recordQueueError(&rdma_queue, seq, e);
                cancelAndWakeQueue(&rdma_queue);
                markLostWith(e, "enqueue_force_commit");
                return error.TpLost;
            };
        }
    }
    rdma_seq = seq;
    rdma_queue.ring[h % queue_cap] = .{
        .seq = seq,
        .fence_val = fence_val,
        .wait_gpu = !host_synced,
        .op = op,
        .dtype = jd,
        .src_ptr = staged_ptr orelse (t_src.store.ptr + t_src.offset),
        .dst_ptr = t_dst.store.ptr + t_dst.offset,
        .count = count,
    };
    rdma_queue.head.store(h + 1, .seq_cst);
    if (overlap_stats_on) _ = overlap.max_inflight.fetchMax(h + 1 -| rdma_queue.tail.load(.acquire), .monotonic);
    if (rdma_queue.parked.load(.seq_cst) == 1) {
        const io = std.Io.Threaded.global_single_threaded.io();
        rdma_queue.park_mu.lockUncancelable(io);
        rdma_queue.parked.store(0, .release);
        rdma_queue.park_cv.signal(io);
        rdma_queue.park_mu.unlock(io);
    }
    return seq;
}

/// Non-blocking handle for an in-flight `sumBegin` -> `sumAwait` RDMA allSum (for 2-microbatch GPU || RDMA overlap).
/// Always pair `sumBegin` with `errdefer h.deinit()` until `sumAwait` consumes it so an error in independent work
/// between `sumBegin` and `sumAwait` drains the RDMA worker before freeing the destination array (skipping the drain
/// when the link is already lost).
pub const AsyncSum = struct {
    result: mlx.mlx_array = .{},
    seq: u64 = 0,
    owns_result: bool = false,
    active: bool = false,
    passthrough: bool = false,

    pub fn deinit(self: *AsyncSum) void {
        if (!self.active) return;
        self.active = false;
        if (self.seq > 0 and worker_thread != null and !isLost()) {
            core.submit() catch {};
            waitRdmaSeq(&rdma_queue, self.seq) catch {};
        }
        if (self.owns_result) {
            self.owns_result = false;
            _ = mlx.mlx_array_free(self.result);
            self.result = .{};
        }
    }
};

fn collective(comptime is_sum: bool, sc: anytype, x: mlx.mlx_array) !mlx.mlx_array {
    var h = try execCollective(if (is_sum) .sum else .all_gather, sc, x, false, is_sum);
    if (h.passthrough) {
        h.active = false;
        return h.result;
    }
    errdefer h.deinit();
    // `sc.keep` takes unconditional ownership and frees `h.result` on OOM (matching `sumAwait`).
    h.owns_result = false;
    const kept = try sc.keep(h.result);
    h.active = false;
    return kept;
}

/// Begins an asynchronous Cooler RDMA `allSum`: commits `x`'s Metal writer pass and enqueues the
/// collective onto `rdma_queue` without blocking the GPU stream from immediately encoding independent work.
/// Pair with `errdefer h.deinit()` and consume via `sumAwait(sc, &h)`.
pub fn sumBegin(sc: anytype, x: mlx.mlx_array) !AsyncSum {
    return execCollective(.sum, sc, x, true, true);
}

/// Begins an asynchronous allGather along axis 0 (`[size * d0, ...]`, rank `r`'s rows at `r * d0`).
pub fn allGatherBegin(sc: anytype, x: mlx.mlx_array) !AsyncSum {
    return execCollective(.all_gather, sc, x, true, true);
}

pub fn allGatherAwait(sc: anytype, h: *AsyncSum) !mlx.mlx_array {
    return sumAwait(sc, h);
}

/// `x` itself where no wire runs: a sum or a one-rank group passes it through, and `SUSHI_TP_SUM=off` keeps an
/// allGather's shape (`size` copies) with placeholder values.
fn passCollective(comptime op: RdmaOp, comptime allow_concat: bool, sc: anytype, x: mlx.mlx_array, esz: u32) !AsyncSum {
    if (comptime (op == .sum or !allow_concat)) return .{ .result = x, .active = true, .passthrough = true };
    if (esz <= 1) return .{ .result = x, .active = true, .passthrough = true };
    var parts: [jaccl.MAX_PEERS]mlx.mlx_array = undefined;
    for (parts[0..esz]) |*p| p.* = x;
    return .{ .result = try sc.concat(parts[0..esz], 0), .active = true, .passthrough = true };
}

/// Test-only loopback: executes `allGather` locally by replicating `x` across `effSize()` ranks without RDMA.
pub var loopback_all_gather_for_test: bool = false;

fn execCollective(
    comptime op: RdmaOp,
    sc: anytype,
    x: mlx.mlx_array,
    comptime force_commit: bool,
    comptime sum_off_passthrough: bool,
) !AsyncSum {
    if (isLost()) return error.TpLost;
    if (comptime builtin.is_test) {
        const ScT = switch (@typeInfo(@TypeOf(sc))) {
            .pointer => |p| p.child,
            else => @TypeOf(sc),
        };
        if (comptime @hasDecl(ScT, "concat")) {
            if (loopback_all_gather_for_test and op == .all_gather and !core.dryOn() and effSize() > 1) {
                return passCollective(op, true, sc, x, effSize());
            }
        }
    }
    if (!configured() and !(core.dryOn() and planned_size > 1)) return passCollective(op, false, sc, x, 1);
    const esz = effSize();
    if (sum_off_passthrough and tp_sum_off and !core.dryOn()) return passCollective(op, sum_off_passthrough, sc, x, esz);
    if (esz <= 1) return passCollective(op, false, sc, x, 1);

    const xc = try sc.contiguous(x);
    const dt = mlx.mlx_array_dtype(xc);
    const jd = try toJacclDtype(dt);
    if (op == .sum and dt == .bool_) return error.TpUnsupportedDtype;
    const ndim = mlx.mlx_array_ndim(xc);
    if (op != .sum and ndim == 0) return error.TpShape;
    if (ndim > 16) return error.TpShape;
    const sh = mlx.mlx_array_shape(xc);
    var out_dims: [16]c_int = undefined;
    for (0..ndim) |i| out_dims[i] = sh[i];
    if (op == .all_gather) out_dims[0] = sh[0] * @as(c_int, @intCast(esz));

    if (core.dryOn()) {
        try route.submit();
        var dst_bytes: []u8 = undefined;
        // `storage.dryScratch` already hands out zeroed memory (lazy anonymous mmap >= 64 KiB);
        // calling `@memset` here faults and zeros hundreds of MB per dry TP probe for no reason.
        const y = route.hostFilled(dt, out_dims[0..ndim], &dst_bytes) orelse return error.OutOfMemory;
        return .{ .result = y, .owns_result = true, .active = true };
    }

    var dst_bytes: []u8 = undefined;
    const y = route.hostFilled(dt, out_dims[0..ndim], &dst_bytes) orelse return error.OutOfMemory;
    var y_owned = true;
    errdefer if (y_owned) {
        _ = mlx.mlx_array_free(y);
    };

    var seq: u64 = 0;
    if (dst_bytes.len > 0) {
        const t_src = try core.ready(xc);
        const t_dst = core.of(y);
        if (!t_src.rowContiguous()) return error.NotRowContiguous;
        const count = if (op == .all_gather) t_src.nbytes() else mlx.mlx_array_size(xc);
        if (worker_thread == null) {
            try route.submit();
            const src_bytes = try core.hostRead(t_src);
            const g = &(grp orelse return error.TpNotInitialized);
            const res = switch (op) {
                .sum => g.allSum(jd, src_bytes.ptr, dst_bytes.ptr, count),
                .all_gather => g.allGather(src_bytes.ptr, dst_bytes.ptr, count),
            };
            res catch |e| return failTransportAt(e, if (op == .sum) "all_sum" else "all_gather");
        } else {
            seq = try enqueueWorkerJob(op, jd, t_src, t_dst, count, force_commit);
        }
    } else {
        try route.submit();
    }

    _ = sums.fetchAdd(1, .monotonic);
    _ = sum_bytes.fetchAdd(dst_bytes.len, .monotonic);
    y_owned = false;
    return .{ .result = y, .seq = seq, .owns_result = true, .active = true };
}

/// Completes an `AsyncSum` begun by `sumBegin`: verifies link health (and waits on `h.seq` when running
/// without Metal fence sync; with Metal fence sync installed, Cooler's `t_dst.store.rdma.write_seq` attaches
/// GPU `fence_wait` on first bind with zero host stall) and transfers the reduced array into `sc`.
pub fn sumAwait(sc: anytype, h: *AsyncSum) !mlx.mlx_array {
    if (!h.active) return error.TpInvalidHandle;
    if (h.passthrough) {
        h.active = false;
        return h.result;
    }
    if (isLost()) {
        h.deinit();
        return error.TpLost;
    }
    if (!rdma_sync_installed and h.seq > 0 and worker_thread != null) {
        waitRdmaSeq(&rdma_queue, h.seq) catch {
            h.deinit();
            return error.TpLost;
        };
    }
    const y = h.result;
    // `Scope.keep` takes ownership of `y` on both success and OOM (freeing `y` on append failure),
    // so clear `owns_result` first while still letting `h.deinit()` drain `h.seq` on error.
    h.owns_result = false;
    const kept = sc.keep(y) catch |e| {
        h.deinit();
        return e;
    };
    h.active = false;
    h.result = .{};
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

fn allGatherBytesDisposition(err: anyerror, failed_or_cancelled: bool, voted_abort: bool) anyerror {
    if (failed_or_cancelled or voted_abort) {
        // Retire the group coherently on every rank: a follower forward returning any error exits
        // its RPC loop (fixed TP shutdown / adaptive TP quarantine), so marking every rank lost
        // guarantees both symmetric link health and zero lead RPCs targeting a departed follower.
        markLostWith(err, if (voted_abort) "all_gather_bytes_abort" else "all_gather_bytes");
        return error.TpLost;
    }
    return failTransportAt(err, "all_gather_bytes");
}

/// Variable-length byte `allGather` across all ranks (`[0 .. size - 1]`), rejecting any rank payload above
/// `max_peer_bytes` before allocating. When `!tp.on()` (or TP1), returns an owned copy of `local` at rank 0.
pub fn allGatherBytes(gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize) !GatheredBytes {
    if (isLost()) return error.TpLost;
    if (!configured() or !on()) {
        if (local.len > max_peer_bytes) return error.JacclSendTooLarge;
        const copy: []u8 = if (local.len > 0) try gpa.dupe(u8, local) else &.{};
        var lens: [jaccl.MAX_PEERS]usize = @splat(0);
        lens[0] = local.len;
        return .{ .data = copy, .offsets = @splat(0), .lens = lens, .size = 1 };
    }
    try waitWorkerIdle();
    const g = &(grp orelse return error.TpNotInitialized);
    var voted_abort = false;
    return g.allGatherBytesChecked(gpa, local, max_peer_bytes, &voted_abort) catch |e| {
        return allGatherBytesDisposition(e, g.isFailedOrCancelled(), voted_abort);
    };
}

pub fn bcastBytes(buf: []u8) !void {
    if (isLost()) return error.TpLost;
    if (!configured() or buf.len == 0) return;
    try waitWorkerIdle();
    const g = &(grp orelse return error.TpNotInitialized);
    g.broadcast(buf.ptr, buf.len, 0) catch |e| return failTransportAt(e, "bcast_bytes");
}

pub fn barrier() !void {
    if (isLost()) return error.TpLost;
    if (!configured()) return;
    var dummy: [4]u8 = .{ 0, 0, 0, 0 };
    try bcastBytes(&dummy);
}

pub fn minU32(val: u32) !u32 {
    if (core.dryOn()) return val;
    if (isLost()) return error.TpLost;
    if (!configured()) return val;
    try waitWorkerIdle();
    var g = &(grp orelse return val);
    var out_vals: [jaccl.MAX_PEERS]u32 = undefined;
    const n_ranks = @min(@as(usize, size), jaccl.MAX_PEERS);
    g.sideAllGather(std.mem.asBytes(&val), std.mem.sliceAsBytes(out_vals[0..n_ranks])) catch |e| return failTransportAt(e, "min_u32");
    var best = out_vals[0];
    for (out_vals[1..n_ranks]) |v| best = @min(best, v);
    return best;
}

pub fn minUsize(val: usize) !usize {
    if (core.dryOn()) return val;
    if (isLost()) return error.TpLost;
    if (!configured()) return val;
    try waitWorkerIdle();
    var g = &(grp orelse return val);
    var v64: u64 = @intCast(val);
    var out_vals: [jaccl.MAX_PEERS]u64 = undefined;
    const n_ranks = @min(@as(usize, size), jaccl.MAX_PEERS);
    g.sideAllGather(std.mem.asBytes(&v64), std.mem.sliceAsBytes(out_vals[0..n_ranks])) catch |e| return failTransportAt(e, "min_usize");
    var best = out_vals[0];
    for (out_vals[1..n_ranks]) |v| best = @min(best, v);
    return @intCast(best);
}

pub fn queue(kind: Book, args: [4]u32) !void {
    if (isLost()) return error.TpLost;
    if (!configured() or rank != 0) return;
    try stream_state.queue(kind, args);
}

fn sendWords(words: []const u32) !void {
    const g = &(grp orelse return error.TpNotInitialized);
    const raw_bytes = std.mem.sliceAsBytes(words);
    try g.broadcast(@constCast(raw_bytes.ptr), raw_bytes.len, 0);
}

fn recvHeadWords(words: []u32) !void {
    const g = &(grp orelse return error.TpNotInitialized);
    const raw_bytes = std.mem.sliceAsBytes(words);
    try g.broadcastIdleWait(raw_bytes.ptr, raw_bytes.len, 0);
}

fn recvWords(words: []u32) !void {
    const g = &(grp orelse return error.TpNotInitialized);
    const raw_bytes = std.mem.sliceAsBytes(words);
    try g.broadcast(raw_bytes.ptr, raw_bytes.len, 0);
}

pub fn lead(op: Op, hdr_in: Header, payload: []const u32) !void {
    if (isLost()) return error.TpLost;
    if (!configured() or rank != 0) return;
    const bounded_abort = op == .shutdown or (op == .warm and hdr_in.arg == 0);
    const prev_wait_ns: ?u64 = if (bounded_abort) blk: {
        const cur = rdma_queue.wait_timeout_ns.load(.acquire);
        const cap = @min(cur, 2 * std.time.ns_per_s);
        rdma_queue.wait_timeout_ns.store(cap, .release);
        if (grp) |*g| g.setCollectiveTimeoutNs(@intCast(cap));
        break :blk cur;
    } else null;
    defer if (prev_wait_ns) |cur| {
        rdma_queue.wait_timeout_ns.store(cur, .release);
        if (grp) |*g| g.setCollectiveTimeoutNs(@intCast(cur));
    };
    try waitWorkerIdle();
    var hdr = hdr_in;
    hdr.op = @backingInt(op);
    stream_state.leadWith(hdr, payload, sendWords) catch |e| return failTransportAt(e, "lead");
}

/// Symmetric fail-fast exit when any rank errors during `warmLoadWith` before `.warm`
/// completion is exchanged: lead sends a bounded-timeout `.warm` abort header (`arg = 0`)
/// so followers parked in `followUntilWarmDone` wake immediately with `error.TpLost`, and
/// either rank marks the link lost and cancels any active collective.
pub fn abortWarm() void {
    if (size <= 1 or isLost()) return;
    if (configured() and isLead()) {
        lead(.warm, .{ .arg = 0 }, &.{}) catch {};
    }
    markLostWith(error.TpLost, "abort_warm");
    if (grp) |*g| g.cancel();
}

fn validateFollowHeader(h: Header) !Header {
    if (h.op == @backingInt(Op.warm) and h.arg == 0) {
        markLostWith(error.TpLost, "warm_abort_header");
        return error.TpLost;
    }
    return h;
}

pub fn follow(allocator: std.mem.Allocator, out_body: *std.ArrayList(u32)) !Header {
    if (isLost()) return error.TpLost;
    if (!configured()) return error.TpNotInitialized;
    try waitWorkerIdle();
    const call = stream_state.followWithSplit(recvHeadWords, recvWords) catch |e| return failTransportAt(e, "follow");
    defer std.heap.c_allocator.free(call.body);
    out_body.clearRetainingCapacity();
    try out_body.appendSlice(allocator, call.body);
    return validateFollowHeader(call.h);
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

        // AsyncSum dryOn lifecycle: pipelined sumBegin -> sumAwait + abandoned handle deinit (0 leaked stores).
        var h1 = try sumBegin(&sc, x);
        errdefer h1.deinit();
        var h2 = try sumBegin(&sc, summed);
        defer h2.deinit(); // abandoned before sumAwait: must free dry Cooler array cleanly!
        try t.expect(!h1.passthrough and h1.active and h1.owns_result);
        const a1 = try sumAwait(&sc, &h1);
        const a_sh = mlx.getShape(a1);
        try t.expectEqual(@as(usize, 2), a_sh.len);
        try t.expectEqual(@as(c_int, 2), a_sh[0]);
        try t.expectEqual(@as(c_int, 128), a_sh[1]);
        try t.expect(!h1.active and !h1.owns_result);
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
    shutting_down.store(false, .seq_cst);
    try t.expect(!canLeadLive());
}

test "tp: H-02 link loss surfaces TpLost across all entrypoints and deinit resets idempotently" {
    const t = std.testing;
    defer deinit();

    size = 2;
    rank = 0;
    planned_size = 2;
    markLost();

    try t.expect(isLost());
    try t.expect(!on());
    try t.expect(!configured());

    const DummyScope = struct {
        pub fn contiguous(_: *@This(), x: mlx.mlx_array) !mlx.mlx_array {
            return x;
        }
        pub fn keep(_: *@This(), x: mlx.mlx_array) !mlx.mlx_array {
            return x;
        }
    };
    var dummy_sc: DummyScope = .{};
    const dummy_arr: mlx.mlx_array = .{};
    try expectError(error.TpLost, sum(&dummy_sc, dummy_arr));
    try expectError(error.TpLost, sumBegin(&dummy_sc, dummy_arr));
    try expectError(error.TpLost, allGather(&dummy_sc, dummy_arr));
    try expectError(error.TpLost, allGatherBytes(t.allocator, "abc", 16));

    var buf = [_]u8{ 1, 2, 3, 4 };
    try expectError(error.TpLost, bcastBytes(&buf));
    try expectError(error.TpLost, barrier());
    try expectError(error.TpLost, lead(.end, .{}, &.{}));
    try expectError(error.TpLost, queue(.reset, .{ 0, 0, 0, 0 }));
    try expectError(error.TpLost, minU32(7));
    try expectError(error.TpLost, minUsize(7));
    var body: std.ArrayList(u32) = .empty;
    defer body.deinit(t.allocator);
    try expectError(error.TpLost, follow(t.allocator, &body));

    // Unconditional, idempotent deinit must clear lost state even though on() == false.
    deinit();
    try t.expect(!isLost());
    try t.expect(!configured());
    try t.expectEqual(@as(u32, 1), size);
    try t.expectEqual(@as(u32, 0), rank);
    deinit(); // Second call is a safe idempotent no-op.
    try t.expect(!isLost());
    try t.expectEqual(@as(u32, 1), size);
}

test "tp: M-89 peekRankSize, validateConfig, and ModelConfig.tpSlicePlan fail loudly on bad ibv-devices" {
    const t = std.testing;
    const model_mod = @import("model.zig");
    defer clearConfig();

    try setConfig(t.allocator, .{ .rank = 0, .ibv_devices = "/nonexistent/sushi-tp-missing.json" });
    try expectError(error.SushiTpDevicesFileError, peekRankSize());

    try setConfig(t.allocator, .{ .rank = 0, .ibv_devices = "[1, 2]" });
    try expectError(error.SushiTpGeometry, peekRankSize());

    // Missing coordinator for valid 2-rank devices JSON fails validateConfig before weight load.
    const valid_mesh2 = "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]";
    try expectError(error.TpMissingCoordinator, validateConfig(.{ .rank = 0, .ibv_devices = valid_mesh2 }));
    try expectError(error.SushiTpDevicesFileError, validateConfig(.{
        .rank = 0,
        .coordinator = "127.0.0.1:29500",
        .ibv_devices = "/nonexistent/sushi-tp-missing.json",
    }));
    const ok_rs = try validateConfig(.{
        .rank = 1,
        .coordinator = "127.0.0.1:29500",
        .ibv_devices = valid_mesh2,
    });
    try t.expectEqual(slice_plan.RankSize{ .rank = 1, .size = 2 }, ok_rs);

    // ModelConfig.tpSlicePlan propagates bad ibv-devices and invalid TP geometry instead of catch null.
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.tp.ibv_devices = "/nonexistent/sushi-tp-missing.json";
    try expectError(error.SushiTpDevicesFileError, cfg.tpSlicePlan());
    cfg.tp.ibv_devices = valid_mesh2;
    cfg.tp.rank = 2; // rank >= size
    try expectError(error.SushiTpGeometry, cfg.tpSlicePlan());
    if (comptime @hasField(@import("arch/config.zig").Tag, "dsv41")) {
        cfg.tp.rank = 0;
        cfg.dsv41 = .{ .o_groups = 8, .moe_inter = 100, .vocab = 129280 }; // moe_inter not % 128
        try expectError(error.SushiTpGeometry, cfg.tpSlicePlan());
        cfg.dsv41 = .{ .o_groups = 8, .moe_inter = 1152, .vocab = 129280 };
        const pl = (try cfg.tpSlicePlan()) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(u32, 2), pl.size);
        try t.expectEqual(@as(u32, 0), pl.rank);
    }
    // Different model geometry or collective-shaping env switches produce distinct startup handshake config digests.
    var cfg2 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
    var cfg3 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 41, .hidden_size = 5120 };
    try t.expect(!std.mem.eql(u8, &cfg2.tpConfigDigest(), &cfg3.tpConfigDigest()));
    var cfg_conc = cfg2;
    cfg_conc.max_concurrent = 3;
    try t.expect(!std.mem.eql(u8, &cfg2.tpConfigDigest(), &cfg_conc.tpConfigDigest()));
    {
        const h0_c = rpc.Handshake.init(0, 2, cfg2.tpConfigDigest());
        const h1_c = rpc.Handshake.init(1, 2, cfg_conc.tpConfigDigest());
        try expectError(error.SushiTpConfigMismatch, h0_c.verifyCluster(&(h0_c.encode() ++ h1_c.encode())));
    }
    if (comptime @hasField(@import("arch/config.zig").Tag, "dsv41")) {
        defer model_mod.ModelConfig.tp_digest_env_for_test = null;
        cfg2.dsv41 = .{};
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        const d_default = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .mb = "0" };
        const d_mb_off = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .sp = "1" };
        const d_sp_on = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .sp = "0" };
        const d_sp_off = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .prof = "1" };
        const d_prof_on = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_default, &d_mb_off));
        try t.expect(!std.mem.eql(u8, &d_default, &d_sp_on));
        try t.expect(!std.mem.eql(u8, &d_default, &d_sp_off));
        try t.expect(!std.mem.eql(u8, &d_sp_on, &d_sp_off));
        try t.expect(!std.mem.eql(u8, &d_default, &d_prof_on));
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .mb = "1", .sp = "", .prof = "0" };
        try t.expectEqualSlices(u8, &d_default, &cfg2.tpConfigDigest());
        // Asymmetric SUSHI_DSV41_PREFILL_PROFILE=1 on just one rank fails cluster handshake.
        const h0 = rpc.Handshake.init(0, 2, d_default);
        const h1_prof = rpc.Handshake.init(1, 2, d_prof_on);
        try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1_prof.encode())));
        // Mixed-residency TP (one rank resident, one rank streaming) fails cluster handshake so
        // microbatch collective layout and static arena sizing stay uniform across every rank.
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        cfg2.expert_resident = true;
        const d_res = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_default, &d_res));
        const h1_res = rpc.Handshake.init(1, 2, d_res);
        try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1_res.encode())));
        // Mixing ledger-backed Cooler (static_ledger != null) with off-ledger (--ds41-mlx-engine /
        // --no-warmup) fails cluster handshake too.
        var dummy_ledger: @import("billing/ledger.zig").Ledger = undefined;
        cfg2.static_ledger = &dummy_ledger;
        const d_ledger = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_res, &d_ledger));
        const h0_res = rpc.Handshake.init(0, 2, d_res);
        const h1_ledger = rpc.Handshake.init(1, 2, d_ledger);
        try expectError(error.SushiTpConfigMismatch, h0_res.verifyCluster(&(h0_res.encode() ++ h1_ledger.encode())));
        // Asymmetric SUSHI_DSV41_CED_CP_STRIDE on a CED-enabled config skips decoder layers on
        // different interior chunks per rank and must fail cluster handshake.
        var ced_cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 4, .hidden_size = 5120 };
        var d_ced: @import("arch/config.zig").OwnConfig("dsv41") = .{
            .layers = 4,
            .window = 16,
            .kv_sources = @as(u64, 1) << 2,
            .index_sources = @as(u64, 1) << 2,
        };
        d_ced.ratios[2] = 1;
        d_ced.ratios[3] = 1;
        ced_cfg.dsv41 = d_ced;
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        const d_ced_default = ced_cfg.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .ced = "32768" };
        try t.expectEqualSlices(u8, &d_ced_default, &ced_cfg.tpConfigDigest());
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .ced = "0" };
        const d_ced_zero = ced_cfg.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .ced = "8192" };
        const d_ced_8k = ced_cfg.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_ced_default, &d_ced_zero));
        try t.expect(!std.mem.eql(u8, &d_ced_default, &d_ced_8k));
        try t.expect(!std.mem.eql(u8, &d_ced_zero, &d_ced_8k));
        const h0_ced = rpc.Handshake.init(0, 2, d_ced_default);
        const h1_ced = rpc.Handshake.init(1, 2, d_ced_8k);
        try expectError(error.SushiTpConfigMismatch, h0_ced.verifyCluster(&(h0_ced.encode() ++ h1_ced.encode())));

        // Regression witnesses for `TpConfigDigest.lean` (`gap1`..`gap9` & `hardenedDigest_implies_identical_collectiveBehavior`):
        // every collective-shaping knob and model geometry field changes the startup handshake digest.
        var base = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
        base.dsv41 = .{ .layers = 40, .n_mtp = 2 };
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        const d_base = base.tpConfigDigest();

        // 1. SUSHI_DS41_TP_LOGITS_DTYPE (f32 vs bf16 vs f16; aliases match canonical names).
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .logits_dtype = "bf16" };
        const d_bf16 = base.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .logits_dtype = "bfloat16" };
        try t.expectEqualSlices(u8, &d_bf16, &base.tpConfigDigest());
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .logits_dtype = "f16" };
        const d_f16 = base.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .logits_dtype = "float16" };
        try t.expectEqualSlices(u8, &d_f16, &base.tpConfigDigest());
        try t.expect(!std.mem.eql(u8, &d_base, &d_bf16));
        try t.expect(!std.mem.eql(u8, &d_base, &d_f16));
        try t.expect(!std.mem.eql(u8, &d_bf16, &d_f16));

        // 2. SUSHI_DSV41_COMPOSED (fused vs composed unfused).
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .composed = "1" };
        const d_comp = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_comp));
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .composed = "0" };
        try t.expectEqualSlices(u8, &d_base, &base.tpConfigDigest());

        // 3. self.adaptive_tp.
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        var cfg_adapt = base;
        cfg_adapt.adaptive_tp = true;
        const d_adapt = cfg_adapt.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_adapt));

        // 4. SUSHI_TP_SUM=off (case-insensitive).
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .tp_sum = "off" };
        const d_sum_off = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_sum_off));
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .tp_sum = "OFF" };
        try t.expectEqualSlices(u8, &d_sum_off, &base.tpConfigDigest());

        // 5. d.cedSplit() must NOT be masked when SUSHI_DSV41_CED_CP_STRIDE=0.
        var noced_cfg = ced_cfg;
        noced_cfg.dsv41.?.kv_sources = 0;
        try t.expect(ced_cfg.dsv41.?.cedSplit() != null);
        try t.expect(noced_cfg.dsv41.?.cedSplit() == null);
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .ced = "0" };
        try t.expect(!std.mem.eql(u8, &ced_cfg.tpConfigDigest(), &noced_cfg.tpConfigDigest()));

        // 6. d.n_mtp.
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        var cfg_mtp = base;
        cfg_mtp.dsv41.?.n_mtp = 3;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_mtp.tpConfigDigest()));

        // 7. d.engram.n.
        var cfg_eng = base;
        cfg_eng.dsv41.?.engram.n = 2;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_eng.tpConfigDigest()));

        // 8. Full 2-bit PREFILL/VERIFY_PROFILE separation (no 1-bit collapse).
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .prof = "1", .vprof = "0" };
        const d_p10 = base.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .prof = "0", .vprof = "1" };
        const d_p01 = base.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .prof = "1", .vprof = "1" };
        const d_p11 = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_p10));
        try t.expect(!std.mem.eql(u8, &d_base, &d_p01));
        try t.expect(!std.mem.eql(u8, &d_p10, &d_p01));
        try t.expect(!std.mem.eql(u8, &d_p10, &d_p11));
        try t.expect(!std.mem.eql(u8, &d_p01, &d_p11));

        // 9. JACCL_ORDERED_RS and JACCL_RING.
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .ordered_rs = "0" };
        try t.expect(!std.mem.eql(u8, &d_base, &base.tpConfigDigest()));
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .force_ring = "1" };
        try t.expect(!std.mem.eql(u8, &d_base, &base.tpConfigDigest()));

        // 10. Per-rank memory ceiling inputs (#1104): iogpu.wired_limit_mb (0 vs 122880 MiB),
        // --wired-margin-gib, and kv_offload_active must match at handshake instead of diverging in warmup.
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .wired_limit_mb = 0 };
        const d_wired_0 = base.tpConfigDigest();
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .wired_limit_mb = 122_880 };
        const d_wired_120g = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_wired_0, &d_wired_120g));
        {
            const h0_w = rpc.Handshake.init(0, 2, d_wired_0);
            const h1_w_ok = rpc.Handshake.init(1, 2, d_wired_0);
            try h0_w.verifyCluster(&(h0_w.encode() ++ h1_w_ok.encode()));
            const h1_w_bad = rpc.Handshake.init(1, 2, d_wired_120g);
            try expectError(error.SushiTpConfigMismatch, h0_w.verifyCluster(&(h0_w.encode() ++ h1_w_bad.encode())));
        }
        // Also verify reading live bills_machine.wiredLimitBytes() via wired_limit_mb_override.
        {
            const bills_machine = @import("billing/machine.zig");
            const saved_wired = bills_machine.wired_limit_mb_override.*;
            defer bills_machine.wired_limit_mb_override.* = saved_wired;
            model_mod.ModelConfig.tp_digest_env_for_test = .{};
            bills_machine.wired_limit_mb_override.* = 0;
            const d_live_0 = base.tpConfigDigest();
            bills_machine.wired_limit_mb_override.* = 122_880;
            const d_live_120g = base.tpConfigDigest();
            try t.expectEqualSlices(u8, &d_wired_0, &d_live_0);
            try t.expectEqualSlices(u8, &d_wired_120g, &d_live_120g);
            try t.expect(!std.mem.eql(u8, &d_live_0, &d_live_120g));
        }
        model_mod.ModelConfig.tp_digest_env_for_test = .{ .wired_limit_mb = 122_880, .wired_margin_gib = 4 };
        const d_margin_4 = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_wired_120g, &d_margin_4));
        model_mod.ModelConfig.tp_digest_env_for_test = .{};
        var cfg_kv_offload = base;
        cfg_kv_offload.kv_offload_active = true;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_kv_offload.tpConfigDigest()));

        // Cluster handshake rejects asymmetric ranks on the newly hashed fields.
        const h0_b = rpc.Handshake.init(0, 2, d_base);
        for ([_][16]u8{ d_bf16, d_comp, d_adapt, d_sum_off, d_p01 }) |bad| {
            const h1_b = rpc.Handshake.init(1, 2, bad);
            try expectError(error.SushiTpConfigMismatch, h0_b.verifyCluster(&(h0_b.encode() ++ h1_b.encode())));
        }
    }
}

test "tp: M-27 waitRdmaSeq monotonic timeout latches TpLost, wakes parked worker, and unblocks rdma_done fence" {
    const t = std.testing;
    defer deinit();

    const ParkedWorker = struct {
        gpu_done: std.atomic.Value(u32) = .init(0),
        rdma_done: std.atomic.Value(u32) = .init(0),
        exited: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
            self.exited.store(true, .release);
        }
    };

    var fail: jaccl.FailureState = .{};
    var pw: ParkedWorker = .{};
    size = 2;
    rank = 0;
    rdma_seq = 1;
    rdma_queue = .{
        .wait_timeout_ns = .init(5 * std.time.ns_per_ms),
        .cancel_state = &fail,
        .rdma_done_override = &pw.rdma_done,
    };
    // Worker starts with head == tail == 0 so it parks on park_cv, while waitRdmaSeq waits on seq 1.
    worker_thread = try std.Thread.spawn(.{}, ParkedWorker.run, .{&pw});
    while (rdma_queue.parked.load(.acquire) == 0) std.atomic.spinLoopHint();

    const t0 = core.nowNs();
    try expectError(error.MetalCommand, waitRdmaSeq(&rdma_queue, 1));
    const elapsed_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
    try t.expect(elapsed_ms >= 4 and elapsed_ms < 500);
    try t.expect(isLost());
    try t.expect(fail.isCancelled());
    try t.expect(rdma_queue.stop.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.JacclCollectiveTimeout), rdma_queue.firstError());
    // GPU fence_wait must be unblocked immediately on timeout (not left at 0 until tp.deinit()).
    try t.expectEqual(@as(u32, 1), pw.rdma_done.load(.acquire));
    // Parked worker must have been woken by cancelAndWakeQueue without waiting for tp.deinit().
    const w0 = core.nowNs();
    while (!pw.exited.load(.acquire)) {
        if ((core.nowNs() -| w0) / std.time.ns_per_ms >= 500) break;
        std.atomic.spinLoopHint();
    }
    try t.expect(pw.exited.load(.acquire));
    try expectError(error.TpLost, barrier());
}

test "tp: M-26 cancelForShutdown and deinit abort wedged worker promptly before tensor teardown" {
    const t = std.testing;
    defer deinit();

    const WedgedCtx = struct {
        fail: jaccl.FailureState = .{},
        entered: std.atomic.Value(bool) = .init(false),
        gpu_done: std.atomic.Value(u32) = .init(1),
        rdma_done: std.atomic.Value(u32) = .init(0),

        fn exec(ctx_ptr: ?*anyopaque, _: RdmaJob, _: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            self.entered.store(true, .release);
            // Simulate a worker blocked in RDMA poll waiting on a dead peer with a 30s timeout.
            var cn: jaccl.Connection = .{
                .failure = &self.fail,
                .timeout_ns = jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS,
            };
            try cn.awaitReady(null);
        }

        fn runWorker(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
        }
    };

    // 1. cancelForShutdown (called before model/pool teardown in dsv41/arch.zig:deinit) must cancel
    //    and join the wedged worker, advance rdma_done, and let pool waitRdmaSeq return immediately.
    {
        var ctx: WedgedCtx = .{};
        size = 2;
        rank = 0;
        rdma_seq = 1;
        rdma_queue = .{
            .wait_timeout_ns = .init(@intCast(jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS)),
            .deinit_drain_ns = 10 * std.time.ns_per_ms,
            .cancel_state = &ctx.fail,
            .rdma_done_override = &ctx.rdma_done,
            .exec_fn = WedgedCtx.exec,
            .exec_ctx = &ctx,
        };
        rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true };
        rdma_queue.head.store(1, .release);
        worker_thread = try std.Thread.spawn(.{}, WedgedCtx.runWorker, .{&ctx});
        while (!ctx.entered.load(.acquire)) std.atomic.spinLoopHint();

        const t0 = core.nowNs();
        cancelForShutdown();
        const cancel_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
        try t.expect(cancel_ms < 500);
        try t.expect(ctx.fail.isCancelled());
        try t.expect(worker_thread == null);
        try t.expectEqual(@as(u32, 1), ctx.rdma_done.load(.acquire));

        // Subsequent pool teardown calling waitRdmaSeq(1) must return immediately (0ms, not 30s).
        const wt0 = core.nowNs();
        try expectError(error.MetalCommand, waitRdmaSeq(&rdma_queue, 1));
        try t.expect((core.nowNs() -| wt0) / std.time.ns_per_ms < 100);
        deinit();
        try t.expect(!isLost());
        try t.expectEqual(@as(u32, 1), size);
    }

    // 2. Direct deinit() on a wedged worker also cancels and joins promptly.
    {
        var ctx: WedgedCtx = .{};
        size = 2;
        rank = 0;
        rdma_seq = 1;
        rdma_queue = .{
            .wait_timeout_ns = .init(@intCast(jaccl.DEFAULT_COLLECTIVE_TIMEOUT_NS)),
            .deinit_drain_ns = 10 * std.time.ns_per_ms,
            .cancel_state = &ctx.fail,
            .rdma_done_override = &ctx.rdma_done,
            .exec_fn = WedgedCtx.exec,
            .exec_ctx = &ctx,
        };
        rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true };
        rdma_queue.head.store(1, .release);
        worker_thread = try std.Thread.spawn(.{}, WedgedCtx.runWorker, .{&ctx});
        while (!ctx.entered.load(.acquire)) std.atomic.spinLoopHint();

        const t0 = core.nowNs();
        deinit();
        const elapsed_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
        try t.expect(elapsed_ms < 500);
        try t.expect(ctx.fail.isCancelled());
        try t.expect(!isLost());
        try t.expectEqual(@as(u32, 1), size);
        try t.expectEqual(@as(u32, 1), ctx.rdma_done.load(.acquire));
    }
}

test "tp: M-25 fence epoch rollover and 64-bit doneCached cross 2^32 without hardware fence wrap" {
    const t = std.testing;
    const pass_mod = @import("tensor/pass.zig");
    defer deinit();

    const EpochCtx = struct {
        gpu_done: std.atomic.Value(u32) = .init(1),
        rdma_done: std.atomic.Value(u32) = .init(1),
        completed: std.atomic.Value(u32) = .init(0),
        last_fence_val: std.atomic.Value(u32) = .init(0),

        fn exec(ctx_ptr: ?*anyopaque, job: RdmaJob, _: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            self.last_fence_val.store(job.fence_val, .release);
            _ = self.completed.fetchAdd(1, .acq_rel);
        }

        fn runWorker(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
        }
    };

    var ctx: EpochCtx = .{};
    // Place the epoch watermark right before 0x1_0000_0000 (epoch_limit = 3):
    // seq 0xFFFF_FFFF uses token 2; seq 0x1_0000_0000 rolls over epoch_base -> 0xFFFF_FFFF and uses token 1;
    // seq 0x1_0000_0001 uses token 2 (hardware 32-bit fence never wraps 0xFFFF_FFFF -> 0).
    const start_seq: u64 = 0xFFFF_FFFE;
    const init_base: u64 = start_seq - 1;
    rdma_seq = start_seq;
    rdma_queue = .{
        .head = .init(start_seq),
        .tail = .init(start_seq),
        .fence_epoch_base = .init(init_base),
        .fence_epoch_limit = 3,
        .wait_timeout_ns = .init(5 * std.time.ns_per_s),
        .exec_fn = EpochCtx.exec,
        .exec_ctx = &ctx,
    };
    worker_thread = try std.Thread.spawn(.{}, EpochCtx.runWorker, .{&ctx});

    const DummyWait = struct {
        fn waitFn(_: *anyopaque, _: u64) core.Error!void {}
    };
    const fake_rs: pass_mod.RdmaSync = .{
        .gpu_done_buf = undefined,
        .rdma_done_buf = undefined,
        .gpu_done_ptr = &ctx.gpu_done,
        .rdma_done_ptr = &ctx.rdma_done,
        .rdma_done_seq = &rdma_queue.tail,
        .fence_epoch_base = &rdma_queue.fence_epoch_base,
        .fence_wait = undefined,
        .input_coherent = undefined,
        .fence_update = undefined,
        .wait_fn = DummyWait.waitFn,
        .ctx = &rdma_queue,
    };

    const cases = [_]struct { seq: u64, expect_tok: u32, expect_rollover: bool }{
        .{ .seq = 0xFFFF_FFFF, .expect_tok = 2, .expect_rollover = false },
        .{ .seq = 0x1_0000_0000, .expect_tok = 1, .expect_rollover = true },
        .{ .seq = 0x1_0000_0001, .expect_tok = 2, .expect_rollover = false },
    };

    for (cases, 0..) |case, idx| {
        const fence_val = try maybeRolloverFenceEpoch(&rdma_queue, case.seq, &ctx.gpu_done, &ctx.rdma_done, false);
        try t.expectEqual(case.expect_tok, fence_val);
        try t.expectEqual(case.expect_tok, fake_rs.fenceToken(case.seq));
        if (case.expect_rollover) {
            try t.expectEqual(@as(u32, 0), ctx.gpu_done.load(.acquire));
            try t.expectEqual(@as(u32, 0), ctx.rdma_done.load(.acquire));
            try t.expectEqual(@as(u64, 0xFFFF_FFFF), rdma_queue.fence_epoch_base.load(.acquire));
        }

        const h = rdma_queue.head.load(.monotonic);
        rdma_queue.ring[h % queue_cap] = .{ .seq = case.seq, .fence_val = fence_val, .wait_gpu = true };
        rdma_seq = case.seq;
        rdma_queue.head.store(h + 1, .seq_cst);
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            rdma_queue.park_mu.lockUncancelable(io);
            rdma_queue.parked.store(0, .release);
            rdma_queue.park_cv.signal(io);
            rdma_queue.park_mu.unlock(io);
        }

        // Before GPU writes fence_val, worker must stay blocked (never read prematurely across rollover).
        var slp = std.c.timespec{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&slp, null);
        try t.expectEqual(@as(u32, @intCast(idx)), ctx.completed.load(.acquire));

        ctx.gpu_done.store(fence_val, .release);
        try waitRdmaSeq(&rdma_queue, case.seq);
        try t.expectEqual(@as(u32, @intCast(idx + 1)), ctx.completed.load(.acquire));
        try t.expectEqual(fence_val, ctx.last_fence_val.load(.acquire));
        try t.expectEqual(fence_val, ctx.rdma_done.load(.acquire));
        // 64-bit doneCached returns the full monotonic 64-bit sequence (never truncated to u32).
        try t.expectEqual(case.seq, pass_mod.RdmaState.doneCached(fake_rs));
    }
    deinit();
}

test "tp: D3-01 liveSessionMatches rejects digest, coordinator, ibv, rank, or size change and deinit frees live metadata" {
    const t = std.testing;
    defer deinit();

    const d1: [16]u8 = @splat(0x11);
    const d2: [16]u8 = @splat(0x22);
    const base: LiveSession = .{
        .rank = 0,
        .size = 2,
        .digest = d1,
        .coord = "127.0.0.1:29500",
        .ibv = "/tmp/ibv-a.json",
    };

    try t.expect(liveSessionMatches(base, base));
    // Different model/config digest on second load MUST NOT reuse live group.
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 2, .digest = d2, .coord = base.coord, .ibv = base.ibv }));
    // Different coordinator, ibv_devices, rank, size, or null config MUST NOT reuse live group.
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 2, .digest = d1, .coord = "127.0.0.1:29501", .ibv = base.ibv }));
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 2, .digest = d1, .coord = base.coord, .ibv = "/tmp/ibv-b.json" }));
    try t.expect(!liveSessionMatches(base, .{ .rank = 1, .size = 2, .digest = d1, .coord = base.coord, .ibv = base.ibv }));
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 4, .digest = d1, .coord = base.coord, .ibv = base.ibv }));
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 2, .digest = d1, .coord = null, .ibv = base.ibv }));
    try t.expect(!liveSessionMatches(base, .{ .rank = 0, .size = 2, .digest = d1, .coord = base.coord, .ibv = null }));

    // deinit() must free live_coord/live_ibv with grp_alloc and zero live_digest (0B leak).
    grp_alloc = t.allocator;
    live_coord = try t.allocator.dupe(u8, "127.0.0.1:29500");
    live_ibv = try t.allocator.dupe(u8, "/tmp/ibv-a.json");
    live_digest = d1;
    deinit();
    try t.expect(live_coord == null);
    try t.expect(live_ibv == null);
    try t.expectEqualSlices(u8, &@as([16]u8, @splat(0)), &live_digest);
}

test "tp: D3-02 warm abort header (arg=0) fails follower fast with TpLost and abortWarm marks lost symmetrically" {
    const t = std.testing;
    defer deinit();

    // 1. Dry-plan / single-rank (size == 1, planned_size == 2): abortWarm is a safe no-op.
    size = 1;
    rank = 0;
    planned_size = 2;
    abortWarm();
    try t.expect(!isLost());
    planned_size = 1;

    // 2. Follower receiving Op.warm with arg == 1 (success) succeeds without marking lost.
    size = 2;
    rank = 1;
    const ok_hdr = try validateFollowHeader(.{ .op = @backingInt(Op.warm), .arg = 1 });
    try t.expectEqual(@backingInt(Op.warm), ok_hdr.op);
    try t.expectEqual(@as(u32, 1), ok_hdr.arg);
    try t.expect(!isLost());

    // 3. Follower receiving Op.warm with arg == 0 (lead warm abort) marks lost and returns error.TpLost.
    try expectError(error.TpLost, validateFollowHeader(.{ .op = @backingInt(Op.warm), .arg = 0 }));
    try t.expect(isLost());
    deinit();

    // 4. abortWarm on lead (rank 0) and follower (rank 1) marks link lost symmetrically.
    size = 2;
    rank = 0;
    abortWarm();
    try t.expect(isLost());
    deinit();

    size = 2;
    rank = 1;
    abortWarm();
    try t.expect(isLost());
    deinit();
}

// Nothing listens on port 1, and the side channel comes up before any device opens: a host with no RDMA
// reaches every formation wait.
const test_dead_coordinator = "127.0.0.1:1";
const test_pair_mesh = "[[null, \"rdma_none\"], [\"rdma_none\", null]]";
const test_four_mesh =
    \\[[null, "rdma_none", "rdma_none", "rdma_none"],
    \\ ["rdma_none", null, "rdma_none", "rdma_none"],
    \\ ["rdma_none", "rdma_none", null, "rdma_none"],
    \\ ["rdma_none", "rdma_none", "rdma_none", null]]
;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn expectTp1() !void {
    const t = std.testing;
    try t.expectEqual(@as(u32, 1), size);
    try t.expectEqual(@as(u32, 0), rank);
    try t.expect(!configured() and !isLost() and !link_failure.isCancelled() and !leaving());
    try t.expectEqual(slice_plan.RankSize{ .rank = 0, .size = 1 }, try peekRankSize());
}

test "tp: a live formation that misses its deadline leaves the rank in TP1" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    const t0 = core.nowNs();
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, .{
        .rank = 1,
        .world_size = 2,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_pair_mesh,
        .deadline_ms = 60,
    }));
    const took_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
    try t.expect(took_ms >= 50 and took_ms < 1500);
    try expectTp1();

    // A budget of less than nothing ends at once, and the largest one is still only a budget.
    var spec: FormSpec = .{ .rank = 0, .world_size = 2, .coordinator = "127.0.0.1:0", .ibv_devices = test_pair_mesh };
    spec.deadline_ms = std.math.minInt(i64);
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, spec));
    spec.deadline_ms = std.math.maxInt(i64);
    cancelLink();
    try expectError(error.JacclCancelled, form(t.allocator, spec));
    try expectTp1();
}

test "tp: a live switch takes its role from the spec and pins TP1 on release" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    // The launch environment names rank 0 of four. Followed, rank 0 would fail to bind port 1; the pair's
    // follower times out instead, and the rank it falls back to is TP1, not the launch group.
    const launch = [_][2][*:0]const u8{
        .{ "MLX_RANK", "0" },
        .{ "MLX_WORLD_SIZE", "4" },
        .{ "MLX_JACCL_COORDINATOR", test_dead_coordinator },
        .{ "MLX_IBV_DEVICES", test_four_mesh },
    };
    var prior: [launch.len]?[:0]u8 = @splat(null);
    defer for (launch, prior) |kv, was| {
        if (was) |value| {
            _ = setenv(kv[0], value, 1);
            t.allocator.free(value);
        } else _ = unsetenv(kv[0]);
    };
    for (launch, &prior) |kv, *was| {
        if (std.c.getenv(kv[0])) |value| was.* = try t.allocator.dupeSentinel(u8, std.mem.span(value), 0);
        _ = setenv(kv[0], kv[1], 1);
    }
    try t.expectEqual(slice_plan.RankSize{ .rank = 0, .size = 4 }, try peekRankSize());
    const pair: FormSpec = .{ .rank = 1, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh, .deadline_ms = 40 };
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, pair));
    try expectTp1();

    // The same rank then joins four as rank 2, and a pair again.
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, .{
        .rank = 2,
        .world_size = 4,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_four_mesh,
        .deadline_ms = 40,
    }));
    try expectTp1();
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, pair));

    try expectError(error.SushiTpGeometry, form(t.allocator, .{ .rank = 2, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh }));
    try expectError(error.SushiTpGeometry, form(t.allocator, .{ .rank = 0, .world_size = 1, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh }));
    try release();
    try expectTp1();
}

test "tp: cancelLink ends a formation in flight and latches only until the rank is released" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    const patient: FormSpec = .{ .rank = 1, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh, .deadline_ms = 20_000 };
    var brief = patient;
    brief.deadline_ms = 40;

    const Later = struct {
        fn run() void {
            var pause: std.c.timespec = .{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&pause, null);
            cancelLink();
        }
    };
    const thread = try std.Thread.spawn(.{}, Later.run, .{});
    const t0 = core.nowNs();
    const formed = form(t.allocator, patient);
    const took_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
    thread.join();
    try expectError(error.JacclCancelled, formed);
    try t.expect(took_ms < 2_000);
    try expectTp1();
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, brief));

    // A cancel that lands before its formation starts still stops it, once.
    cancelLink();
    try expectError(error.JacclCancelled, form(t.allocator, patient));
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, brief));
    try expectTp1();

    // With no formation to stop, the release that follows a cancel drops it.
    cancelLink();
    try release();
    try expectTp1();

    // A cancelled launch bring-up drops it too, so a reload is not refused.
    try setConfig(t.allocator, .{ .rank = 1, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh });
    cancelLink();
    try expectError(error.JacclCancelled, init(t.allocator));
    try t.expect(!link_failure.isCancelled());

    // Left alone, a launch bring-up is still waiting for its peers when the cancel arrives.
    const again = try std.Thread.spawn(.{}, Later.run, .{});
    const launched = init(t.allocator);
    again.join();
    try expectError(error.JacclCancelled, launched);
    try t.expect(!link_failure.isCancelled() and !leaving());
}

const TestListener = struct {
    reports: u32 = 0,
    /// Stands in for a release the device refused somewhere inside the formation.
    refuse_release: bool = false,

    fn ready(ctx: *anyopaque) void {
        const self: *TestListener = @ptrCast(@alignCast(ctx));
        self.reports += 1;
        if (self.refuse_release) _ = jaccl.release_failures.fetchAdd(1, .monotonic);
    }

    fn spec(self: *TestListener, coordinator: []const u8) FormSpec {
        return .{
            .rank = 0,
            .world_size = 2,
            .coordinator = coordinator,
            .ibv_devices = test_pair_mesh,
            .deadline_ms = 60,
            .listening = .{ .ctx = self, .ready = ready },
        };
    }
};

test "tp: a forming leader reports its listener once, and never when the bind fails" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    // Port 0 binds a free port; no follower ever joins it.
    var open: TestListener = .{};
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, open.spec("127.0.0.1:0")));
    try t.expectEqual(@as(u32, 1), open.reports);
    try expectTp1();

    var refused: TestListener = .{};
    try expectError(error.JacclTcpBindFailed, form(t.allocator, refused.spec(test_dead_coordinator)));
    try t.expectEqual(@as(u32, 0), refused.reports);
    try expectTp1();
}

test "tp: a release the device refused anywhere inside a formation is reported as a teardown failure" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    var leaky: TestListener = .{ .refuse_release = true };
    try expectError(error.TpTeardownFailed, form(t.allocator, leaky.spec("127.0.0.1:0")));
    try t.expectEqual(@as(u32, 1), leaky.reports);
    try expectTp1();
    try release();
}

test "tp: a formation that cannot even store its settings leaves the rank in TP1, not its launch group" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    const launch = [_][2][*:0]const u8{ .{ "MLX_RANK", "1" }, .{ "MLX_WORLD_SIZE", "2" } };
    var prior: [launch.len]?[:0]u8 = @splat(null);
    defer for (launch, prior) |kv, was| {
        if (was) |value| {
            _ = setenv(kv[0], value, 1);
            t.allocator.free(value);
        } else _ = unsetenv(kv[0]);
    };
    for (launch, &prior) |kv, *was| {
        if (std.c.getenv(kv[0])) |value| was.* = try t.allocator.dupeSentinel(u8, std.mem.span(value), 0);
        _ = setenv(kv[0], kv[1], 1);
    }
    try t.expectEqual(slice_plan.RankSize{ .rank = 1, .size = 2 }, try peekRankSize());

    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try expectError(error.OutOfMemory, form(failing.allocator(), .{
        .rank = 1,
        .world_size = 2,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_pair_mesh,
        .deadline_ms = 40,
    }));
    try expectTp1();
}

test "tp: a cancel survives the teardown of the group a formation replaces, and marks the rank as leaving" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    try t.expect(!leaving());
    // The rank still carries a group whose link died and whose waits were cancelled; forming again first tears
    // that down, and the cancel its own teardown left behind does not stop the new formation.
    size = 2;
    markLost();
    link_failure.cancel();
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, .{
        .rank = 1,
        .world_size = 2,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_pair_mesh,
        .deadline_ms = 40,
    }));
    try expectTp1();

    // A cancel asked for from outside does.
    size = 2;
    markLost();
    cancelLink();
    try t.expect(leaving());
    const t0 = core.nowNs();
    try expectError(error.JacclCancelled, form(t.allocator, .{
        .rank = 1,
        .world_size = 2,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_pair_mesh,
        .deadline_ms = 3_000,
    }));
    try t.expect((core.nowNs() -| t0) / std.time.ns_per_ms < 1_500);
    try expectTp1();

    cancelLink();
    try release();
    try t.expect(!leaving());
}

const TestSlowWorker = struct {
    fn run(ms: u64) void {
        var pause: std.c.timespec = .{ .sec = 0, .nsec = @intCast(ms * std.time.ns_per_ms) };
        _ = std.c.nanosleep(&pause, null);
    }

    /// Leaves the rank holding a lost group whose worker takes `ms` to stop.
    fn hold(ms: u64) !void {
        size = 2;
        markLost();
        worker_thread = try std.Thread.spawn(.{}, run, .{ms});
    }
};

test "tp: tearing down the group a formation replaces spends that formation's one deadline" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    // The old group takes 300 of the 400 ms: the formation gets the 100 left, not a second 400.
    try TestSlowWorker.hold(300);
    const t0 = core.nowNs();
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, .{
        .rank = 1,
        .world_size = 2,
        .coordinator = test_dead_coordinator,
        .ibv_devices = test_pair_mesh,
        .deadline_ms = 400,
    }));
    const took_ms = (core.nowNs() -| t0) / std.time.ns_per_ms;
    try t.expect(took_ms >= 300 and took_ms < 600);
    try expectTp1();

    // The old group outlasts the whole budget: nothing is left, and a leader never opens its listener.
    try TestSlowWorker.hold(150);
    var late: TestListener = .{};
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, late.spec("127.0.0.1:0")));
    try t.expectEqual(@as(u32, 0), late.reports);
    try expectTp1();
}

/// Leaves the rank holding a live group of `spec`'s shape that owns no device, socket or buffer.
fn testSeedLiveGroup(a: std.mem.Allocator, spec: FormSpec) !void {
    grp_alloc = a;
    live_coord = try a.dupe(u8, spec.coordinator);
    live_ibv = try a.dupe(u8, spec.ibv_devices);
    live_digest = spec.config_digest;
    grp = .{
        .allocator = a,
        .rank = spec.rank,
        .world_size = spec.world_size,
        .backend = .{ .mesh = .{
            .allocator = a,
            .rank = spec.rank,
            .size = spec.world_size,
            .n_wires = 0,
            .ordered_rs = true,
            .side_channel = .{ .allocator = a, .rank = spec.rank, .size = spec.world_size, .sockets = &.{}, .timeout_ms = 0 },
            .failure = &link_failure,
            .owns_failure = false,
            .conns = &.{},
            .send_buffers = &.{},
            .scatter_send_buffers = &.{},
            .staging_mem = &.{},
        } },
    };
    rank = spec.rank;
    size = spec.world_size;
    planned_size = spec.world_size;
}

test "tp: a group that is already live answers a live switch only inside that switch's deadline" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();

    // Nothing answers this coordinator: a switch that returns at all kept the group it found.
    var pair: FormSpec = .{ .rank = 1, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh, .deadline_ms = 2_000 };
    try testSeedLiveGroup(t.allocator, pair);
    try form(t.allocator, pair);
    try t.expect(grp != null and configured() and !isLost());
    try t.expectEqual(slice_plan.RankSize{ .rank = 1, .size = 2 }, slice_plan.RankSize{ .rank = rank, .size = size });

    // A launch bring-up keeps it too.
    try init(t.allocator);
    try t.expect(grp != null);

    // Out of time, the switch fails as a formation would, and the rank is back in TP1.
    pair.deadline_ms = 0;
    try expectError(error.JacclCoordinatorTimeout, form(t.allocator, pair));
    try t.expect(grp == null);
    try expectTp1();

    // A cancel outranks the spent deadline, as it does when the group has to be formed.
    try testSeedLiveGroup(t.allocator, pair);
    cancelLink();
    try expectError(error.JacclCancelled, form(t.allocator, pair));
    try expectTp1();
}

test "tp: a cancel is published, kept and dropped as one step" {
    const t = std.testing;
    defer clearConfig();
    defer deinit();
    const io = std.Io.Threaded.global_single_threaded.io();

    const Other = struct {
        done: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This(), step: *const fn () void) void {
            step();
            self.done.store(true, .release);
        }

        /// The step is still waiting after far longer than it takes to run.
        fn held(self: *@This()) bool {
            for (0..40) |_| {
                if (self.done.load(.acquire)) return false;
                TestSlowWorker.run(1);
            }
            return !self.done.load(.acquire);
        }
    };

    // A cancel is half published: the rank is marked as leaving, the link latch is not yet set. A teardown
    // that ran now would drop the mark and leave the latch to stop the next formation.
    for ([_]*const fn () void{ &dropCancel, &dropGroupFailure }, [_]bool{ false, true }) |step, kept| {
        cancel_mu.lockUncancelable(io);
        cancel_asked.store(true, .seq_cst);
        var other: Other = .{};
        const thread = try std.Thread.spawn(.{}, Other.run, .{ &other, step });
        const held = other.held();
        link_failure.cancel();
        cancel_mu.unlock(io);
        thread.join();
        try t.expect(held);
        try t.expectEqual(kept, leaving());
        try t.expectEqual(kept, link_failure.isCancelled());
    }

    // A teardown is dropping the last cancel: the next one waits for it and then lands whole.
    dropCancel();
    cancel_mu.lockUncancelable(io);
    var other: Other = .{};
    const thread = try std.Thread.spawn(.{}, Other.run, .{ &other, &cancelLink });
    const held = other.held();
    const early = leaving();
    link_failure.reset();
    cancel_asked.store(false, .seq_cst);
    cancel_mu.unlock(io);
    thread.join();
    try t.expect(held and !early);
    try t.expect(leaving() and link_failure.isCancelled());
}

test "tp: AsyncSum passthrough, dryOn, pipelined 2-in-flight ordering, and abort cleanup" {
    const t = std.testing;
    defer deinit();

    // 1. Passthrough when !tp.on() (TP1) — zero GPU/MLX required.
    const DummyScope = struct {
        keeps: usize = 0,
        fail_keep: bool = false,
        pub fn contiguous(_: *@This(), x: mlx.mlx_array) !mlx.mlx_array {
            return x;
        }
        pub fn keep(self: *@This(), x: mlx.mlx_array) !mlx.mlx_array {
            if (self.fail_keep) return error.OutOfMemory;
            self.keeps += 1;
            return x;
        }
    };
    var dsc: DummyScope = .{};
    const sentinel: mlx.mlx_array = .{ .ctx = @ptrFromInt(0x1234) };
    var hp = try sumBegin(&dsc, sentinel);
    try t.expect(hp.passthrough and hp.active and hp.seq == 0);
    const out_p = try sumAwait(&dsc, &hp);
    try t.expectEqual(sentinel.ctx, out_p.ctx);
    try t.expect(!hp.active);
    try t.expectEqual(@as(usize, 0), dsc.keeps);
    // Second sumAwait on consumed handle fails cleanly; deinit is an idempotent no-op.
    try expectError(error.TpInvalidHandle, sumAwait(&dsc, &hp));
    hp.deinit();

    // 2. allGatherBytes TP1 passthrough (empty, non-empty, and max_peer_bytes guard) + local_forward passthrough.
    {
        var g_empty = try allGatherBytes(t.allocator, &.{}, 0);
        defer g_empty.deinit(t.allocator);
        try t.expectEqual(@as(u32, 1), g_empty.size);
        try t.expectEqual(@as(usize, 0), g_empty.lens[0]);
        try t.expectEqual(@as(usize, 0), g_empty.offsets[0]);
        try t.expectEqual(@as(usize, 0), g_empty.slice(0).len);

        var g_nonempty = try allGatherBytes(t.allocator, "engram-shard-0", 64);
        defer g_nonempty.deinit(t.allocator);
        try t.expectEqual(@as(u32, 1), g_nonempty.size);
        try t.expectEqual(@as(usize, 0), g_nonempty.offsets[0]);
        try t.expectEqual(@as(usize, 14), g_nonempty.lens[0]);
        try t.expectEqualStrings("engram-shard-0", g_nonempty.slice(0));

        try expectError(error.JacclSendTooLarge, allGatherBytes(t.allocator, "engram-shard-0", 4));
    }

    // 3. Pipelined 2-in-flight ordering + abandoned handle cleanup with mock exec_fn on rdma_queue
    //    (pure host/CPU queue simulation, zero GPU required).
    const PipeCtx = struct {
        gpu_done: std.atomic.Value(u32) = .init(2),
        rdma_done: std.atomic.Value(u32) = .init(0),
        gate_release: std.atomic.Value(bool) = .init(false),
        started_1: std.atomic.Value(bool) = .init(false),
        order: [4]u64 = @splat(0),
        order_len: std.atomic.Value(usize) = .init(0),

        fn exec(ctx_ptr: ?*anyopaque, job: RdmaJob, stop: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            if (job.seq == 1) {
                self.started_1.store(true, .release);
                while (!self.gate_release.load(.acquire) and !stop.load(.acquire)) {
                    std.atomic.spinLoopHint();
                }
            }
            const idx = self.order_len.fetchAdd(1, .acq_rel);
            if (idx < self.order.len) self.order[idx] = job.seq;
            // Write doubled bf16/u32 marker into dst so caller verifies distinct outputs.
            if (job.count > 0) {
                const s: [*]const u32 = @ptrCast(@alignCast(job.src_ptr));
                const d: [*]u32 = @ptrCast(@alignCast(job.dst_ptr));
                for (0..job.count) |i| d[i] = s[i] * 2;
            }
        }

        fn runWorker(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
        }
    };

    var pctx: PipeCtx = .{};
    size = 2;
    rank = 0;
    rdma_seq = 0;
    rdma_sync_installed = false;
    rdma_queue = .{
        .wait_timeout_ns = .init(5 * std.time.ns_per_s),
        .rdma_done_override = &pctx.rdma_done,
        .exec_fn = PipeCtx.exec,
        .exec_ctx = &pctx,
    };
    worker_thread = try std.Thread.spawn(.{}, PipeCtx.runWorker, .{&pctx});

    var src_a = [_]u32{ 10, 20, 30, 40 };
    var dst_a = [_]u32{ 0, 0, 0, 0 };
    var src_b = [_]u32{ 100, 200, 300, 400 };
    var dst_b = [_]u32{ 0, 0, 0, 0 };

    // Enqueue 2 jobs back-to-back while job 1 is gated -> proves 2 in flight simultaneously on rdma_queue.
    rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true, .op = .sum, .dtype = .u32, .src_ptr = std.mem.sliceAsBytes(&src_a).ptr, .dst_ptr = std.mem.sliceAsBytes(&dst_a).ptr, .count = src_a.len };
    rdma_seq = 1;
    rdma_queue.head.store(1, .seq_cst);
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        rdma_queue.park_mu.lockUncancelable(io);
        rdma_queue.parked.store(0, .release);
        rdma_queue.park_cv.signal(io);
        rdma_queue.park_mu.unlock(io);
    }
    while (!pctx.started_1.load(.acquire)) std.atomic.spinLoopHint();

    // Job 2 enqueued while job 1 is actively executing!
    rdma_queue.ring[1] = .{ .seq = 2, .fence_val = 2, .wait_gpu = true, .op = .sum, .dtype = .u32, .src_ptr = std.mem.sliceAsBytes(&src_b).ptr, .dst_ptr = std.mem.sliceAsBytes(&dst_b).ptr, .count = src_b.len };
    rdma_seq = 2;
    rdma_queue.head.store(2, .seq_cst);
    try t.expectEqual(@as(u64, 0), rdma_queue.tail.load(.acquire));

    var h_a: AsyncSum = .{ .result = .{ .ctx = @ptrFromInt(0xaaa0) }, .seq = 1, .owns_result = false, .active = true };
    var h_b: AsyncSum = .{ .result = .{ .ctx = @ptrFromInt(0xbbb0) }, .seq = 2, .owns_result = false, .active = true };

    // Release job 1 and await both handles in order.
    pctx.gate_release.store(true, .release);
    const res_a = try sumAwait(&dsc, &h_a);
    try t.expectEqual(@as(?*anyopaque, @ptrFromInt(0xaaa0)), res_a.ctx);
    try t.expectEqualSlices(u32, &[_]u32{ 20, 40, 60, 80 }, &dst_a);

    const res_b = try sumAwait(&dsc, &h_b);
    try t.expectEqual(@as(?*anyopaque, @ptrFromInt(0xbbb0)), res_b.ctx);
    try t.expectEqualSlices(u32, &[_]u32{ 200, 400, 600, 800 }, &dst_b);
    try t.expectEqual(@as(usize, 2), pctx.order_len.load(.acquire));
    try t.expectEqual(@as(u64, 1), pctx.order[0]);
    try t.expectEqual(@as(u64, 2), pctx.order[1]);

    // 4. Abandoned AsyncSum.deinit() drains its in-flight seq cleanly without deadlocking rdma_queue.
    pctx.gpu_done.store(3, .release);
    var dst_c = [_]u32{ 0, 0, 0, 0 };
    rdma_queue.ring[2] = .{ .seq = 3, .fence_val = 3, .wait_gpu = true, .op = .sum, .dtype = .u32, .src_ptr = std.mem.sliceAsBytes(&src_a).ptr, .dst_ptr = std.mem.sliceAsBytes(&dst_c).ptr, .count = src_a.len };
    rdma_seq = 3;
    rdma_queue.head.store(3, .seq_cst);
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        rdma_queue.park_mu.lockUncancelable(io);
        rdma_queue.parked.store(0, .release);
        rdma_queue.park_cv.signal(io);
        rdma_queue.park_mu.unlock(io);
    }
    var h_abandoned: AsyncSum = .{ .result = .{}, .seq = 3, .owns_result = false, .active = true };
    h_abandoned.deinit();
    try t.expect(!h_abandoned.active);
    try t.expectEqual(@as(u64, 3), rdma_queue.tail.load(.acquire));
    try t.expectEqualSlices(u32, &[_]u32{ 20, 40, 60, 80 }, &dst_c);

    // 5. Link loss during sumAwait returns error.TpLost and marks handle inactive.
    markLost();
    var h_lost: AsyncSum = .{ .result = .{}, .seq = 0, .owns_result = false, .active = true };
    try expectError(error.TpLost, sumAwait(&dsc, &h_lost));
    try t.expect(!h_lost.active);

    // 6. tp_sum_off passthrough even with a live configured group.
    deinit();
    const pair: FormSpec = .{ .rank = 0, .world_size = 2, .coordinator = test_dead_coordinator, .ibv_devices = test_pair_mesh };
    try testSeedLiveGroup(t.allocator, pair);
    tp_sum_off = true;
    var h_skip = try sumBegin(&dsc, sentinel);
    try t.expect(h_skip.passthrough);
    const out_skip = try sumAwait(&dsc, &h_skip);
    try t.expectEqual(sentinel.ctx, out_skip.ctx);

    // 7. local_forward passthrough for both sumBegin and allGatherBytes.
    tp_sum_off = false;
    const prev_lf = setLocalForward(true);
    defer _ = setLocalForward(prev_lf);
    var h_lf = try sumBegin(&dsc, sentinel);
    try t.expect(h_lf.passthrough);
    _ = try sumAwait(&dsc, &h_lf);
    var g_lf = try allGatherBytes(t.allocator, "local-only", 32);
    defer g_lf.deinit(t.allocator);
    try t.expectEqual(@as(u32, 1), g_lf.size);
    try t.expectEqualStrings("local-only", g_lf.slice(0));

    // 8. sumAwait transfers ownership of `h.result` BEFORE `sc.keep(y)` so an OOM in `sc.keep`
    //    never triggers a second free inside `h.deinit()`.
    {
        const FailingScope = struct {
            freed: usize = 0,
            pub fn keep(self: *@This(), x: mlx.mlx_array) !mlx.mlx_array {
                _ = x;
                self.freed += 1;
                return error.OutOfMemory;
            }
        };
        var fsc: FailingScope = .{};
        var h_oom: AsyncSum = .{ .result = sentinel, .seq = 0, .owns_result = true, .active = true };
        try expectError(error.OutOfMemory, sumAwait(&fsc, &h_oom));
        try t.expectEqual(@as(usize, 1), fsc.freed);
        try t.expect(!h_oom.owns_result);
        try t.expect(!h_oom.active);
    }

    // 9. Discarding an open pass or failing an earlier Metal command with a pending RDMA job
    //    (e.g. ordinary `sum` with `force_commit=false` under SUSHI_RDMA_CB_STRIDE=2 followed by a
    //    failing `sumBegin` or failed `waitFor`) latches cancellation BEFORE `gpu_done`/`rdma_done`
    //    advance so the worker makes zero transport calls and marks TP2 lost.
    {
        deinit();
        try testSeedLiveGroup(t.allocator, pair);
        const DiscardCtx = struct {
            gpu_done: std.atomic.Value(u32) = .init(0),
            rdma_done: std.atomic.Value(u32) = .init(0),
            exec_calls: std.atomic.Value(usize) = .init(0),

            fn exec(raw: ?*anyopaque, _: RdmaJob, _: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                _ = self.exec_calls.fetchAdd(1, .monotonic);
            }

            fn runWorker(self: *@This()) void {
                workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
            }
        };
        var dctx: DiscardCtx = .{};
        rdma_seq = 1;
        rdma_queue = .{
            .wait_timeout_ns = .init(5 * std.time.ns_per_s),
            .exec_fn = DiscardCtx.exec,
            .exec_ctx = &dctx,
        };
        worker_thread = try std.Thread.spawn(.{}, DiscardCtx.runWorker, .{&dctx});

        // Ordinary `sum` job A published onto the open pass before `sumBegin` forces commit
        // (or before an earlier flying Metal command fails in `waitFor`).
        rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true };
        rdma_queue.head.store(1, .seq_cst);
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            rdma_queue.park_mu.lockUncancelable(io);
            rdma_queue.parked.store(0, .release);
            rdma_queue.park_cv.signal(io);
            rdma_queue.park_mu.unlock(io);
        }

        // Open pass is discarded unrun or an earlier flying pass fails in `waitFor`:
        // `discard_fn` (`discardRdmaPass`) runs BEFORE advancing completion fences, so the worker
        // drains job A with zero transport calls and latches `TpLost`.
        discardRdmaPass(&rdma_queue, 1);
        dctx.gpu_done.store(1, .release);
        dctx.rdma_done.store(1, .release);
        stopWorker();
        try t.expectEqual(@as(usize, 0), dctx.exec_calls.load(.acquire));
        try t.expect(isLost());
        try expectError(error.TpLost, sumBegin(&dsc, sentinel));
    }

    // 10. Voted pre-transfer aborts in `allGatherBytes` retire every rank coherently (`TpLost`),
    //     so neither fixed TP nor adaptive TP leaves a live lead targeting a departed follower, and
    //     a subsequent collective rejects immediately instead of hanging.
    for ([_]anyerror{ error.OutOfMemory, error.JacclGatherAborted, error.JacclSendTooLarge, error.JacclRecvTooLarge }) |e| {
        deinit();
        try testSeedLiveGroup(t.allocator, pair);
        try t.expectEqual(error.TpLost, allGatherBytesDisposition(e, false, true));
        try t.expect(isLost());
        try expectError(error.TpLost, allGatherBytes(t.allocator, "retry", 32));
        try expectError(error.TpLost, sumBegin(&dsc, sentinel));
    }
    {
        deinit();
        try testSeedLiveGroup(t.allocator, pair);
        try t.expectEqual(error.TpLost, allGatherBytesDisposition(error.JacclCollectiveTimeout, false, false));
        try t.expect(isLost());
    }
}

test "tp: maybeRolloverFenceEpoch multi-epoch rollover, waitRdmaSeq timeout, and collective sc.keep OOM" {
    const t = std.testing;
    defer deinit();

    // 1. Multi-epoch 32-bit fence rollover across `fence_epoch_limit = 4`.
    {
        deinit();
        var gpu_done: std.atomic.Value(u32) = .init(0);
        var rdma_done: std.atomic.Value(u32) = .init(0);
        size = 2;
        rank = 0;
        rdma_seq = 0;
        rdma_queue = .{ .fence_epoch_limit = 4 };
        for (1..10) |seq_usize| {
            const seq: u64 = seq_usize;
            const tok = try maybeRolloverFenceEpoch(&rdma_queue, seq, &gpu_done, &rdma_done, false);
            try t.expect(tok >= 1 and tok < 4);
            // Simulate worker completing seq and advancing hardware fences.
            rdma_seq = seq;
            gpu_done.store(tok, .release);
            rdma_done.store(tok, .release);
            rdma_queue.tail.store(seq, .release);
            const expected_tok: u32 = @intCast(((seq - 1) % 3) + 1);
            try t.expectEqual(expected_tok, tok);
        }
        try t.expectEqual(@as(u64, 6), rdma_queue.fence_epoch_base.load(.acquire));
    }

    // 2. waitRdmaSeq timeout records JacclCollectiveTimeout, cancels queue, marks lost, and returns error.MetalCommand.
    {
        deinit();
        size = 2;
        rank = 0;
        rdma_seq = 1;
        rdma_queue = .{ .wait_timeout_ns = .init(2 * std.time.ns_per_ms) };
        try expectError(error.MetalCommand, waitRdmaSeq(&rdma_queue, 1));
        try t.expect(isLost());
        try t.expect(rdma_queue.stop.load(.acquire));
        try t.expectEqual(@as(?anyerror, error.JacclCollectiveTimeout), rdma_queue.firstError());
    }

    // 3. collective() OOM in sc.keep drains/frees cleanly with no double free (tested under dryOn with FailingScope).
    {
        deinit();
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
        defer core.endRecording() catch {};

        const s = mlx.engine.stream();
        const Scope = @import("dsv41/dsv41_scope.zig").Scope;
        var real_sc = Scope.plain(t.allocator, s);
        defer real_sc.deinit();
        const x = try real_sc.zeros(&.{ 2, 16 }, .bfloat16);

        const OomKeepScope = struct {
            inner: *Scope,
            freed: usize = 0,
            pub fn contiguous(self: *@This(), a: mlx.mlx_array) !mlx.mlx_array {
                return self.inner.contiguous(a);
            }
            pub fn keep(self: *@This(), a: mlx.mlx_array) !mlx.mlx_array {
                _ = mlx.mlx_array_free(a);
                self.freed += 1;
                return error.OutOfMemory;
            }
        };
        var oom_sc: OomKeepScope = .{ .inner = &real_sc };
        try expectError(error.OutOfMemory, sum(&oom_sc, x));
        try t.expectEqual(@as(usize, 1), oom_sc.freed);
    }

    // 4. takeDown() under rdma_cb_stride > 1 flushes an uncommitted open RDMA pass so the worker drains
    //    the in-flight job cleanly instead of stalling for deinit_drain_ns and cancelling it.
    {
        deinit();
        try mlx.requireGpu();
        const was_enabled = route.enabled;
        route.enabled = true;
        defer route.enabled = was_enabled;
        const prev_stride = core.rdma_cb_stride;
        core.rdma_cb_stride = 2;
        defer core.rdma_cb_stride = prev_stride;

        const dev = try metal.device();
        const gbuf = try dev.alloc(64);
        @memset(gbuf.bytes(), 0);
        gpu_done_buf = gbuf;
        const rbuf = try dev.alloc(64);
        @memset(rbuf.bytes(), 0);
        rdma_done_buf = rbuf;
        const fence_wait_pipe = try stock.kernel("fence_wait");
        const input_coherent_pipe = try stock.kernel("input_coherent");
        const fence_update_pipe = try stock.kernel("fence_update");

        const DrainCtx = struct {
            exec_calls: std.atomic.Value(usize) = .init(0),
            fn exec(raw: ?*anyopaque, _: RdmaJob, _: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                _ = self.exec_calls.fetchAdd(1, .monotonic);
            }
        };
        var dctx: DrainCtx = .{};
        size = 2;
        rank = 0;
        rdma_seq = 0;
        rdma_queue = .{
            .wait_timeout_ns = .init(2 * std.time.ns_per_s),
            .deinit_drain_ns = 150 * std.time.ns_per_ms,
            .exec_fn = DrainCtx.exec,
            .exec_ctx = &dctx,
        };
        worker_thread = try std.Thread.spawn(.{}, workerMain, .{});
        core.setRdmaSync(.{
            .gpu_done_buf = gbuf,
            .rdma_done_buf = rbuf,
            .gpu_done_ptr = @ptrCast(@alignCast(gbuf.bytes().ptr)),
            .rdma_done_ptr = @ptrCast(@alignCast(rbuf.bytes().ptr)),
            .rdma_done_seq = &rdma_queue.tail,
            .fence_epoch_base = &rdma_queue.fence_epoch_base,
            .fence_wait = fence_wait_pipe,
            .input_coherent = input_coherent_pipe,
            .fence_update = fence_update_pipe,
            .wait_fn = waitRdmaSeq,
            .discard_fn = discardRdmaPass,
            .ctx = &rdma_queue,
        });
        rdma_sync_installed = true;

        const s = mlx.engine.stream();
        const Scope = @import("dsv41/dsv41_scope.zig").Scope;
        var sc = Scope.plain(t.allocator, s);
        defer sc.deinit();
        const x = try sc.zeros(&.{ 2, 16 }, .bfloat16);
        const y = try sc.zeros(&.{ 2, 16 }, .bfloat16);
        const t_src = try core.ready(x);
        const t_dst = try core.ready(y);
        // Enqueue 1 job with force_commit = false under rdma_cb_stride = 2: leaves pass open & uncommitted.
        _ = try enqueueWorkerJob(.sum, .bf16, t_src, t_dst, 32, false);
        // Graceful teardown must flush the open pass so job 1 executes instead of timing out and cancelling.
        takeDown();
        try t.expectEqual(@as(usize, 1), dctx.exec_calls.load(.acquire));
    }

    // 5. Dead-peer / lost-link takeDown() while a GPU pass is actively flying on `fence_wait(rdma_done_buf)`
    //    must unblock `rdma_done_buf` and drain all flying GPU passes (`core.sync()`) BEFORE releasing
    //    `gpu_done_buf` / `rdma_done_buf` (preventing Metal 3 unretained CB & Metal 4 raw-gpuAddress UAF).
    {
        deinit();
        try mlx.requireGpu();
        const was_enabled = route.enabled;
        route.enabled = true;
        defer route.enabled = was_enabled;

        const dev = try metal.device();
        const gbuf = try dev.alloc(64);
        @memset(gbuf.bytes(), 0);
        gpu_done_buf = gbuf;
        const rbuf = try dev.alloc(64);
        @memset(rbuf.bytes(), 0);
        rdma_done_buf = rbuf;
        const fence_wait_pipe = try stock.kernel("fence_wait");
        const input_coherent_pipe = try stock.kernel("input_coherent");
        const fence_update_pipe = try stock.kernel("fence_update");

        const StallCtx = struct {
            entered: std.atomic.Value(bool) = .init(false),
            fn exec(raw: ?*anyopaque, _: RdmaJob, stop: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                self.entered.store(true, .release);
                // Block until cancelled by takeDown/stopWorker (simulating a hung/dead peer).
                while (!stop.load(.acquire)) {
                    var req: std.c.timespec = .{ .sec = 0, .nsec = 100 * std.time.ns_per_us };
                    _ = std.c.nanosleep(&req, null);
                }
                return error.JacclCollectiveTimeout;
            }
        };
        var sctx: StallCtx = .{};
        size = 2;
        rank = 0;
        rdma_seq = 0;
        rdma_queue = .{
            .wait_timeout_ns = .init(2 * std.time.ns_per_s),
            .deinit_drain_ns = 10 * std.time.ns_per_ms,
            .exec_fn = StallCtx.exec,
            .exec_ctx = &sctx,
        };
        worker_thread = try std.Thread.spawn(.{}, workerMain, .{});
        core.setRdmaSync(.{
            .gpu_done_buf = gbuf,
            .rdma_done_buf = rbuf,
            .gpu_done_ptr = @ptrCast(@alignCast(gbuf.bytes().ptr)),
            .rdma_done_ptr = @ptrCast(@alignCast(rbuf.bytes().ptr)),
            .rdma_done_seq = &rdma_queue.tail,
            .fence_epoch_base = &rdma_queue.fence_epoch_base,
            .fence_wait = fence_wait_pipe,
            .input_coherent = input_coherent_pipe,
            .fence_update = fence_update_pipe,
            .wait_fn = waitRdmaSeq,
            .discard_fn = discardRdmaPass,
            .ctx = &rdma_queue,
        });
        rdma_sync_installed = true;

        const s = mlx.engine.stream();
        const Scope = @import("dsv41/dsv41_scope.zig").Scope;
        var sc = Scope.plain(t.allocator, s);
        defer sc.deinit();
        const x = try sc.zeros(&.{ 2, 16 }, .bfloat16);
        const y = try sc.zeros(&.{ 2, 16 }, .bfloat16);
        const t_src = try core.ready(x);
        const t_dst = try core.ready(y);
        // Enqueue job 1 (commits fence_update -> worker enters hung StallCtx.exec and marks t_dst with seq1),
        // then encode a dependent GPU pass polling `fence_wait(rdma_done_buf, 1)` and submit it while peer is hung.
        _ = try enqueueWorkerJob(.sum, .bf16, t_src, t_dst, 32, true);
        const z = try @import("tensor/ops.zig").binary(.add, t_dst, t_dst);
        defer core.release(z);
        try core.submit();
        // Wait briefly for worker to enter hung collective, then mark link lost and tear down.
        var tries: usize = 0;
        while (!sctx.entered.load(.acquire) and tries < 2000) : (tries += 1) {
            var req: std.c.timespec = .{ .sec = 0, .nsec = 100 * std.time.ns_per_us };
            _ = std.c.nanosleep(&req, null);
        }
        markLost();
        takeDown();
        try t.expect(core.idle());
        try t.expectEqual(@as(?metal.Buffer, null), gpu_done_buf);
        try t.expectEqual(@as(?metal.Buffer, null), rdma_done_buf);
        // Subsequent GPU work must run cleanly without fault after teardown.
        const check_z = try @import("tensor/ops.zig").binary(.add, t_src, t_src);
        defer core.release(check_z);
        try core.sync();
    }
}

test "RdmaQueue isolates producer, consumer, fence, park and error atomics on distinct cache lines" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(RdmaQueue) >= cl);
    const isolated = [_]usize{
        @offsetOf(RdmaQueue, "head") / cl,
        @offsetOf(RdmaQueue, "tail") / cl,
        @offsetOf(RdmaQueue, "fence_epoch_base") / cl,
        @offsetOf(RdmaQueue, "parked") / cl,
        @offsetOf(RdmaQueue, "err_seq") / cl,
        @offsetOf(RdmaQueue, "err_code") / cl,
        @offsetOf(RdmaQueue, "stop") / cl,
        @offsetOf(RdmaQueue, "park_mu") / cl,
    };
    for (isolated, 0..) |line_a, i| {
        for (isolated[i + 1 ..]) |line_b| {
            try t.expect(line_a != line_b);
        }
        inline for (.{ "ring", "wait_timeout_ns", "exec_fn", "park_cv" }) |tail_field| {
            try t.expect(line_a != @offsetOf(RdmaQueue, tail_field) / cl);
        }
    }
}

test "tp: workerLoop early ReadySignal wakeup, idempotent fallback fire, and error-after-early-fire" {
    const t = std.testing;
    defer deinit();

    const SigCtx = struct {
        gpu_done: std.atomic.Value(u32) = .init(4),
        rdma_done: std.atomic.Value(u32) = .init(0),
        release_early_job: std.atomic.Value(bool) = .init(false),
        calls: std.atomic.Value(u32) = .init(0),

        fn exec(ctx_ptr: ?*anyopaque, job: RdmaJob, stop: *const std.atomic.Value(bool), ready: *jaccl.ReadySignal) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            _ = self.calls.fetchAdd(1, .acq_rel);
            switch (job.seq) {
                1 => {
                    // Early ReadySignal wakeup: fire before simulated postRecvBytes finishes.
                    ready.fire();
                    while (!self.release_early_job.load(.acquire) and !stop.load(.acquire)) {
                        std.atomic.spinLoopHint();
                    }
                },
                2 => {
                    // Fallback fire path: do not call ready.fire(); workerLoop fires after exec returns.
                },
                3 => {
                    // Error-after-early-fire: output written + ready fired, then RX repost fails.
                    ready.fire();
                    return error.JacclPostRecvFailed;
                },
                else => return error.UnexpectedJob,
            }
        }

        fn runWorker(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
        }
    };

    var ctx: SigCtx = .{};
    size = 2;
    rank = 0;
    rdma_seq = 4;
    rdma_queue = .{
        .wait_timeout_ns = .init(500 * std.time.ns_per_ms),
        .rdma_done_override = &ctx.rdma_done,
        .exec_fn = SigCtx.exec,
        .exec_ctx = &ctx,
    };
    rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true };
    rdma_queue.ring[1] = .{ .seq = 2, .fence_val = 2, .wait_gpu = true };
    rdma_queue.ring[2] = .{ .seq = 3, .fence_val = 3, .wait_gpu = true };
    rdma_queue.ring[3] = .{ .seq = 4, .fence_val = 4, .wait_gpu = true };
    rdma_queue.head.store(1, .release);

    worker_thread = try std.Thread.spawn(.{}, SigCtx.runWorker, .{&ctx});

    const wake = struct {
        fn signal() void {
            const io = std.Io.Threaded.global_single_threaded.io();
            rdma_queue.park_mu.lockUncancelable(io);
            rdma_queue.parked.store(0, .release);
            rdma_queue.park_cv.signal(io);
            rdma_queue.park_mu.unlock(io);
        }
    };

    // 1. Job 1 fires ReadySignal early: rdma_done advances to 1 while q.tail is still 0.
    while (ctx.rdma_done.load(.acquire) < 1) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u64, 0), rdma_queue.tail.load(.acquire));
    // Release simulated postRecvBytes; workerLoop's fallback ready.fire() is idempotent and advances tail.
    ctx.release_early_job.store(true, .release);
    while (rdma_queue.tail.load(.acquire) < 1) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u32, 1), ctx.rdma_done.load(.acquire));

    // 2. Job 2 does not call ready.fire(); workerLoop's fallback fire advances rdma_done to 2.
    rdma_queue.head.store(2, .seq_cst);
    wake.signal();
    while (rdma_queue.tail.load(.acquire) < 2) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u32, 2), ctx.rdma_done.load(.acquire));
    try t.expect(!isLost());

    // 3. Job 3 fires early then returns error; Job 4 is skipped (err_seq != 0) yet fallback-fired.
    rdma_queue.head.store(4, .seq_cst);
    wake.signal();
    while (rdma_queue.tail.load(.acquire) < 4) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u32, 4), ctx.rdma_done.load(.acquire));
    try t.expectEqual(@as(u32, 3), ctx.calls.load(.acquire));
    try t.expectEqual(@as(u64, 3), rdma_queue.err_seq.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.JacclPostRecvFailed), rdma_queue.firstError());
    try t.expect(isLost());
    try expectError(error.MetalCommand, waitRdmaSeq(&rdma_queue, 3));
}

test "tp: workerLoop keeps FIFO order across mixed staged (wait_gpu) and host_synced (no wait_gpu) jobs" {
    const t = std.testing;
    defer deinit();

    const MixCtx = struct {
        gpu_done: std.atomic.Value(u32) = .init(0),
        rdma_done: std.atomic.Value(u32) = .init(0),
        order: [3]std.atomic.Value(u64) = .{ .init(0), .init(0), .init(0) },
        calls: std.atomic.Value(usize) = .init(0),

        fn exec(ctx_ptr: ?*anyopaque, job: RdmaJob, _: *const std.atomic.Value(bool), _: *jaccl.ReadySignal) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            const idx = self.calls.fetchAdd(1, .acq_rel);
            if (idx < self.order.len) self.order[idx].store(job.seq, .release);
        }

        fn runWorker(self: *@This()) void {
            workerLoop(&rdma_queue, &self.gpu_done, &self.rdma_done);
        }

        fn nap() void {
            const req: std.c.timespec = .{ .sec = 0, .nsec = 30 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&req, null);
        }
    };

    var ctx: MixCtx = .{};
    size = 2;
    rank = 0;
    rdma_seq = 3;
    rdma_queue = .{
        .wait_timeout_ns = .init(5 * std.time.ns_per_s),
        .rdma_done_override = &ctx.rdma_done,
        .exec_fn = MixCtx.exec,
        .exec_ctx = &ctx,
    };
    // Job 1 and 3 are staged (the worker waits for `gpu_done >= fence_val`); job 2 is `host_synced`
    // (its source was synchronized on the host, so the worker must not wait for its GPU fence).
    rdma_queue.ring[0] = .{ .seq = 1, .fence_val = 1, .wait_gpu = true };
    rdma_queue.ring[1] = .{ .seq = 2, .fence_val = 2, .wait_gpu = false };
    rdma_queue.ring[2] = .{ .seq = 3, .fence_val = 3, .wait_gpu = true };
    rdma_queue.head.store(3, .release);
    worker_thread = try std.Thread.spawn(.{}, MixCtx.runWorker, .{&ctx});

    // 1. Job 1 gates the queue: the un-gated job 2 behind it must not overtake it.
    MixCtx.nap();
    try t.expectEqual(@as(usize, 0), ctx.calls.load(.acquire));
    try t.expectEqual(@as(u64, 0), rdma_queue.tail.load(.acquire));

    // 2. GPU reaches job 1's fence: job 1 runs, then host_synced job 2 runs without `gpu_done >= 2`.
    ctx.gpu_done.store(1, .release);
    while (rdma_queue.tail.load(.acquire) < 2) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u64, 1), ctx.order[0].load(.acquire));
    try t.expectEqual(@as(u64, 2), ctx.order[1].load(.acquire));
    try t.expectEqual(@as(u32, 2), ctx.rdma_done.load(.acquire));

    // 3. Staged job 3 still waits for its own GPU fence.
    MixCtx.nap();
    try t.expectEqual(@as(usize, 2), ctx.calls.load(.acquire));
    try t.expectEqual(@as(u64, 2), rdma_queue.tail.load(.acquire));
    ctx.gpu_done.store(3, .release);
    while (rdma_queue.tail.load(.acquire) < 3) std.atomic.spinLoopHint();
    try t.expectEqual(@as(u64, 3), ctx.order[2].load(.acquire));
    try t.expectEqual(@as(u32, 3), ctx.rdma_done.load(.acquire));
    try t.expect(!isLost());
}

test "splithunt2: tpConfigDigest hashes --loop config so asymmetric looped ranks fail at handshake" {
    const t = std.testing;
    const model_mod = @import("model.zig");
    const saved_ov = model_mod.ModelConfig.tp_digest_env_for_test;
    defer model_mod.ModelConfig.tp_digest_env_for_test = saved_ov;
    model_mod.ModelConfig.tp_digest_env_for_test = .{};

    var base = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
    base.dsv41 = .{ .layers = 40, .n_mtp = 2 };
    const d_plain = base.tpConfigDigest();

    var looped = base;
    looped.loop.active = true;
    looped.loop.depth = 3;
    looped.loop.core_start = 4;
    looped.loop.core_end = 36;
    const d_loop3 = looped.tpConfigDigest();

    var looped2 = looped;
    looped2.loop.depth = 2;
    const d_loop2 = looped2.tpConfigDigest();

    var looped_span = looped;
    looped_span.loop.core_end = 32;
    const d_span = looped_span.tpConfigDigest();

    var looped_digest = looped;
    looped_digest.loop.digest = 0x1234_5678_9abc_def0;
    const d_digest = looped_digest.tpConfigDigest();

    try t.expect(!std.mem.eql(u8, &d_plain, &d_loop3));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_loop2));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_span));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_digest));
    const h0 = rpc.Handshake.init(0, 2, d_plain);
    const h1 = rpc.Handshake.init(1, 2, d_loop3);
    try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1.encode())));
}

test "splithunt3: tpConfigDigest distinguishes EXL3 quant rate/codebook/trunk rate, quant_group_size/mode, and SUSHI_LOOP_RING_WINDOW" {
    const t = std.testing;
    const model_mod = @import("model.zig");
    const saved_ov = model_mod.ModelConfig.tp_digest_env_for_test;
    defer model_mod.ModelConfig.tp_digest_env_for_test = saved_ov;
    model_mod.ModelConfig.tp_digest_env_for_test = .{};

    var base = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .expert_layout = .exl3_k4,
        .expert_quant_rate = .{ .n = 40 }, // 2.5-bit EXL3
        .expert_quant_codebook = .pair1,
        .trunk_quant_rate = .{ .n = 64 }, // 4.0-bit trunk
    };
    base.dsv41 = .{ .layers = 40, .n_mtp = 2 };
    const d_base = base.tpConfigDigest();

    // 1. Different EXL3 routed-expert bitrate (2.5-bit vs 4.0-bit pack of same model).
    var diff_rate = base;
    diff_rate.expert_quant_rate = .{ .n = 64 };
    try t.expect(!std.mem.eql(u8, &d_base, &diff_rate.tpConfigDigest()));

    // 2. Different EXL3 codebook (pair1 vs spec1).
    var diff_cb = base;
    diff_cb.expert_quant_codebook = .spec1;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_cb.tpConfigDigest()));

    // 3. Different EXL3 trunk quant rate (4.0-bit vs 3.0-bit).
    var diff_trunk = base;
    diff_trunk.trunk_quant_rate = .{ .n = 48 };
    try t.expect(!std.mem.eql(u8, &d_base, &diff_trunk.tpConfigDigest()));

    // 4. Different affine quant_group_size (64 vs 128) or quant_mode (.affine vs .mxfp4).
    var diff_gs = base;
    diff_gs.quant_group_size = 128;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_gs.tpConfigDigest()));

    var diff_mode = base;
    diff_mode.quant_mode = .mxfp4;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_mode.tpConfigDigest()));

    // 5. Asymmetric SUSHI_LOOP_RING_WINDOW when --loop is active.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    var looped = base;
    looped.loop.active = true;
    looped.loop.depth = 3;
    looped.loop.core_start = 4;
    looped.loop.core_end = 36;
    _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    const d_loop_full = looped.tpConfigDigest();
    try t.expectEqual(@as(c_int, 0), c_env.setenv("SUSHI_LOOP_RING_WINDOW", "12", 1));
    const d_loop_win12 = looped.tpConfigDigest();
    try t.expect(!std.mem.eql(u8, &d_loop_full, &d_loop_win12));
}

test "splithunt3-siblings: tpConfigDigest distinguishes expert_quant_window and quant_overrides_hash and ignores SUSHI_LOOP_RING_WINDOW when loop inactive" {
    const t = std.testing;
    const model_mod = @import("model.zig");
    const saved_ov = model_mod.ModelConfig.tp_digest_env_for_test;
    defer model_mod.ModelConfig.tp_digest_env_for_test = saved_ov;
    model_mod.ModelConfig.tp_digest_env_for_test = .{};

    var base = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .expert_layout = .exl3_k4,
        .expert_quant_window = .w16,
        .quant_overrides_hash = 0x1111,
    };
    const d_base = base.tpConfigDigest();

    var diff_win = base;
    diff_win.expert_quant_window = .w12;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_win.tpConfigDigest()));

    var diff_ov = base;
    diff_ov.quant_overrides_hash = 0x2222;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_ov.tpConfigDigest()));

    // When loop is inactive, SUSHI_LOOP_RING_WINDOW must not alter the digest.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    const d_unlooped_off = base.tpConfigDigest();
    try t.expectEqual(@as(c_int, 0), c_env.setenv("SUSHI_LOOP_RING_WINDOW", "12", 1));
    try t.expectEqualSlices(u8, &d_unlooped_off, &base.tpConfigDigest());
}

test "tp: coherent RDMA staging slot covers 192-row DSv4.1 BF16 hidden state without host_synced drain" {
    const t = std.testing;
    const dsv41_192_bf16_bytes: usize = 192 * 5120 * 2;
    try t.expect(rdma_stage_slot_bytes >= dsv41_192_bf16_bytes);
    try t.expectEqual(@as(usize, 0), rdma_stage_slot_bytes & 3);
}

test "tp: failTransport and recordQueueError latch first underlying error and log once without spam" {
    const t = std.testing;
    const prev_hook = swapOnLostHook(null);
    defer setOnLostHook(prev_hook);
    defer deinit();

    // Non-transport errors pass through untouched without latching loss or logging.
    size = 2;
    rank = 0;
    try t.expectEqual(error.OutOfMemory, failTransport(error.OutOfMemory));
    try t.expect(!isLost());
    try t.expectEqual(@as(?anyerror, null), firstLostError());
    try t.expectEqual(@as(u32, 0), lost_log_count.load(.acquire));

    // First transport error wins and logs exactly once across subsequent transport/queue failures.
    try t.expectEqual(error.TpLost, failTransportAt(error.JacclQpErrorState, "lead"));
    try t.expect(isLost());
    try t.expectEqual(@as(?anyerror, error.JacclQpErrorState), firstLostError());
    try t.expectEqualStrings("JacclQpErrorState", firstLostErrorName().?);
    try t.expectEqual(@as(u32, 1), lost_log_count.load(.acquire));

    try t.expectEqual(error.TpLost, failTransport(error.JacclCollectiveTimeout));
    recordQueueError(&rdma_queue, 1, error.JacclTcpClosed);
    markLost();
    try t.expectEqual(@as(?anyerror, error.JacclQpErrorState), firstLostError());
    try t.expectEqual(@as(u32, 1), lost_log_count.load(.acquire));

    // deinit() clears latched root error and log guard cleanly.
    deinit();
    try t.expect(!isLost());
    try t.expectEqual(@as(?anyerror, null), firstLostError());
    try t.expectEqual(@as(?[]const u8, null), firstLostErrorName());
    try t.expectEqual(@as(u32, 0), lost_log_count.load(.acquire));

    // Queue-recorded error surfaces through firstLostError() and logs once on markLost().
    size = 2;
    rank = 1;
    recordQueueError(&rdma_queue, 7, error.JacclPostSendFailed);
    try t.expect(isLost());
    try t.expectEqual(@as(?anyerror, error.JacclPostSendFailed), firstLostError());
    markLost();
    markLostWith(error.JacclPollFailed, "worker_all_sum");
    try t.expectEqual(@as(?anyerror, error.JacclPostSendFailed), firstLostError());
    try t.expectEqual(@as(u32, 1), lost_log_count.load(.acquire));
}

test "tp: on_lost_hook invokes on live TP loss only and resets cleanly" {
    const t = std.testing;
    const Counter = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn hit() void {
            _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    Counter.calls.store(0, .release);
    const prev_hook = swapOnLostHook(&Counter.hit);
    defer setOnLostHook(prev_hook);
    defer deinit();

    // TP1 (size == 1): markLostWith does not latch lost_flag/firstLostError or invoke on_lost_hook.
    size = 1;
    rank = 0;
    markLostWith(error.JacclTcpClosed, "tp1_noop");
    try t.expectEqual(@as(u32, 0), Counter.calls.load(.acquire));
    try t.expect(!lost_flag.load(.acquire));
    try t.expectEqual(@as(?anyerror, null), firstLostError());

    // Transitioning to size = 2 must not inherit stale lost state from a TP1 markLost call.
    size = 2;
    rank = 0;
    try t.expect(!isLost());
    try t.expectEqual(error.TpLost, failTransportAt(error.JacclTcpClosed, "follow"));
    try t.expectEqual(@as(u32, 1), Counter.calls.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.JacclTcpClosed), firstLostError());
}
