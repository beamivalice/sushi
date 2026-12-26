//! Zero-overhead TP client facade for non-`expert_io_tp` compile units.
//! Keeps all hot predicates (`on`, `isLead`, `isFollower`, `isLost`, `configured`, `effSize`,
//! `leaving`, `isShuttingDown`, `leadSuppressed`, `shared`) 100% inline on `TpHotState` (0 ns
//! on single-Mac loads), while dispatching actual collectives and lifecycle ops to `expert_io_tp.o`.
const std = @import("std");
const build_options = @import("build_options");
const cells = @import("expert_io_tp_cells.zig");
const tensor_types = @import("tensor/types.zig");
const core = @import("tensor/core.zig");
const err_name = @import("err_name.zig");
const call_mod = @import("expert_io_tp_call.zig");

pub const slice_plan = @import("tp/slice_plan.zig");
pub const shard_spec = @import("tp/shard_spec.zig");
pub const k_grain_offset = @import("tp/k_grain_offset.zig");
pub const contract = @import("tp/contract.zig");
pub const snap_mirror = @import("tp/snap_mirror.zig");
pub const rpc = @import("tp/rpc_types.zig");
pub const codec_slice = @import("tp/codec_slice.zig");
pub const flight = @import("tp/flight.zig");

pub const KGrainOffset = k_grain_offset.KGrainOffset;
pub const TpWorld = contract.TpWorld;
pub const CodecKind = contract.CodecKind;
pub const MoeSharding = contract.MoeSharding;
pub const Locality = contract.Locality;
pub const WireGeometry = contract.WireGeometry;
pub const TpSessionEpoch = contract.TpSessionEpoch;
pub const EpochedSnapId = contract.EpochedSnapId;
pub const HandshakeMode = contract.HandshakeMode;
pub const TpLifecyclePhase = contract.TpLifecyclePhase;
pub const TpArchToken = contract.TpArchToken;
pub const TpSpecDescriptor = contract.TpSpecDescriptor;
pub const ShardRange = shard_spec.ShardRange;
pub const TpShardSpec = shard_spec.TpShardSpec;
pub const SlicePlan = slice_plan.SlicePlan;
pub const Rule = slice_plan.Rule;
pub const grainRange = slice_plan.grainRange;
pub const validateGrainDivisible = slice_plan.validateGrainDivisible;
pub const Op = rpc.Op;
pub const Book = rpc.Book;
pub const Header = rpc.Header;
pub const TpReqId = rpc.TpReqId;
pub const GroupSlot = rpc.GroupSlot;
pub const GroupRoundStamp = rpc.GroupRoundStamp;
pub const ForwardRowSeg = rpc.ForwardRowSeg;
pub const PrefillOpts = rpc.PrefillOpts;
pub const RestoreStateOpts = rpc.RestoreStateOpts;
pub const MediaMeta = rpc.MediaMeta;
pub const FinishGroupEntry = rpc.FinishGroupEntry;
pub const RestoreSub = rpc.RestoreSub;
pub const SnapRestoreMsg = rpc.SnapRestoreMsg;
pub const TpRpcMsg = rpc.TpRpcMsg;
pub const GroupVerifyGuard = rpc.GroupVerifyGuard;
pub const FollowerContract = rpc.FollowerContract;
pub const CoolerFollowerOps = rpc.CoolerFollowerOps;
pub const CoolerFollower = rpc.CoolerFollower;
pub const packU64 = rpc.packU64;
pub const unpackU64 = rpc.unpackU64;
pub const OnLostFn = cells.OnLostFn;
pub const ErrorNameLatch = cells.ErrorNameLatch;
pub const SharedState = cells.TpHotState;
pub const state_cell = cells.tp_state_cell;
pub const local_forward_tls = cells.tp_local_forward_tls;

pub const MAX_PEERS: usize = 8;
pub const DEFAULT_FORMATION_DEADLINE_MS: i64 = 1900;
pub const LEADER_IDLE_HEALTH_POLL_NS: u64 = 150 * std.time.ns_per_ms;

pub const Listening = struct {
    ctx: *anyopaque,
    ready: *const fn (ctx: *anyopaque) callconv(.c) void,
};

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

pub const ConfigOverrides = struct {
    rank: ?u32 = null,
    world_size: ?u32 = null,
    coordinator: ?[]const u8 = null,
    ibv_devices: ?[]const u8 = null,
    config_digest: [16]u8 = @splat(0),
};

pub const FormSpec = struct {
    rank: u32,
    world_size: u32,
    coordinator: []const u8,
    ibv_devices: []const u8,
    config_digest: [16]u8 = @splat(0),
    deadline_ms: i64 = DEFAULT_FORMATION_DEADLINE_MS,
    listening: ?Listening = null,
};

pub const AsyncSum = struct {
    result: tensor_types.Array = .{},
    seq: u64 = 0,
    owns_result: bool = false,
    active: bool = false,
    passthrough: bool = false,

    pub fn deinit(self: *AsyncSum) void {
        if (!self.active) return;
        call_mod.call("tp_asyncSumDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }
};

// ── Inline 0-ns Hot Predicates & Cell Accessors ────────────────────────────

pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub inline fn setPlannedSize(world_size: u32) void {
    shared().planned_size = @max(world_size, 1);
}

pub inline fn setLocalForward(value: bool) bool {
    const slot = local_forward_tls.get();
    const previous = slot.*;
    slot.* = value;
    return previous;
}

pub inline fn effSize() u32 {
    if (local_forward_tls.get().*) return 1;
    if (shared().size > 1) return shared().size;
    return shared().planned_size;
}

pub inline fn phase() TpLifecyclePhase {
    return shared().phase.load(.seq_cst);
}

pub inline fn sessionEpoch() TpSessionEpoch {
    return TpSessionEpoch.fromRaw(shared().session_epoch.load(.acquire));
}

pub inline fn configured() bool {
    return @atomicLoad(u32, &shared().size, .acquire) > 1 and shared().grp_live.load(.acquire);
}

pub inline fn isLost() bool {
    const p = phase();
    if (p.isLost()) return true;
    if (p.isLeaving()) return false;
    return shared().rdma_err_seq.load(.acquire) != 0 and @atomicLoad(u32, &shared().size, .acquire) > 1;
}

pub inline fn isReconnecting() bool {
    return phase().isReconnecting();
}

/// Clears the post-reconnect health gate (`reconnecting_reset_cache -> active`) once state reset completes.
/// Preserves `.lost` or `.leaving` if a failure or cancel raced during reset.
pub inline fn finishReconnect() void {
    _ = shared().phase.cmpxchgStrong(.reconnecting_reset_cache, .active, .seq_cst, .seq_cst);
}

/// Flicker-free `/health` fault predicate driven directly by the single atomic `TpLifecyclePhase`.
pub inline fn isHealthLost() bool {
    const p = phase();
    if (p.isLeaving()) return false;
    if (p.isHealthLost()) return true;
    return shared().rdma_err_seq.load(.acquire) != 0 and @atomicLoad(u32, &shared().size, .acquire) > 1;
}

pub inline fn shouldPollIdleHealth() bool {
    return configured() and isLead() and phase() == .active and !isShuttingDown() and shared().rdma_err_seq.load(.acquire) == 0;
}

pub inline fn on() bool {
    if (local_forward_tls.get().*) return false;
    if (configured() and phase().canLeadCollectives() and shared().rdma_err_seq.load(.acquire) == 0) return true;
    return shared().planned_size > 1 and core.dryOn();
}

pub inline fn isLead() bool {
    return shared().rank == 0;
}

pub inline fn isFollower() bool {
    return @atomicLoad(u32, &shared().size, .acquire) > 1 and shared().rank > 0;
}

pub inline fn setSuppressLead(on_val: bool) void {
    shared().suppress_lead = on_val;
}

pub inline fn leadSuppressed() bool {
    return shared().suppress_lead;
}

pub inline fn leaving() bool {
    return phase().isLeaving();
}

pub inline fn markShutdown() void {
    shared().shutting_down.store(true, .seq_cst);
}

pub inline fn isShuttingDown() bool {
    return shared().shutting_down.load(.acquire);
}

pub inline fn canLeadLive() bool {
    return configured() and phase().canLeadCollectives() and shared().rdma_err_seq.load(.acquire) == 0 and !shared().shutting_down.load(.acquire) and !core.dryOn() and isLead() and !leadSuppressed() and shared().lead_tid == std.Thread.getCurrentId();
}

pub inline fn setOnLostHook(hook: ?OnLostFn) void {
    shared().on_lost_hook.store(hook, .release);
}

pub inline fn swapOnLostHook(hook: ?OnLostFn) ?OnLostFn {
    return shared().on_lost_hook.swap(hook, .acq_rel);
}

pub inline fn setOnLostFatalHook(hook: ?OnLostFn) void {
    shared().on_lost_fatal_hook.store(hook, .release);
}

pub inline fn swapOnLostFatalHook(hook: ?OnLostFn) ?OnLostFn {
    return shared().on_lost_fatal_hook.swap(hook, .acq_rel);
}

pub inline fn notifyLostFatal() void {
    if (shared().on_lost_fatal_hook.load(.acquire)) |hook| hook();
}

pub inline fn resetStats() void {
    shared().sums.store(0, .monotonic);
    shared().sum_bytes.store(0, .monotonic);
}

pub inline fn bytes() u64 {
    return shared().sum_bytes.load(.monotonic);
}

// ── Cross-Unit C-ABI Dispatch ──────────────────────────────────────────────

pub fn logOverlapStats(rows: usize) void {
    call_mod.call("tp_logOverlapStats", .{rows});
}

pub fn setConfig(allocator: std.mem.Allocator, ov: ConfigOverrides) !void {
    return call_mod.call("tp_setConfig", .{ allocator, ov.rank, ov.world_size, ov.coordinator, ov.ibv_devices, ov.config_digest });
}

pub fn clearConfig() void {
    call_mod.call("tp_clearConfig", .{});
}

pub fn validateConfig(ov: ConfigOverrides) !slice_plan.RankSize {
    return call_mod.call("tp_validateConfig", .{ ov.rank, ov.world_size, ov.coordinator, ov.ibv_devices, ov.config_digest });
}

pub fn firstLostErrorName() ?[]const u8 {
    return call_mod.call("tp_firstLostErrorName", .{});
}

pub fn firstLostError() ?anyerror {
    const n = firstLostErrorName() orelse return null;
    return err_name.toError(n);
}

pub fn markLostWith(err: ?anyerror, context: []const u8) void {
    const ename: ?[]const u8 = if (err) |e| err_name.format(e) else null;
    call_mod.call("tp_markLostWithName", .{ ename, context });
}

pub fn markLost() void {
    call_mod.call("tp_markLostWithName", .{ @as(?[]const u8, null), @as([]const u8, "mark_lost") });
}

pub fn init(allocator: std.mem.Allocator) !void {
    return call_mod.call("tp_init", .{allocator});
}

pub fn form(allocator: std.mem.Allocator, spec: FormSpec) !void {
    const l_ctx: ?*anyopaque = if (spec.listening) |l| l.ctx else null;
    const l_fn: ?*const fn (*anyopaque) callconv(.c) void = if (spec.listening) |l| l.ready else null;
    return call_mod.call("tp_form", .{ allocator, spec.rank, spec.world_size, spec.coordinator, spec.ibv_devices, spec.config_digest, spec.deadline_ms, l_ctx, l_fn });
}

pub fn release() error{TpTeardownFailed}!void {
    call_mod.call("tp_release", .{}) catch |err| switch (err) {
        error.TpTeardownFailed => return error.TpTeardownFailed,
        else => return error.TpTeardownFailed,
    };
}

pub fn cancelLink() void {
    call_mod.call("tp_cancelLink", .{});
}

pub fn cancelForShutdown() void {
    call_mod.call("tp_cancelForShutdown", .{});
}

pub fn deinit() void {
    call_mod.call("tp_deinit", .{});
}

pub fn checkIdleLinkHealth() bool {
    return call_mod.call("tp_checkIdleLinkHealth", .{});
}

pub fn reconnect(allocator: std.mem.Allocator, window_ms: u64) !void {
    return call_mod.call("tp_reconnect", .{ allocator, window_ms, false });
}

/// Same as `reconnect`, but leaves `isReconnecting() == true` on success so `/health` stays 503
/// until the caller finishes post-reconnect state reset (`resetCache`) and calls `finishReconnect()`.
pub fn reconnectHoldingHealth(allocator: std.mem.Allocator, window_ms: u64) !void {
    return call_mod.call("tp_reconnect", .{ allocator, window_ms, true });
}

pub fn setCollectiveTimeoutNs(ns: u64, cap_only: bool) u64 {
    return call_mod.call("tp_setCollectiveTimeoutNs", .{ ns, cap_only });
}

pub fn waitWorkerIdle() !void {
    return call_mod.call("tp_waitWorkerIdle", .{});
}

// ── Inline Fast-Path Generic Collectives ───────────────────────────────────

const RdmaOpTag = enum(u8) { sum = 0, all_gather = 1 };

fn passCollective(comptime op: RdmaOpTag, comptime allow_concat: bool, sc: anytype, x: tensor_types.Array, esz: u32) !AsyncSum {
    if (comptime (op == .sum or !allow_concat)) return .{ .result = x, .active = true, .passthrough = true };
    if (esz <= 1) return .{ .result = x, .active = true, .passthrough = true };
    var parts: [MAX_PEERS]tensor_types.Array = undefined;
    for (parts[0..esz]) |*p| p.* = x;
    return .{ .result = try sc.concat(parts[0..esz], 0), .active = true, .passthrough = true };
}

fn execCollective(
    comptime op: RdmaOpTag,
    sc: anytype,
    x: tensor_types.Array,
    comptime force_commit: bool,
    comptime sum_off_passthrough: bool,
) !AsyncSum {
    if (isLost()) return error.TpLost;
    if (comptime build_options.test_seams) {
        const ScT = switch (@typeInfo(@TypeOf(sc))) {
            .pointer => |p| p.child,
            else => @TypeOf(sc),
        };
        if (comptime @hasDecl(ScT, "concat")) {
            if (shared().loopback_all_gather_for_test and op == .all_gather and !core.dryOn() and effSize() > 1) {
                return passCollective(op, true, sc, x, effSize());
            }
        }
    }
    if (!configured() and !(shared().planned_size > 1 and core.dryOn())) return passCollective(op, false, sc, x, 1);
    const esz = effSize();
    if (sum_off_passthrough and shared().tp_sum_off and !core.dryOn()) return passCollective(op, sum_off_passthrough, sc, x, esz);
    if (esz <= 1) return passCollective(op, false, sc, x, 1);

    const xc = try sc.contiguous(x);
    var out_h: AsyncSum = .{};
    try call_mod.call("tp_execCollective", .{ @backingInt(op), xc, force_commit, esz, @as(*anyopaque, @ptrCast(&out_h)) });
    return out_h;
}

fn collective(comptime is_sum: bool, sc: anytype, x: tensor_types.Array) !tensor_types.Array {
    var h = try execCollective(if (is_sum) .sum else .all_gather, sc, x, false, is_sum);
    if (h.passthrough) {
        h.active = false;
        return h.result;
    }
    errdefer h.deinit();
    h.owns_result = false;
    const kept = try sc.keep(h.result);
    h.active = false;
    return kept;
}

pub fn sumBegin(sc: anytype, x: tensor_types.Array) !AsyncSum {
    return execCollective(.sum, sc, x, true, true);
}

pub fn allGatherBegin(sc: anytype, x: tensor_types.Array) !AsyncSum {
    return execCollective(.all_gather, sc, x, true, true);
}

pub fn sumAwait(sc: anytype, h: *AsyncSum) !tensor_types.Array {
    if (!h.active) return error.TpInvalidHandle;
    if (h.passthrough) {
        h.active = false;
        return h.result;
    }
    try call_mod.call("tp_waitAsyncSum", .{@as(*anyopaque, @ptrCast(h))});
    const y = h.result;
    h.owns_result = false;
    const kept = sc.keep(y) catch |e| {
        h.deinit();
        return e;
    };
    h.active = false;
    h.result = .{};
    return kept;
}

pub fn allGatherAwait(sc: anytype, h: *AsyncSum) !tensor_types.Array {
    return sumAwait(sc, h);
}

pub fn sum(sc: anytype, x: tensor_types.Array) !tensor_types.Array {
    return collective(true, sc, x);
}

pub fn allGather(sc: anytype, x: tensor_types.Array) !tensor_types.Array {
    return collective(false, sc, x);
}

pub fn allGatherBytes(gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize) !GatheredBytes {
    var out: GatheredBytes = .{ .data = &.{} };
    try call_mod.call("tp_allGatherBytes", .{ gpa, local, max_peer_bytes, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn bcastBytes(buf: []u8) !void {
    return call_mod.call("tp_bcastBytes", .{buf});
}

pub fn barrier() !void {
    return call_mod.call("tp_barrier", .{});
}

pub fn minU32(val: u32) !u32 {
    return call_mod.call("tp_minU32", .{val});
}

pub fn minUsize(val: usize) !usize {
    return call_mod.call("tp_minUsize", .{val});
}

pub fn queue(kind: Book, args: [4]u32) !void {
    return call_mod.call("tp_queue", .{ kind, args });
}

pub fn lead(op: Op, hdr_in: Header, payload: []const u32) !void {
    return call_mod.call("tp_lead", .{ op, hdr_in, payload });
}

/// Broadcasts a single typed `.drop_req` RPC for `rid` when live leader.
pub fn leadDropReq(rid: u64) void {
    if (rid == 0 or !canLeadLive()) return;
    lead(.drop_req, (Header{}).withReqId(rid), &.{}) catch {};
}

/// Broadcasts a single typed `.finish_group` RPC packing all `entries` in one wire frame.
pub fn leadFinishGroup(allocator: std.mem.Allocator, entries: []const FinishGroupEntry, flags: u32) !void {
    const n_words = try rpc.finishGroupWords(entries.len);
    var stack_buf: [1 + 16 * FinishGroupEntry.words]u32 = undefined;
    var heap_buf: ?[]u32 = null;
    defer if (heap_buf) |h| allocator.free(h);
    const body = if (n_words <= stack_buf.len) stack_buf[0..n_words] else blk: {
        const h = try allocator.alloc(u32, n_words);
        heap_buf = h;
        break :blk h;
    };
    rpc.encodeFinishGroup(entries, body);
    const msg: TpRpcMsg = .{ .finish_group = .{ .entries = entries, .flags = flags } };
    try lead(.finish_group, msg.toHeader(), body);
}

/// Broadcasts a strongly-typed `TpRpcMsg` (validating `EpochedSnapId` on `.snap_restore`).
pub fn leadMsg(allocator: std.mem.Allocator, msg: TpRpcMsg) !void {
    switch (msg) {
        .finish_group => |fg| return leadFinishGroup(allocator, fg.entries, fg.flags),
        .snap_restore => |sr| {
            const cur = sessionEpoch();
            if (!sr.cp_snap.matches(cur) or !sr.rows_snap.matches(cur)) return error.TpStaleSnapshot;
            const body = rpc.encodeSnapRestoreMsg(sr);
            return lead(.restore_state, msg.toHeader(), &body);
        },
        .begin_group => |bg| return lead(.begin_group, msg.toHeader(), bg.payload),
        .verify => |v| return lead(.verify, msg.toHeader(), v.ids),
        .prefill => |p| return lead(.prefill, msg.toHeader(), p.body),
        .forward_rows => |fr| return lead(.forward_rows, msg.toHeader(), fr.body),
        else => return lead(msg.op(), msg.toHeader(), &.{}),
    }
}

pub fn abortWarm() void {
    call_mod.call("tp_abortWarm", .{});
}

/// Mandatory single follower gateway: executes the TP follower event loop inside `expert_io_tp.o`
/// with `SuppressLeadGuard`, bookkeeping validation, and typed `FollowerContract` dispatch.
pub fn runFollower(allocator: std.mem.Allocator, fc: FollowerContract, stop_on_warm: bool) !void {
    return call_mod.call("tp_runFollower", .{ allocator, &fc, stop_on_warm });
}

/// Shared Cooler TP follower gateway executed inside `expert_io_tp.o` (`Hy4Follower` / `Qwen4Follower`).
pub fn runCoolerFollower(allocator: std.mem.Allocator, ctx: *anyopaque, ops: CoolerFollowerOps, stop_on_warm: bool) !void {
    return call_mod.call("tp_runCoolerFollower", .{ allocator, ctx, &ops, stop_on_warm });
}

/// Mandatory single typed Leader RPC Gateway (all heavy wire execution lives in `expert_io_tp.o`).
/// Enforced across all arch folders (`src/{dsv41,mistral5,qwen4,hy4flash}/*`) via `scripts/unit_closure.py`.
pub const leader = struct {
    fn guardDropCb(_: ?*anyopaque, rid: TpReqId, is_batch: bool) void {
        if (is_batch) {
            call_mod.call("tp_leaderDropOpenRound", .{});
        } else {
            dropGroup(rid) catch {};
        }
    }

    fn guardFinishCb(
        _: ?*anyopaque,
        allocator: std.mem.Allocator,
        entries: []const FinishGroupEntry,
        flags: u32,
        stamp: GroupRoundStamp,
    ) anyerror!void {
        return call_mod.call("tp_leaderFinishGroupWithStamp", .{ allocator, entries, flags, stamp });
    }

    pub fn prefill(opts: PrefillOpts, payload: []const u32) !void {
        return call_mod.call("tp_leaderPrefill", .{ &opts, payload });
    }

    pub fn verify(rid: TpReqId, ids: []const u32, flags: u32) !void {
        return call_mod.call("tp_leaderVerify", .{ rid, ids, flags });
    }

    pub fn forwardRows(count: u32, flags: u32, payload: []const u32) !void {
        return call_mod.call("tp_leaderForwardRows", .{ count, flags, payload });
    }

    pub fn forwardRowsSegs(allocator: std.mem.Allocator, segs: []const ForwardRowSeg, flags: u32) !void {
        return call_mod.call("tp_leaderForwardRowsSegs", .{ allocator, segs, flags });
    }

    pub fn beginGroupVerify(rid: TpReqId, rows: u32, payload: []const u32) !GroupVerifyGuard {
        const stamp = try call_mod.call("tp_leaderBeginGroup", .{ rid, rows, payload });
        return GroupVerifyGuard.armedLeader(stamp, rid, false, null, guardDropCb, null, guardFinishCb);
    }

    pub fn beginGroupVerifyBatch(slots: []const GroupSlot, payloads: ?[]const []const u32) !GroupVerifyGuard {
        if (slots.len == 0 or slots.len > rpc.max_group_slots) return error.SushiTpInvalidPayload;
        if (payloads) |ps| if (ps.len != slots.len) return error.SushiTpInvalidPayload;
        var opened: usize = 0;
        errdefer {
            var i: usize = opened;
            while (i > 0) {
                i -= 1;
                dropGroup(slots[i].rid) catch {};
            }
        }
        var last_stamp: GroupRoundStamp = .none;
        for (slots, 0..) |s, i| {
            const p: []const u32 = if (payloads) |ps| ps[i] else &.{};
            last_stamp = try call_mod.call("tp_leaderBeginGroup", .{ s.rid, s.width, p });
            opened = i + 1;
        }
        return GroupVerifyGuard.armedLeader(last_stamp, slots[0].rid, true, null, guardDropCb, null, guardFinishCb);
    }

    pub fn dropGroup(rid: TpReqId) !void {
        return call_mod.call("tp_leaderDropGroup", .{rid});
    }

    pub fn finishGroup(allocator: std.mem.Allocator, entries: []const FinishGroupEntry, flags: u32) !void {
        return call_mod.call("tp_leaderFinishGroup", .{ allocator, entries, flags });
    }

    pub fn dropReq(rid: TpReqId) void {
        if (!rid.isValid() or !canLeadLive()) return;
        call_mod.call("tp_leaderDropReq", .{rid});
    }

    pub fn reserveReq(rid: TpReqId, pos: u32, goal: u32, payload: []const u32) !void {
        return call_mod.call("tp_leaderReserveReq", .{ rid, pos, goal, payload });
    }

    pub fn restoreState(opts: RestoreStateOpts, payload: []const u32) !void {
        return call_mod.call("tp_leaderRestoreState", .{ &opts, payload });
    }

    pub fn end(rid: TpReqId, accepted: u32) !void {
        return call_mod.call("tp_leaderEnd", .{ rid, accepted });
    }

    pub fn warm(arg: u32) !void {
        return call_mod.call("tp_leaderWarm", .{arg});
    }

    pub fn resetCache() !void {
        return call_mod.call("tp_leaderResetCache", .{});
    }

    pub fn shutdown() !void {
        return call_mod.call("tp_leaderShutdown", .{});
    }

    pub fn snapRestore(rid: TpReqId, cp_snap: EpochedSnapId, rows_snap: EpochedSnapId) !void {
        return call_mod.call("tp_leaderSnapRestore", .{ rid, cp_snap, rows_snap });
    }

    pub fn snapLean(snap: EpochedSnapId) !void {
        return call_mod.call("tp_leaderSnapLean", .{snap});
    }

    pub fn snapFree(snap: EpochedSnapId) !void {
        return call_mod.call("tp_leaderSnapFree", .{snap});
    }

    /// Returns true iff `Spec` declares `pub const drafter_locality = .tp_sharded`.
    pub fn allowsShardedDrafter(comptime Spec: type) bool {
        if (!@hasDecl(Spec, "drafter_locality")) return false;
        if (@TypeOf(Spec.drafter_locality) != Locality) return false;
        return Spec.drafter_locality == .tp_sharded;
    }

    /// Zero-size comptime-gated drafter RPC handle. Calling `shardedDrafter(Spec)` on any model with
    /// `Spec.drafter_locality != .tp_sharded` (`mistral5`, `hy4flash`, `qwen4`) is a hard `@compileError`.
    pub fn ShardedDrafter(comptime Spec: type) type {
        comptime {
            if (!@hasDecl(Spec, "drafter_locality")) {
                @compileError("TP LeaderGateway: " ++ @typeName(Spec) ++ " missing `pub const drafter_locality: Locality`");
            }
            if (@TypeOf(Spec.drafter_locality) != Locality) {
                @compileError("TP LeaderGateway: " ++ @typeName(Spec) ++ ".drafter_locality must have type `tp.Locality`");
            }
            if (Spec.drafter_locality != .tp_sharded) {
                @compileError("TP LeaderGateway: " ++ @typeName(Spec) ++ " has `drafter_locality = ." ++ @tagName(Spec.drafter_locality) ++ "` — `.draft`/`.draft_batch` RPCs are forbidden for rank-0-local drafters");
            }
        }
        return struct {
            pub fn draft(_: @This(), rid: TpReqId, rows: u32, flags: u32, strength_bits: u32, payload: []const u32) !void {
                return call_mod.call("tp_leaderDraft", .{ rid, rows, flags, strength_bits, payload });
            }

            pub fn draftBatch(_: @This(), count: u32, flags: u32, payload: []const u32) !void {
                return call_mod.call("tp_leaderDraftBatch", .{ count, flags, payload });
            }
        };
    }

    pub inline fn shardedDrafter(comptime Spec: type) ShardedDrafter(Spec) {
        return .{};
    }
};

pub fn follow(allocator: std.mem.Allocator, out_body: *std.ArrayList(u32)) !Header {
    return call_mod.call("tp_follow", .{ allocator, out_body });
}
