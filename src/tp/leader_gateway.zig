//! Mandatory single TP leader RPC gateway (compiled inside `expert_io_tp.o`).
//!
//! ALL model architectures broadcast leader->follower RPCs exclusively through `tp.leader.*`
//! (enforced by `scripts/unit_closure.py --strict` forbidding raw `tp.lead(` in arch folders).
//!
//! Guarantees by construction for every model:
//! 1. Typed request handles (`TpReqId`) and zero manual `u32` wire packing in arch modules.
//! 2. Comptime drafter locality guard (`shardedDrafter(Spec)`) that `@compileError`s on
//!    non-`.tp_sharded` models (`mistral5`, `hy4flash`, `qwen4`) so rank-0-local models cannot
//!    compile a stray `.draft` / `.draft_batch` RPC.
//! 3. Auto-incrementing `(round_seq, slots_hash)` lockstep stamping across `.begin_group` ->
//!    `.finish_group`, paired with `GroupVerifyGuard` `defer abortIfUnfinished()` `.drop_group`
//!    guarantees and follower-side `OpenGroupTracker` validation (`error.SushiTpRoundMismatch`).
//! 4. Epoch-checked `EpochedSnapId` gating on `snapRestore`, `snapLean`, and `snapFree`.
const std = @import("std");
const rpc_types = @import("rpc_types.zig");
const contract = @import("contract.zig");
const tp = @import("../tp.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Op = rpc_types.Op;
pub const Book = rpc_types.Book;
pub const Header = rpc_types.Header;
pub const TpReqId = rpc_types.TpReqId;
pub const GroupSlot = rpc_types.GroupSlot;
pub const GroupRoundStamp = rpc_types.GroupRoundStamp;
pub const ForwardRowSeg = rpc_types.ForwardRowSeg;
pub const PrefillOpts = rpc_types.PrefillOpts;
pub const RestoreStateOpts = rpc_types.RestoreStateOpts;
pub const FinishGroupEntry = rpc_types.FinishGroupEntry;
pub const RestoreSub = rpc_types.RestoreSub;
pub const GroupVerifyGuard = rpc_types.GroupVerifyGuard;
pub const TpSessionEpoch = contract.TpSessionEpoch;
pub const EpochedSnapId = contract.EpochedSnapId;
pub const Locality = contract.Locality;

/// Transport-injectable sink used by `LeaderGateway` (live `tp.lead`/`tp.queue` or loopback test).
pub const LeadSink = struct {
    ctx: *anyopaque,
    lead: *const fn (*anyopaque, Op, Header, []const u32) anyerror!void,
    queue: *const fn (*anyopaque, Book, [4]u32) anyerror!void,
    epoch: *const fn (*anyopaque) TpSessionEpoch,
    can_lead: *const fn (*anyopaque) bool,
    /// Optional gate returning false when `lead` would silently no-op (e.g. `!tp.configured()` during
    /// dry-record or standalone TP1) so `round_state` is never mutated by dry/no-op calls.
    is_active: ?*const fn (*anyopaque) bool = null,
};

/// Leader-side lockstep state tracking the currently open grouped verify round.
pub const GroupRoundState = struct {
    mu: std.c.pthread_mutex_t = .{},
    next_round_seq: u32 = 0,
    open_round_seq: u32 = 0,
    open_slots_hash: u32 = 0,
    open_slots: [rpc_types.max_group_slots]GroupSlot = undefined,
    open_len: usize = 0,

    pub fn reset(self: *GroupRoundState) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.open_round_seq = 0;
        self.open_slots_hash = 0;
        self.open_len = 0;
    }

    pub fn beginSlot(self: *GroupRoundState, rid: TpReqId, width: u32) error{ SushiTpInvalidPayload, SushiTpRoundMismatch }!GroupRoundStamp {
        if (width == 0) return error.SushiTpInvalidPayload;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.open_len >= self.open_slots.len) return error.SushiTpRoundMismatch;
        for (self.open_slots[0..self.open_len]) |s| {
            if (s.rid == rid) return error.SushiTpRoundMismatch;
        }
        if (self.open_len == 0) {
            const next = self.next_round_seq +% 1;
            self.next_round_seq = if (next == 0) 1 else next;
            self.open_round_seq = self.next_round_seq;
            self.open_slots_hash = 0;
        }
        self.open_slots[self.open_len] = .{ .rid = rid, .width = width };
        self.open_len += 1;
        self.open_slots_hash +%= rpc_types.hashGroupSlot(rid, width);
        return .{ .round_seq = self.open_round_seq, .slots_hash = self.open_slots_hash };
    }

    pub fn removeSlot(self: *GroupRoundState, rid: TpReqId) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        for (self.open_slots[0..self.open_len], 0..) |s, i| {
            if (s.rid == rid) {
                self.open_slots_hash -%= rpc_types.hashGroupSlot(s.rid, s.width);
                self.open_len -= 1;
                if (i < self.open_len) self.open_slots[i] = self.open_slots[self.open_len];
                if (self.open_len == 0) {
                    self.open_round_seq = 0;
                    self.open_slots_hash = 0;
                }
                return;
            }
        }
    }

    pub fn peekStamp(self: *GroupRoundState) GroupRoundStamp {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{ .round_seq = self.open_round_seq, .slots_hash = self.open_slots_hash };
    }

    pub fn clearOpen(self: *GroupRoundState) void {
        self.reset();
    }

    pub fn popAllOpen(self: *GroupRoundState, out_rids: *[rpc_types.max_group_slots]TpReqId) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const n = self.open_len;
        for (0..n) |i| out_rids[i] = self.open_slots[i].rid;
        self.open_len = 0;
        self.open_round_seq = 0;
        self.open_slots_hash = 0;
        return n;
    }
};

/// Returns true iff `Spec` declares `pub const drafter_locality = .tp_sharded`.
pub fn allowsShardedDrafter(comptime Spec: type) bool {
    if (!@hasDecl(Spec, "drafter_locality")) return false;
    if (@TypeOf(Spec.drafter_locality) != Locality) return false;
    return Spec.drafter_locality == .tp_sharded;
}

/// Comptime-gated zero-size drafter RPC handle. Calling `ShardedDrafter(Spec)` on any model with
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
        gw: *LeaderGateway,

        pub fn draft(self: @This(), rid: TpReqId, rows: u32, flags: u32, strength_bits: u32, payload: []const u32) !void {
            return self.gw.draftUnchecked(rid, rows, flags, strength_bits, payload);
        }

        pub fn draftBatch(self: @This(), count: u32, flags: u32, payload: []const u32) !void {
            return self.gw.draftBatchUnchecked(count, flags, payload);
        }
    };
}

/// Transport-injectable symmetric leader RPC gateway.
pub const LeaderGateway = struct {
    sink: LeadSink,
    round_state: GroupRoundState = .{},

    pub fn init(sink: LeadSink) LeaderGateway {
        return .{ .sink = sink };
    }

    pub fn resetRoundState(self: *LeaderGateway) void {
        self.round_state.reset();
    }

    inline fn sinkActive(self: *const LeaderGateway) bool {
        if (self.sink.is_active) |f| return f(self.sink.ctx);
        return true;
    }

    pub fn shardedDrafter(self: *LeaderGateway, comptime Spec: type) ShardedDrafter(Spec) {
        return .{ .gw = self };
    }

    pub fn prefill(self: *LeaderGateway, opts: PrefillOpts, payload: []const u32) !void {
        var hdr: Header = .{
            .rows = opts.rows,
            .flags = opts.flags,
            .strength_bits = opts.strength_bits,
        };
        if (opts.rid.isValid()) hdr = hdr.withReqHandle(opts.rid);
        if (opts.reserve_tokens > 0) hdr = hdr.withPrefillReserveTokens(opts.reserve_tokens);
        if (opts.media) |m| m.applyToHeader(&hdr);
        return self.sink.lead(self.sink.ctx, .prefill, hdr, payload);
    }

    pub fn verify(self: *LeaderGateway, rid: TpReqId, ids: []const u32, flags: u32) !void {
        const rows_u32 = std.math.cast(u32, ids.len) orelse return error.SushiTpInvalidPayload;
        const hdr = (Header{ .rows = rows_u32, .flags = flags }).withReqHandle(rid);
        return self.sink.lead(self.sink.ctx, .verify, hdr, ids);
    }

    pub fn forwardRows(self: *LeaderGateway, count: u32, flags: u32, payload: []const u32) !void {
        return self.sink.lead(self.sink.ctx, .forward_rows, .{ .rows = count, .flags = flags }, payload);
    }

    /// Packs `segs` into the shared `CoolerFollower` wire format `[count, {rid_lo, rid_hi, n_ids, ids...}...]`
    /// inside `expert_io_tp.o` and broadcasts ONE `.forward_rows` RPC.
    pub fn forwardRowsSegs(self: *LeaderGateway, allocator: std.mem.Allocator, segs: []const ForwardRowSeg, flags: u32) !void {
        const count_u32 = std.math.cast(u32, segs.len) orelse return error.SushiTpInvalidPayload;
        var total_words: usize = 1;
        for (segs) |sg| {
            _ = std.math.cast(u32, sg.ids.len) orelse return error.SushiTpInvalidPayload;
            total_words = std.math.add(usize, total_words, 3) catch return error.SushiTpInvalidPayload;
            total_words = std.math.add(usize, total_words, sg.ids.len) catch return error.SushiTpInvalidPayload;
        }
        var stack_buf: [128]u32 = undefined;
        var heap_buf: ?[]u32 = null;
        defer if (heap_buf) |h| allocator.free(h);
        const body = if (total_words <= stack_buf.len) stack_buf[0..total_words] else blk: {
            const h = try allocator.alloc(u32, total_words);
            heap_buf = h;
            break :blk h;
        };
        body[0] = count_u32;
        var at: usize = 1;
        for (segs) |sg| {
            const rw = rpc_types.packU64(sg.rid.toU64());
            body[at] = rw[0];
            body[at + 1] = rw[1];
            body[at + 2] = @intCast(sg.ids.len);
            at += 3;
            @memcpy(body[at..][0..sg.ids.len], sg.ids);
            at += sg.ids.len;
        }
        return self.sink.lead(self.sink.ctx, .forward_rows, .{ .rows = count_u32, .flags = flags }, body);
    }

    /// Opens one slot in the current grouped verify round, stamps `(round_seq, slots_hash)` onto `.begin_group`,
    /// and returns the stamp (rolling back leader round state if the transport broadcast fails).
    /// When the sink is inactive (e.g. `!tp.configured()` during dry-record/TP1), returns `.none` without
    /// mutating `round_state`.
    pub fn beginGroupVerifyRaw(self: *LeaderGateway, rid: TpReqId, rows: u32, payload: []const u32) !GroupRoundStamp {
        if (!self.sinkActive()) return .none;
        const stamp = try self.round_state.beginSlot(rid, rows);
        errdefer self.round_state.removeSlot(rid);
        const hdr = (Header{ .rows = rows }).withReqHandle(rid).withGroupRound(stamp);
        try self.sink.lead(self.sink.ctx, .begin_group, hdr, payload);
        return stamp;
    }

    fn guardDropCb(raw: ?*anyopaque, rid: TpReqId, is_batch: bool) void {
        const self: *LeaderGateway = @ptrCast(@alignCast(raw.?));
        if (is_batch) {
            self.dropOpenRound();
        } else {
            self.dropGroup(rid) catch {};
        }
    }

    fn guardFinishCb(
        raw: ?*anyopaque,
        allocator: std.mem.Allocator,
        entries: []const FinishGroupEntry,
        flags: u32,
        stamp: GroupRoundStamp,
    ) anyerror!void {
        const self: *LeaderGateway = @ptrCast(@alignCast(raw.?));
        if (!self.sinkActive()) return;
        if (!stamp.isStamped()) return self.finishGroupWithStamp(allocator, entries, flags, stamp);
        const live_stamp = self.round_state.peekStamp();
        if (!live_stamp.isStamped() or live_stamp.round_seq != stamp.round_seq) return error.SushiTpRoundMismatch;
        return self.finishGroupWithStamp(allocator, entries, flags, live_stamp);
    }

    /// Opens a slot in the current grouped verify round and returns an armed `GroupVerifyGuard`
    /// whose `finish(...)` echoes `(round_seq, slots_hash)` and whose `defer abortIfUnfinished()`
    /// guarantees `.drop_group` is sent on leader error.
    pub fn beginGroupVerify(self: *LeaderGateway, rid: TpReqId, rows: u32, payload: []const u32) !GroupVerifyGuard {
        const stamp = try self.beginGroupVerifyRaw(rid, rows, payload);
        return GroupVerifyGuard.armedLeader(stamp, rid, false, @ptrCast(self), guardDropCb, @ptrCast(self), guardFinishCb);
    }

    /// Opens an entire batch of `(rid, width)` slots under one shared `round_seq` and returns ONE
    /// armed `GroupVerifyGuard` covering the whole batch (on partial failure or `abortIfUnfinished`,
    /// `.drop_group` is sent for every opened slot).
    pub fn beginGroupVerifyBatch(
        self: *LeaderGateway,
        slots: []const GroupSlot,
        payloads: ?[]const []const u32,
    ) !GroupVerifyGuard {
        if (slots.len == 0 or slots.len > rpc_types.max_group_slots) return error.SushiTpInvalidPayload;
        if (payloads) |ps| if (ps.len != slots.len) return error.SushiTpInvalidPayload;
        var opened: usize = 0;
        errdefer {
            var i: usize = opened;
            while (i > 0) {
                i -= 1;
                self.dropGroup(slots[i].rid) catch {};
            }
        }
        var last_stamp: GroupRoundStamp = .none;
        for (slots, 0..) |s, i| {
            const p: []const u32 = if (payloads) |ps| ps[i] else &.{};
            last_stamp = try self.beginGroupVerifyRaw(s.rid, s.width, p);
            opened = i + 1;
        }
        return GroupVerifyGuard.armedLeader(last_stamp, slots[0].rid, true, @ptrCast(self), guardDropCb, @ptrCast(self), guardFinishCb);
    }

    /// Broadcasts ONE `.finish_group` RPC stamping the currently open `(round_seq, slots_hash)`
    /// (and clearing the leader's open round state on send).
    pub fn finishGroup(self: *LeaderGateway, allocator: std.mem.Allocator, entries: []const FinishGroupEntry, flags: u32) !void {
        const stamp = self.round_state.peekStamp();
        return self.finishGroupWithStamp(allocator, entries, flags, stamp);
    }

    /// Broadcasts ONE `.finish_group` RPC echoing an explicit `stamp` (`(round_seq, slots_hash)`).
    pub fn finishGroupWithStamp(
        self: *LeaderGateway,
        allocator: std.mem.Allocator,
        entries: []const FinishGroupEntry,
        flags: u32,
        stamp: GroupRoundStamp,
    ) !void {
        if (!self.sinkActive()) return;
        const n_words = try rpc_types.finishGroupWords(entries.len);
        var stack_buf: [1 + 16 * FinishGroupEntry.words]u32 = undefined;
        var heap_buf: ?[]u32 = null;
        defer if (heap_buf) |h| allocator.free(h);
        const body = if (n_words <= stack_buf.len) stack_buf[0..n_words] else blk: {
            const h = try allocator.alloc(u32, n_words);
            heap_buf = h;
            break :blk h;
        };
        rpc_types.encodeFinishGroup(entries, body);
        const hdr = (Header{ .rows = @intCast(entries.len), .flags = flags }).withGroupRound(stamp);
        try self.sink.lead(self.sink.ctx, .finish_group, hdr, body);
        self.round_state.clearOpen();
    }

    pub fn dropGroup(self: *LeaderGateway, rid: TpReqId) !void {
        if (!self.sinkActive()) return;
        self.round_state.removeSlot(rid);
        return self.sink.lead(self.sink.ctx, .drop_group, (Header{}).withReqHandle(rid), &.{});
    }

    pub fn dropOpenRound(self: *LeaderGateway) void {
        if (!self.sinkActive()) return;
        var rids: [rpc_types.max_group_slots]TpReqId = undefined;
        const n = self.round_state.popAllOpen(&rids);
        for (rids[0..n]) |rid| {
            self.sink.lead(self.sink.ctx, .drop_group, (Header{}).withReqHandle(rid), &.{}) catch {};
        }
    }

    pub fn dropReq(self: *LeaderGateway, rid: TpReqId) void {
        if (!rid.isValid() or !self.sink.can_lead(self.sink.ctx)) return;
        self.round_state.removeSlot(rid);
        self.sink.lead(self.sink.ctx, .drop_req, (Header{}).withReqHandle(rid), &.{}) catch {};
    }

    pub fn reserveReq(self: *LeaderGateway, rid: TpReqId, pos: u32, goal: u32, payload: []const u32) !void {
        const hdr = (Header{ .rows = goal, .flags = pos }).withReqHandle(rid);
        return self.sink.lead(self.sink.ctx, .reserve_req, hdr, payload);
    }

    pub fn restoreState(self: *LeaderGateway, opts: RestoreStateOpts, payload: []const u32) !void {
        const hdr: Header = .{
            .pos = opts.pos,
            .rows = opts.rows,
            .arg = opts.arg,
            .flags = opts.flags,
            .strength_bits = opts.strength_bits,
        };
        return self.sink.lead(self.sink.ctx, .restore_state, hdr, payload);
    }

    pub fn end(self: *LeaderGateway, rid: TpReqId, accepted: u32) !void {
        const hdr = (Header{ .prev_accepted = accepted }).withReqHandle(rid);
        return self.sink.lead(self.sink.ctx, .end, hdr, &.{});
    }

    pub fn warm(self: *LeaderGateway, arg: u32) !void {
        return self.sink.lead(self.sink.ctx, .warm, .{ .arg = arg }, &.{});
    }

    pub fn resetCache(self: *LeaderGateway) !void {
        self.round_state.reset();
        return self.sink.lead(self.sink.ctx, .reset_cache, .{}, &.{});
    }

    pub fn shutdown(self: *LeaderGateway) !void {
        self.round_state.reset();
        return self.sink.lead(self.sink.ctx, .shutdown, .{}, &.{});
    }

    /// Epoch-checked `.restore_state` (`RestoreSub.snap_restore`) RPC.
    /// Rejects stale pre-reconnect snapshots with `error.TpStaleSnapshot` before touching the wire.
    pub fn snapRestore(self: *LeaderGateway, rid: TpReqId, cp_snap: EpochedSnapId, rows_snap: EpochedSnapId) !void {
        const cur = self.sink.epoch(self.sink.ctx);
        if (!cp_snap.matches(cur) or !rows_snap.matches(cur)) return error.TpStaleSnapshot;
        const body = rpc_types.encodeSnapRestoreMsg(.{
            .rid = rid.toU64(),
            .cp_snap = cp_snap,
            .rows_snap = rows_snap,
        });
        return self.sink.lead(self.sink.ctx, .restore_state, .{ .flags = @backingInt(RestoreSub.snap_restore) }, &body);
    }

    /// Epoch-checked inline `.snap_slice` bookkeeping record queued onto the next leader RPC.
    pub fn snapLean(self: *LeaderGateway, snap: EpochedSnapId) !void {
        const cur = self.sink.epoch(self.sink.ctx);
        if (!snap.matches(cur)) return error.TpStaleSnapshot;
        const w = rpc_types.packU64(snap.id);
        return self.sink.queue(self.sink.ctx, .snap_slice, .{ w[0], w[1], 0, 0 });
    }

    /// Epoch-checked inline `.snap_free` bookkeeping record queued onto the next leader RPC.
    pub fn snapFree(self: *LeaderGateway, snap: EpochedSnapId) !void {
        const cur = self.sink.epoch(self.sink.ctx);
        if (!snap.matches(cur)) return error.TpStaleSnapshot;
        const w = rpc_types.packU64(snap.id);
        return self.sink.queue(self.sink.ctx, .snap_free, .{ w[0], w[1], 0, 0 });
    }

    /// Internal backend for comptime-gated `ShardedDrafter(Spec).draft(...)`.
    pub fn draftUnchecked(self: *LeaderGateway, rid: TpReqId, rows: u32, flags: u32, strength_bits: u32, payload: []const u32) !void {
        const hdr = (Header{ .rows = rows, .flags = flags, .strength_bits = strength_bits }).withReqHandle(rid);
        return self.sink.lead(self.sink.ctx, .draft, hdr, payload);
    }

    /// Internal backend for comptime-gated `ShardedDrafter(Spec).draftBatch(...)`.
    pub fn draftBatchUnchecked(self: *LeaderGateway, count: u32, flags: u32, payload: []const u32) !void {
        return self.sink.lead(self.sink.ctx, .draft_batch, .{ .rows = count, .flags = flags }, payload);
    }
};

// ── Live Process-Global LeaderGateway (owned by `expert_io_tp.o`) ──────────

var live_dummy: u8 = 0;

fn liveLead(_: *anyopaque, op: Op, hdr: Header, payload: []const u32) anyerror!void {
    return tp.lead(op, hdr, payload);
}

fn liveQueue(_: *anyopaque, kind: Book, args: [4]u32) anyerror!void {
    return tp.queue(kind, args);
}

fn liveEpoch(_: *anyopaque) TpSessionEpoch {
    return tp.sessionEpoch();
}

fn liveCanLead(_: *anyopaque) bool {
    return tp.canLeadLive();
}

fn liveActive(_: *anyopaque) bool {
    return tp.isLost() or (tp.configured() and tp.isLead() and !@import("../tensor/core.zig").dryOn());
}

var live_gateway: LeaderGateway = LeaderGateway.init(.{
    .ctx = @ptrCast(&live_dummy),
    .lead = liveLead,
    .queue = liveQueue,
    .epoch = liveEpoch,
    .can_lead = liveCanLead,
    .is_active = liveActive,
});

pub fn live() *LeaderGateway {
    return &live_gateway;
}

pub fn resetLiveRoundState() void {
    live_gateway.resetRoundState();
}

// ── Pure-Host Unit Tests ──────────────────────────────────────────────────

test "leader_gateway: TpReqId, GroupRoundStamp, shardedDrafter comptime gate, and epoch checks" {
    const t = std.testing;
    const Rec = struct {
        op: Op,
        hdr: Header,
        payload_len: usize,
    };
    const MockSink = struct {
        recs: [16]Rec = undefined,
        rec_len: usize = 0,
        books: [8]Book = undefined,
        book_len: usize = 0,
        epoch: TpSessionEpoch,
        can_lead_flag: bool = true,
        fail_next: bool = false,

        fn lead(raw: *anyopaque, op: Op, hdr: Header, payload: []const u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.fail_next) return error.TpLost;
            self.recs[self.rec_len] = .{ .op = op, .hdr = hdr, .payload_len = payload.len };
            self.rec_len += 1;
        }
        fn queue(raw: *anyopaque, kind: Book, _: [4]u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.books[self.book_len] = kind;
            self.book_len += 1;
        }
        fn getEpoch(raw: *anyopaque) TpSessionEpoch {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.epoch;
        }
        fn canLead(raw: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.can_lead_flag;
        }
        fn sink(self: *@This()) LeadSink {
            return .{ .ctx = @ptrCast(self), .lead = lead, .queue = queue, .epoch = getEpoch, .can_lead = canLead };
        }
    };

    const e1 = TpSessionEpoch.invalid.next();
    const e2 = e1.next();
    var ms: MockSink = .{ .epoch = e1 };
    var gw = LeaderGateway.init(ms.sink());

    // 1. Comptime shardedDrafter gate accepts .tp_sharded and rejects .rank0_local.
    const ShardedSpec = struct {
        pub const drafter_locality: Locality = .tp_sharded;
    };
    const LocalSpec = struct {
        pub const drafter_locality: Locality = .rank0_local;
    };
    try t.expect(comptime allowsShardedDrafter(ShardedSpec));
    try t.expect(!(comptime allowsShardedDrafter(LocalSpec)));
    const drafter = gw.shardedDrafter(ShardedSpec);
    try drafter.draft(TpReqId.fromU64(0x55), 4, 1, 0, &.{99});
    try t.expectEqual(Op.draft, ms.recs[0].op);
    try t.expectEqual(@as(u64, 0x55), ms.recs[0].hdr.reqId());

    // 2. GroupVerifyGuard stamps round_seq + slots_hash and echoes on finish; abortIfUnfinished sends .drop_group.
    {
        var g = try gw.beginGroupVerify(TpReqId.fromU64(0xA1), 4, &.{ 1, 2, 3, 4 });
        defer g.abortIfUnfinished();
        const st = g.roundStamp();
        try t.expectEqual(@as(u32, 1), st.round_seq);
        try t.expectEqual(rpc_types.hashGroupSlot(TpReqId.fromU64(0xA1), 4), st.slots_hash);
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(TpReqId.fromU64(0xA1), 2)};
        try g.finish(t.allocator, &entries, 0);
        try t.expectEqual(Op.finish_group, ms.recs[ms.rec_len - 1].op);
        try t.expect(st.eql(ms.recs[ms.rec_len - 1].hdr.groupRound()));
    }
    const after_finish_n = ms.rec_len;
    {
        var g = try gw.beginGroupVerify(TpReqId.fromU64(0xB2), 3, &.{ 7, 8, 9 });
        defer g.abortIfUnfinished();
        try t.expectEqual(@as(u32, 2), g.roundStamp().round_seq);
        // Simulate early exit without calling finish(): defer must emit .drop_group.
    }
    try t.expectEqual(after_finish_n + 2, ms.rec_len);
    try t.expectEqual(Op.drop_group, ms.recs[ms.rec_len - 1].op);
    try t.expectEqual(@as(u64, 0xB2), ms.recs[ms.rec_len - 1].hdr.reqId());

    // 3. EpochedSnapId stale-epoch rejection on snapRestore, snapLean, snapFree.
    const live_snap: EpochedSnapId = .{ .epoch = e1, .id = 10 };
    const stale_snap: EpochedSnapId = .{ .epoch = e2, .id = 10 };
    try gw.snapLean(live_snap);
    try gw.snapFree(live_snap);
    try gw.snapRestore(TpReqId.fromU64(0x1), live_snap, live_snap);
    try t.expectEqual(@as(usize, 2), ms.book_len);
    try expectError(error.TpStaleSnapshot, gw.snapLean(stale_snap));
    try expectError(error.TpStaleSnapshot, gw.snapFree(stale_snap));
    try expectError(error.TpStaleSnapshot, gw.snapRestore(TpReqId.fromU64(0x1), stale_snap, live_snap));
    try expectError(error.TpStaleSnapshot, gw.snapRestore(TpReqId.fromU64(0x1), live_snap, stale_snap));

    // 4. Inactive sink (e.g. dry-record / !tp.configured()) never mutates round_state or emits packets.
    const DrySink = struct {
        active: bool = false,
        sends: usize = 0,
        fn lead(raw: *anyopaque, _: Op, _: Header, _: []const u32) anyerror!void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.sends += 1;
        }
        fn queue(_: *anyopaque, _: Book, _: [4]u32) anyerror!void {}
        fn getEpoch(_: *anyopaque) TpSessionEpoch {
            return TpSessionEpoch.invalid.next();
        }
        fn canLead(_: *anyopaque) bool {
            return false;
        }
        fn isActive(raw: *anyopaque) bool {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return s.active;
        }
    };
    var ds: DrySink = .{};
    var dry_gw = LeaderGateway.init(.{
        .ctx = @ptrCast(&ds),
        .lead = DrySink.lead,
        .queue = DrySink.queue,
        .epoch = DrySink.getEpoch,
        .can_lead = DrySink.canLead,
        .is_active = DrySink.isActive,
    });
    var dry_g = try dry_gw.beginGroupVerify(TpReqId.fromU64(0xDEAD), 4, &.{ 1, 2, 3, 4 });
    try t.expect(!dry_g.roundStamp().isStamped());
    try t.expect(!dry_gw.round_state.peekStamp().isStamped());
    dry_g.abortIfUnfinished();
    try t.expectEqual(@as(usize, 0), ds.sends);

    // Once active (e.g. after bringUp), first live round starts cleanly at round_seq == 1.
    ds.active = true;
    var live_g = try dry_gw.beginGroupVerify(TpReqId.fromU64(0x1234), 3, &.{ 1, 2, 3 });
    defer live_g.abortIfUnfinished();
    try t.expectEqual(@as(u32, 1), live_g.roundStamp().round_seq);
    try t.expectEqual(@as(usize, 1), ds.sends);
}
