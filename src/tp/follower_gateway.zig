//! Mandatory single TP follower RPC gateway (compiled inside `expert_io_tp.o`).
//!
//! ALL model architectures connect to the TP follower loop exclusively through `runFollower`
//! (enforced by `scripts/unit_closure.py --strict` forbidding raw `tp.follow(` in arch files).
//!
//! Guarantees by construction for every model:
//! 1. `SuppressLeadGuard` suppresses nested `tp.lead(...)` calls for the entire follower loop
//!    and unconditionally restores the prior flag on normal return or error unwind.
//! 2. Validates `book_words` framing (`<= body.len` and `% record_words == 0`) once and decodes
//!    `.snap_slice` / `.snap_free` bookkeeping records as epoch-stamped `EpochedSnapId`.
//! 3. Validates `Header` `Op` tag, `MediaMeta` dimensions/overflow, `.verify` row count,
//!    `.finish_group` `FinishGroupEntry` slices, and `.snap_restore` `EpochedSnapId` epoch match
//!    before invoking model callbacks.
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
pub const MediaMeta = rpc_types.MediaMeta;
pub const FinishGroupEntry = rpc_types.FinishGroupEntry;
pub const RestoreSub = rpc_types.RestoreSub;
pub const FollowerContract = rpc_types.FollowerContract;
pub const CoolerFollowerOps = rpc_types.CoolerFollowerOps;
pub const CoolerFollower = rpc_types.CoolerFollower;
pub const TpSessionEpoch = contract.TpSessionEpoch;
pub const EpochedSnapId = contract.EpochedSnapId;

/// Follower-side lockstep tracker for grouped verification rounds (`.begin_group` -> `.finish_group`).
/// Validates `(round_seq, slots_hash)` and slot membership/width bounds before invoking `on_finish_group`,
/// returning `error.SushiTpRoundMismatch` immediately if leader and follower drifted by even 1 slot or 1 token.
pub const OpenGroupTracker = struct {
    active: bool = false,
    round_seq: u32 = 0,
    actual_slots_hash: u32 = 0,
    slots: [rpc_types.max_group_slots]GroupSlot = undefined,
    slots_len: usize = 0,

    pub fn reset(self: *OpenGroupTracker) void {
        self.active = false;
        self.round_seq = 0;
        self.actual_slots_hash = 0;
        self.slots_len = 0;
    }

    pub fn onBeginGroup(
        self: *OpenGroupTracker,
        stamp: GroupRoundStamp,
        rid: TpReqId,
        width: u32,
    ) error{ SushiTpInvalidPayload, SushiTpRoundMismatch }!void {
        if (width == 0) return error.SushiTpInvalidPayload;
        if (self.slots_len >= self.slots.len) return error.SushiTpRoundMismatch;
        for (self.slots[0..self.slots_len]) |s| {
            if (s.rid == rid) return error.SushiTpRoundMismatch;
        }
        if (stamp.isStamped()) {
            if (self.active) {
                if (self.round_seq != stamp.round_seq) return error.SushiTpRoundMismatch;
            } else {
                if (self.slots_len != 0) return error.SushiTpRoundMismatch;
                self.active = true;
                self.round_seq = stamp.round_seq;
            }
        } else if (self.active) {
            return error.SushiTpRoundMismatch;
        }
        self.slots[self.slots_len] = .{ .rid = rid, .width = width };
        self.slots_len += 1;
        self.actual_slots_hash +%= rpc_types.hashGroupSlot(rid, width);
        if (stamp.isStamped() and self.actual_slots_hash != stamp.slots_hash) {
            self.onDropGroup(rid);
            return error.SushiTpRoundMismatch;
        }
    }

    pub fn onDropGroup(self: *OpenGroupTracker, rid: TpReqId) void {
        for (self.slots[0..self.slots_len], 0..) |s, i| {
            if (s.rid == rid) {
                self.actual_slots_hash -%= rpc_types.hashGroupSlot(s.rid, s.width);
                self.slots_len -= 1;
                if (i < self.slots_len) self.slots[i] = self.slots[self.slots_len];
                if (self.slots_len == 0) self.reset();
                return;
            }
        }
    }

    pub fn validateAndConsumeFinish(
        self: *OpenGroupTracker,
        fin_stamp: GroupRoundStamp,
        entries: []const FinishGroupEntry,
    ) error{SushiTpRoundMismatch}!void {
        if (fin_stamp.isStamped()) {
            if (!self.active) return error.SushiTpRoundMismatch;
            if (self.round_seq != fin_stamp.round_seq) return error.SushiTpRoundMismatch;
            if (self.actual_slots_hash != fin_stamp.slots_hash) return error.SushiTpRoundMismatch;
            if (entries.len != self.slots_len) return error.SushiTpRoundMismatch;
            var matched: [rpc_types.max_group_slots]bool = @splat(false);
            for (entries) |e| {
                const erid = e.reqHandle();
                var found = false;
                for (self.slots[0..self.slots_len], 0..) |s, i| {
                    if (s.rid == erid) {
                        if (matched[i] or e.accepted >= s.width) return error.SushiTpRoundMismatch;
                        matched[i] = true;
                        found = true;
                        break;
                    }
                }
                if (!found) return error.SushiTpRoundMismatch;
            }
            self.reset();
            return;
        }
        if (self.active) return error.SushiTpRoundMismatch;
        self.reset();
    }
};

/// RAII guard that forces `tp.setSuppressLead(true)` for the duration of a follower loop
/// and unconditionally restores the previous suppression state on exit or error.
pub const SuppressLeadGuard = struct {
    prev: bool,
    set_fn: *const fn (bool) void,

    pub fn enter(get_fn: *const fn () bool, set_fn: *const fn (bool) void) SuppressLeadGuard {
        const prev = get_fn();
        set_fn(true);
        return .{ .prev = prev, .set_fn = set_fn };
    }

    pub fn deinit(self: SuppressLeadGuard) void {
        self.set_fn(self.prev);
    }
};

pub const FollowSource = struct {
    ctx: *anyopaque,
    next: *const fn (*anyopaque, std.mem.Allocator, *std.ArrayList(u32)) anyerror!Header,
    epoch: *const fn (*anyopaque) TpSessionEpoch,
    get_suppress: *const fn () bool,
    set_suppress: *const fn (bool) void,
};

fn tpNext(_: *anyopaque, gpa: std.mem.Allocator, out_body: *std.ArrayList(u32)) anyerror!Header {
    return tp.follow(gpa, out_body);
}

fn tpEpoch(_: *anyopaque) TpSessionEpoch {
    return tp.sessionEpoch();
}

/// Runs the mandatory single TP follower event loop against live `tp.follow`.
pub fn runFollower(gpa: std.mem.Allocator, fc: FollowerContract, stop_on_warm: bool) !void {
    var dummy: u8 = 0;
    return runFollowerWith(gpa, .{
        .ctx = @ptrCast(&dummy),
        .next = tpNext,
        .epoch = tpEpoch,
        .get_suppress = tp.leadSuppressed,
        .set_suppress = tp.setSuppressLead,
    }, fc, stop_on_warm);
}

/// Runs the shared `CoolerFollower` loop inside `expert_io_tp.o` against live `tp.follow`
/// (shared by `Hy4Follower`, `Qwen4Follower`, and any future `CoolerArchKit` model).
pub fn runCoolerFollower(gpa: std.mem.Allocator, ctx: *anyopaque, ops: CoolerFollowerOps, stop_on_warm: bool) !void {
    var follower: CoolerFollower = .{ .gpa = gpa, .ctx = ctx, .ops = ops };
    defer follower.deinit();
    try runFollower(gpa, FollowerContract.from(CoolerFollower, &follower), stop_on_warm);
}

/// Transport-injectable `CoolerFollower` loop for loopback and pure-host tests.
pub fn runCoolerFollowerWith(
    gpa: std.mem.Allocator,
    src: FollowSource,
    ctx: *anyopaque,
    ops: CoolerFollowerOps,
    stop_on_warm: bool,
) !void {
    var follower: CoolerFollower = .{ .gpa = gpa, .ctx = ctx, .ops = ops };
    defer follower.deinit();
    try runFollowerWith(gpa, src, FollowerContract.from(CoolerFollower, &follower), stop_on_warm);
}

/// Transport-injectable core of the mandatory follower gateway (used by `runFollower` and host tests).
pub fn runFollowerWith(
    gpa: std.mem.Allocator,
    src: FollowSource,
    fc: FollowerContract,
    stop_on_warm: bool,
) !void {
    const guard = SuppressLeadGuard.enter(src.get_suppress, src.set_suppress);
    defer guard.deinit();

    var body: std.ArrayList(u32) = .empty;
    defer body.deinit(gpa);

    var fg_stack: [64]FinishGroupEntry = undefined;
    var fg_heap: std.ArrayList(FinishGroupEntry) = .empty;
    defer fg_heap.deinit(gpa);

    var open_group: OpenGroupTracker = .{};

    while (true) {
        const hdr = try src.next(src.ctx, gpa, &body);
        if (hdr.book_words > body.items.len or hdr.book_words % rpc_types.record_words != 0)
            return error.SushiTpInvalidBook;

        if (hdr.book_words > 0) {
            const cur_epoch = src.epoch(src.ctx);
            var bi: usize = 0;
            while (bi < hdr.book_words) : (bi += rpc_types.record_words) {
                const rec_words = body.items[bi..][0..rpc_types.record_words];
                const kind = try rpc_types.decodeBook(rec_words[0]);
                switch (kind) {
                    .snap_slice => {
                        if (rec_words[3] != 0 or rec_words[4] != 0) return error.SushiTpInvalidBook;
                        const snap_id = rpc_types.unpackU64(.{ rec_words[1], rec_words[2] });
                        if (snap_id == 0) return error.SushiTpInvalidBook;
                        const epoched: EpochedSnapId = .{ .epoch = cur_epoch, .id = snap_id };
                        if (!epoched.matches(cur_epoch)) return error.TpStaleSnapshot;
                        const cb = fc.on_snap_lean orelse return error.SushiTpUnsupportedOp;
                        try cb(fc.ctx, epoched);
                    },
                    .snap_free => {
                        if (rec_words[3] != 0 or rec_words[4] != 0) return error.SushiTpInvalidBook;
                        const snap_id = rpc_types.unpackU64(.{ rec_words[1], rec_words[2] });
                        if (snap_id == 0) return error.SushiTpInvalidBook;
                        const epoched: EpochedSnapId = .{ .epoch = cur_epoch, .id = snap_id };
                        if (!epoched.matches(cur_epoch)) return error.TpStaleSnapshot;
                        const cb = fc.on_snap_free orelse return error.SushiTpUnsupportedOp;
                        cb(fc.ctx, epoched);
                    },
                    else => {
                        if (fc.on_book) |cb| {
                            try cb(fc.ctx, kind, .{ rec_words[1], rec_words[2], rec_words[3], rec_words[4] });
                        } else {
                            return error.SushiTpInvalidBook;
                        }
                    },
                }
            }
        }

        const payload = body.items[@intCast(hdr.book_words)..];
        const op = try hdr.decodeOp();
        switch (op) {
            .shutdown => return,
            .warm => {
                try fc.on_warm(fc.ctx, stop_on_warm);
                if (stop_on_warm) return;
            },
            .reset_cache => {
                open_group.reset();
                try fc.on_reset_cache(fc.ctx);
            },
            .prefill => {
                const media = try MediaMeta.fromHeader(hdr);
                try fc.on_prefill(fc.ctx, hdr, payload, media);
            },
            .verify => {
                if (payload.len < hdr.rows) return error.SushiTpInvalidPayload;
                try fc.on_verify(fc.ctx, hdr, hdr.reqId(), payload[0..hdr.rows]);
            },
            .forward_rows => {
                try fc.on_forward_rows(fc.ctx, hdr, payload);
            },
            .drop_req => {
                open_group.onDropGroup(hdr.reqHandle());
                fc.on_drop_req(fc.ctx, hdr.reqId());
            },
            .end => {
                const cb = fc.on_end orelse return error.SushiTpUnsupportedOp;
                try cb(fc.ctx, hdr.reqId(), hdr.prev_accepted);
            },
            .begin_group => {
                const cb = fc.on_begin_group orelse return error.SushiTpUnsupportedOp;
                try open_group.onBeginGroup(hdr.groupRound(), hdr.reqHandle(), hdr.rows);
                errdefer open_group.onDropGroup(hdr.reqHandle());
                try cb(fc.ctx, hdr, hdr.reqId(), payload);
            },
            .drop_group => {
                const cb = fc.on_drop_group orelse return error.SushiTpUnsupportedOp;
                open_group.onDropGroup(hdr.reqHandle());
                cb(fc.ctx, hdr.reqId());
            },
            .finish_group => {
                const cb = fc.on_finish_group orelse return error.SushiTpUnsupportedOp;
                if (payload.len < 1) return error.SushiTpInvalidPayload;
                const count: usize = payload[0];
                const need_words = try rpc_types.finishGroupWords(count);
                if (payload.len < need_words) return error.SushiTpInvalidPayload;
                const entries: []FinishGroupEntry = if (count <= fg_stack.len)
                    fg_stack[0..count]
                else blk: {
                    try fg_heap.resize(gpa, count);
                    break :blk fg_heap.items;
                };
                _ = try rpc_types.decodeFinishGroup(payload, entries);
                try open_group.validateAndConsumeFinish(hdr.groupRound(), entries);
                try cb(fc.ctx, entries, hdr.flags);
            },
            .draft => {
                const cb = fc.on_draft orelse return error.SushiTpUnsupportedOp;
                try cb(fc.ctx, hdr, payload);
            },
            .draft_batch => {
                const cb = fc.on_draft_batch orelse return error.SushiTpUnsupportedOp;
                try cb(fc.ctx, hdr, payload);
            },
            .reserve_req => {
                if (fc.on_reserve_req) |cb| {
                    try cb(fc.ctx, hdr, payload);
                } else {
                    return error.SushiTpUnsupportedOp;
                }
            },
            .restore_state => {
                if (fc.on_snap_restore) |cb| {
                    if (hdr.flags == @backingInt(RestoreSub.snap_restore)) {
                        const cur_epoch = src.epoch(src.ctx);
                        const msg = try rpc_types.decodeSnapRestoreMsg(payload, cur_epoch);
                        try cb(fc.ctx, msg.rid, msg.cp_snap, msg.rows_snap);
                        continue;
                    }
                }
                const cb = fc.on_restore_state orelse return error.SushiTpUnsupportedOp;
                try cb(fc.ctx, hdr, payload);
            },
        }
    }
}

// ── Pure-Host Unit Tests ──────────────────────────────────────────────────

test "follower_gateway: SuppressLeadGuard sets and restores on normal return and error unwind" {
    const t = std.testing;
    const State = struct {
        var suppressed: bool = false;
        fn get() bool {
            return suppressed;
        }
        fn set(v: bool) void {
            suppressed = v;
        }
    };

    State.suppressed = false;
    {
        const g = SuppressLeadGuard.enter(State.get, State.set);
        defer g.deinit();
        try t.expect(State.suppressed);
    }
    try t.expect(!State.suppressed);

    // Preserves pre-existing true state across error return.
    State.suppressed = true;
    const Helper = struct {
        fn run() !void {
            const g = SuppressLeadGuard.enter(State.get, State.set);
            defer g.deinit();
            try t.expect(State.suppressed);
            return error.SimulatedFailure;
        }
    };
    try expectError(error.SimulatedFailure, Helper.run());
    try t.expect(State.suppressed);
}

test "follower_gateway: dispatches warm, reset_cache, finish_group, drop_req, snap book/restore, and rejects bad epochs" {
    const t = std.testing;
    const gpa = t.allocator;

    const Msg = struct {
        hdr: Header,
        body: []const u32 = &.{},
    };
    const MockWire = struct {
        var suppressed: bool = false;
        msgs: []const Msg,
        idx: usize = 0,
        epoch: TpSessionEpoch,

        fn getSup() bool {
            return suppressed;
        }
        fn setSup(v: bool) void {
            suppressed = v;
        }
        fn next(raw: *anyopaque, a: std.mem.Allocator, out_body: *std.ArrayList(u32)) anyerror!Header {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.idx >= self.msgs.len) return Header{ .op = @backingInt(Op.shutdown) };
            const m = self.msgs[self.idx];
            self.idx += 1;
            out_body.clearRetainingCapacity();
            try out_body.appendSlice(a, m.body);
            return m.hdr;
        }
        fn curEpoch(raw: *anyopaque) TpSessionEpoch {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.epoch;
        }
        fn source(self: *@This()) FollowSource {
            return .{
                .ctx = @ptrCast(self),
                .next = next,
                .epoch = curEpoch,
                .get_suppress = getSup,
                .set_suppress = setSup,
            };
        }
    };

    const MockHandler = struct {
        warm_count: usize = 0,
        reset_count: usize = 0,
        prefill_count: usize = 0,
        verify_count: usize = 0,
        fwd_rows_count: usize = 0,
        dropped_rid: u64 = 0,
        fg_count: usize = 0,
        fg_rids: [4]u64 = @splat(0),
        fg_accs: [4]u32 = @splat(0),
        fg_flags: u32 = 0,
        leaned_snap: EpochedSnapId = .none,
        freed_snap: EpochedSnapId = .none,
        restored_cp: EpochedSnapId = .none,
        restored_rows: EpochedSnapId = .none,
        saw_suppressed_in_cb: bool = false,
        fail_on_reset: bool = false,

        pub fn onWarm(self: *@This(), _: bool) !void {
            self.saw_suppressed_in_cb = MockWire.suppressed;
            self.warm_count += 1;
        }
        pub fn onResetCache(self: *@This()) !void {
            self.saw_suppressed_in_cb = MockWire.suppressed;
            self.reset_count += 1;
            if (self.fail_on_reset) return error.SimulatedResetFail;
        }
        pub fn onPrefill(self: *@This(), _: Header, _: []const u32, _: ?MediaMeta) !void {
            self.prefill_count += 1;
        }
        pub fn onVerify(self: *@This(), _: Header, _: u64, _: []const u32) !void {
            self.verify_count += 1;
        }
        pub fn onForwardRows(self: *@This(), _: Header, _: []const u32) !void {
            self.fwd_rows_count += 1;
        }
        pub fn onDropReq(self: *@This(), rid: u64) void {
            self.dropped_rid = rid;
        }
        pub fn onFinishGroup(self: *@This(), entries: []const FinishGroupEntry, flags: u32) !void {
            self.fg_count = entries.len;
            self.fg_flags = flags;
            for (entries[0..@min(entries.len, self.fg_rids.len)], 0..) |e, i| {
                self.fg_rids[i] = e.rid();
                self.fg_accs[i] = e.accepted;
            }
        }
        pub fn onSnapLean(self: *@This(), snap: EpochedSnapId) !void {
            self.leaned_snap = snap;
        }
        pub fn onSnapFree(self: *@This(), snap: EpochedSnapId) void {
            self.freed_snap = snap;
        }
        pub fn onSnapRestore(self: *@This(), _: u64, cp_snap: EpochedSnapId, rows_snap: EpochedSnapId) !void {
            self.restored_cp = cp_snap;
            self.restored_rows = rows_snap;
        }
    };

    const e1 = TpSessionEpoch.invalid.next();

    // 1. stop_on_warm=true stops immediately after .warm and restores SuppressLeadGuard.
    {
        MockWire.suppressed = false;
        const msgs = [_]Msg{
            .{ .hdr = .{ .op = @backingInt(Op.warm), .arg = 1 } },
            .{ .hdr = .{ .op = @backingInt(Op.reset_cache) } },
        };
        var wire: MockWire = .{ .msgs = &msgs, .epoch = e1 };
        var h: MockHandler = .{};
        try runFollowerWith(gpa, wire.source(), FollowerContract.from(MockHandler, &h), true);
        try t.expectEqual(@as(usize, 1), h.warm_count);
        try t.expectEqual(@as(usize, 0), h.reset_count);
        try t.expect(h.saw_suppressed_in_cb);
        try t.expect(!MockWire.suppressed);
    }

    // 2. Full event loop: .reset_cache, .finish_group, .drop_req, inline book (.snap_slice/.snap_free),
    //    and .restore_state (RestoreSub.snap_restore) typed with EpochedSnapId.
    {
        MockWire.suppressed = false;
        var fg_body: [1 + 2 * FinishGroupEntry.words]u32 = undefined;
        const fg_entries = [_]FinishGroupEntry{
            try FinishGroupEntry.init(0x1111_2222_3333_4444, 3),
            try FinishGroupEntry.init(0x5555_6666_7777_8888, 7),
        };
        rpc_types.encodeFinishGroup(&fg_entries, &fg_body);

        const snap_restore_words = rpc_types.encodeSnapRestoreMsg(.{
            .rid = 0xABCD_0001,
            .cp_snap = .{ .epoch = e1, .id = 42 },
            .rows_snap = .{ .epoch = e1, .id = 99 },
        });

        const lean_w = rpc_types.packU64(17);
        const free_w = rpc_types.packU64(23);
        const book_plus_reset = [_]u32{
            @backingInt(Book.snap_slice), lean_w[0], lean_w[1], 0, 0,
            @backingInt(Book.snap_free),  free_w[0], free_w[1], 0, 0,
        };

        const msgs = [_]Msg{
            .{ .hdr = .{ .op = @backingInt(Op.warm), .arg = 1 } },
            .{ .hdr = .{ .op = @backingInt(Op.reset_cache), .book_words = 10 }, .body = &book_plus_reset },
            .{ .hdr = .{ .op = @backingInt(Op.finish_group), .rows = 2, .flags = 1 }, .body = &fg_body },
            .{ .hdr = (Header{ .op = @backingInt(Op.drop_req) }).withReqId(0xDEAD_BEEF_CAFE_0001) },
            .{ .hdr = .{ .op = @backingInt(Op.restore_state), .flags = @backingInt(RestoreSub.snap_restore) }, .body = &snap_restore_words },
            .{ .hdr = .{ .op = @backingInt(Op.shutdown) } },
        };
        var wire: MockWire = .{ .msgs = &msgs, .epoch = e1 };
        var h: MockHandler = .{};
        try runFollowerWith(gpa, wire.source(), FollowerContract.from(MockHandler, &h), false);
        try t.expectEqual(@as(usize, 1), h.warm_count);
        try t.expectEqual(@as(usize, 1), h.reset_count);
        try t.expectEqual(@as(usize, 2), h.fg_count);
        try t.expectEqual(@as(u32, 1), h.fg_flags);
        try t.expectEqual(@as(u64, 0x1111_2222_3333_4444), h.fg_rids[0]);
        try t.expectEqual(@as(u32, 3), h.fg_accs[0]);
        try t.expectEqual(@as(u64, 0x5555_6666_7777_8888), h.fg_rids[1]);
        try t.expectEqual(@as(u32, 7), h.fg_accs[1]);
        try t.expectEqual(@as(u64, 0xDEAD_BEEF_CAFE_0001), h.dropped_rid);
        try t.expect(h.leaned_snap.eql(.{ .epoch = e1, .id = 17 }));
        try t.expect(h.freed_snap.eql(.{ .epoch = e1, .id = 23 }));
        try t.expect(h.restored_cp.eql(.{ .epoch = e1, .id = 42 }));
        try t.expect(h.restored_rows.eql(.{ .epoch = e1, .id = 99 }));
        try t.expect(!MockWire.suppressed);
    }

    // 3. Invalid epoch (.invalid) rejects snap_restore and book records with TpStaleSnapshot,
    //    and error unwind still restores SuppressLeadGuard.
    {
        MockWire.suppressed = false;
        const snap_restore_words = rpc_types.encodeSnapRestoreMsg(.{
            .rid = 1,
            .cp_snap = .{ .epoch = e1, .id = 5 },
            .rows_snap = .{ .epoch = e1, .id = 6 },
        });
        const msgs = [_]Msg{
            .{ .hdr = .{ .op = @backingInt(Op.restore_state), .flags = @backingInt(RestoreSub.snap_restore) }, .body = &snap_restore_words },
        };
        var wire: MockWire = .{ .msgs = &msgs, .epoch = .invalid };
        var h: MockHandler = .{};
        try expectError(error.TpStaleSnapshot, runFollowerWith(gpa, wire.source(), FollowerContract.from(MockHandler, &h), false));
        try t.expect(!MockWire.suppressed);
    }

    // 4. Error in callback unwinds SuppressLeadGuard cleanly.
    {
        MockWire.suppressed = false;
        const msgs = [_]Msg{
            .{ .hdr = .{ .op = @backingInt(Op.reset_cache) } },
        };
        var wire: MockWire = .{ .msgs = &msgs, .epoch = e1 };
        var h: MockHandler = .{ .fail_on_reset = true };
        try expectError(error.SimulatedResetFail, runFollowerWith(gpa, wire.source(), FollowerContract.from(MockHandler, &h), false));
        try t.expect(h.saw_suppressed_in_cb);
        try t.expect(!MockWire.suppressed);
    }

    // 5. Invalid book_words (misaligned, snap_id=0, non-zero pad) fail with SushiTpInvalidBook.
    {
        MockWire.suppressed = false;
        const zero_snap = [_]u32{ @backingInt(Book.snap_free), 0, 0, 0, 0 };
        var wire0: MockWire = .{
            .msgs = &.{.{ .hdr = .{ .op = @backingInt(Op.reset_cache), .book_words = 5 }, .body = &zero_snap }},
            .epoch = e1,
        };
        var h0: MockHandler = .{};
        try expectError(error.SushiTpInvalidBook, runFollowerWith(gpa, wire0.source(), FollowerContract.from(MockHandler, &h0), false));
        try t.expect(!MockWire.suppressed);

        const bad_pad = [_]u32{ @backingInt(Book.snap_slice), 1, 0, 1, 0 };
        var wire1: MockWire = .{
            .msgs = &.{.{ .hdr = .{ .op = @backingInt(Op.reset_cache), .book_words = 5 }, .body = &bad_pad }},
            .epoch = e1,
        };
        var h1: MockHandler = .{};
        try expectError(error.SushiTpInvalidBook, runFollowerWith(gpa, wire1.source(), FollowerContract.from(MockHandler, &h1), false));
        try t.expect(!MockWire.suppressed);

        var wire2: MockWire = .{
            .msgs = &.{.{ .hdr = .{ .op = @backingInt(Op.reset_cache), .book_words = 3 }, .body = &.{ 1, 2, 3 } }},
            .epoch = e1,
        };
        var h2: MockHandler = .{};
        try expectError(error.SushiTpInvalidBook, runFollowerWith(gpa, wire2.source(), FollowerContract.from(MockHandler, &h2), false));
        try t.expect(!MockWire.suppressed);
    }

    // 6. Wide .finish_group (> 64 entries) exercises heap fallback cleanly without leaks.
    {
        MockWire.suppressed = false;
        const wide_n: usize = 70;
        var wide_entries: [wide_n]FinishGroupEntry = undefined;
        for (&wide_entries, 0..) |*e, i| e.* = try FinishGroupEntry.init(0x1000 + i, i % 5);
        var wide_body: [1 + wide_n * FinishGroupEntry.words]u32 = undefined;
        rpc_types.encodeFinishGroup(&wide_entries, &wide_body);
        var wire: MockWire = .{
            .msgs = &.{
                .{ .hdr = .{ .op = @backingInt(Op.finish_group), .rows = wide_n, .flags = 1 }, .body = &wide_body },
                .{ .hdr = .{ .op = @backingInt(Op.shutdown) } },
            },
            .epoch = e1,
        };
        var h: MockHandler = .{};
        try runFollowerWith(gpa, wire.source(), FollowerContract.from(MockHandler, &h), false);
        try t.expectEqual(wide_n, h.fg_count);
        try t.expectEqual(@as(u64, 0x1000), h.fg_rids[0]);
        try t.expectEqual(@as(u64, 0x1003), h.fg_rids[3]);
        try t.expect(!MockWire.suppressed);
    }
}
