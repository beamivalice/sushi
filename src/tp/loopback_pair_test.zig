//! In-process 2-rank loopback transport test connecting `LeaderGateway` (rank 0) <->
//! `FollowerContract` / `CoolerFollower` (rank 1) through the real 64-byte `Header` +
//! `BookRecord` + `rpc.StreamState` packet framing (0 GPU / RDMA required, runs in `test-host`).
const std = @import("std");
const rpc = @import("rpc.zig");
const rpc_types = @import("rpc_types.zig");
const contract = @import("contract.zig");
const leader_gateway = @import("leader_gateway.zig");
const follower_gateway = @import("follower_gateway.zig");
const expectError = @import("../test_expect.zig").expectError;

const Op = rpc_types.Op;
const Book = rpc_types.Book;
const Header = rpc_types.Header;
const TpReqId = rpc_types.TpReqId;
const MediaMeta = rpc_types.MediaMeta;
const FinishGroupEntry = rpc_types.FinishGroupEntry;
const FollowerContract = rpc_types.FollowerContract;
const CoolerFollowerOps = rpc_types.CoolerFollowerOps;
const TpSessionEpoch = contract.TpSessionEpoch;
const EpochedSnapId = contract.EpochedSnapId;
const Locality = contract.Locality;
const LeaderGateway = leader_gateway.LeaderGateway;

/// In-memory FIFO word-chunk wire connecting `rpc.StreamState` (leader) -> `rpc.StreamState` (follower).
const LoopbackPipe = struct {
    gpa: std.mem.Allocator,
    chunks: std.ArrayList([]u32) = .empty,
    read_idx: usize = 0,
    leader_stream: rpc.StreamState = .{},
    follower_stream: rpc.StreamState = .{},
    leader_epoch: TpSessionEpoch = TpSessionEpoch.invalid.next(),
    follower_epoch: TpSessionEpoch = TpSessionEpoch.invalid.next(),
    can_lead: bool = true,
    suppressed: bool = false,
    fail_lead_at: ?usize = null,
    lead_attempts: usize = 0,

    threadlocal var active_pipe: ?*LoopbackPipe = null;

    fn init(gpa: std.mem.Allocator) LoopbackPipe {
        const e1 = TpSessionEpoch.invalid.next();
        return .{
            .gpa = gpa,
            .leader_epoch = e1,
            .follower_epoch = e1,
        };
    }

    fn deinit(self: *LoopbackPipe) void {
        for (self.chunks.items) |c| self.gpa.free(c);
        self.chunks.deinit(self.gpa);
        self.leader_stream.book.deinit(std.heap.c_allocator);
        self.follower_stream.book.deinit(std.heap.c_allocator);
    }

    fn bumpEpoch(self: *LoopbackPipe) TpSessionEpoch {
        const next = self.leader_epoch.next();
        self.leader_epoch = next;
        self.follower_epoch = next;
        return next;
    }

    fn sendWords(words: []u32) !void {
        const self = active_pipe orelse return error.TpNotInitialized;
        const copy = try self.gpa.dupe(u32, words);
        try self.chunks.append(self.gpa, copy);
    }

    fn recvWords(words: []u32) !void {
        const self = active_pipe orelse return error.TpNotInitialized;
        if (self.read_idx >= self.chunks.items.len) return error.EndOfStream;
        const src = self.chunks.items[self.read_idx];
        self.read_idx += 1;
        if (src.len != words.len) return error.SushiTpInvalidPayload;
        @memcpy(words, src);
    }

    fn sinkLead(raw: *anyopaque, op: Op, hdr_in: Header, payload: []const u32) anyerror!void {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        const attempt = self.lead_attempts;
        self.lead_attempts += 1;
        if (self.fail_lead_at) |target| {
            if (attempt == target) return error.TpLost;
        }
        const prev = active_pipe;
        active_pipe = self;
        defer active_pipe = prev;
        var hdr = hdr_in;
        hdr.op = @backingInt(op);
        try self.leader_stream.leadWith(hdr, payload, sendWords);
    }

    fn sinkQueue(raw: *anyopaque, kind: Book, args: [4]u32) anyerror!void {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        try self.leader_stream.queue(kind, args);
    }

    fn sinkEpoch(raw: *anyopaque) TpSessionEpoch {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        return self.leader_epoch;
    }

    fn sinkCanLead(raw: *anyopaque) bool {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        return self.can_lead;
    }

    fn leadSink(self: *LoopbackPipe) leader_gateway.LeadSink {
        return .{
            .ctx = @ptrCast(self),
            .lead = sinkLead,
            .queue = sinkQueue,
            .epoch = sinkEpoch,
            .can_lead = sinkCanLead,
        };
    }

    fn srcNext(raw: *anyopaque, a: std.mem.Allocator, out_body: *std.ArrayList(u32)) anyerror!Header {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        if (self.read_idx >= self.chunks.items.len) return .{ .op = @backingInt(Op.shutdown) };
        const prev = active_pipe;
        active_pipe = self;
        defer active_pipe = prev;
        const call = try self.follower_stream.followWith(recvWords);
        defer std.heap.c_allocator.free(call.body);
        out_body.clearRetainingCapacity();
        try out_body.appendSlice(a, call.body);
        return call.h;
    }

    fn srcEpoch(raw: *anyopaque) TpSessionEpoch {
        const self: *LoopbackPipe = @ptrCast(@alignCast(raw));
        return self.follower_epoch;
    }

    fn getSuppress() bool {
        return if (active_pipe) |p| p.suppressed else false;
    }

    fn setSuppress(v: bool) void {
        if (active_pipe) |p| p.suppressed = v;
    }

    fn runFollower(self: *LoopbackPipe, fc: FollowerContract, stop_on_warm: bool) !void {
        const prev = active_pipe;
        active_pipe = self;
        defer active_pipe = prev;
        try follower_gateway.runFollowerWith(self.gpa, .{
            .ctx = @ptrCast(self),
            .next = srcNext,
            .epoch = srcEpoch,
            .get_suppress = getSuppress,
            .set_suppress = setSuppress,
        }, fc, stop_on_warm);
    }

    fn runCoolerFollower(self: *LoopbackPipe, ctx: *anyopaque, ops: CoolerFollowerOps, stop_on_warm: bool) !void {
        const prev = active_pipe;
        active_pipe = self;
        defer active_pipe = prev;
        try follower_gateway.runCoolerFollowerWith(self.gpa, .{
            .ctx = @ptrCast(self),
            .next = srcNext,
            .epoch = srcEpoch,
            .get_suppress = getSuppress,
            .set_suppress = setSuppress,
        }, ctx, ops, stop_on_warm);
    }

    /// Mutates the header word inside queued packet chunk `chunk_idx` (for tamper / drift injection tests).
    fn headerAt(self: *LoopbackPipe, chunk_idx: usize) *Header {
        return @ptrCast(@alignCast(self.chunks.items[chunk_idx].ptr));
    }
};

const RecordingFollower = struct {
    warm_n: usize = 0,
    reset_n: usize = 0,
    prefill_n: usize = 0,
    last_prefill_rid: u64 = 0,
    last_prefill_rows: u32 = 0,
    last_prefill_media_elems: usize = 0,
    verify_n: usize = 0,
    last_verify_rid: u64 = 0,
    last_verify_len: usize = 0,
    forward_rows_n: usize = 0,
    last_forward_rows_count: u32 = 0,
    begin_group_n: usize = 0,
    drop_group_n: usize = 0,
    dropped_group_rids: [8]u64 = @splat(0),
    finish_group_n: usize = 0,
    last_fg_count: usize = 0,
    last_fg_rids: [8]u64 = @splat(0),
    last_fg_accs: [8]u32 = @splat(0),
    end_n: usize = 0,
    last_end_acc: u32 = 0,
    drop_req_n: usize = 0,
    last_drop_rid: u64 = 0,
    reserve_req_n: usize = 0,
    restore_state_n: usize = 0,
    draft_n: usize = 0,
    draft_batch_n: usize = 0,
    snap_lean_n: usize = 0,
    snap_free_n: usize = 0,
    snap_restore_n: usize = 0,
    last_lean_snap: EpochedSnapId = .none,
    last_free_snap: EpochedSnapId = .none,
    last_restore_cp: EpochedSnapId = .none,
    last_restore_rows: EpochedSnapId = .none,

    pub fn onWarm(self: *@This(), _: bool) !void {
        self.warm_n += 1;
    }
    pub fn onResetCache(self: *@This()) !void {
        self.reset_n += 1;
    }
    pub fn onPrefill(self: *@This(), hdr: Header, _: []const u32, media: ?MediaMeta) !void {
        self.prefill_n += 1;
        self.last_prefill_rid = hdr.reqId();
        self.last_prefill_rows = hdr.rows;
        self.last_prefill_media_elems = if (media) |m| m.elems else 0;
    }
    pub fn onVerify(self: *@This(), _: Header, rid: u64, ids: []const u32) !void {
        self.verify_n += 1;
        self.last_verify_rid = rid;
        self.last_verify_len = ids.len;
    }
    pub fn onForwardRows(self: *@This(), hdr: Header, _: []const u32) !void {
        self.forward_rows_n += 1;
        self.last_forward_rows_count = hdr.rows;
    }
    pub fn onDropReq(self: *@This(), rid: u64) void {
        self.drop_req_n += 1;
        self.last_drop_rid = rid;
    }
    pub fn onEnd(self: *@This(), _: u64, accepted: u32) !void {
        self.end_n += 1;
        self.last_end_acc = accepted;
    }
    pub fn onBeginGroup(self: *@This(), _: Header, _: u64, _: []const u32) !void {
        self.begin_group_n += 1;
    }
    pub fn onDropGroup(self: *@This(), rid: u64) void {
        if (self.drop_group_n < self.dropped_group_rids.len) {
            self.dropped_group_rids[self.drop_group_n] = rid;
        }
        self.drop_group_n += 1;
    }
    pub fn onFinishGroup(self: *@This(), entries: []const FinishGroupEntry, _: u32) !void {
        self.finish_group_n += 1;
        self.last_fg_count = entries.len;
        for (entries[0..@min(entries.len, self.last_fg_rids.len)], 0..) |e, i| {
            self.last_fg_rids[i] = e.rid();
            self.last_fg_accs[i] = e.accepted;
        }
    }
    pub fn onReserveReq(self: *@This(), _: Header, _: []const u32) !void {
        self.reserve_req_n += 1;
    }
    pub fn onRestoreState(self: *@This(), _: Header, _: []const u32) !void {
        self.restore_state_n += 1;
    }
    pub fn onDraft(self: *@This(), _: Header, _: []const u32) !void {
        self.draft_n += 1;
    }
    pub fn onDraftBatch(self: *@This(), _: Header, _: []const u32) !void {
        self.draft_batch_n += 1;
    }
    pub fn onSnapLean(self: *@This(), snap: EpochedSnapId) !void {
        self.snap_lean_n += 1;
        self.last_lean_snap = snap;
    }
    pub fn onSnapFree(self: *@This(), snap: EpochedSnapId) void {
        self.snap_free_n += 1;
        self.last_free_snap = snap;
    }
    pub fn onSnapRestore(self: *@This(), _: u64, cp_snap: EpochedSnapId, rows_snap: EpochedSnapId) !void {
        self.snap_restore_n += 1;
        self.last_restore_cp = cp_snap;
        self.last_restore_rows = rows_snap;
    }
};

test "loopback pair: 1-to-1 lockstep round-trip for prefill, verify, forward_rows, begin/finish_group, drop_req, reset_cache" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0x1001_AAAA_0001);
    const r2 = TpReqId.fromU64(0x2002_BBBB_0002);

    // 1. Warm + Prefill (overflow > 32 inline words + MediaMeta) + Verify + End + ForwardRows.
    try leader.warm(1);
    var big_prompt: [40]u32 = undefined;
    for (&big_prompt, 0..) |*v, i| v.* = @intCast(100 + i);
    try leader.prefill(.{
        .rid = r1,
        .rows = big_prompt.len,
        .media = .{ .ndim = 2, .shape = .{ 4, 8, 0 }, .dtype = 1, .offset = 0, .elems = 32 },
    }, &big_prompt);
    try leader.verify(r1, &.{ 501, 502, 503 }, 0);
    try leader.end(r1, 2);
    try leader.forwardRowsSegs(t.allocator, &.{
        .{ .rid = r1, .ids = &.{601} },
        .{ .rid = r2, .ids = &.{ 701, 702 } },
    }, 0);
    try leader.reserveReq(r2, 0, 128, &.{});
    try leader.restoreState(.{ .pos = 12, .rows = 4, .arg = 256 }, &.{ 1, 2, 3, 4 });

    // 2. Multi-slot grouped verify: open in [r1, r2] order, finish in permuted [r2, r1] order.
    {
        var guard = try leader.beginGroupVerifyBatch(&.{
            .{ .rid = r1, .width = 4 },
            .{ .rid = r2, .width = 3 },
        }, &.{
            &.{ 11, 12, 13, 14 },
            &.{ 21, 22, 23 },
        });
        defer guard.abortIfUnfinished();
        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.initHandle(r2, 2),
            try FinishGroupEntry.initHandle(r1, 3),
        };
        try guard.finish(t.allocator, &entries, 1);
    }

    // 3. DropReq + ResetCache + Shutdown.
    leader.dropReq(r1);
    try leader.resetCache();
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);

    try t.expectEqual(@as(usize, 1), rec.warm_n);
    try t.expectEqual(@as(usize, 1), rec.prefill_n);
    try t.expectEqual(r1.toU64(), rec.last_prefill_rid);
    try t.expectEqual(@as(u32, 40), rec.last_prefill_rows);
    try t.expectEqual(@as(usize, 32), rec.last_prefill_media_elems);
    try t.expectEqual(@as(usize, 1), rec.verify_n);
    try t.expectEqual(r1.toU64(), rec.last_verify_rid);
    try t.expectEqual(@as(usize, 3), rec.last_verify_len);
    try t.expectEqual(@as(usize, 1), rec.end_n);
    try t.expectEqual(@as(u32, 2), rec.last_end_acc);
    try t.expectEqual(@as(usize, 1), rec.forward_rows_n);
    try t.expectEqual(@as(u32, 2), rec.last_forward_rows_count);
    try t.expectEqual(@as(usize, 1), rec.reserve_req_n);
    try t.expectEqual(@as(usize, 1), rec.restore_state_n);
    try t.expectEqual(@as(usize, 2), rec.begin_group_n);
    try t.expectEqual(@as(usize, 0), rec.drop_group_n);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(@as(usize, 2), rec.last_fg_count);
    try t.expectEqual(r2.toU64(), rec.last_fg_rids[0]);
    try t.expectEqual(@as(u32, 2), rec.last_fg_accs[0]);
    try t.expectEqual(r1.toU64(), rec.last_fg_rids[1]);
    try t.expectEqual(@as(u32, 3), rec.last_fg_accs[1]);
    try t.expectEqual(@as(usize, 1), rec.drop_req_n);
    try t.expectEqual(r1.toU64(), rec.last_drop_rid);
    try t.expectEqual(@as(usize, 1), rec.reset_n);
    try t.expect(!pipe.suppressed);
}

test "loopback pair: GroupVerifyGuard round-ID / slots-hash / slot-count / width drift triggers error.SushiTpRoundMismatch" {
    const t = std.testing;
    const r1 = TpReqId.fromU64(0xAAAA_0001);
    const r2 = TpReqId.fromU64(0xBBBB_0002);

    // Case A: tampered round_seq on .finish_group.
    {
        var pipe = LoopbackPipe.init(t.allocator);
        defer pipe.deinit();
        var leader = LeaderGateway.init(pipe.leadSink());
        var g = try leader.beginGroupVerify(r1, 4, &.{ 1, 2, 3, 4 });
        defer g.abortIfUnfinished();
        const fin_chunk = pipe.chunks.items.len;
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 2)};
        try g.finish(t.allocator, &entries, 0);
        // Flip round_seq by +1 in the serialized .finish_group packet header.
        pipe.headerAt(fin_chunk).media_shape[0] +%= 1;

        var rec: RecordingFollower = .{};
        try expectError(error.SushiTpRoundMismatch, pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false));
        try t.expectEqual(@as(usize, 0), rec.finish_group_n);
    }

    // Case B: tampered slots_hash on .finish_group (simulating 1-token width drift).
    {
        var pipe = LoopbackPipe.init(t.allocator);
        defer pipe.deinit();
        var leader = LeaderGateway.init(pipe.leadSink());
        var g = try leader.beginGroupVerifyBatch(&.{
            .{ .rid = r1, .width = 4 },
            .{ .rid = r2, .width = 3 },
        }, null);
        defer g.abortIfUnfinished();
        const fin_chunk = pipe.chunks.items.len;
        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.initHandle(r1, 1),
            try FinishGroupEntry.initHandle(r2, 2),
        };
        try g.finish(t.allocator, &entries, 0);
        // Corrupt slots_hash by 1 bit.
        pipe.headerAt(fin_chunk).media_shape[1] ^= 1;

        var rec: RecordingFollower = .{};
        try expectError(error.SushiTpRoundMismatch, pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false));
        try t.expectEqual(@as(usize, 0), rec.finish_group_n);
    }

    // Case C: follower got 1-token different width on .begin_group (3 instead of 4) -> slots_hash mismatch!
    {
        var pipe = LoopbackPipe.init(t.allocator);
        defer pipe.deinit();
        var leader = LeaderGateway.init(pipe.leadSink());
        var g = try leader.beginGroupVerify(r1, 4, &.{ 1, 2, 3, 4 });
        defer g.abortIfUnfinished();
        pipe.headerAt(0).rows = 3; // 1-token drift!
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 2)};
        try g.finish(t.allocator, &entries, 0);

        var rec: RecordingFollower = .{};
        try expectError(error.SushiTpRoundMismatch, pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false));
        try t.expectEqual(@as(usize, 0), rec.finish_group_n);
    }

    // Case D: accepted >= slot width -> SushiTpRoundMismatch!
    {
        var pipe = LoopbackPipe.init(t.allocator);
        defer pipe.deinit();
        var leader = LeaderGateway.init(pipe.leadSink());
        var g = try leader.beginGroupVerify(r1, 3, &.{ 1, 2, 3 });
        defer g.abortIfUnfinished();
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 3)}; // valid accepted is 0..2
        try g.finish(t.allocator, &entries, 0);

        var rec: RecordingFollower = .{};
        try expectError(error.SushiTpRoundMismatch, pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false));
        try t.expectEqual(@as(usize, 0), rec.finish_group_n);
    }

    // Case E: unstamped .finish_group after stamped .begin_group -> SushiTpRoundMismatch!
    {
        var pipe = LoopbackPipe.init(t.allocator);
        defer pipe.deinit();
        var leader = LeaderGateway.init(pipe.leadSink());
        var g = try leader.beginGroupVerify(r1, 3, &.{ 1, 2, 3 });
        defer g.abortIfUnfinished();
        const fin_chunk = pipe.chunks.items.len;
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 1)};
        try g.finish(t.allocator, &entries, 0);
        pipe.headerAt(fin_chunk).media_shape[0] = 0;
        pipe.headerAt(fin_chunk).media_shape[1] = 0;

        var rec: RecordingFollower = .{};
        try expectError(error.SushiTpRoundMismatch, pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false));
        try t.expectEqual(@as(usize, 0), rec.finish_group_n);
    }
}

test "loopback pair: GroupVerifyGuard defer abortIfUnfinished sends .drop_group on leader error and recovers next round" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xCAFE_0001);
    const r2 = TpReqId.fromU64(0xCAFE_0002);

    // 1. Single-slot leader failure unwinds via defer abortIfUnfinished -> emits .drop_group.
    const FailingSingle = struct {
        fn run(gw: *LeaderGateway, rid: TpReqId) !void {
            var g = try gw.beginGroupVerify(rid, 4, &.{ 1, 2, 3, 4 });
            defer g.abortIfUnfinished();
            return error.SimulatedLeaderFault;
        }
    };
    try expectError(error.SimulatedLeaderFault, FailingSingle.run(&leader, r1));

    // 2. Multi-slot batch leader failure unwinds via defer abortIfUnfinished -> emits .drop_group for BOTH slots.
    const FailingBatch = struct {
        fn run(gw: *LeaderGateway, a: TpReqId, b: TpReqId) !void {
            var g = try gw.beginGroupVerifyBatch(&.{
                .{ .rid = a, .width = 3 },
                .{ .rid = b, .width = 2 },
            }, null);
            defer g.abortIfUnfinished();
            return error.SimulatedBatchFault;
        }
    };
    try expectError(error.SimulatedBatchFault, FailingBatch.run(&leader, r1, r2));

    // 3. Subsequent clean round succeeds with monotonic round_seq == 3.
    {
        var g = try leader.beginGroupVerify(r2, 2, &.{ 9, 10 });
        defer g.abortIfUnfinished();
        try t.expectEqual(@as(u32, 3), g.roundStamp().round_seq);
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r2, 1)};
        try g.finish(t.allocator, &entries, 0);
    }
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    try t.expectEqual(@as(usize, 4), rec.begin_group_n);
    try t.expectEqual(@as(usize, 3), rec.drop_group_n);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(r2.toU64(), rec.last_fg_rids[0]);
}

test "loopback pair: comptime shardedDrafter accepts .tp_sharded and rejects .rank0_local" {
    const t = std.testing;
    const Dsv41LikeSpec = struct {
        pub const drafter_locality: Locality = .tp_sharded;
    };
    const Rank0LocalSpec = struct {
        pub const drafter_locality: Locality = .rank0_local;
    };

    try t.expect(comptime leader_gateway.allowsShardedDrafter(Dsv41LikeSpec));
    try t.expect(!(comptime leader_gateway.allowsShardedDrafter(Rank0LocalSpec)));

    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());
    const drafter = leader.shardedDrafter(Dsv41LikeSpec);

    try drafter.draft(TpReqId.fromU64(0xD541), 5, 1, 0, &.{77});
    try drafter.draftBatch(2, 1, &.{ 2, 1, 0, 77, 4, 0, 0, 0 });
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    try t.expectEqual(@as(usize, 1), rec.draft_n);
    try t.expectEqual(@as(usize, 1), rec.draft_batch_n);
}

test "loopback pair: EpochedSnapId stale-epoch rejection across #1230 reconnect epoch bump" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const rid = TpReqId.fromU64(0x5A00_0001);
    const e1 = pipe.leader_epoch;
    const s1_cp: EpochedSnapId = .{ .epoch = e1, .id = 101 };
    const s1_rows: EpochedSnapId = .{ .epoch = e1, .id = 102 };

    // Epoch 1: snapLean, snapFree (piggybacked on snapRestore), and snapRestore succeed end-to-end.
    try leader.snapLean(s1_cp);
    try leader.snapFree(s1_rows);
    try leader.snapRestore(rid, s1_cp, s1_rows);
    try leader.shutdown();

    var rec1: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec1), false);
    try t.expectEqual(@as(usize, 1), rec1.snap_lean_n);
    try t.expectEqual(@as(usize, 1), rec1.snap_free_n);
    try t.expectEqual(@as(usize, 1), rec1.snap_restore_n);
    try t.expect(rec1.last_lean_snap.eql(s1_cp));
    try t.expect(rec1.last_free_snap.eql(s1_rows));
    try t.expect(rec1.last_restore_cp.eql(s1_cp));
    try t.expect(rec1.last_restore_rows.eql(s1_rows));

    // Simulate #1230 reconnect epoch bump (e1 -> e2): old e1 handles fail fast on leader before touching wire!
    const e2 = pipe.bumpEpoch();
    try t.expect(e2 != e1);
    const chunks_before = pipe.chunks.items.len;
    try expectError(error.TpStaleSnapshot, leader.snapLean(s1_cp));
    try expectError(error.TpStaleSnapshot, leader.snapFree(s1_rows));
    try expectError(error.TpStaleSnapshot, leader.snapRestore(rid, s1_cp, s1_rows));
    try t.expectEqual(chunks_before, pipe.chunks.items.len);

    // Fresh e2 handles succeed immediately after reconnect bump.
    const s2_cp: EpochedSnapId = .{ .epoch = e2, .id = 201 };
    const s2_rows: EpochedSnapId = .{ .epoch = e2, .id = 202 };
    try leader.snapRestore(rid, s2_cp, s2_rows);
    try leader.shutdown();

    var rec2: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec2), false);
    try t.expectEqual(@as(usize, 1), rec2.snap_restore_n);
    try t.expect(rec2.last_restore_cp.eql(s2_cp));
    try t.expect(rec2.last_restore_rows.eql(s2_rows));
}

test "loopback pair: CoolerSched LeaderGateway <-> CoolerFollower end-to-end wire parity" {
    const t = std.testing;
    const MockCooler = struct {
        warm_n: usize = 0,
        reset_n: usize = 0,
        tokens_n: usize = 0,
        begin_group_n: usize = 0,
        finish_group_n: usize = 0,
        drop_group_n: usize = 0,
        drop_req_n: usize = 0,
        last_acc: u32 = 0,

        fn warmup(raw: *anyopaque) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.warm_n += 1;
        }
        fn reset(raw: *anyopaque) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.reset_n += 1;
        }
        fn runTokens(raw: *anyopaque, _: u64, ids: []const u32, _: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.tokens_n += ids.len;
        }
        fn dropReq(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.drop_req_n += 1;
        }
        fn beginGroup(raw: *anyopaque, _: u64, _: []const u32) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.begin_group_n += 1;
        }
        fn finishGroup(raw: *anyopaque, _: u64, acc: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.finish_group_n += 1;
            self.last_acc = acc;
        }
        fn dropGroup(raw: *anyopaque, _: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.drop_group_n += 1;
        }
    };

    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xC001_0001);
    const r2 = TpReqId.fromU64(0xC001_0002);

    try leader.warm(1);
    try leader.prefill(.{ .rid = r1, .rows = 4, .flags = rpc_types.prefill_flag_reset }, &.{ 1, 2, 3, 4 });
    try leader.prefill(.{ .rid = r2, .rows = 2, .flags = rpc_types.prefill_flag_reset }, &.{ 5, 6 });
    try leader.verify(r1, &.{ 7, 8, 9 }, 0);
    try leader.end(r1, 1);

    // Joined plain decode tick via forwardRowsSegs.
    try leader.forwardRowsSegs(t.allocator, &.{
        .{ .rid = r1, .ids = &.{10} },
        .{ .rid = r2, .ids = &.{11} },
    }, 0);

    // Grouped verify round: begin -> forwardRowsSegs -> finishGroup.
    {
        var g = try leader.beginGroupVerifyBatch(&.{
            .{ .rid = r1, .width = 3 },
            .{ .rid = r2, .width = 2 },
        }, &.{
            &.{ 20, 21, 22 },
            &.{ 30, 31 },
        });
        defer g.abortIfUnfinished();
        try leader.forwardRowsSegs(t.allocator, &.{
            .{ .rid = r1, .ids = &.{ 20, 21, 22 } },
            .{ .rid = r2, .ids = &.{ 30, 31 } },
        }, 0);
        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.initHandle(r1, 2),
            try FinishGroupEntry.initHandle(r2, 1),
        };
        try g.finish(t.allocator, &entries, 0);
    }

    // Aborted grouped verify round via defer abortIfUnfinished().
    {
        var g = try leader.beginGroupVerify(r1, 2, &.{ 40, 41 });
        defer g.abortIfUnfinished();
    }

    leader.dropReq(r1);
    try leader.resetCache();
    try leader.shutdown();

    var mock: MockCooler = .{};
    try pipe.runCoolerFollower(@ptrCast(&mock), .{
        .warmup = MockCooler.warmup,
        .reset_cache = MockCooler.reset,
        .run_tokens = MockCooler.runTokens,
        .drop_req = MockCooler.dropReq,
        .begin_group = MockCooler.beginGroup,
        .finish_group = MockCooler.finishGroup,
        .drop_group = MockCooler.dropGroup,
    }, false);

    try t.expectEqual(@as(usize, 1), mock.warm_n);
    try t.expectEqual(@as(usize, 1), mock.reset_n);
    // prefill(4+2) + verify(3) + plain_rows(1+1) + group_rows(3+2) = 16 tokens.
    try t.expectEqual(@as(usize, 16), mock.tokens_n);
    try t.expectEqual(@as(usize, 3), mock.begin_group_n);
    // 1 solo .end + 2 entries in .finish_group = 3 finish callbacks.
    try t.expectEqual(@as(usize, 3), mock.finish_group_n);
    try t.expectEqual(@as(u32, 1), mock.last_acc);
    try t.expectEqual(@as(usize, 1), mock.drop_group_n);
    // 1 explicit dropReq(r1) + 1 remaining r2 dropped on resetCache = 2.
    try t.expectEqual(@as(usize, 2), mock.drop_req_n);
}

test "loopback pair: sink.lead failure during beginGroupVerify / beginGroupVerifyBatch emits zero spurious drop_group and recovers" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xFA11_0001);
    const r2 = TpReqId.fromU64(0xFA11_0002);
    const r3 = TpReqId.fromU64(0xFA11_0003);

    // 1. Single beginGroupVerify fails on attempt 0: zero packets emitted, zero spurious .drop_group,
    //    and leader round_state rolls back cleanly.
    pipe.fail_lead_at = 0;
    try expectError(error.TpLost, leader.beginGroupVerify(r1, 4, &.{ 1, 2, 3, 4 }));
    try t.expectEqual(@as(usize, 0), pipe.chunks.items.len);
    try t.expect(!leader.round_state.peekStamp().isStamped());

    // 2. Batch beginGroupVerifyBatch opens r1 (attempt 1), then fails on r2 (attempt 2):
    //    errdefer sends .drop_group for r1 ONLY (never r2 or r3), and round_state returns clean.
    pipe.fail_lead_at = 2;
    try expectError(error.TpLost, leader.beginGroupVerifyBatch(&.{
        .{ .rid = r1, .width = 4 },
        .{ .rid = r2, .width = 3 },
        .{ .rid = r3, .width = 2 },
    }, null));
    try t.expect(!leader.round_state.peekStamp().isStamped());

    // 3. Subsequent round succeeds cleanly end-to-end on both leader and follower.
    pipe.fail_lead_at = null;
    {
        var g = try leader.beginGroupVerify(r2, 3, &.{ 10, 11, 12 });
        defer g.abortIfUnfinished();
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r2, 2)};
        try g.finish(t.allocator, &entries, 0);
    }
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    // 1 opened r1 (rolled back) + 1 opened r2 (committed) = 2 begin_group, 1 drop_group (for r1 only), 1 finish_group.
    try t.expectEqual(@as(usize, 2), rec.begin_group_n);
    try t.expectEqual(@as(usize, 1), rec.drop_group_n);
    try t.expectEqual(r1.toU64(), rec.dropped_group_rids[0]);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(r2.toU64(), rec.last_fg_rids[0]);
}

test "loopback pair: LeaderGateway.prefill round-trips reserve_tokens to CoolerFollower.prefill_tokens across chunked prefill" {
    const t = std.testing;
    const Call = struct { rid: u64, pos: u32, rows: usize, reserve_tokens: u32 };
    const MockCooler = struct {
        calls: [4]Call = undefined,
        call_n: usize = 0,
        run_tokens_n: usize = 0,

        fn warmup(_: *anyopaque) !void {}
        fn reset(_: *anyopaque) !void {}
        fn runTokens(raw: *anyopaque, _: u64, ids: []const u32, _: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.run_tokens_n += ids.len;
        }
        fn prefillTokens(raw: *anyopaque, rid: u64, ids: []const u32, pos: u32, reserve_tokens: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls[self.call_n] = .{ .rid = rid, .pos = pos, .rows = ids.len, .reserve_tokens = reserve_tokens };
            self.call_n += 1;
        }
        fn dropReq(_: *anyopaque, _: u64) void {}
    };

    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xCAFE_1001);
    const r2 = TpReqId.fromU64(0xCAFE_1002);

    // Chunk 0 & Chunk 1 of 16k prefill carry reserve_tokens=16384; r2 omits reserve_tokens (defaults to 0).
    try leader.prefill(.{ .rid = r1, .rows = 4, .flags = rpc_types.prefill_flag_reset, .reserve_tokens = 16384 }, &.{ 1, 2, 3, 4 });
    try leader.prefill(.{ .rid = r1, .rows = 4, .flags = 0, .reserve_tokens = 16384 }, &.{ 5, 6, 7, 8 });
    try leader.prefill(.{ .rid = r2, .rows = 2, .flags = rpc_types.prefill_flag_reset }, &.{ 9, 10 });
    try leader.verify(r1, &.{ 11, 12 }, 0);
    try leader.shutdown();

    var mock: MockCooler = .{};
    try pipe.runCoolerFollower(@ptrCast(&mock), .{
        .warmup = MockCooler.warmup,
        .reset_cache = MockCooler.reset,
        .run_tokens = MockCooler.runTokens,
        .prefill_tokens = MockCooler.prefillTokens,
        .drop_req = MockCooler.dropReq,
    }, false);

    try t.expectEqual(@as(usize, 3), mock.call_n);
    try t.expectEqual(Call{ .rid = r1.toU64(), .pos = 0, .rows = 4, .reserve_tokens = 16384 }, mock.calls[0]);
    try t.expectEqual(Call{ .rid = r1.toU64(), .pos = 4, .rows = 4, .reserve_tokens = 16384 }, mock.calls[1]);
    try t.expectEqual(Call{ .rid = r2.toU64(), .pos = 0, .rows = 2, .reserve_tokens = 0 }, mock.calls[2]);
    // Verify still routes through run_tokens (2 tokens) without touching prefill_tokens.
    try t.expectEqual(@as(usize, 2), mock.run_tokens_n);
}

test "loopback pair: GroupVerifyGuard.finish stays in lockstep after mid-round dropGroup" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xBEEF_0001);
    const r2 = TpReqId.fromU64(0xBEEF_0002);

    {
        var g = try leader.beginGroupVerifyBatch(&.{
            .{ .rid = r1, .width = 4 },
            .{ .rid = r2, .width = 3 },
        }, &.{
            &.{ 1, 2, 3, 4 },
            &.{ 5, 6, 7 },
        });
        defer g.abortIfUnfinished();

        try leader.dropGroup(r2);

        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.initHandle(r1, 2),
        };
        try g.finish(t.allocator, &entries, 0);
    }
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    try t.expectEqual(@as(usize, 2), rec.begin_group_n);
    try t.expectEqual(@as(usize, 1), rec.drop_group_n);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(r1.toU64(), rec.last_fg_rids[0]);
    try t.expectEqual(@as(u32, 2), rec.last_fg_accs[0]);
}

test "loopback pair: GroupVerifyGuard.finish stays in lockstep after mid-round dropReq" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xBEEF_0011);
    const r2 = TpReqId.fromU64(0xBEEF_0012);

    {
        var g = try leader.beginGroupVerifyBatch(&.{
            .{ .rid = r1, .width = 4 },
            .{ .rid = r2, .width = 3 },
        }, &.{
            &.{ 1, 2, 3, 4 },
            &.{ 5, 6, 7 },
        });
        defer g.abortIfUnfinished();

        leader.dropReq(r2);

        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.initHandle(r1, 3),
        };
        try g.finish(t.allocator, &entries, 0);
    }
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    try t.expectEqual(@as(usize, 2), rec.begin_group_n);
    try t.expectEqual(@as(usize, 1), rec.drop_req_n);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(r1.toU64(), rec.last_fg_rids[0]);
    try t.expectEqual(@as(u32, 3), rec.last_fg_accs[0]);
}

test "loopback pair: GroupVerifyGuard.finish rejects closed or stale round with SushiTpRoundMismatch" {
    const t = std.testing;
    var pipe = LoopbackPipe.init(t.allocator);
    defer pipe.deinit();
    var leader = LeaderGateway.init(pipe.leadSink());

    const r1 = TpReqId.fromU64(0xBEEF_0021);
    const r2 = TpReqId.fromU64(0xBEEF_0022);

    // Closed round: all slots dropped before finish -> live stamp is unstamped.
    {
        var g = try leader.beginGroupVerify(r1, 2, &.{ 1, 2 });
        defer g.abortIfUnfinished();
        try leader.dropGroup(r1);
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 1)};
        try expectError(error.SushiTpRoundMismatch, g.finish(t.allocator, &entries, 0));
        g.disown();
    }

    // Stale round: original round closed and a new round opened with a different round_seq.
    {
        var g_stale = try leader.beginGroupVerify(r1, 2, &.{ 3, 4 });
        defer g_stale.abortIfUnfinished();
        try leader.dropGroup(r1);

        var g_new = try leader.beginGroupVerify(r2, 2, &.{ 5, 6 });
        defer g_new.abortIfUnfinished();

        const entries_stale = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r1, 1)};
        try expectError(error.SushiTpRoundMismatch, g_stale.finish(t.allocator, &entries_stale, 0));
        g_stale.disown();

        const entries_new = [_]FinishGroupEntry{try FinishGroupEntry.initHandle(r2, 1)};
        try g_new.finish(t.allocator, &entries_new, 0);
    }
    try leader.shutdown();

    var rec: RecordingFollower = .{};
    try pipe.runFollower(FollowerContract.from(RecordingFollower, &rec), false);
    try t.expectEqual(@as(usize, 3), rec.begin_group_n);
    try t.expectEqual(@as(usize, 2), rec.drop_group_n);
    try t.expectEqual(@as(usize, 1), rec.finish_group_n);
    try t.expectEqual(r2.toU64(), rec.last_fg_rids[0]);
    try t.expectEqual(@as(u32, 1), rec.last_fg_accs[0]);
}
