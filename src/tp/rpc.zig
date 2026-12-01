//! TP leader->follower 64-byte Header RPC + inline bookkeeping queue.
const std = @import("std");

pub const Op = enum(u32) {
    prefill = 1,
    draft,
    verify,
    end,
    reset_cache,
    shutdown,
    warm,
    forward_rows,
    draft_batch,
    begin_group,
    drop_group,
    finish_group,
    drop_req,
    reserve_req,
    restore_state,
};

pub const Book = enum(u32) {
    reset = 1,
    arm,
    snap_take,
    snap_slice,
    snap_free,
    restore,
};

pub const Header = extern struct {
    seq: u32 = 0,
    pos: u32 = 0,
    op: u32 = 0,
    rows: u32 = 0,
    arg: u32 = 0,
    book_words: u32 = 0,
    payload_words: u32 = 0,
    flags: u32 = 0,
    prev_accepted: u32 = 0,
    strength_bits: u32 = 0,
    media_ndim: u32 = 0,
    media_shape: [3]u32 = .{ 0, 0, 0 },
    media_dtype: u32 = 0,
    media_offset: u32 = 0,

    pub const flag_want_all: u32 = 1 << 0;
    pub const flag_ablate: u32 = 1 << 1;
    pub const flag_prev_finish: u32 = 1 << 2;
    pub const flag_prev_record: u32 = 1 << 3;
    pub const flag_greedy_head: u32 = 1 << 4;
    pub const flag_state_only: u32 = 1 << 5;
    pub const flag_verify_open: u32 = 1 << 6;

    pub const words = @sizeOf(Header) / 4;

    pub fn hasWantAll(self: Header) bool {
        return (self.flags & flag_want_all) != 0;
    }

    pub fn hasAblate(self: Header) bool {
        return (self.flags & flag_ablate) != 0;
    }

    pub fn hasPrevFinish(self: Header) bool {
        return (self.flags & flag_prev_finish) != 0;
    }

    pub fn prevFinishRecord(self: Header) bool {
        return (self.flags & flag_prev_record) != 0;
    }

    pub fn hasGreedyHead(self: Header) bool {
        return (self.flags & flag_greedy_head) != 0;
    }

    pub fn hasStateOnly(self: Header) bool {
        return (self.flags & flag_state_only) != 0;
    }

    pub fn hasVerifyOpen(self: Header) bool {
        return (self.flags & flag_verify_open) != 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(Header) == 64);
}

pub const inline_words: usize = 32;
pub const packet_words: usize = Header.words + inline_words;
pub const record_words: usize = 5;

pub const Call = struct {
    h: Header,
    body: []u32,
};

pub const StreamState = struct {
    book: std.ArrayList(u32) = .empty,
    mu: std.c.pthread_mutex_t = .{},
    seq: u32 = 0,

    pub fn queue(self: *StreamState, kind: Book, args: [4]u32) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.book.append(std.heap.c_allocator, @intFromEnum(kind));
        try self.book.appendSlice(std.heap.c_allocator, &args);
    }

    pub fn clear(self: *StreamState) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.book.clearRetainingCapacity();
    }

    pub fn leadWith(self: *StreamState, h: Header, payload: []const u32, send_fn: anytype) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var head = h;
        self.seq +%= 1;
        head.seq = self.seq;
        head.book_words = @intCast(self.book.items.len);
        head.payload_words = @intCast(payload.len);
        const total_body = self.book.items.len + payload.len;
        var pkt: [packet_words]u32 = undefined;
        const overflow = if (total_body > inline_words) try std.heap.c_allocator.alloc(u32, total_body - inline_words) else null;
        defer if (overflow) |ov| std.heap.c_allocator.free(ov);
        packPacket(head, self.book.items, payload, &pkt, overflow);
        try send_fn(&pkt);
        if (overflow) |ov| try send_fn(ov);
        self.book.clearRetainingCapacity();
    }

    pub fn followWith(self: *StreamState, recv_fn: anytype) !Call {
        var pkt: [packet_words]u32 = undefined;
        try recv_fn(&pkt);
        const h = unpackHeader(&pkt);
        self.seq +%= 1;
        if (h.seq != self.seq) return error.SushiTpSequence;
        const total_body: usize = @as(usize, h.book_words) + @as(usize, h.payload_words);
        const body = try std.heap.c_allocator.alloc(u32, total_body);
        errdefer std.heap.c_allocator.free(body);
        const inlined = @min(total_body, inline_words);
        @memcpy(body[0..inlined], pkt[Header.words..][0..inlined]);
        if (total_body > inline_words) try recv_fn(body[inline_words..]);
        return .{ .h = h, .body = body };
    }
};

fn writeBodySlice(dst_inline: []u32, dst_over: ?[]u32, offset: usize, src: []const u32) usize {
    var pos = offset;
    var rem = src;
    if (pos < dst_inline.len and rem.len > 0) {
        const take = @min(rem.len, dst_inline.len - pos);
        @memcpy(dst_inline[pos..][0..take], rem[0..take]);
        pos += take;
        rem = rem[take..];
    }
    if (rem.len > 0) {
        const over = dst_over.?;
        const over_off = pos - dst_inline.len;
        @memcpy(over[over_off..][0..rem.len], rem);
        pos += rem.len;
    }
    return pos;
}

pub fn packPacket(head: Header, book_items: []const u32, payload: []const u32, pkt: *[packet_words]u32, overflow: ?[]u32) void {
    pkt[0..Header.words].* = @bitCast(std.mem.toBytes(head));
    @memset(pkt[Header.words..], 0);
    const after_book = writeBodySlice(pkt[Header.words..], overflow, 0, book_items);
    _ = writeBodySlice(pkt[Header.words..], overflow, after_book, payload);
}

pub fn unpackHeader(pkt: *const [packet_words]u32) Header {
    return std.mem.bytesToValue(Header, std.mem.asBytes(pkt[0..Header.words]));
}

/// Opens the leader's local grouped-verify snapshot before broadcasting `.begin_group` to followers.
/// `beginVerifyReq` executes no TP collectives, so validating and opening it locally first guarantees
/// followers never receive `.begin_group` when the leader fails (preventing leaked/desynced follower
/// verify state or follower loop errors). If broadcasting fails after local open succeeds, `dropLocal`
/// rolls back the freshly opened leader snapshot without touching any previously open snapshot on
/// `beginLocal` errors such as `Dsv41VerifyOpen`.
pub fn beginGroupVerify(ctx: anytype, rows: usize) !void {
    try ctx.beginLocal(rows);
    errdefer ctx.dropLocal();
    try ctx.leadBeginGroup(rows);
}

test "rpc: packed bcast sends Header+body in 1 round-trip up to inline_words and splits wider overflow" {
    const t = std.testing;
    const Wire = struct {
        var pkts: [4][64]u32 = undefined;
        var lens: [4]usize = @splat(0);
        var send_n: usize = 0;
        var recv_n: usize = 0;

        fn resetWire() void {
            send_n = 0;
            recv_n = 0;
            lens = @splat(0);
        }
        fn send(words: []u32) !void {
            lens[send_n] = words.len;
            @memcpy(pkts[send_n][0..words.len], words);
            send_n += 1;
        }
        fn recv(words: []u32) !void {
            try t.expectEqual(lens[recv_n], words.len);
            @memcpy(words, pkts[recv_n][0..words.len]);
            recv_n += 1;
        }
    };
    var st: StreamState = .{};
    defer {
        st.clear();
        st.book.deinit(std.heap.c_allocator);
    }
    for ([_]struct { book_n: usize, payload_n: usize, calls: usize }{
        .{ .book_n = 0, .payload_n = 0, .calls = 1 },
        .{ .book_n = 0, .payload_n = 17, .calls = 1 },
        .{ .book_n = 1, .payload_n = 27, .calls = 1 },
        .{ .book_n = 0, .payload_n = inline_words, .calls = 1 },
        .{ .book_n = 3, .payload_n = 22, .calls = 2 },
    }) |tc| {
        Wire.resetWire();
        st.seq = 10;
        for (0..tc.book_n) |bi| try st.queue(.arm, .{ @intCast(bi + 1), 2, 3, 4 });
        var payload_buf: [32]u32 = undefined;
        for (payload_buf[0..tc.payload_n], 0..) |*p, i| p.* = @intCast(1000 + i);
        const h_in: Header = .{
            .pos = 42,
            .op = @intFromEnum(Op.verify),
            .rows = @intCast(tc.payload_n),
            .flags = Header.flag_prev_finish | Header.flag_prev_record | Header.flag_want_all,
            .prev_accepted = 5,
        };
        try st.leadWith(h_in, payload_buf[0..tc.payload_n], Wire.send);
        try t.expectEqual(tc.calls, Wire.send_n);
        try t.expectEqual(packet_words, Wire.lens[0]);
        if (tc.calls == 2) try t.expectEqual(tc.book_n * record_words + tc.payload_n - inline_words, Wire.lens[1]);

        st.seq = 10;
        const call = try st.followWith(Wire.recv);
        defer std.heap.c_allocator.free(call.body);
        try t.expectEqual(tc.calls, Wire.recv_n);
        try t.expectEqual(@as(u32, 11), call.h.seq);
        try t.expect(call.h.hasPrevFinish() and call.h.prevFinishRecord() and call.h.hasWantAll());
        try t.expectEqual(@as(u32, 5), call.h.prev_accepted);
        try t.expectEqual(tc.book_n * record_words, call.h.book_words);
        try t.expectEqual(tc.payload_n, call.h.payload_words);
        for (0..tc.book_n) |bi| {
            const rec = call.body[bi * record_words ..][0..record_words];
            try t.expectEqualSlices(u32, &.{ @intFromEnum(Book.arm), @intCast(bi + 1), 2, 3, 4 }, rec);
        }
        try t.expectEqualSlices(u32, payload_buf[0..tc.payload_n], call.body[call.h.book_words..]);
    }
    Wire.resetWire();
    st.seq = 0;
    try st.leadWith(.{ .op = @intFromEnum(Op.end) }, &.{}, Wire.send);
    st.seq = 9;
    try t.expectError(error.SushiTpSequence, st.followWith(Wire.recv));
}

test "rpc: beginGroupVerify suppresses follower broadcast on local error and rolls back on lead error" {
    const t = std.testing;
    const Wire = struct {
        var pkts: [4][packet_words]u32 = undefined;
        var send_n: usize = 0;
        var recv_n: usize = 0;
        var fail_send: bool = false;

        fn reset() void {
            send_n = 0;
            recv_n = 0;
            fail_send = false;
        }
        fn send(words: []u32) !void {
            if (fail_send) return error.TpLost;
            @memcpy(pkts[send_n][0..words.len], words);
            send_n += 1;
        }
        fn recv(words: []u32) !void {
            @memcpy(words, pkts[recv_n][0..words.len]);
            recv_n += 1;
        }
    };
    const Harness = struct {
        leader_rpc: *StreamState,
        rid: u64,
        leader_verify: ?usize = null,
        max_rows: usize = 8,

        pub fn beginLocal(self: *@This(), rows: usize) !void {
            if (self.leader_verify != null) return error.Dsv41VerifyOpen;
            if (rows <= 1) return;
            if (rows > self.max_rows) return error.Dsv41VerifyTooWide;
            self.leader_verify = rows;
        }
        pub fn dropLocal(self: *@This()) void {
            self.leader_verify = null;
        }
        pub fn leadBeginGroup(self: *@This(), rows: usize) !void {
            try self.leader_rpc.leadWith(.{
                .op = @intFromEnum(Op.begin_group),
                .pos = @truncate(self.rid),
                .arg = @truncate(self.rid >> 32),
                .rows = @intCast(rows),
            }, &.{}, Wire.send);
        }
    };

    var leader_rpc: StreamState = .{};
    var follower_rpc: StreamState = .{};
    defer {
        leader_rpc.book.deinit(std.heap.c_allocator);
        follower_rpc.book.deinit(std.heap.c_allocator);
    }
    var h: Harness = .{ .leader_rpc = &leader_rpc, .rid = 0x1234_5678_9abc_def0 };
    var follower_verify: ?usize = null;

    // 1. Local beginVerifyReq fails (too wide): zero packets sent, follower stays clean.
    Wire.reset();
    try t.expectError(error.Dsv41VerifyTooWide, beginGroupVerify(&h, 9));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, null), h.leader_verify);
    try t.expectEqual(@as(?usize, null), follower_verify);
    try t.expectEqual(@as(u32, 0), leader_rpc.seq);

    // 2. Local beginVerifyReq succeeds, then RPC send fails: leader rolls back fresh snapshot,
    //    and followers receive no .begin_group packet.
    Wire.reset();
    Wire.fail_send = true;
    try t.expectError(error.TpLost, beginGroupVerify(&h, 4));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, null), h.leader_verify);
    try t.expectEqual(@as(?usize, null), follower_verify);

    // 3. Normal success: leader opens snapshot first, then broadcasts .begin_group to follower.
    Wire.reset();
    leader_rpc.seq = 0;
    follower_rpc.seq = 0;
    try beginGroupVerify(&h, 4);
    try t.expectEqual(@as(?usize, 4), h.leader_verify);
    try t.expectEqual(@as(usize, 1), Wire.send_n);
    const call = try follower_rpc.followWith(Wire.recv);
    defer std.heap.c_allocator.free(call.body);
    try t.expectEqual(@intFromEnum(Op.begin_group), call.h.op);
    try t.expectEqual(@as(u32, 4), call.h.rows);
    const got_rid: u64 = @as(u64, call.h.pos) | (@as(u64, call.h.arg) << 32);
    try t.expectEqual(h.rid, got_rid);
    follower_verify = call.h.rows;

    // 4. Local beginVerifyReq fails with Dsv41VerifyOpen: zero packets sent, and the already-open
    //    leader and follower snapshots remain intact (errdefer must not drop an existing snapshot).
    Wire.reset();
    try t.expectError(error.Dsv41VerifyOpen, beginGroupVerify(&h, 2));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, 4), h.leader_verify);
    try t.expectEqual(@as(?usize, 4), follower_verify);
}
