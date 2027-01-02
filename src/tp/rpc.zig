//! TP leader->follower 64-byte Header RPC + inline bookkeeping queue.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const rpc_types = @import("rpc_types.zig");

pub const Op = rpc_types.Op;
pub const Book = rpc_types.Book;
pub const wire_magic = rpc_types.wire_magic;
pub const protocol_version = rpc_types.protocol_version;
pub const max_body_words = rpc_types.max_body_words;
pub const decodeOp = rpc_types.decodeOp;
pub const decodeBook = rpc_types.decodeBook;
pub const wireAbiDigest = rpc_types.wireAbiDigest;
pub const Handshake = rpc_types.Handshake;
pub const Channel = rpc_types.Channel;
pub const exchangeHandshake = rpc_types.exchangeHandshake;
pub const Header = rpc_types.Header;
pub const inline_words = rpc_types.inline_words;
pub const packet_words = rpc_types.packet_words;
pub const record_words = rpc_types.record_words;
pub const BookRecord = rpc_types.BookRecord;
pub const Call = rpc_types.Call;
pub const WordsFn = rpc_types.WordsFn;
pub const TpReqId = rpc_types.TpReqId;
pub const GroupSlot = rpc_types.GroupSlot;
pub const GroupRoundStamp = rpc_types.GroupRoundStamp;
pub const ForwardRowSeg = rpc_types.ForwardRowSeg;
pub const PrefillOpts = rpc_types.PrefillOpts;
pub const RestoreStateOpts = rpc_types.RestoreStateOpts;
pub const EpochedSnapId = rpc_types.EpochedSnapId;
pub const CoolerFollowerOps = rpc_types.CoolerFollowerOps;
pub const CoolerFollower = rpc_types.CoolerFollower;
pub const GroupVerifyHooks = rpc_types.GroupVerifyHooks;
pub const GroupVerifyGuard = rpc_types.GroupVerifyGuard;
pub const beginGroupVerify = rpc_types.beginGroupVerify;
pub const packU64 = rpc_types.packU64;
pub const unpackU64 = rpc_types.unpackU64;
pub const frameWords = rpc_types.frameWords;
pub const frameToWords = rpc_types.frameToWords;
pub const writeFrame = rpc_types.writeFrame;
pub const readFrame = rpc_types.readFrame;
pub const MediaMeta = rpc_types.MediaMeta;
pub const FinishGroupEntry = rpc_types.FinishGroupEntry;
pub const finishGroupWords = rpc_types.finishGroupWords;
pub const encodeFinishGroup = rpc_types.encodeFinishGroup;
pub const decodeFinishGroup = rpc_types.decodeFinishGroup;
pub const RestoreSub = rpc_types.RestoreSub;
pub const SnapRestoreFrame = rpc_types.SnapRestoreFrame;
pub const SnapRestoreMsg = rpc_types.SnapRestoreMsg;
pub const encodeSnapRestoreMsg = rpc_types.encodeSnapRestoreMsg;
pub const decodeSnapRestoreMsg = rpc_types.decodeSnapRestoreMsg;
pub const TpRpcMsg = rpc_types.TpRpcMsg;
pub const FollowerContract = rpc_types.FollowerContract;

pub const StreamState = struct {
    book: std.ArrayList(BookRecord) = .empty,
    mu: std.c.pthread_mutex_t = .{},
    seq: u32 = 0,

    pub fn queue(self: *StreamState, kind: Book, args: [4]u32) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.appendRecord(std.heap.c_allocator, kind, args);
    }

    /// Appends one whole `BookRecord` atomically, so a failed append can never leave a partial record in `book`.
    fn appendRecord(self: *StreamState, allocator: std.mem.Allocator, kind: Book, args: [4]u32) !void {
        try self.book.append(allocator, BookRecord.init(kind, args));
    }

    pub fn clear(self: *StreamState) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.book.clearRetainingCapacity();
    }

    pub fn leadWith(self: *StreamState, h: Header, payload: []const u32, send_fn: WordsFn) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const book_words_len = std.math.mul(usize, self.book.items.len, record_words) catch return error.SushiTpPayloadTooLarge;
        const total_body = std.math.add(usize, book_words_len, payload.len) catch return error.SushiTpPayloadTooLarge;
        if (total_body > max_body_words) return error.SushiTpPayloadTooLarge;
        var head = h;
        const next_seq = self.seq +% 1;
        head.seq = next_seq;
        head.book_words = std.math.cast(u32, book_words_len) orelse return error.SushiTpPayloadTooLarge;
        head.payload_words = std.math.cast(u32, payload.len) orelse return error.SushiTpPayloadTooLarge;
        var pkt: [packet_words]u32 = undefined;
        const overflow = if (total_body > inline_words) try std.heap.c_allocator.alloc(u32, total_body - inline_words) else null;
        defer if (overflow) |ov| std.heap.c_allocator.free(ov);
        try packPacket(head, self.book.items, payload, &pkt, overflow);
        try send_fn(&pkt);
        if (overflow) |ov| try send_fn(ov);
        self.seq = next_seq;
        self.book.clearRetainingCapacity();
    }

    pub fn followWith(self: *StreamState, recv_fn: WordsFn) !Call {
        return self.followWithSplit(recv_fn, recv_fn);
    }

    pub fn followWithSplit(self: *StreamState, recv_head_fn: WordsFn, recv_overflow_fn: WordsFn) !Call {
        var pkt: [packet_words]u32 = undefined;
        try recv_head_fn(&pkt);
        const h = unpackHeader(&pkt);
        self.seq +%= 1;
        if (h.seq != self.seq) return error.SushiTpSequence;
        _ = try h.decodeOp();
        if (h.book_words % record_words != 0) return error.SushiTpInvalidBook;
        const total_body: usize = @as(usize, h.book_words) + @as(usize, h.payload_words);
        if (total_body > max_body_words) return error.SushiTpPayloadTooLarge;
        const body = try std.heap.c_allocator.alloc(u32, total_body);
        errdefer std.heap.c_allocator.free(body);
        const inlined = @min(total_body, inline_words);
        @memcpy(body[0..inlined], pkt[Header.words..][0..inlined]);
        if (total_body > inline_words) try recv_overflow_fn(body[inline_words..]);
        var bi: usize = 0;
        while (bi < h.book_words) : (bi += record_words) {
            _ = try decodeBook(body[bi]);
        }
        return .{ .h = h, .body = body };
    }
};

fn writeBodySlice(dst_inline: []u32, dst_over: ?[]u32, offset: usize, src: []const u32) error{OverflowTooSmall}!usize {
    var pos = offset;
    var rem = src;
    if (pos < dst_inline.len and rem.len > 0) {
        const take = @min(rem.len, dst_inline.len - pos);
        @memcpy(dst_inline[pos..][0..take], rem[0..take]);
        pos += take;
        rem = rem[take..];
    }
    if (rem.len > 0) {
        const over = dst_over orelse return error.OverflowTooSmall;
        const over_off = pos - dst_inline.len;
        if (over.len < over_off or over.len - over_off < rem.len) return error.OverflowTooSmall;
        @memcpy(over[over_off..][0..rem.len], rem);
        pos += rem.len;
    }
    return pos;
}

pub fn packPacket(head: Header, book_records: []const BookRecord, payload: []const u32, pkt: *[packet_words]u32, overflow: ?[]u32) error{OverflowTooSmall}!void {
    pkt[0..Header.words].* = @bitCast(std.mem.toBytes(head));
    @memset(pkt[Header.words..], 0);
    const book_items = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(book_records));
    const after_book = try writeBodySlice(pkt[Header.words..], overflow, 0, book_items);
    _ = try writeBodySlice(pkt[Header.words..], overflow, after_book, payload);
}

pub fn unpackHeader(pkt: *const [packet_words]u32) Header {
    return std.mem.bytesToValue(Header, std.mem.asBytes(pkt[0..Header.words]));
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
            .op = @backingInt(Op.verify),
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
            try t.expectEqualSlices(u32, &.{ @backingInt(Book.arm), @intCast(bi + 1), 2, 3, 4 }, rec);
        }
        try t.expectEqualSlices(u32, payload_buf[0..tc.payload_n], call.body[call.h.book_words..]);
    }
    Wire.resetWire();
    st.seq = 0;
    try st.leadWith(.{ .op = @backingInt(Op.end) }, &.{}, Wire.send);
    st.seq = 9;
    try expectError(error.SushiTpSequence, st.followWith(Wire.recv));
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
                .op = @backingInt(Op.begin_group),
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
    try expectError(error.Dsv41VerifyTooWide, beginGroupVerify(GroupVerifyHooks.from(Harness, &h), 9));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, null), h.leader_verify);
    try t.expectEqual(@as(?usize, null), follower_verify);
    try t.expectEqual(@as(u32, 0), leader_rpc.seq);

    // 2. Local beginVerifyReq succeeds, then RPC send fails: leader rolls back fresh snapshot,
    //    and followers receive no .begin_group packet.
    Wire.reset();
    Wire.fail_send = true;
    try expectError(error.TpLost, beginGroupVerify(GroupVerifyHooks.from(Harness, &h), 4));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, null), h.leader_verify);
    try t.expectEqual(@as(?usize, null), follower_verify);

    // 3. Normal success: leader opens snapshot first, then broadcasts .begin_group to follower.
    Wire.reset();
    leader_rpc.seq = 0;
    follower_rpc.seq = 0;
    try beginGroupVerify(GroupVerifyHooks.from(Harness, &h), 4);
    try t.expectEqual(@as(?usize, 4), h.leader_verify);
    try t.expectEqual(@as(usize, 1), Wire.send_n);
    const call = try follower_rpc.followWith(Wire.recv);
    defer std.heap.c_allocator.free(call.body);
    try t.expectEqual(@backingInt(Op.begin_group), call.h.op);
    try t.expectEqual(@as(u32, 4), call.h.rows);
    const got_rid: u64 = @as(u64, call.h.pos) | (@as(u64, call.h.arg) << 32);
    try t.expectEqual(h.rid, got_rid);
    follower_verify = call.h.rows;

    // 4. Local beginVerifyReq fails with Dsv41VerifyOpen: zero packets sent, and the already-open
    //    leader and follower snapshots remain intact (errdefer must not drop an existing snapshot).
    Wire.reset();
    try expectError(error.Dsv41VerifyOpen, beginGroupVerify(GroupVerifyHooks.from(Harness, &h), 2));
    try t.expectEqual(@as(usize, 0), Wire.send_n);
    try t.expectEqual(@as(?usize, 4), h.leader_verify);
    try t.expectEqual(@as(?usize, 4), follower_verify);
}

test "rpc: followWith rejects invalid op, invalid book tags, misaligned book_words, and oversized body" {
    const t = std.testing;
    const BadWire = struct {
        var pkt: [packet_words]u32 = @splat(0);
        fn recv(words: []u32) !void {
            @memcpy(words, pkt[0..words.len]);
        }
    };
    var st: StreamState = .{};
    defer st.book.deinit(std.heap.c_allocator);

    // Invalid op tags (0, 999, max u32) must fail with structured protocol error, never @enumFromInt.
    for ([_]u32{ 0, 999, std.math.maxInt(u32) }) |bad_op| {
        st.seq = 0;
        try expectError(error.SushiTpInvalidOp, decodeOp(bad_op));
        try packPacket(.{ .seq = 1, .op = bad_op }, &.{}, &.{}, &BadWire.pkt, null);
        try expectError(error.SushiTpInvalidOp, st.followWith(BadWire.recv));
    }

    // Valid ops decode cleanly.
    const op_info = @typeInfo(Op).@"enum";
    inline for (op_info.field_names, op_info.field_values) |f_name, f_val| {
        try t.expectEqual(@field(Op, f_name), try decodeOp(@intCast(f_val)));
    }

    // Misaligned book_words (not multiple of record_words=5) must fail cleanly.
    st.seq = 0;
    try packPacket(.{ .seq = 1, .op = @backingInt(Op.end), .book_words = 3 }, &.{}, &.{}, &BadWire.pkt, null);
    try expectError(error.SushiTpInvalidBook, st.followWith(BadWire.recv));

    // Unknown Book tag inside inline bookkeeping record must fail cleanly without leaking body.
    st.seq = 0;
    const bad_book = [_]BookRecord{.{ .kind = 99, .args = .{ 1, 2, 3, 4 } }};
    try packPacket(.{ .seq = 1, .op = @backingInt(Op.end), .book_words = record_words }, &bad_book, &.{}, &BadWire.pkt, null);
    try expectError(error.SushiTpInvalidBook, st.followWith(BadWire.recv));

    // Oversized body claim must fail before allocating multi-GiB buffers.
    st.seq = 0;
    try packPacket(.{ .seq = 1, .op = @backingInt(Op.end), .payload_words = @intCast(max_body_words + 1) }, &.{}, &.{}, &BadWire.pkt, null);
    try expectError(error.SushiTpPayloadTooLarge, st.followWith(BadWire.recv));
}

test "rpc: startup Handshake rejects mismatched version, wire ABI, config digest, rank, or magic" {
    const cfg_a: [16]u8 = @splat(0x41);
    const cfg_b: [16]u8 = @splat(0x42);

    const MockChannel = struct {
        peer_bytes: [Handshake.wire_bytes]u8,
        pub fn allGather(self: *@This(), src: []const u8, dst: []u8) !void {
            @memcpy(dst[0..Handshake.wire_bytes], src);
            @memcpy(dst[Handshake.wire_bytes .. 2 * Handshake.wire_bytes], &self.peer_bytes);
        }
    };

    const h0 = Handshake.init(0, 2, cfg_a);
    const h1_ok = Handshake.init(1, 2, cfg_a);
    var ch_ok = MockChannel{ .peer_bytes = h1_ok.encode() };
    try exchangeHandshake(Channel.from(MockChannel, &ch_ok), h0);

    // Mismatched protocol version.
    var h1_ver = h1_ok;
    h1_ver.protocol_version += 1;
    var ch_ver = MockChannel{ .peer_bytes = h1_ver.encode() };
    try expectError(error.SushiTpVersionMismatch, exchangeHandshake(Channel.from(MockChannel, &ch_ver), h0));

    // Mismatched wire ABI / build digest.
    var h1_abi = h1_ok;
    h1_abi.build_digest[0] ^= 0xff;
    var ch_abi = MockChannel{ .peer_bytes = h1_abi.encode() };
    try expectError(error.SushiTpBuildMismatch, exchangeHandshake(Channel.from(MockChannel, &ch_abi), h0));

    // Mismatched model/config digest.
    const h1_cfg = Handshake.init(1, 2, cfg_b);
    var ch_cfg = MockChannel{ .peer_bytes = h1_cfg.encode() };
    try expectError(error.SushiTpConfigMismatch, exchangeHandshake(Channel.from(MockChannel, &ch_cfg), h0));

    // Mismatched world_size.
    var h1_ws = h1_ok;
    h1_ws.world_size = 4;
    var ch_ws = MockChannel{ .peer_bytes = h1_ws.encode() };
    try expectError(error.SushiTpWorldSizeMismatch, exchangeHandshake(Channel.from(MockChannel, &ch_ws), h0));

    // Mismatched rank slot.
    var h1_rk = h1_ok;
    h1_rk.rank = 0;
    var ch_rk = MockChannel{ .peer_bytes = h1_rk.encode() };
    try expectError(error.SushiTpRankMismatch, exchangeHandshake(Channel.from(MockChannel, &ch_rk), h0));

    // Corrupt magic bytes.
    var bad_magic = h1_ok.encode();
    bad_magic[0] = 'X';
    var ch_magic = MockChannel{ .peer_bytes = bad_magic };
    try expectError(error.SushiTpHandshakeBadMagic, exchangeHandshake(Channel.from(MockChannel, &ch_magic), h0));
}

test "rpc: R3W-14 StreamState.leadWith keeps self.seq intact when send_fn fails and rejects oversized body" {
    const t = std.testing;
    const Wire = struct {
        var fail: bool = true;
        var last_pkt: [packet_words]u32 = @splat(0);
        fn send(words: []u32) !void {
            if (fail) return error.TpLost;
            @memcpy(last_pkt[0..words.len], words);
        }
        fn recv(words: []u32) !void {
            @memcpy(words, last_pkt[0..words.len]);
        }
    };
    var leader: StreamState = .{};
    var follower: StreamState = .{};
    defer {
        leader.book.deinit(std.heap.c_allocator);
        follower.book.deinit(std.heap.c_allocator);
    }
    Wire.fail = true;
    try expectError(error.TpLost, leader.leadWith(.{ .op = @backingInt(Op.end) }, &.{}, Wire.send));
    try t.expectEqual(@as(u32, 0), leader.seq);

    Wire.fail = false;
    try leader.leadWith(.{ .op = @backingInt(Op.end) }, &.{}, Wire.send);
    const call = try follower.followWith(Wire.recv);
    defer std.heap.c_allocator.free(call.body);
    try t.expectEqual(@as(u32, 1), call.h.seq);
    try t.expectEqual(@as(u32, 1), leader.seq);

    // Oversized payload is rejected before mutating seq or sending.
    const huge_slice: []const u32 = @as([*]const u32, @ptrFromInt(4))[0 .. max_body_words + 1];
    try expectError(error.SushiTpPayloadTooLarge, leader.leadWith(.{ .op = @backingInt(Op.end) }, huge_slice, Wire.send));
    try t.expectEqual(@as(u32, 1), leader.seq);
}

test "rpc: StreamState.queue reserves its whole record so a failed append leaves no partial entry" {
    const t = std.testing;
    const FailNext = struct {
        var fail: bool = false;
        const vt: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };
        fn alloc(_: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
            if (fail) return null;
            return t.allocator.rawAlloc(len, al, ra);
        }
        fn resize(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) bool {
            if (fail) return false;
            return t.allocator.rawResize(mem, al, new_len, ra);
        }
        fn remap(_: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
            if (fail) return null;
            return t.allocator.rawRemap(mem, al, new_len, ra);
        }
        fn free(_: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
            t.allocator.rawFree(mem, al, ra);
        }
    };
    var st: StreamState = .{};
    defer st.book.deinit(t.allocator);

    // At full capacity, a failed append leaves `book.items.len` unchanged and every stored entry is a complete BookRecord.
    try st.book.ensureTotalCapacity(t.allocator, 1);
    while (st.book.items.len < st.book.capacity) try st.book.append(t.allocator, BookRecord.init(.reset, .{ 0, 0, 0, 0 }));
    const before = st.book.items.len;
    FailNext.fail = true;
    defer FailNext.fail = false;
    try expectError(error.OutOfMemory, st.appendRecord(.{ .ptr = undefined, .vtable = &FailNext.vt }, .arm, .{ 1, 2, 3, 4 }));
    try t.expectEqual(before, st.book.items.len);
    try t.expectEqual(before * record_words, BookRecord.words(st.book.items).len);
}

test "rpc: BookRecord extern layout matches 5-word wire format" {
    const t = std.testing;
    try t.expectEqual(record_words * @sizeOf(u32), @sizeOf(BookRecord));
    const recs = [_]BookRecord{
        BookRecord.init(.arm, .{ 10, 20, 30, 40 }),
        BookRecord.init(.restore, .{ 1, 2, 3, 4 }),
    };
    try t.expectEqual(Book.arm, try recs[0].decodeKind());
    try t.expectEqualSlices(u32, &.{
        @backingInt(Book.arm),     10, 20, 30, 40,
        @backingInt(Book.restore), 1,  2,  3,  4,
    }, BookRecord.words(&recs));
}

test "v1 and v2 peers cannot join a v3 group using wide RDMA collectives" {
    const current = Handshake.init(0, 2, @splat(0));
    for ([_]u32{ 1, 2 }) |old_ver| {
        var legacy = current;
        legacy.protocol_version = old_ver;
        legacy.rank = 1;
        try @import("std").testing.expectError(error.SushiTpVersionMismatch, current.verifyCluster(&(current.encode() ++ legacy.encode())));
    }
}

test "jaccl transport: WrId packed struct is bit-identical to legacy bit-shifts and safe on unknown kinds" {
    const t = std.testing;
    const jaccl_common = @import("jaccl/common.zig");
    const transport = @import("jaccl/transport.zig");
    const WrId = transport.WrId;
    const WrKind = transport.WrKind;
    const Connection = transport.Connection;
    for ([_]usize{ 0, 1, 7, 255 }) |peer| {
        for ([_]usize{ 0, 1, 2, 255 }) |slot| {
            const raw: u64 = (jaccl_common.SEND_WR << 16) | (@as(u64, slot) << 8) | peer;
            const wr = WrId.send(slot, peer);
            try t.expectEqual(raw, wr.toU64());
            const decoded = WrId.fromU64(raw);
            try t.expectEqual(WrKind.send, decoded.kind);
            try t.expectEqual(@as(u8, @intCast(slot)), decoded.slot);
            try t.expectEqual(@as(u8, @intCast(peer)), decoded.peer);
            try t.expectEqual(@as(u40, 0), decoded._pad);
        }
    }
    for ([_]usize{ 0, 1, 2, 3, 255 }) |slot| {
        const raw: u64 = (jaccl_common.RECV_WR << 16) | slot;
        const wr = WrId.recv(slot);
        try t.expectEqual(raw, wr.toU64());
        const decoded = WrId.fromU64(raw);
        try t.expectEqual(WrKind.recv, decoded.kind);
        try t.expectEqual(@as(u8, @intCast(slot)), decoded.peer);
        try t.expectEqual(@as(u8, 0), decoded.slot);
    }
    try t.expectEqual(Connection.ready_recv_wr << 16, WrId.readyRecv().toU64());
    try t.expectEqual(Connection.ready_send_wr << 16, WrId.readySend().toU64());

    // Unknown kind and non-zero upper pad bits decode cleanly without UB and are ignored by applyWc.
    var cn: Connection = .{};
    try cn.applyWc(.{ .wr_id = (@as(u64, 99) << 16) | 7, .status = 0, .opcode = 0, .byte_len = 0, .qp_num = 0 }, null);
    try cn.applyWc(.{ .wr_id = (@as(u64, 1) << 24) | WrId.readyRecv().toU64(), .status = 0, .opcode = 0, .byte_len = 0, .qp_num = 0 }, null);
    try t.expectEqual(@as(usize, 0), cn.ready_received);
    try t.expectEqual(@as(usize, 0), cn.arrived_len);
}

test "rpc: GroupVerifyGuard sends single finish_group RPC and rolls back via abortIfUnfinished on error" {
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
        open: bool = false,
        aborts: usize = 0,
        commits: usize = 0,
        fail_commit: bool = false,

        pub fn beginLocal(self: *@This(), _: usize) !void {
            self.open = true;
        }
        pub fn dropLocal(self: *@This()) void {
            if (self.open) self.aborts += 1;
            self.open = false;
        }
        pub fn leadBeginGroup(self: *@This(), rows: usize) !void {
            const msg: TpRpcMsg = .{ .begin_group = .{ .rid = self.rid, .rows = @intCast(rows) } };
            try self.leader_rpc.leadWith(msg.toHeader(), &.{}, Wire.send);
        }
        fn leadFinish(raw: *anyopaque, entries: []const FinishGroupEntry, flags: u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var buf: [1 + 4 * FinishGroupEntry.words]u32 = undefined;
            const n_words = try finishGroupWords(entries.len);
            encodeFinishGroup(entries, buf[0..n_words]);
            const msg: TpRpcMsg = .{ .finish_group = .{ .entries = entries, .flags = flags } };
            try self.leader_rpc.leadWith(msg.toHeader(), buf[0..n_words], Wire.send);
        }
        fn commitLocal(raw: *anyopaque) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.fail_commit) return error.SimulatedCommitFail;
            self.commits += 1;
            self.open = false;
        }
    };

    var leader_rpc: StreamState = .{};
    var follower_rpc: StreamState = .{};
    defer {
        leader_rpc.book.deinit(std.heap.c_allocator);
        follower_rpc.book.deinit(std.heap.c_allocator);
    }

    // 1. Happy path: begin -> single finish_group RPC for 3 entries -> defer abortIfUnfinished is a no-op.
    Wire.reset();
    var h: Harness = .{ .leader_rpc = &leader_rpc, .rid = 0xCAFE_BABE_1234_5678 };
    {
        var guard = try GroupVerifyGuard.begin(GroupVerifyHooks.from(Harness, &h), 4);
        defer guard.abortIfUnfinished();
        const entries = [_]FinishGroupEntry{
            try FinishGroupEntry.init(0x1001, 2),
            try FinishGroupEntry.init(0x2002, 5),
            try FinishGroupEntry.init(0x3003, 0),
        };
        try guard.finishGroup(&entries, 1, @ptrCast(&h), Harness.leadFinish, @ptrCast(&h), Harness.commitLocal);
    }
    try t.expectEqual(@as(usize, 0), h.aborts);
    try t.expectEqual(@as(usize, 1), h.commits);
    try t.expectEqual(@as(usize, 2), Wire.send_n); // 1 begin_group + 1 finish_group (NOT 3 serial .end!)

    const c0 = try follower_rpc.followWith(Wire.recv);
    defer std.heap.c_allocator.free(c0.body);
    try t.expectEqual(Op.begin_group, try c0.h.decodeOp());
    try t.expectEqual(h.rid, c0.h.reqId());

    const c1 = try follower_rpc.followWith(Wire.recv);
    defer std.heap.c_allocator.free(c1.body);
    try t.expectEqual(Op.finish_group, try c1.h.decodeOp());
    var decoded: [4]FinishGroupEntry = undefined;
    const got = try decodeFinishGroup(c1.body, &decoded);
    try t.expectEqual(@as(usize, 3), got.len);
    try t.expectEqual(@as(u64, 0x1001), got[0].rid());
    try t.expectEqual(@as(u32, 2), got[0].accepted);
    try t.expectEqual(@as(u64, 0x2002), got[1].rid());
    try t.expectEqual(@as(u32, 5), got[1].accepted);
    try t.expectEqual(@as(u64, 0x3003), got[2].rid());
    try t.expectEqual(@as(u32, 0), got[2].accepted);

    // 2. Error between begin and finish triggers defer abortIfUnfinished rollback.
    Wire.reset();
    leader_rpc.seq = 0;
    h = .{ .leader_rpc = &leader_rpc, .rid = 0x9999 };
    const EarlyExit = struct {
        fn run(hh: *Harness) !void {
            var guard = try GroupVerifyGuard.begin(GroupVerifyHooks.from(Harness, hh), 2);
            defer guard.abortIfUnfinished();
            return error.MidVerifyFailure;
        }
    };
    try expectError(error.MidVerifyFailure, EarlyExit.run(&h));
    try t.expectEqual(@as(usize, 1), h.aborts);
    try t.expect(!h.open);

    // 3. Local commit error inside finishGroup still triggers defer abortIfUnfinished rollback.
    Wire.reset();
    leader_rpc.seq = 0;
    h = .{ .leader_rpc = &leader_rpc, .rid = 0x8888, .fail_commit = true };
    {
        var guard = try GroupVerifyGuard.begin(GroupVerifyHooks.from(Harness, &h), 2);
        defer guard.abortIfUnfinished();
        const entries = [_]FinishGroupEntry{try FinishGroupEntry.init(0x8888, 1)};
        try expectError(error.SimulatedCommitFail, guard.finishGroup(&entries, 0, @ptrCast(&h), Harness.leadFinish, @ptrCast(&h), Harness.commitLocal));
    }
    try t.expectEqual(@as(usize, 1), h.aborts);
    try t.expect(!h.open);
}

test "rpc: packU64/unpackU64, TpRpcMsg, and SnapRestoreMsg EpochedSnapId round-trip" {
    const t = std.testing;
    const contract = @import("contract.zig");
    const vals = [_]u64{ 0, 1, 0xFFFF_FFFF, 0x1_0000_0000, 0xDEAD_BEEF_CAFE_BABE, std.math.maxInt(u64) };
    for (vals) |v| {
        const w = packU64(v);
        try t.expectEqual(v, unpackU64(w));
        const h = (Header{}).withReqId(v);
        try t.expectEqual(v, h.reqId());
    }

    const e1 = contract.TpSessionEpoch.invalid.next();
    const raw = encodeSnapRestoreMsg(.{
        .rid = 0x1234_5678_9ABC_DEF0,
        .cp_snap = .{ .epoch = e1, .id = 11 },
        .rows_snap = .{ .epoch = e1, .id = 22 },
    });
    const ok = try decodeSnapRestoreMsg(&raw, e1);
    try t.expectEqual(@as(u64, 0x1234_5678_9ABC_DEF0), ok.rid);
    try t.expect(ok.cp_snap.eql(.{ .epoch = e1, .id = 11 }));
    try t.expect(ok.rows_snap.eql(.{ .epoch = e1, .id = 22 }));
    try expectError(error.TpStaleSnapshot, decodeSnapRestoreMsg(&raw, .invalid));
}

test "rpc: packPacket returns OverflowTooSmall when overflow is missing or too short" {
    const t = std.testing;
    var pkt: [packet_words]u32 = undefined;
    const wide_payload: [inline_words + 3]u32 = @splat(7);
    try expectError(error.OverflowTooSmall, packPacket(.{}, &.{}, &wide_payload, &pkt, null));
    var short_over: [2]u32 = undefined;
    try expectError(error.OverflowTooSmall, packPacket(.{}, &.{}, &wide_payload, &pkt, &short_over));
    var exact_over: [3]u32 = undefined;
    try packPacket(.{}, &.{}, &wide_payload, &pkt, &exact_over);
    try t.expectEqualSlices(u32, wide_payload[inline_words..], &exact_over);

    // Book records filling inline_words + payload spilling into overflow.
    const book: [(inline_words / record_words) + 1]BookRecord = @splat(BookRecord.init(.arm, .{ 1, 2, 3, 4 }));
    const needed = book.len * record_words + 1 - inline_words;
    try expectError(error.OverflowTooSmall, packPacket(.{}, &book, &.{9}, &pkt, null));
    var book_over: [16]u32 = undefined;
    try expectError(error.OverflowTooSmall, packPacket(.{}, &book, &.{9}, &pkt, book_over[0 .. needed - 1]));
    try packPacket(.{}, &book, &.{9}, &pkt, book_over[0..needed]);
    try t.expectEqual(@as(u32, 9), book_over[needed - 1]);
}
