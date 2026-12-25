//! Minimal RFC 6455 WebSocket framing + handshake.
//!
//! Server-side only — no masking on outbound frames; rejects fragmented
//! control frames per spec; tear down on a message over the caller's live limit.
//!
//! Designed to layer on top of `server.Conn`: the caller drives the read/write
//! loop and decides what to do with text frames.

const std = @import("std");
const http_head = @import("http_head.zig");
const expectError = @import("test_expect.zig").expectError;
const ByteBudget = @import("byte_budget.zig").ByteBudget;

/// Magic GUID per RFC 6455 §1.3.
const ws_magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub const Opcode = enum(u4) {
    continuation = 0x0,
    text = 0x1,
    binary = 0x2,
    close = 0x8,
    ping = 0x9,
    pong = 0xA,
    _,
};

pub const Message = struct {
    opcode: Opcode,
    /// Owned by the caller's allocator (free with the same allocator after use).
    payload: []u8,
};

/// Concrete byte-stream transport interface used by WebSocket framing and handshake.
/// Keeps `ws.zig` independent of `server.zig` without duck-typed `anytype` helpers.
pub const Transport = struct {
    ctx: *anyopaque,
    read_fn: *const fn (*anyopaque, []u8, ?i64) anyerror!usize,
    write_all_fn: *const fn (*anyopaque, []const u8) anyerror!void,
    write_all_no_flush_fn: *const fn (*anyopaque, []const u8) anyerror!void,
    flush_fn: *const fn (*anyopaque) anyerror!void,
    now_ms_fn: ?*const fn (*anyopaque) i64 = null,

    pub fn from(comptime ConnT: type, conn: *ConnT) Transport {
        const Adapter = struct {
            fn read(ctx: *anyopaque, buf: []u8, limit_ms: ?i64) anyerror!usize {
                const self: *ConnT = @ptrCast(@alignCast(ctx));
                return self.read(buf, limit_ms);
            }
            fn writeAll(ctx: *anyopaque, data: []const u8) anyerror!void {
                const self: *ConnT = @ptrCast(@alignCast(ctx));
                return self.writeAll(data);
            }
            fn writeAllNoFlush(ctx: *anyopaque, data: []const u8) anyerror!void {
                const self: *ConnT = @ptrCast(@alignCast(ctx));
                return self.writeAllNoFlush(data);
            }
            fn flush(ctx: *anyopaque) anyerror!void {
                const self: *ConnT = @ptrCast(@alignCast(ctx));
                return self.flush();
            }
            fn nowMs(ctx: *anyopaque) i64 {
                const self: *ConnT = @ptrCast(@alignCast(ctx));
                return self.nowMs();
            }
        };
        return .{
            .ctx = @ptrCast(conn),
            .read_fn = Adapter.read,
            .write_all_fn = Adapter.writeAll,
            .write_all_no_flush_fn = Adapter.writeAllNoFlush,
            .flush_fn = Adapter.flush,
            .now_ms_fn = if (comptime @hasDecl(ConnT, "nowMs")) Adapter.nowMs else null,
        };
    }

    pub fn read(self: Transport, buf: []u8, limit_ms: ?i64) !usize {
        return self.read_fn(self.ctx, buf, limit_ms);
    }

    pub fn writeAll(self: Transport, data: []const u8) !void {
        return self.write_all_fn(self.ctx, data);
    }

    pub fn writeAllNoFlush(self: Transport, data: []const u8) !void {
        return self.write_all_no_flush_fn(self.ctx, data);
    }

    pub fn flush(self: Transport) !void {
        return self.flush_fn(self.ctx);
    }
};

/// Minimal `Conn`-like interface used by this module. Keeps `ws.zig`
/// independent of `server.zig`. Any caller that exposes `read(buf, limit_ms) -> usize`
/// and `writeAll([]const u8) -> !void` works.
pub fn WsConn(comptime ConnT: type) type {
    return struct {
        const Self = @This();
        conn: *ConnT,
        /// The cap on a reassembled message, read once when the message starts.
        limit: *const std.atomic.Value(usize),
        /// The cap of the message being read, or of the last one.
        message_limit: usize = 0,
        /// How long a frame, once its first byte came, may wait for each of the rest (null: no limit), as a request
        /// body waits.
        frame_limit_ms: ?i64 = null,
        /// Set when a control or fragmented data message has been partially
        /// reassembled. When non-null, any incoming frame with opcode != 0
        /// (continuation) and != control is a protocol violation.
        in_message: ?std.ArrayList(u8) = null,
        in_opcode: Opcode = .continuation,
        /// What the fragments read so far cost: their payload against `message_limit`; an empty fragment's whole frame
        /// as idle framing, so frames that carry nothing still end.
        budget: ByteBudget = .init(0),

        pub fn init(conn: *ConnT, limit: *const std.atomic.Value(usize)) Self {
            return .{ .conn = conn, .limit = limit };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.in_message) |*buf| buf.deinit(allocator);
        }

        /// Read a complete WebSocket message (handles fragmentation). The
        /// returned `payload` is owned by the caller and must be freed with
        /// the same allocator. On close/ping/pong, the corresponding opcode
        /// is returned with its payload — the caller decides how to respond.
        pub fn readMessage(self: *Self, allocator: std.mem.Allocator) !Message {
            const tr = Transport.from(ConnT, self.conn);
            while (true) {
                if (self.in_message == null) self.message_limit = self.limit.load(.monotonic);
                const frame = try readFrame(tr, allocator, self.message_limit, self.frame_limit_ms);
                // The payload is freed on every exit except the ones that hand it to the caller.
                var returned = false;
                defer if (!returned) allocator.free(frame.payload);

                // Control frames (close/ping/pong) cannot be fragmented and
                // can interleave inside a fragmented data message. Bubble
                // them up immediately to the caller.
                if (isControlOpcode(frame.opcode)) {
                    if (!frame.fin or frame.payload.len > 125) return error.WsProtocol;
                    // RFC 6455 §5.5.1: a Close payload is empty, or carries a 2-byte code and a reason; one byte is
                    // neither.
                    if (frame.opcode == .close and frame.payload.len == 1) return error.WsProtocol;
                    returned = true;
                    return .{ .opcode = frame.opcode, .payload = frame.payload };
                }

                // Data frame: handle fragmentation.
                if (self.in_message == null) {
                    if (frame.opcode == .continuation) return error.WsProtocol;
                    if (frame.fin) {
                        // Single-frame message — return directly.
                        if (frame.opcode == .text and !std.unicode.utf8ValidateSlice(frame.payload)) return self.failInvalidUtf8();
                        returned = true;
                        return .{ .opcode = frame.opcode, .payload = frame.payload };
                    }
                    // First frame of a fragmented message. Charge before storing `in_message` so an error
                    // cannot run both `errdefer buf.deinit` and `WsConn.deinit` on the same buffer.
                    self.budget = .init(self.message_limit);
                    try self.charge(frame);
                    var buf: std.ArrayList(u8) = .empty;
                    errdefer buf.deinit(allocator);
                    try buf.appendSlice(allocator, frame.payload);
                    self.in_message = buf;
                    self.in_opcode = frame.opcode;
                } else {
                    if (frame.opcode != .continuation) return error.WsProtocol;
                    var buf = &self.in_message.?;
                    try self.charge(frame);
                    try buf.appendSlice(allocator, frame.payload);
                    if (frame.fin) {
                        const owned = try buf.toOwnedSlice(allocator);
                        const op = self.in_opcode;
                        self.in_message = null;
                        // RFC 6455 §5.6: a text message is UTF-8 whole, so it is checked once reassembled.
                        if (op == .text and !std.unicode.utf8ValidateSlice(owned)) {
                            allocator.free(owned);
                            return self.failInvalidUtf8();
                        }
                        return .{ .opcode = op, .payload = owned };
                    }
                }
            }
        }

        fn charge(self: *Self, frame: RawFrame) error{ WsTooLarge, WsFraming }!void {
            self.budget.take(frame.payload.len, if (frame.payload.len == 0) frame.wire else 0) catch |err| return switch (err) {
                error.TooLarge => error.WsTooLarge,
                error.FramingOverAllowance => error.WsFraming,
            };
        }

        /// Fails the connection for a text message that is not UTF-8 (RFC 6455 §5.6, §7.4.1): the close frame with
        /// 1007 goes out here, where the code is known, and `error.WsClosed` is the error the caller ends its loop on
        /// without writing a second one (RFC 6455 §5.5.1: an endpoint sends no more than one Close frame).
        fn failInvalidUtf8(self: *Self) error{WsClosed} {
            self.writeClose(1007, "a text message that is not UTF-8") catch {};
            return error.WsClosed;
        }

        pub fn writeText(self: *Self, payload: []const u8) !void {
            try writeFrame(Transport.from(ConnT, self.conn), .text, true, payload);
        }

        pub fn writePong(self: *Self, payload: []const u8) !void {
            try writeFrame(Transport.from(ConnT, self.conn), .pong, true, payload);
        }

        pub fn writeClose(self: *Self, code: u16, reason: []const u8) !void {
            var buf: [125]u8 = undefined;
            const n = @min(reason.len, buf.len - 2);
            std.mem.writeInt(u16, buf[0..2], code, .big);
            @memcpy(buf[2 .. 2 + n], reason[0..n]);
            try writeFrame(Transport.from(ConnT, self.conn), .close, true, buf[0 .. 2 + n]);
        }
    };
}

fn isControlOpcode(op: Opcode) bool {
    return switch (op) {
        .close, .ping, .pong => true,
        else => false,
    };
}

fn isReservedOpcode(op: Opcode) bool {
    return switch (op) {
        .continuation, .text, .binary, .close, .ping, .pong => false,
        else => true,
    };
}

const RawFrame = struct {
    opcode: Opcode,
    fin: bool,
    payload: []u8,
    /// The frame's bytes on the wire: its head, extended length, mask and payload.
    wire: usize,
};

fn readExact(conn: Transport, buf: []u8, deadline_ms: ?i64, fallback_limit_ms: ?i64) !void {
    var off: usize = 0;
    while (off < buf.len) {
        const limit: ?i64 = if (conn.now_ms_fn) |now_ms| blk: {
            if (deadline_ms) |dl| {
                const left = dl -| now_ms(conn.ctx);
                if (left <= 0) return error.ReadStalled;
                break :blk left;
            }
            break :blk fallback_limit_ms;
        } else fallback_limit_ms;
        const n = try conn.read(buf[off..], limit);
        if (n == 0) return error.WsClosed;
        off += n;
    }
}

/// Applies RFC 6455 §5.3 4-byte repeating XOR masking/unmasking in place.
fn applyMask(payload: []u8, mask_key: [4]u8) void {
    const key32: u32 = @bitCast(mask_key);
    var i: usize = 0;
    if (payload.len >= 32) {
        const m32: @Vector(32, u8) = @bitCast(@as(@Vector(8, u32), @splat(key32)));
        while (i + 32 <= payload.len) : (i += 32) {
            const v: @Vector(32, u8) = payload[i..][0..32].*;
            payload[i..][0..32].* = v ^ m32;
        }
    }
    if (i + 16 <= payload.len) {
        const m16: @Vector(16, u8) = @bitCast(@as(@Vector(4, u32), @splat(key32)));
        const v: @Vector(16, u8) = payload[i..][0..16].*;
        payload[i..][0..16].* = v ^ m16;
        i += 16;
    }
    while (i + 4 <= payload.len) : (i += 4) {
        const v: u32 = @bitCast(payload[i..][0..4].*);
        payload[i..][0..4].* = @bitCast(v ^ key32);
    }
    while (i < payload.len) : (i += 1) payload[i] ^= mask_key[i & 3];
}

/// One frame. The wait for its first byte has no limit (a socket idle between messages); once the first byte arrives,
/// the remainder of the frame must complete within `frame_limit_ms` (total per-frame deadline when `conn` provides
/// `nowMs`, or per-read limit on test mocks without a clock), so a frame dripped past the limit is dropped.
fn readFrame(conn: Transport, allocator: std.mem.Allocator, limit: usize, frame_limit_ms: ?i64) !RawFrame {
    var hdr: [2]u8 = undefined;
    try readExact(conn, hdr[0..1], null, null);
    const frame_deadline: ?i64 = if (conn.now_ms_fn) |now_ms|
        if (frame_limit_ms) |ms| now_ms(conn.ctx) +| ms else null
    else
        null;
    try readExact(conn, hdr[1..], frame_deadline, frame_limit_ms);

    const fin = (hdr[0] & 0x80) != 0;
    const rsv = (hdr[0] & 0x70) != 0;
    if (rsv) return error.WsProtocol;
    const op_raw: u4 = @intCast(hdr[0] & 0x0F);
    const opcode: Opcode = @fromBackingInt(@intCast(op_raw));
    if (isReservedOpcode(opcode)) return error.WsProtocol;
    const masked = (hdr[1] & 0x80) != 0;
    if (!masked) return error.WsProtocol; // Client→server MUST be masked.
    const len7: u8 = hdr[1] & 0x7F;
    // RFC 6455 §5.5: control frames cannot be fragmented and payload length must be <= 125 (never 126/127).
    // Reject before reading extended length or allocating the payload buffer.
    if (isControlOpcode(opcode) and (!fin or len7 > 125)) return error.WsProtocol;

    var payload_len: u64 = len7;
    if (len7 == 126) {
        var ext: [2]u8 = undefined;
        try readExact(conn, &ext, frame_deadline, frame_limit_ms);
        payload_len = std.mem.readInt(u16, &ext, .big);
    } else if (len7 == 127) {
        var ext: [8]u8 = undefined;
        try readExact(conn, &ext, frame_deadline, frame_limit_ms);
        payload_len = std.mem.readInt(u64, &ext, .big);
    }
    if (payload_len > limit) return error.WsTooLarge;

    var mask_key: [4]u8 = undefined;
    try readExact(conn, &mask_key, frame_deadline, frame_limit_ms);

    const len_usize: usize = @intCast(payload_len);
    const payload = try allocator.alloc(u8, len_usize);
    errdefer allocator.free(payload);
    if (len_usize > 0) try readExact(conn, payload, frame_deadline, frame_limit_ms);
    applyMask(payload, mask_key);

    const ext_len: usize = if (len7 == 126) 2 else if (len7 == 127) 8 else 0;
    return .{ .opcode = opcode, .fin = fin, .payload = payload, .wire = 2 + ext_len + 4 + len_usize };
}

fn writeFrame(conn: Transport, opcode: Opcode, fin: bool, payload: []const u8) !void {
    var hdr_buf: [10]u8 = undefined;
    var off: usize = 0;
    hdr_buf[off] = (if (fin) @as(u8, 0x80) else 0) | @as(u8, @backingInt(opcode));
    off += 1;
    if (payload.len <= 125) {
        hdr_buf[off] = @intCast(payload.len);
        off += 1;
    } else if (payload.len <= 0xFFFF) {
        hdr_buf[off] = 126;
        off += 1;
        std.mem.writeInt(u16, hdr_buf[off..][0..2], @intCast(payload.len), .big);
        off += 2;
    } else {
        hdr_buf[off] = 127;
        off += 1;
        std.mem.writeInt(u64, hdr_buf[off..][0..8], payload.len, .big);
        off += 8;
    }
    try conn.writeAllNoFlush(hdr_buf[0..off]);
    if (payload.len > 0) try conn.writeAllNoFlush(payload);
    try conn.flush();
}

// ─── handshake ────────────────────────────────────────────────────────────

/// Compute the `Sec-WebSocket-Accept` value for a given client key.
pub fn computeAccept(out: *[28]u8, key: []const u8) void {
    var hasher = std.crypto.hash.Sha1.init(.{});
    hasher.update(key);
    hasher.update(ws_magic);
    var digest: [20]u8 = undefined;
    hasher.final(&digest);
    const enc = std.base64.standard.Encoder;
    _ = enc.encode(out, &digest);
}

/// Returns true if the given headers represent a WebSocket upgrade request.
pub fn isUpgrade(headers: []const u8) bool {
    return http_head.hasToken(headers, "upgrade", "websocket") and http_head.hasToken(headers, "connection", "upgrade");
}

/// The only `Sec-WebSocket-Version` this server speaks (RFC 6455 §4.1).
pub const version = "13";

/// Perform the server-side handshake. Writes the 101 response, or the 426 refusal of a version it does not speak
/// (RFC 6455 §4.2.1, §4.4), which names the one it does.
pub fn handshake(conn: Transport, headers: []const u8) !void {
    // RFC 6455 §4.1 / §4.2.1: `Sec-WebSocket-Key` is a single header whose value is the
    // standard base64 encoding of a 16-byte nonce (24 base64 characters).
    var keys = http_head.fields(headers, "Sec-WebSocket-Key");
    const key = keys.next() orelse return error.WsHandshake;
    if (keys.next() != null) return error.WsHandshake;
    if (key.len != 24) return error.WsHandshake;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(key) catch return error.WsHandshake;
    if (dec_len != 16) return error.WsHandshake;
    var nonce: [16]u8 = undefined;
    std.base64.standard.Decoder.decode(&nonce, key) catch return error.WsHandshake;
    // `Sec-WebSocket-Version` is a single field, not a list (RFC 6455 §4.1, RFC 9110 §5.3): a second one — even the
    // same version twice — is no request this server speaks, so it is refused like any other version.
    var versions = http_head.fields(headers, "Sec-WebSocket-Version");
    const asked = versions.next() orelse "";
    if (!std.mem.eql(u8, asked, version) or versions.next() != null) {
        try conn.writeAll("HTTP/1.1 426 Upgrade Required\r\nSec-WebSocket-Version: " ++ version ++ "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return error.WsVersion;
    }
    var accept_buf: [28]u8 = undefined;
    computeAccept(&accept_buf, key);

    var resp_buf: [256]u8 = undefined;
    const resp = try std.fmt.bufPrint(&resp_buf, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {s}\r\n\r\n", .{accept_buf});
    try conn.writeAll(resp);
}

// ─── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "computeAccept matches RFC 6455 §1.3 example" {
    var out: [28]u8 = undefined;
    computeAccept(&out, "dGhlIHNhbXBsZSBub25jZQ==");
    try testing.expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", &out);
}

test "isUpgrade detects upgrade headers" {
    try testing.expect(isUpgrade("Upgrade: websocket\r\nConnection: Upgrade\r\n"));
    try testing.expect(isUpgrade("Upgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\n"));
    try testing.expect(!isUpgrade("Upgrade: h2c\r\nConnection: Upgrade\r\n"));
    try testing.expect(!isUpgrade("Connection: keep-alive\r\n"));
}

test "handshake answers 101 for version 13, and 426 naming 13 for any other" {
    const a = testing.allocator;
    const head = "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";
    {
        var mock = MockConn.init(a, "");
        defer mock.deinit();
        try handshake(Transport.from(MockConn, &mock), head ++ "Sec-WebSocket-Version: 13\r\n\r\n");
        try testing.expect(std.mem.startsWith(u8, mock.write_buf.items, "HTTP/1.1 101 Switching Protocols\r\n"));
        try testing.expect(std.mem.indexOf(u8, mock.write_buf.items, "\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n") != null);
    }
    // RFC 6455 §4.2.1/§4.4: a version this server does not speak is refused with 426, which names the one it does.
    for ([_][]const u8{ "8", "12", "13, 8", "" }) |v| {
        var mock = MockConn.init(a, "");
        defer mock.deinit();
        var wire_buf: [256]u8 = undefined;
        const wire = if (v.len == 0) head ++ "\r\n" else try std.fmt.bufPrint(&wire_buf, "{s}Sec-WebSocket-Version: {s}\r\n\r\n", .{ head, v });
        try expectError(error.WsVersion, handshake(Transport.from(MockConn, &mock), wire));
        try testing.expect(std.mem.startsWith(u8, mock.write_buf.items, "HTTP/1.1 426 Upgrade Required\r\n"));
        try testing.expect(std.mem.indexOf(u8, mock.write_buf.items, "\r\nSec-WebSocket-Version: 13\r\n") != null);
    }
}

test "repro: handshake rejects malformed, wrong-length, and duplicate Sec-WebSocket-Key" {
    const a = testing.allocator;
    const base = "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n";
    for ([_][]const u8{
        base ++ "\r\n",
        base ++ "Sec-WebSocket-Key: not-base64\r\n\r\n",
        base ++ "Sec-WebSocket-Key: YWJj\r\n\r\n",
        base ++ "Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAAAA\r\n\r\n", // 24 chars -> 18 decoded bytes, not 16
        base ++ "Sec-WebSocket-Key: !!!!!!!!!!!!!!!!!!!!!!==\r\n\r\n",
        base ++ "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        base ++ "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n\r\n",
    }) |wire| {
        var mock = MockConn.init(a, "");
        defer mock.deinit();
        try expectError(error.WsHandshake, handshake(Transport.from(MockConn, &mock), wire));
        try testing.expectEqual(@as(usize, 0), mock.write_buf.items.len);
    }
    // Valid RFC 6455 16-byte nonce succeeds with 101.
    var mock = MockConn.init(a, "");
    defer mock.deinit();
    try handshake(Transport.from(MockConn, &mock), base ++ "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n");
    try testing.expect(std.mem.startsWith(u8, mock.write_buf.items, "HTTP/1.1 101 Switching Protocols\r\n"));
}

test "handshake refuses duplicate Sec-WebSocket-Version fields with 426" {
    const a = testing.allocator;
    const head = "GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";
    // RFC 6455 §4.1 / RFC 9110 §5.3: the version is one field, so a second one is refused — the same version twice
    // included — with the 426 that names the one this server speaks.
    for ([_][]const u8{
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Version: 8\r\n",
        "Sec-WebSocket-Version: 8\r\nSec-WebSocket-Version: 13\r\n",
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Version: 13\r\n",
        "Sec-WebSocket-Version: 13\r\nsec-websocket-version: 13\r\n",
    }) |dup| {
        var mock = MockConn.init(a, "");
        defer mock.deinit();
        var wire_buf: [512]u8 = undefined;
        const wire = try std.fmt.bufPrint(&wire_buf, "{s}{s}\r\n", .{ head, dup });
        try expectError(error.WsVersion, handshake(Transport.from(MockConn, &mock), wire));
        try testing.expect(std.mem.startsWith(u8, mock.write_buf.items, "HTTP/1.1 426 Upgrade Required\r\n"));
        try testing.expect(std.mem.indexOf(u8, mock.write_buf.items, "\r\nSec-WebSocket-Version: 13\r\n") != null);
        try testing.expect(std.mem.indexOf(u8, mock.write_buf.items, "101 Switching Protocols") == null);
    }
    // One field, and it is the version this server speaks: the handshake goes through.
    {
        var mock = MockConn.init(a, "");
        defer mock.deinit();
        try handshake(Transport.from(MockConn, &mock), head ++ "Sec-WebSocket-Version: 13\r\n\r\n");
        try testing.expect(std.mem.startsWith(u8, mock.write_buf.items, "HTTP/1.1 101 Switching Protocols\r\n"));
    }
}

var test_limit = std.atomic.Value(usize).init(1 << 20);

// MockConn — exercises the framing path without a real socket.
const MockConn = struct {
    read_data: []const u8,
    read_pos: usize = 0,
    write_buf: std.ArrayList(u8) = .empty,
    allocator: std.mem.Allocator,

    fn init(allocator: std.mem.Allocator, read_data: []const u8) MockConn {
        return .{ .read_data = read_data, .allocator = allocator };
    }

    fn deinit(self: *MockConn) void {
        self.write_buf.deinit(self.allocator);
    }

    pub fn read(self: *MockConn, buf: []u8, _: ?i64) !usize {
        const remaining = self.read_data.len - self.read_pos;
        if (remaining == 0) return 0;
        // Simulate short reads to exercise the readExact loop.
        const n = @min(buf.len, @min(remaining, 3));
        @memcpy(buf[0..n], self.read_data[self.read_pos .. self.read_pos + n]);
        self.read_pos += n;
        return n;
    }

    pub fn writeAll(self: *MockConn, data: []const u8) !void {
        try self.write_buf.appendSlice(self.allocator, data);
    }

    pub fn writeAllNoFlush(self: *MockConn, data: []const u8) !void {
        try self.write_buf.appendSlice(self.allocator, data);
    }

    pub fn flush(_: *MockConn) !void {}
};

fn buildClientFrame(allocator: std.mem.Allocator, opcode: Opcode, fin: bool, payload: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, (if (fin) @as(u8, 0x80) else 0) | @as(u8, @backingInt(opcode)));
    if (payload.len <= 125) {
        try buf.append(allocator, 0x80 | @as(u8, @intCast(payload.len)));
    } else if (payload.len <= 0xFFFF) {
        try buf.append(allocator, 0x80 | 126);
        var ext: [2]u8 = undefined;
        std.mem.writeInt(u16, &ext, @intCast(payload.len), .big);
        try buf.appendSlice(allocator, &ext);
    } else {
        try buf.append(allocator, 0x80 | 127);
        var ext: [8]u8 = undefined;
        std.mem.writeInt(u64, &ext, payload.len, .big);
        try buf.appendSlice(allocator, &ext);
    }
    const mask_key = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    try buf.appendSlice(allocator, &mask_key);
    const start = buf.items.len;
    try buf.appendSlice(allocator, payload);
    applyMask(buf.items[start..], mask_key);
    return try buf.toOwnedSlice(allocator);
}

test "round-trip a small text frame" {
    const a = testing.allocator;
    const frame_bytes = try buildClientFrame(a, .text, true, "hello");
    defer a.free(frame_bytes);

    var mock = MockConn.init(a, frame_bytes);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    const msg = try ws.readMessage(a);
    defer a.free(msg.payload);
    try testing.expectEqual(Opcode.text, msg.opcode);
    try testing.expectEqualStrings("hello", msg.payload);
}

test "fragmented text reassembles" {
    const a = testing.allocator;
    const f1 = try buildClientFrame(a, .text, false, "hel");
    defer a.free(f1);
    const f2 = try buildClientFrame(a, .continuation, true, "lo!");
    defer a.free(f2);
    const all = try std.mem.concat(a, u8, &.{ f1, f2 });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    const msg = try ws.readMessage(a);
    defer a.free(msg.payload);
    try testing.expectEqual(Opcode.text, msg.opcode);
    try testing.expectEqualStrings("hello!", msg.payload);
}

test "ping interleaved during fragmented data is reported separately" {
    const a = testing.allocator;
    const f1 = try buildClientFrame(a, .text, false, "ab");
    defer a.free(f1);
    const ping = try buildClientFrame(a, .ping, true, "p");
    defer a.free(ping);
    const f2 = try buildClientFrame(a, .continuation, true, "cd");
    defer a.free(f2);
    const all = try std.mem.concat(a, u8, &.{ f1, ping, f2 });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    const m1 = try ws.readMessage(a);
    defer a.free(m1.payload);
    try testing.expectEqual(Opcode.ping, m1.opcode);
    try testing.expectEqualStrings("p", m1.payload);

    const m2 = try ws.readMessage(a);
    defer a.free(m2.payload);
    try testing.expectEqual(Opcode.text, m2.opcode);
    try testing.expectEqualStrings("abcd", m2.payload);
}

test "a Close frame of one payload byte is a protocol error, of none or a code and reason is reported" {
    const a = testing.allocator;
    // RFC 6455 §5.5.1: a Close payload is empty, or carries a 2-byte code and a reason; one byte is neither.
    {
        const bytes = try buildClientFrame(a, .close, true, "x");
        defer a.free(bytes);
        var mock = MockConn.init(a, bytes);
        defer mock.deinit();
        var ws = WsConn(MockConn).init(&mock, &test_limit);
        defer ws.deinit(a);
        try expectError(error.WsProtocol, ws.readMessage(a));
    }
    for ([_][]const u8{ "", "\x03\xe8" }) |payload| {
        const bytes = try buildClientFrame(a, .close, true, payload);
        defer a.free(bytes);
        var mock = MockConn.init(a, bytes);
        defer mock.deinit();
        var ws = WsConn(MockConn).init(&mock, &test_limit);
        defer ws.deinit(a);
        const msg = try ws.readMessage(a);
        defer a.free(msg.payload);
        try testing.expectEqual(Opcode.close, msg.opcode);
        try testing.expectEqualStrings(payload, msg.payload);
    }
}

test "a text frame that is not UTF-8 fails the connection with one Close frame of 1007" {
    const a = testing.allocator;
    // RFC 6455 §5.6/§7.4.1: a text message that is not UTF-8 fails the connection, never reaches the caller.
    for ([_][]const u8{ "\xff\xfe", "{\"a\":\"\x80\"}" }) |payload| {
        const bytes = try buildClientFrame(a, .text, true, payload);
        defer a.free(bytes);
        var mock = MockConn.init(a, bytes);
        defer mock.deinit();
        var ws = WsConn(MockConn).init(&mock, &test_limit);
        defer ws.deinit(a);
        try expectError(error.WsClosed, ws.readMessage(a));
        // The one close frame the failure sends: FIN, opcode 8, a payload holding 1007 and a reason. `error.WsClosed`
        // is what the caller ends its loop on without a Close frame of its own, so the peer sees exactly this one.
        try testing.expectEqual(@as(u8, 0x88), mock.write_buf.items[0]);
        const len: usize = mock.write_buf.items[1];
        try testing.expectEqual(@as(usize, 2 + len), mock.write_buf.items.len);
        try testing.expectEqual(@as(u16, 1007), std.mem.readInt(u16, mock.write_buf.items[2..4], .big));
        try testing.expect(std.unicode.utf8ValidateSlice(mock.write_buf.items[4..]));
    }
    // A text message of multi-byte UTF-8 is read whole.
    const ok = try buildClientFrame(a, .text, true, "h\xc3\xa9llo \xe2\x82\xac");
    defer a.free(ok);
    var mock = MockConn.init(a, ok);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);
    const msg = try ws.readMessage(a);
    defer a.free(msg.payload);
    try testing.expectEqualStrings("h\xc3\xa9llo \xe2\x82\xac", msg.payload);
}

test "a fragmented text message that is not UTF-8 whole fails the connection with one Close frame of 1007" {
    const a = testing.allocator;
    // Each fragment alone is not the message: the lead byte of a 3-byte sequence, then a byte that cannot continue it.
    const f1 = try buildClientFrame(a, .text, false, "\xe2\x82");
    defer a.free(f1);
    const f2 = try buildClientFrame(a, .continuation, true, "x");
    defer a.free(f2);
    const all = try std.mem.concat(a, u8, &.{ f1, f2 });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);
    try expectError(error.WsClosed, ws.readMessage(a));
    try testing.expectEqual(@as(u8, 0x88), mock.write_buf.items[0]);
    const len: usize = mock.write_buf.items[1];
    try testing.expectEqual(@as(usize, 2 + len), mock.write_buf.items.len);
    try testing.expectEqual(@as(u16, 1007), std.mem.readInt(u16, mock.write_buf.items[2..4], .big));
}

test "writeText emits unmasked frame with correct length encoding" {
    const a = testing.allocator;
    var mock = MockConn.init(a, "");
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    try ws.writeText("hi");
    try testing.expectEqual(@as(usize, 4), mock.write_buf.items.len);
    try testing.expectEqual(@as(u8, 0x81), mock.write_buf.items[0]);
    try testing.expectEqual(@as(u8, 2), mock.write_buf.items[1]);
    try testing.expectEqualStrings("hi", mock.write_buf.items[2..]);
}

test "writeText with 16-bit length boundary" {
    const a = testing.allocator;
    var mock = MockConn.init(a, "");
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    const payload = try a.alloc(u8, 200);
    defer a.free(payload);
    @memset(payload, 'x');
    try ws.writeText(payload);
    try testing.expectEqual(@as(u8, 0x81), mock.write_buf.items[0]);
    try testing.expectEqual(@as(u8, 126), mock.write_buf.items[1]);
    const len = std.mem.readInt(u16, mock.write_buf.items[2..4], .big);
    try testing.expectEqual(@as(u16, 200), len);
}

test "unmasked client frame is rejected" {
    const a = testing.allocator;
    // FIN=1, text, no mask bit, len=2, payload "hi"
    const bytes = [_]u8{ 0x81, 0x02, 'h', 'i' };
    var mock = MockConn.init(a, &bytes);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    try expectError(error.WsProtocol, ws.readMessage(a));
}

test "fragmented control frame is rejected" {
    const a = testing.allocator;
    // ping with FIN=0
    const bytes = try buildClientFrame(a, .ping, false, "x");
    defer a.free(bytes);
    var mock = MockConn.init(a, bytes);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);

    try expectError(error.WsProtocol, ws.readMessage(a));
}

test "a fragmented message over the cap frees each payload once" {
    const a = testing.allocator;
    var limit = std.atomic.Value(usize).init(8);
    const f1 = try buildClientFrame(a, .text, false, "12345678");
    defer a.free(f1);
    const f2 = try buildClientFrame(a, .continuation, true, "9");
    defer a.free(f2);
    const all = try std.mem.concat(a, u8, &.{ f1, f2 });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &limit);
    defer ws.deinit(a);
    try expectError(error.WsTooLarge, ws.readMessage(a));
    try testing.expectEqual(@as(usize, 8), ws.message_limit);
}

test "a message reads the live limit when it starts: one under it is read, one over it is refused" {
    const a = testing.allocator;
    var limit = std.atomic.Value(usize).init(5);
    const under = try buildClientFrame(a, .text, true, "12345");
    defer a.free(under);
    const over = try buildClientFrame(a, .text, true, "1234");
    defer a.free(over);
    const all = try std.mem.concat(a, u8, &.{ under, over });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &limit);
    defer ws.deinit(a);
    const msg = try ws.readMessage(a);
    defer a.free(msg.payload);
    try testing.expectEqualStrings("12345", msg.payload);
    limit.store(3, .monotonic);
    try expectError(error.WsTooLarge, ws.readMessage(a));
    try testing.expectEqual(@as(usize, 3), ws.message_limit);
}

test "a fragmented message keeps the limit it started with across an interleaved ping" {
    const a = testing.allocator;
    var limit = std.atomic.Value(usize).init(5);
    const f1 = try buildClientFrame(a, .text, false, "abc");
    defer a.free(f1);
    const ping = try buildClientFrame(a, .ping, true, "p");
    defer a.free(ping);
    const f2 = try buildClientFrame(a, .continuation, true, "de");
    defer a.free(f2);
    const all = try std.mem.concat(a, u8, &.{ f1, ping, f2 });
    defer a.free(all);

    var mock = MockConn.init(a, all);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &limit);
    defer ws.deinit(a);
    const m1 = try ws.readMessage(a);
    defer a.free(m1.payload);
    try testing.expectEqual(Opcode.ping, m1.opcode);
    limit.store(2, .monotonic);
    const m2 = try ws.readMessage(a);
    defer a.free(m2.payload);
    try testing.expectEqualStrings("abcde", m2.payload);
}

test "oversized control frame is rejected as WsProtocol before reading extended length or allocating" {
    const a = testing.allocator;
    // Masked ping (FIN=1, opcode=0x9) declaring 16-bit extended length (len7=126), with no further bytes.
    // Must fail immediately as WsProtocol without trying to read extended length or allocate a payload buffer.
    const hdr_only = [_]u8{ 0x89, 0x80 | 126 };
    var mock = MockConn.init(a, &hdr_only);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);
    try expectError(error.WsProtocol, ws.readMessage(a));
}

test "readFrame enforces a single per-frame deadline across dripped reads" {
    const a = testing.allocator;
    const SlowConn = struct {
        data: []const u8,
        pos: usize = 0,
        clock_ms: i64 = 1000,
        step_ms: i64 = 15,

        pub fn nowMs(self: *const @This()) i64 {
            return self.clock_ms;
        }

        pub fn read(self: *@This(), buf: []u8, limit_ms: ?i64) !usize {
            if (limit_ms) |ms| {
                if (ms <= 0) return error.ReadStalled;
            }
            if (self.pos >= self.data.len) return 0;
            // Deliver 1 byte per read and advance the clock so each read would stay under limit_ms=40
            // individually, but total frame time exceeds 40 ms.
            buf[0] = self.data[self.pos];
            self.pos += 1;
            if (limit_ms != null) self.clock_ms += self.step_ms;
            return 1;
        }

        pub fn writeAll(_: *@This(), _: []const u8) !void {}
        pub fn writeAllNoFlush(_: *@This(), _: []const u8) !void {}
        pub fn flush(_: *@This()) !void {}
    };

    const frame = try buildClientFrame(a, .text, true, "abcdefgh");
    defer a.free(frame);
    var slow = SlowConn{ .data = frame };
    var ws = WsConn(SlowConn).init(&slow, &test_limit);
    ws.frame_limit_ms = 40;
    defer ws.deinit(a);
    try expectError(error.ReadStalled, ws.readMessage(a));
}

test "applyMask: bit-exact scalar parity across lengths, unaligned offsets, asymmetric keys, and round-trip" {
    const Scalar = struct {
        fn apply(payload: []u8, mask_key: [4]u8) void {
            for (payload, 0..) |*b, i| b.* ^= mask_key[i & 3];
        }
    };

    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 259 };
    const keys = [_][4]u8{
        .{ 0x01, 0x23, 0x45, 0x67 },
        .{ 0xAA, 0xBB, 0xCC, 0xDD },
        .{ 0xFF, 0x00, 0x80, 0x7F },
        .{ 0x00, 0x00, 0x00, 0x00 },
        .{ 0xDE, 0xAD, 0xBE, 0xEF },
    };
    const offsets = [_]usize{ 0, 1, 2, 3, 7 };

    var orig_backing: [272]u8 = undefined;
    var got_backing: [272]u8 = undefined;
    var ref_backing: [272]u8 = undefined;
    for (&orig_backing, 0..) |*b, idx| b.* = @truncate(idx *% 73 +% 19);

    for (keys) |key| {
        for (offsets) |off| {
            for (lengths) |len| {
                const orig = orig_backing[off .. off + len];
                const got = got_backing[off .. off + len];
                const ref = ref_backing[off .. off + len];
                @memcpy(got, orig);
                @memcpy(ref, orig);

                applyMask(got, key);
                Scalar.apply(ref, key);
                try testing.expectEqualSlices(u8, ref, got);

                // Applying the same mask key a second time must restore the exact original bytes.
                applyMask(got, key);
                try testing.expectEqualSlices(u8, orig, got);
            }
        }
    }

    // End-to-end framing round-trip with a 259-byte payload exercising 32B/16B/4B/1B mask paths.
    const a = testing.allocator;
    var payload: [259]u8 = undefined;
    for (&payload, 0..) |*b, idx| b.* = @intCast('a' + (idx % 26));
    const wire = try buildClientFrame(a, .text, true, &payload);
    defer a.free(wire);
    var mock = MockConn.init(a, wire);
    defer mock.deinit();
    var ws = WsConn(MockConn).init(&mock, &test_limit);
    defer ws.deinit(a);
    const msg = try ws.readMessage(a);
    defer a.free(msg.payload);
    try testing.expectEqual(Opcode.text, msg.opcode);
    try testing.expectEqualSlices(u8, &payload, msg.payload);
}
