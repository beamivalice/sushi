//! Pure-Zig MLX-free loopback HTTP/1.1 client & atomic file helper shared by `sushi mcp`
//! and future MCP tool extensions (e.g. Unlimited-SVG).
//!
//! Exposes `CancelSlot` (mutex-protected `{ fd, cancelled, wake_mu, wake_cv }` state) so
//! `sushi mcp`'s `notifications/cancelled` handler and stdin-EOF shutdown can `shutdown(fd, SHUT.RDWR)`
//! AND wake any condvar-blocked tool (e.g. `agent_status(wait_ms=...)`) with 0% idle polling CPU
//! and zero FD-reuse or lost-cancellation TOCTOU races.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const posix = std.posix;

pub const CancelSlot = struct {
    mu: std.Io.Mutex = .init,
    fd: i32 = -1,
    /// Atomic so `isCancelled()` is lock-free (preventing AB-BA lock inversion when called
    /// while holding `wake_mu`, while `cancel()` holds `self.mu` across `wake_mu` lock/broadcast).
    cancelled: std.atomic.Value(bool) = .init(false),
    wake_mu: ?*std.Io.Mutex = null,
    wake_cv: ?*std.Io.Condition = null,

    pub fn bind(self: *CancelSlot, io: std.Io, sock: posix.socket_t) !void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.cancelled.load(.acquire)) return error.Cancelled;
        self.fd = @intCast(sock);
    }

    pub fn clear(self: *CancelSlot, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.fd = -1;
    }

    /// Registers a condvar (and its protecting mutex) to broadcast immediately if `cancel()` fires,
    /// allowing condvar waiters like `agent_status(wait_ms=...)` to sleep for their full timeout at 0% CPU.
    /// Returns `false` if the slot is already cancelled.
    pub fn bindWake(self: *CancelSlot, io: std.Io, wake_mu: *std.Io.Mutex, wake_cv: *std.Io.Condition) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.cancelled.load(.acquire)) return false;
        self.wake_mu = wake_mu;
        self.wake_cv = wake_cv;
        return true;
    }

    pub fn clearWake(self: *CancelSlot, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.wake_mu = null;
        self.wake_cv = null;
    }

    pub fn cancel(self: *CancelSlot, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.cancelled.store(true, .release);
        if (self.fd >= 0) {
            _ = std.c.shutdown(self.fd, std.c.SHUT.RDWR);
        }
        // Keep `self.mu` locked across `wake_mu` lock + broadcast so a concurrent `clearWake()`
        // cannot return and release/destroy `wake_mu` / `wake_cv` while we are still using them.
        if (self.wake_mu) |m| {
            if (self.wake_cv) |cv| {
                m.lockUncancelable(io);
                cv.broadcast(io);
                m.unlock(io);
            }
        }
    }

    pub fn isCancelled(self: *const CancelSlot, _: std.Io) bool {
        return self.cancelled.load(.acquire);
    }

    pub fn reset(self: *CancelSlot, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.cancelled.store(false, .release);
        self.fd = -1;
    }
};

pub const ParsedUrl = struct {
    host: []const u8,
    port: u16,
    base_path: []const u8,
};

pub fn parseHttpUrl(url: []const u8) !ParsedUrl {
    const rest = if (std.mem.startsWith(u8, url, "http://"))
        url["http://".len..]
    else
        return error.UnsupportedUrlScheme;
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const authority = rest[0..slash];
    const base_path = std.mem.trimEnd(u8, rest[slash..], "/");
    if (authority.len == 0) return error.InvalidUrl;
    var host = authority;
    var port: u16 = 80;
    if (std.mem.lastIndexOfScalar(u8, authority, ':')) |colon| {
        host = authority[0..colon];
        port = std.fmt.parseInt(u16, authority[colon + 1 ..], 10) catch return error.InvalidUrl;
    }
    if (host.len == 0) return error.InvalidUrl;
    return .{ .host = host, .port = port, .base_path = base_path };
}

/// Percent-encodes a query parameter value per RFC 3986 (leaves unreserved `A-Za-z0-9-_.~` bare).
pub fn appendPercentEncoded(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: []const u8) !void {
    const hex = "0123456789ABCDEF";
    for (value) |c| {
        if ((c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or
            c == '-' or c == '_' or c == '.' or c == '~')
        {
            try out.append(allocator, c);
        } else {
            try out.appendSlice(allocator, &.{ '%', hex[c >> 4], hex[c & 0x0f] });
        }
    }
}

fn hasRequestTokenUnsafe(s: []const u8) bool {
    for (s) |c| {
        if (c <= 0x20 or c == 0x7f) return true;
    }
    return false;
}

fn hasHeaderValueUnsafe(s: []const u8) bool {
    for (s) |c| {
        if (c == '\r' or c == '\n' or c == 0) return true;
    }
    return false;
}

pub const HttpResponse = struct {
    status: u16,
    body: []u8,

    pub fn deinit(self: HttpResponse, allocator: std.mem.Allocator) void {
        allocator.free(self.body);
    }
};

pub const RequestOptions = struct {
    send_timeout_sec: i64 = 30,
    recv_timeout_sec: i64 = 600,
    max_response_bytes: usize = 64 * 1024 * 1024,
};

pub const SseStreamResult = struct {
    status: u16,
    error_body: ?[]u8 = null,

    pub fn deinit(self: SseStreamResult, allocator: std.mem.Allocator) void {
        if (self.error_body) |b| allocator.free(b);
    }
};

pub const SseLineFn = *const fn (ctx: *anyopaque, line: []const u8) anyerror!bool;

pub const SseOptions = struct {
    send_timeout_sec: i64 = 30,
    recv_timeout_sec: i64 = 600,
    max_header_bytes: usize = 64 * 1024,
    max_error_body_bytes: usize = 8 * 1024,
    max_line_bytes: usize = 4 * 1024 * 1024,
};

fn parseIp4(host: []const u8) ?[4]u8 {
    if (std.mem.eql(u8, host, "localhost")) return .{ 127, 0, 0, 1 };
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    var i: usize = 0;
    while (it.next()) |part| {
        if (i >= 4) return null;
        out[i] = std.fmt.parseInt(u8, part, 10) catch return null;
        i += 1;
    }
    return if (i == 4) out else null;
}

fn writeAllFd(fd: posix.socket_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.ConnectionClosed;
        }
        if (n == 0) return error.ConnectionClosed;
        off += @intCast(n);
    }
}

fn parseStrictHexUsize(s: []const u8) !usize {
    if (s.len == 0) return error.BadHttpResponse;
    for (s) |c| if (!std.ascii.isHex(c)) return error.BadHttpResponse;
    return std.fmt.parseInt(usize, s, 16) catch return error.BadHttpResponse;
}

fn parseStrictDecUsize(s: []const u8) !usize {
    if (s.len == 0) return error.BadHttpResponse;
    for (s) |c| if (!std.ascii.isDigit(c)) return error.BadHttpResponse;
    return std.fmt.parseInt(usize, s, 10) catch return error.BadHttpResponse;
}

const max_trailer_bytes = 64 * 1024;

pub fn decodeChunked(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    var saw_terminator = false;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse return error.BadHttpResponse;
        const size_line = std.mem.trim(u8, raw[pos..crlf], " \t");
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const sz_str = std.mem.trim(u8, size_line[0..semi], " \t");
        const sz = try parseStrictHexUsize(sz_str);
        pos = crlf + 2;
        if (sz == 0) {
            var trailers = raw[pos..][0..@min(raw.len - pos, max_trailer_bytes)];
            while (trailers.len != 0) {
                const end = std.mem.indexOf(u8, trailers, "\r\n") orelse return error.BadHttpResponse;
                const line = trailers[0..end];
                if (line.len == 0) {
                    saw_terminator = true;
                    break;
                }
                if (std.mem.indexOfScalar(u8, line, ':') == null or
                    std.mem.indexOfAny(u8, line, "\r\n") != null) return error.BadHttpResponse;
                trailers = trailers[end + 2 ..];
            }
            break;
        }
        // Overflow-safe bounds check plus mandatory trailing CRLF.
        if (sz > raw.len - pos) return error.BadHttpResponse;
        try out.appendSlice(allocator, raw[pos .. pos + sz]);
        pos += sz;
        if (raw.len - pos < 2 or raw[pos] != '\r' or raw[pos + 1] != '\n') return error.BadHttpResponse;
        pos += 2;
    }
    if (!saw_terminator) return error.BadHttpResponse;
    return out.toOwnedSlice(allocator);
}

fn parseContentLength(head: []const u8) !?usize {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next(); // status line
    var found: ?usize = null;
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            var tokens = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
            while (tokens.next()) |token| {
                const value = try parseStrictDecUsize(std.mem.trim(u8, token, " \t"));
                if (found != null and found.? != value) return error.BadHttpResponse;
                found = value;
            }
        }
    }
    return found;
}

/// Strict RFC 9112 §6.1 `Transfer-Encoding` check: accepts only a single `chunked` coding.
fn hasChunkedTransferEncoding(head: []const u8) !bool {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next(); // status line
    var seen_any = false;
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "transfer-encoding")) continue;
        var tokens = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
        while (tokens.next()) |raw_tok| {
            const tok = std.mem.trim(u8, raw_tok, " \t");
            if (tok.len == 0 or seen_any) return error.BadHttpResponse;
            if (!std.ascii.eqlIgnoreCase(tok, "chunked")) return error.BadHttpResponse;
            seen_any = true;
        }
    }
    return seen_any;
}

/// Rejects any non-`identity` `Content-Encoding` since this client does not negotiate compression.
fn validateContentEncoding(head: []const u8) !void {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next(); // status line
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "content-encoding")) continue;
        var tokens = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
        while (tokens.next()) |raw_tok| {
            const tok = std.mem.trim(u8, raw_tok, " \t");
            if (tok.len > 0 and !std.ascii.eqlIgnoreCase(tok, "identity")) {
                return error.UnsupportedContentEncoding;
            }
        }
    }
}

fn parseHttpStatus(head: []const u8) !u16 {
    const first_crlf = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
    const status_line = head[0..first_crlf];
    const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.BadHttpResponse;
    const after_sp1 = std.mem.trimStart(u8, status_line[sp1 + 1 ..], " ");
    const sp2 = std.mem.indexOfScalar(u8, after_sp1, ' ') orelse after_sp1.len;
    return std.fmt.parseInt(u16, after_sp1[0..sp2], 10) catch return error.BadHttpResponse;
}

const ChunkStreamDecoder = struct {
    state: enum { size_line, data, data_cr, data_lf, trailer_line, done } = .size_line,
    size_buf: [64]u8 = undefined,
    size_len: usize = 0,
    remaining: usize = 0,
    trailer_line_len: usize = 0,
    trailer_had_colon: bool = false,
    trailer_prev_cr: bool = false,
    trailer_total_bytes: usize = 0,

    fn feed(self: *ChunkStreamDecoder, bytes: []const u8, sink: anytype) !bool {
        var pos: usize = 0;
        while (pos < bytes.len) {
            switch (self.state) {
                .done => return false,
                .size_line => {
                    const b = bytes[pos];
                    pos += 1;
                    if (b == '\n') {
                        if (self.size_len == 0 or self.size_buf[self.size_len - 1] != '\r') {
                            return error.BadHttpResponse;
                        }
                        const size_line = std.mem.trim(u8, self.size_buf[0 .. self.size_len - 1], " \t");
                        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
                        const sz_str = std.mem.trim(u8, size_line[0..semi], " \t");
                        self.size_len = 0;
                        const sz = try parseStrictHexUsize(sz_str);
                        if (sz == 0) {
                            self.state = .trailer_line;
                            continue;
                        }
                        self.remaining = sz;
                        self.state = .data;
                    } else {
                        if (self.size_len >= self.size_buf.len) return error.BadHttpResponse;
                        self.size_buf[self.size_len] = b;
                        self.size_len += 1;
                    }
                },
                .trailer_line => {
                    if (self.trailer_total_bytes >= max_trailer_bytes) return error.BadHttpResponse;
                    self.trailer_total_bytes += 1;
                    const b = bytes[pos];
                    pos += 1;
                    if (self.trailer_prev_cr) {
                        if (b != '\n') return error.BadHttpResponse;
                        if (self.trailer_line_len == 0) {
                            self.state = .done;
                            return false;
                        }
                        if (!self.trailer_had_colon) return error.BadHttpResponse;
                        self.trailer_line_len = 0;
                        self.trailer_had_colon = false;
                        self.trailer_prev_cr = false;
                    } else if (b == '\r') {
                        self.trailer_prev_cr = true;
                    } else {
                        if (b == '\n') return error.BadHttpResponse;
                        if (b == ':') self.trailer_had_colon = true;
                        self.trailer_line_len += 1;
                    }
                },
                .data => {
                    const take = @min(self.remaining, bytes.len - pos);
                    const keep = try sink.write(bytes[pos .. pos + take]);
                    pos += take;
                    self.remaining -= take;
                    if (!keep) return false;
                    if (self.remaining == 0) self.state = .data_cr;
                },
                .data_cr => {
                    if (bytes[pos] != '\r') return error.BadHttpResponse;
                    pos += 1;
                    self.state = .data_lf;
                },
                .data_lf => {
                    if (bytes[pos] != '\n') return error.BadHttpResponse;
                    pos += 1;
                    self.state = .size_line;
                },
            }
        }
        return true;
    }
};

const ErrBodySink = struct {
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    cap: usize,

    fn write(self: *ErrBodySink, chunk: []const u8) !bool {
        if (self.buf.items.len >= self.cap) return false;
        const take = @min(chunk.len, self.cap - self.buf.items.len);
        try self.buf.appendSlice(self.allocator, chunk[0..take]);
        return self.buf.items.len < self.cap;
    }
};

const BoundedBodySink = struct {
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    cap: usize,

    fn write(self: *BoundedBodySink, chunk: []const u8) !bool {
        if (chunk.len > self.cap -| self.buf.items.len) return error.ResponseTooLarge;
        try self.buf.appendSlice(self.allocator, chunk);
        return true;
    }
};

fn readHttpHead(
    allocator: std.mem.Allocator,
    sock: posix.socket_t,
    io: std.Io,
    cancel_slot: ?*CancelSlot,
    raw_head: *std.ArrayList(u8),
    max_header_bytes: usize,
) !usize {
    var rbuf: [4096]u8 = undefined;
    while (true) {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        const n = std.c.read(sock, &rbuf, rbuf.len);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return error.ConnectionClosed;
        }
        if (n == 0) {
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return error.BadHttpResponse;
        }
        const prev_len = raw_head.items.len;
        const nu: usize = @intCast(n);
        try raw_head.appendSlice(allocator, rbuf[0..nu]);
        const scan_from = prev_len -| 3;
        if (std.mem.indexOfPos(u8, raw_head.items, scan_from, "\r\n\r\n")) |sep| {
            if (sep > max_header_bytes) return error.ResponseTooLarge;
            return sep;
        }
        if (raw_head.items.len > max_header_bytes) return error.ResponseTooLarge;
    }
}

const SseLineSink = struct {
    allocator: std.mem.Allocator,
    line_buf: *std.ArrayList(u8),
    max_line_bytes: usize,
    ctx: *anyopaque,
    on_line: SseLineFn,
    stopped_early: bool = false,

    fn write(self: *SseLineSink, chunk: []const u8) !bool {
        var pos: usize = 0;
        while (pos < chunk.len) {
            if (std.mem.indexOfScalarPos(u8, chunk, pos, '\n')) |nl| {
                const seg = chunk[pos..nl];
                if (seg.len > self.max_line_bytes -| self.line_buf.items.len) return error.LineTooLong;
                try self.line_buf.appendSlice(self.allocator, seg);
                const line = std.mem.trimEnd(u8, self.line_buf.items, "\r");
                const keep = try self.on_line(self.ctx, line);
                pos = nl + 1;
                if (!keep) {
                    self.line_buf.clearRetainingCapacity();
                    self.stopped_early = true;
                    return false;
                }
                self.line_buf.clearRetainingCapacity();
            } else {
                const seg = chunk[pos..];
                if (seg.len > self.max_line_bytes -| self.line_buf.items.len) return error.LineTooLong;
                try self.line_buf.appendSlice(self.allocator, seg);
                break;
            }
        }
        return true;
    }

    fn flushTrailing(self: *SseLineSink) !void {
        if (self.stopped_early or self.line_buf.items.len == 0) return;
        const line = std.mem.trimEnd(u8, self.line_buf.items, "\r");
        _ = try self.on_line(self.ctx, line);
        self.line_buf.clearRetainingCapacity();
    }
};

fn pumpStreamBody(
    sock: posix.socket_t,
    io: std.Io,
    cancel_slot: ?*CancelSlot,
    is_chunked: bool,
    content_length: ?usize,
    leftover: []const u8,
    sink: anytype,
) !bool {
    if (is_chunked) {
        var dec: ChunkStreamDecoder = .{};
        if (leftover.len > 0) {
            if (!try dec.feed(leftover, sink)) return dec.state == .done;
        }
        var rbuf: [8192]u8 = undefined;
        while (dec.state != .done) {
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            const n = std.c.read(sock, &rbuf, rbuf.len);
            if (n < 0) {
                if (posix.errno(n) == .INTR) continue;
                if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
                return error.ConnectionClosed;
            }
            if (n == 0) {
                if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
                return error.BadHttpResponse;
            }
            const nu: usize = @intCast(n);
            if (!try dec.feed(rbuf[0..nu], sink)) return dec.state == .done;
        }
        return true;
    }

    var rem: ?usize = content_length;
    if (leftover.len > 0) {
        const take = if (rem) |r| @min(r, leftover.len) else leftover.len;
        if (take > 0) {
            const keep = try sink.write(leftover[0..take]);
            if (rem) |*r| r.* -= take;
            if (!keep) return true;
        }
        if (rem) |r| if (r == 0) return true;
    }

    var rbuf: [8192]u8 = undefined;
    while (true) {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        const max_read = if (rem) |r| @min(rbuf.len, r) else rbuf.len;
        if (max_read == 0) return true;
        const n = std.c.read(sock, &rbuf, max_read);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return error.ConnectionClosed;
        }
        if (n == 0) {
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return rem == null or rem.? == 0;
        }
        const nu: usize = @intCast(n);
        const keep = try sink.write(rbuf[0..nu]);
        if (rem) |*r| r.* -= nu;
        if (!keep) return true;
        if (rem) |r| if (r == 0) return true;
    }
}

/// Sends a streaming `POST` SSE request (`Accept: text/event-stream`, `Connection: close`) and delivers
/// each `\n`-delimited line (with trailing `\r` stripped) incrementally to `on_line`.
/// Non-2xx responses read up to `opts.max_error_body_bytes` (default 8 KiB) into `error_body` and return cleanly.
pub fn postSseStream(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_url: []const u8,
    path_and_query: []const u8,
    api_key: ?[]const u8,
    body: []const u8,
    cancel_slot: ?*CancelSlot,
    on_line_ctx: *anyopaque,
    on_line: SseLineFn,
    opts: SseOptions,
) !SseStreamResult {
    const u = try parseHttpUrl(base_url);
    if (hasRequestTokenUnsafe(u.host) or hasRequestTokenUnsafe(u.base_path) or hasRequestTokenUnsafe(path_and_query)) {
        return error.InvalidRequestHeader;
    }
    if (api_key) |k| if (hasHeaderValueUnsafe(k)) return error.InvalidRequestHeader;

    const ip4 = parseIp4(u.host) orelse return error.UnsupportedHost;

    const sock_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (sock_raw < 0) return error.SocketFailed;
    const sock: posix.socket_t = @intCast(sock_raw);
    defer _ = std.c.close(sock);
    _ = std.c.fcntl(sock, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));
    const snd_tv: posix.timeval = .{ .sec = opts.send_timeout_sec, .usec = 0 };
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.SNDTIMEO, @ptrCast(&snd_tv), @sizeOf(posix.timeval));
    const rcv_tv: posix.timeval = .{ .sec = opts.recv_timeout_sec, .usec = 0 };
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&rcv_tv), @sizeOf(posix.timeval));

    if (cancel_slot) |cs| try cs.bind(io, sock);
    defer if (cancel_slot) |cs| cs.clear(io);

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, u.port),
        .addr = @bitCast(ip4),
    };
    if (std.c.connect(sock, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        return error.ConnectionRefused;
    }
    if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.print(
        allocator,
        "POST {s}{s} HTTP/1.1\r\nHost: {s}:{d}\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nConnection: close\r\n",
        .{ u.base_path, path_and_query, u.host, u.port },
    );
    if (api_key) |k| if (k.len > 0) {
        try hdr.print(allocator, "Authorization: Bearer {s}\r\n", .{k});
    };
    try hdr.print(allocator, "Content-Length: {d}\r\n\r\n", .{body.len});

    writeAllFd(sock, hdr.items) catch |err| {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        return err;
    };
    if (body.len > 0) {
        writeAllFd(sock, body) catch |err| {
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return err;
        };
    }

    // Incrementally read response headers only until `\r\n\r\n` arrives.
    var raw_head: std.ArrayList(u8) = .empty;
    defer raw_head.deinit(allocator);
    const sep = try readHttpHead(allocator, sock, io, cancel_slot, &raw_head, opts.max_header_bytes);
    const head = raw_head.items[0..sep];
    const leftover = raw_head.items[sep + 4 ..];

    const status = try parseHttpStatus(head);
    try validateContentEncoding(head);
    const is_chunked = try hasChunkedTransferEncoding(head);
    const parsed_cl = try parseContentLength(head);
    if (is_chunked and parsed_cl != null) return error.BadHttpResponse;
    const content_length = if (!is_chunked) parsed_cl else null;

    if (status < 200 or status >= 300) {
        var err_buf: std.ArrayList(u8) = .empty;
        errdefer err_buf.deinit(allocator);
        var err_sink: ErrBodySink = .{
            .allocator = allocator,
            .buf = &err_buf,
            .cap = opts.max_error_body_bytes,
        };
        _ = pumpStreamBody(sock, io, cancel_slot, is_chunked, content_length, leftover, &err_sink) catch |err| switch (err) {
            error.Cancelled => return error.Cancelled,
            else => {},
        };
        return .{ .status = status, .error_body = try err_buf.toOwnedSlice(allocator) };
    }

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);
    var line_sink: SseLineSink = .{
        .allocator = allocator,
        .line_buf = &line_buf,
        .max_line_bytes = opts.max_line_bytes,
        .ctx = on_line_ctx,
        .on_line = on_line,
    };
    const finished = try pumpStreamBody(sock, io, cancel_slot, is_chunked, content_length, leftover, &line_sink);
    if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
    if (!line_sink.stopped_early) {
        try line_sink.flushTrailing();
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        if (content_length != null and !finished) return error.BadHttpResponse;
    }
    return .{ .status = status, .error_body = null };
}

/// Sends a single HTTP/1.1 request (`Connection: close`) over TCP to `base_url` + `path_and_query`.
pub fn request(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_url: []const u8,
    method: []const u8,
    path_and_query: []const u8,
    content_type: ?[]const u8,
    accept: []const u8,
    api_key: ?[]const u8,
    body: []const u8,
    cancel_slot: ?*CancelSlot,
) !HttpResponse {
    return requestWithOptions(
        allocator,
        io,
        base_url,
        method,
        path_and_query,
        content_type,
        accept,
        api_key,
        body,
        cancel_slot,
        .{},
    );
}

/// Sends a single HTTP/1.1 request with custom timeouts and response size limits.
pub fn requestWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_url: []const u8,
    method: []const u8,
    path_and_query: []const u8,
    content_type: ?[]const u8,
    accept: []const u8,
    api_key: ?[]const u8,
    body: []const u8,
    cancel_slot: ?*CancelSlot,
    opts: RequestOptions,
) !HttpResponse {
    const u = try parseHttpUrl(base_url);
    if (method.len == 0 or hasRequestTokenUnsafe(method) or hasRequestTokenUnsafe(u.host) or
        hasRequestTokenUnsafe(u.base_path) or hasRequestTokenUnsafe(path_and_query) or
        hasHeaderValueUnsafe(accept))
    {
        return error.InvalidRequestHeader;
    }
    if (content_type) |ct| if (hasHeaderValueUnsafe(ct)) return error.InvalidRequestHeader;
    if (api_key) |k| if (hasHeaderValueUnsafe(k)) return error.InvalidRequestHeader;

    const ip4 = parseIp4(u.host) orelse return error.UnsupportedHost;

    const sock_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (sock_raw < 0) return error.SocketFailed;
    const sock: posix.socket_t = @intCast(sock_raw);
    defer _ = std.c.close(sock);
    _ = std.c.fcntl(sock, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    // Avoid SIGPIPE on peer close; bound stalled sockets.
    const one: c_int = 1;
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));
    const snd_tv: posix.timeval = .{ .sec = opts.send_timeout_sec, .usec = 0 };
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.SNDTIMEO, @ptrCast(&snd_tv), @sizeOf(posix.timeval));
    const rcv_tv: posix.timeval = .{ .sec = opts.recv_timeout_sec, .usec = 0 };
    _ = std.c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&rcv_tv), @sizeOf(posix.timeval));

    if (cancel_slot) |cs| try cs.bind(io, sock);
    defer if (cancel_slot) |cs| cs.clear(io);

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, u.port),
        .addr = @bitCast(ip4),
    };
    if (std.c.connect(sock, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        return error.ConnectionRefused;
    }
    // Re-check immediately after `connect` succeeds: if `cancel()` fired between `bind()` and
    // `connect()`, `shutdown()` was a no-op (`ENOTCONN`) and `read()` would otherwise block.
    if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.print(allocator, "{s} {s}{s} HTTP/1.1\r\nHost: {s}:{d}\r\nAccept: {s}\r\nConnection: close\r\n", .{
        method, u.base_path, path_and_query, u.host, u.port, accept,
    });
    if (content_type) |ct| {
        try hdr.print(allocator, "Content-Type: {s}\r\n", .{ct});
    }
    if (api_key) |k| if (k.len > 0) {
        try hdr.print(allocator, "Authorization: Bearer {s}\r\n", .{k});
    };
    if (body.len > 0 or std.mem.eql(u8, method, "POST")) {
        try hdr.print(allocator, "Content-Length: {d}\r\n", .{body.len});
    }
    try hdr.appendSlice(allocator, "\r\n");

    writeAllFd(sock, hdr.items) catch |err| {
        if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
        return err;
    };
    if (body.len > 0) {
        writeAllFd(sock, body) catch |err| {
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return err;
        };
    }

    var raw_head: std.ArrayList(u8) = .empty;
    defer raw_head.deinit(allocator);
    const sep = try readHttpHead(allocator, sock, io, cancel_slot, &raw_head, opts.max_response_bytes);
    if (opts.max_response_bytes < 4 or sep > opts.max_response_bytes - 4) return error.ResponseTooLarge;
    const head = raw_head.items[0..sep];
    const leftover = raw_head.items[sep + 4 ..];

    const status = try parseHttpStatus(head);
    try validateContentEncoding(head);
    const is_chunked = try hasChunkedTransferEncoding(head);
    const parsed_cl = try parseContentLength(head);
    if (is_chunked and parsed_cl != null) return error.BadHttpResponse;
    const content_length = if (!is_chunked) parsed_cl else null;

    var body_buf: std.ArrayList(u8) = .empty;
    errdefer body_buf.deinit(allocator);
    var body_sink: BoundedBodySink = .{
        .allocator = allocator,
        .buf = &body_buf,
        .cap = opts.max_response_bytes -| (sep + 4),
    };
    const finished = try pumpStreamBody(sock, io, cancel_slot, is_chunked, content_length, leftover, &body_sink);
    if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
    if (content_length != null and !finished) return error.TruncatedResponse;
    return .{ .status = status, .body = try body_buf.toOwnedSlice(allocator) };
}

fn ensureParentDirsAbsolute(io: std.Io, abs_dir: []const u8) void {
    if (abs_dir.len <= 1 or abs_dir[0] != '/') return;
    var i: usize = 1;
    while (i <= abs_dir.len) : (i += 1) {
        if (i == abs_dir.len or abs_dir[i] == '/') {
            const sub = abs_dir[0..i];
            if (sub.len > 1) {
                std.Io.Dir.createDirAbsolute(io, sub, .default_dir) catch {};
            }
        }
    }
}

var tmp_file_seq: std.atomic.Value(u64) = .init(0);

/// Writes `content` atomically to `abs_path` via unique sibling `.tmp` + `rename`, creating parent directories if needed.
pub fn writeFileAtomic(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(abs_path)) |dir_name| {
        ensureParentDirsAbsolute(io, dir_name);
    }
    const seq = tmp_file_seq.fetchAdd(1, .monotonic);
    const pid = std.c.getpid();
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.sushi-tmp.{d}.{d}.{d}", .{
        abs_path,
        pid,
        std.Io.Timestamp.now(io, .real).toNanoseconds(),
        seq,
    });
    defer allocator.free(tmp_path);

    {
        var f = try std.Io.Dir.createFileAbsolute(io, tmp_path, .{ .exclusive = true, .truncate = true });
        errdefer {
            f.close(io);
            std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};
        }
        var wbuf: [8192]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(content);
        try w.interface.flush();
        f.close(io);
    }
    errdefer std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};
    const tmp_z = try allocator.dupeSentinel(u8, tmp_path, 0);
    defer allocator.free(tmp_z);
    const dst_z = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(dst_z);
    if (std.c.rename(tmp_z.ptr, dst_z.ptr) != 0) {
        return error.RenameFailed;
    }
}

test "mcp_http: parseHttpUrl, percent-encode, chunked header parsing, and header smuggling" {
    const a = std.testing.allocator;
    const u = try parseHttpUrl("http://127.0.0.1:8080/api/");
    try std.testing.expectEqualStrings("127.0.0.1", u.host);
    try std.testing.expectEqual(@as(u16, 8080), u.port);
    try std.testing.expectEqualStrings("/api", u.base_path);

    try expectError(error.UnsupportedUrlScheme, parseHttpUrl("https://127.0.0.1:8080"));
    try expectError(error.InvalidUrl, parseHttpUrl("http://:8080"));

    try std.testing.expect(try hasChunkedTransferEncoding("HTTP/1.1 200 OK\r\nTransfer-Encoding:  CHUNKED \r\nContent-Type: text/plain"));
    try std.testing.expect(!try hasChunkedTransferEncoding("HTTP/1.1 200 OK\r\nX-Note: transfer-encoding: chunked"));
    for ([_][]const u8{
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: ",
    }) |bad_te| {
        try expectError(error.BadHttpResponse, hasChunkedTransferEncoding(bad_te));
    }
    try validateContentEncoding("HTTP/1.1 200 OK");
    try validateContentEncoding("HTTP/1.1 200 OK\r\nContent-Encoding: identity");
    try validateContentEncoding("HTTP/1.1 200 OK\r\nContent-Encoding: identity, IDENTITY");
    for ([_][]const u8{
        "HTTP/1.1 200 OK\r\nContent-Encoding: gzip",
        "HTTP/1.1 200 OK\r\nContent-Encoding: br",
        "HTTP/1.1 200 OK\r\nContent-Encoding: identity, gzip",
    }) |bad_ce| {
        try expectError(error.UnsupportedContentEncoding, validateContentEncoding(bad_ce));
    }

    var enc: std.ArrayList(u8) = .empty;
    defer enc.deinit(a);
    try appendPercentEncoded(a, &enc, "org/model name\r\n&x=1");
    try std.testing.expectEqualStrings("org%2Fmodel%20name%0D%0A%26x%3D1", enc.items);

    const ok_body = try decodeChunked(a, "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
    defer a.free(ok_body);
    try std.testing.expectEqualStrings("hello world", ok_body);

    try expectError(error.BadHttpResponse, decodeChunked(a, "ffffffffffffffff\r\nabc\r\n0\r\n\r\n"));
    try expectError(error.BadHttpResponse, decodeChunked(a, "5\r\nhello\r\n"));

    try expectError(
        error.InvalidRequestHeader,
        request(a, std.testing.io, "http://127.0.0.1:12345", "GET", "/v1/models?a=1\r\nX-Evil: 1", null, "application/json", null, &.{}, null),
    );
    try expectError(
        error.InvalidRequestHeader,
        request(a, std.testing.io, "http://127.0.0.1:12345", "GET", "/v1/models", null, "application/json", "tok\r\nX-Evil: 1", &.{}, null),
    );
}

test "mcp_http: CancelSlot aborts an in-flight blocked loopback HTTP request and wakes condvars" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Condvar wakeup via CancelSlot.bindWake
    var wmu: std.Io.Mutex = .init;
    var wcv: std.Io.Condition = .init;
    var wake_slot: CancelSlot = .{};
    try std.testing.expect(wake_slot.bindWake(io, &wmu, &wcv));
    const WakeCanceller = struct {
        slot: *CancelSlot,
        io: std.Io,
        fn run(self: @This()) void {
            std.Io.sleep(self.io, .fromMilliseconds(20), .awake) catch {};
            self.slot.cancel(self.io);
        }
    };
    const wt = try std.Thread.spawn(.{}, WakeCanceller.run, .{WakeCanceller{ .slot = &wake_slot, .io = io }});
    defer wt.join();
    wmu.lockUncancelable(io);
    while (!wake_slot.isCancelled(io)) {
        wcv.waitTimeout(io, &wmu, .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } }) catch break;
    }
    wmu.unlock(io);
    wake_slot.clearWake(io);
    try std.testing.expect(wake_slot.isCancelled(io));

    // 2. Socket shutdown cancellation
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));

    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 4));

    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const HoldServer = struct {
        lfd: posix.socket_t,
        accepted: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            const cfd = std.c.accept(self.lfd, null, null);
            if (cfd < 0) return;
            defer _ = std.c.close(cfd);
            var req_buf: [512]u8 = undefined;
            _ = std.c.read(cfd, &req_buf, req_buf.len);
            self.accepted.store(true, .release);
            while (!self.release.load(.acquire)) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
            }
        }
    };

    var srv = HoldServer{ .lfd = listen_fd };
    const srv_thread = try std.Thread.spawn(.{}, HoldServer.run, .{&srv});
    defer {
        srv.release.store(true, .release);
        srv_thread.join();
    }

    var cancel_slot: CancelSlot = .{};
    const Canceller = struct {
        slot: *CancelSlot,
        srv: *HoldServer,
        io: std.Io,
        fn run(self: @This()) void {
            while (!self.srv.accepted.load(.acquire)) {
                std.Io.sleep(self.io, .fromMilliseconds(5), .awake) catch {};
            }
            self.slot.cancel(self.io);
        }
    };
    const cancel_thread = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{
        .slot = &cancel_slot,
        .srv = &srv,
        .io = io,
    }});
    defer cancel_thread.join();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    const err_res = requestWithOptions(a, io, url, "GET", "/slow", null, "application/json", null, &.{}, &cancel_slot, .{
        .recv_timeout_sec = 10,
    });
    try expectError(error.Cancelled, err_res);
}

test "mcp_http: postSseStream handles chunked SSE incrementally, non-200 error bodies, and <500ms CancelSlot cancel" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));

    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const SseTestServer = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        first_chunk_seen: std.atomic.Value(bool) = .init(false),
        release_stall: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var req_buf: [4096]u8 = undefined;
                var total: usize = 0;
                while (total < req_buf.len) {
                    const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
                    if (n <= 0) break;
                    total += @intCast(n);
                    if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                        var cl: usize = 0;
                        if (std.ascii.findIgnoreCase(req_buf[0..sep], "content-length:")) |ci| {
                            const rest = req_buf[ci + "content-length:".len .. sep];
                            const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                            cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                        }
                        if (total >= sep + 4 + cl) break;
                    }
                }
                if (total == 0) continue;
                const req = req_buf[0..total];

                if (std.mem.startsWith(u8, req, "POST /sse-chunked ")) {
                    const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    // Deliver first line split across two chunks; wait until client observes it to prove incremental delivery!
                    sendChunk(cfd, "data: {\"n\":");
                    sendChunk(cfd, "1}\r\n\r\n");
                    var waited: usize = 0;
                    while (!self.first_chunk_seen.load(.acquire) and waited < 200) : (waited += 1) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
                    }
                    sendChunk(cfd, "data: {\"n\":2}\n\ndata: [DONE]\n");
                    sendChunk(cfd, "");
                } else if (std.mem.startsWith(u8, req, "POST /sse-err ")) {
                    const body = "{\"error\":\"rate_limited\"}";
                    var hdr_buf: [256]u8 = undefined;
                    const hdr = std.fmt.bufPrint(
                        &hdr_buf,
                        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                        .{body.len},
                    ) catch continue;
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                } else if (std.mem.startsWith(u8, req, "POST /sse-trunc ")) {
                    const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 100\r\nConnection: close\r\n\r\ndata: {\"n\":1}\n\n";
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                } else if (std.mem.startsWith(u8, req, "POST /sse-trailing-cancel ")) {
                    const body = "data: {\"n\":99}";
                    var hdr_buf: [256]u8 = undefined;
                    const hdr = std.fmt.bufPrint(
                        &hdr_buf,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                        .{body.len},
                    ) catch continue;
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                } else if (std.mem.startsWith(u8, req, "POST /sse-cancel ")) {
                    const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    sendChunk(cfd, "data: {\"n\":1}\n\n");
                    while (!self.release_stall.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                }
            }
        }
    };

    var srv = SseTestServer{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, SseTestServer.run, .{&srv});
    defer {
        srv.stop.store(true, .release);
        srv.release_stall.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    // (a) Chunked SSE streaming delivers lines incrementally before stream ends and stops cleanly on [DONE].
    {
        const Collector = struct {
            alloc: std.mem.Allocator,
            srv: *SseTestServer,
            lines: std.ArrayList([]u8) = .empty,

            fn onLine(raw_ctx: *anyopaque, line: []const u8) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                if (line.len == 0) return true;
                const copy = try self.alloc.dupe(u8, line);
                try self.lines.append(self.alloc, copy);
                if (std.mem.eql(u8, line, "data: {\"n\":1}")) {
                    self.srv.first_chunk_seen.store(true, .release);
                }
                if (std.mem.eql(u8, line, "data: [DONE]")) return false;
                return true;
            }
        };
        var col: Collector = .{ .alloc = a, .srv = &srv };
        defer {
            for (col.lines.items) |l| a.free(l);
            col.lines.deinit(a);
        }
        const res = try postSseStream(a, io, url, "/sse-chunked", "k-test", "{\"stream\":true}", null, &col, Collector.onLine, .{});
        defer res.deinit(a);
        try std.testing.expectEqual(@as(u16, 200), res.status);
        try std.testing.expect(res.error_body == null);
        try std.testing.expectEqual(@as(usize, 3), col.lines.items.len);
        try std.testing.expectEqualStrings("data: {\"n\":1}", col.lines.items[0]);
        try std.testing.expectEqualStrings("data: {\"n\":2}", col.lines.items[1]);
        try std.testing.expectEqualStrings("data: [DONE]", col.lines.items[2]);
    }

    // (b) Non-200 HTTP response returns status + bounded error body cleanly.
    {
        const Dummy = struct {
            fn onLine(_: *anyopaque, _: []const u8) anyerror!bool {
                return true;
            }
        };
        var dummy: u8 = 0;
        const res = try postSseStream(a, io, url, "/sse-err", null, "{}", null, &dummy, Dummy.onLine, .{});
        defer res.deinit(a);
        try std.testing.expectEqual(@as(u16, 429), res.status);
        try std.testing.expectEqualStrings("{\"error\":\"rate_limited\"}", res.error_body.?);
    }

    // (c) Mid-stream CancelSlot cancellation returns error.Cancelled in <500ms.
    {
        var cancel_slot: CancelSlot = .{};
        const CancelCtx = struct {
            slot: *CancelSlot,
            io: std.Io,
            seen_first: std.atomic.Value(bool) = .init(false),

            fn onLine(raw_ctx: *anyopaque, line: []const u8) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                if (std.mem.eql(u8, line, "data: {\"n\":1}")) {
                    self.seen_first.store(true, .release);
                }
                return true;
            }
        };
        var cctx: CancelCtx = .{ .slot = &cancel_slot, .io = io };

        const Canceller = struct {
            cctx: *CancelCtx,
            fn run(self: @This()) void {
                while (!self.cctx.seen_first.load(.acquire)) {
                    std.Io.sleep(self.cctx.io, .fromMilliseconds(5), .awake) catch {};
                }
                self.cctx.slot.cancel(self.cctx.io);
            }
        };
        const ct = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .cctx = &cctx }});
        defer ct.join();

        const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const err_res = postSseStream(a, io, url, "/sse-cancel", null, "{}", &cancel_slot, &cctx, CancelCtx.onLine, .{
            .recv_timeout_sec = 10,
        });
        const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms;
        srv.release_stall.store(true, .release);
        try expectError(error.Cancelled, err_res);
        try std.testing.expect(cctx.seen_first.load(.acquire));
        try std.testing.expect(elapsed_ms < 500);
    }

    // (d) Truncated Content-Length SSE response returns error.BadHttpResponse cleanly.
    {
        const Dummy = struct {
            fn onLine(_: *anyopaque, _: []const u8) anyerror!bool {
                return true;
            }
        };
        var dummy: u8 = 0;
        const trunc_res = postSseStream(a, io, url, "/sse-trunc", null, "{}", null, &dummy, Dummy.onLine, .{});
        try expectError(error.BadHttpResponse, trunc_res);
    }

    // (e) Cancellation triggered inside flushTrailing() (final line without '\n') returns error.Cancelled.
    {
        var cancel_slot: CancelSlot = .{};
        const TrailingCancel = struct {
            slot: *CancelSlot,
            io: std.Io,
            fn onLine(raw_ctx: *anyopaque, _: []const u8) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                self.slot.cancel(self.io);
                return false;
            }
        };
        var tctx: TrailingCancel = .{ .slot = &cancel_slot, .io = io };
        const res = postSseStream(a, io, url, "/sse-trailing-cancel", null, "{}", &cancel_slot, &tctx, TrailingCancel.onLine, .{});
        try expectError(error.Cancelled, res);
    }
}

test "http_client: decodeChunked and ChunkStreamDecoder require RFC 9112 final CRLF and allow trailers" {
    const t = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(t.allocator);
    var sink: ErrBodySink = .{ .allocator = t.allocator, .buf = &buf, .cap = 16 };
    const raw = "1\r\nx\r\n0\r\nX: a\r\nY:\r\n\r\n";
    const body = try decodeChunked(t.allocator, raw);
    defer t.allocator.free(body);
    try t.expectEqualStrings("x", body);
    var dec: ChunkStreamDecoder = .{};
    for (0..raw.len) |i| {
        try t.expectEqual(i + 1 < raw.len, try dec.feed(raw[i..][0..1], &sink));
    }
    try t.expect(dec.state == .done);
    try t.expectEqualStrings("x", buf.items);

    var fds: [2]c_int = undefined;
    try t.expect(std.c.pipe(&fds) == 0);
    defer _ = std.c.close(fds[0]);
    _ = std.c.close(fds[1]);
    for ([_][]const u8{ "0\r\n", "0\r\nX: a\r\n", "0\r\n\r", "0\r\nbad\r\n\r\n", "0\r\nX:\n\r\n\r\n" }) |bad| {
        try expectError(error.BadHttpResponse, decodeChunked(t.allocator, bad));
        try expectError(error.BadHttpResponse, pumpStreamBody(fds[0], t.io, null, true, null, bad, &sink));
    }

    const fields = "X: a\r\nY: ";
    const end = "\r\n\r\n";
    const padding: [64 * 1024 - fields.len - end.len]u8 = @splat('a');
    const prefix = "0\r\n" ++ fields ++ padding;
    const at_limit = try decodeChunked(t.allocator, prefix ++ end);
    defer t.allocator.free(at_limit);
    try t.expectEqualStrings("", at_limit);
    try expectError(error.BadHttpResponse, decodeChunked(t.allocator, prefix ++ "a" ++ end));

    var capped: ChunkStreamDecoder = .{};
    try t.expect(try capped.feed(prefix, &sink));
    var over = capped;
    try t.expect(!try capped.feed(end, &sink));
    try expectError(error.BadHttpResponse, over.feed("a" ++ end, &sink));
}

test "http_client: parseContentLength rejects conflicting duplicate headers and non-digits" {
    const prefix = "HTTP/1.1 200 OK\r\nContent-Length: ";
    try std.testing.expectEqual(@as(?usize, null), try parseContentLength("HTTP/1.1 200 OK"));
    try std.testing.expectEqual(@as(?usize, 7), try parseContentLength(prefix ++ "7\r\nOther: a\r\ncontent-length: 07,\t7 "));
    for ([_][]const u8{ "7\r\nContent-Length: 8", "7,8", "7\r\nContent-Length: +7", "", ",7", "7,", "7, ,7", "+1", "-0", "1_0", "1a", "18446744073709551616" }) |value| {
        var buf: [128]u8 = undefined;
        const head = try std.fmt.bufPrint(&buf, prefix ++ "{s}", .{value});
        try expectError(error.BadHttpResponse, parseContentLength(head));
    }
}

test "http_client: chunked decoders reject + and _ in hex chunk sizes" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    var sink: ErrBodySink = .{ .allocator = std.testing.allocator, .buf = &buf, .cap = 16 };
    for ([_][]const u8{ "+0", "0_0", "-0", "", "g", "10000000000000000" }) |size| {
        var raw: [64]u8 = undefined;
        const bad = try std.fmt.bufPrint(&raw, "{s}\r\n\r\n", .{size});
        try expectError(error.BadHttpResponse, decodeChunked(std.testing.allocator, bad));
        var dec: ChunkStreamDecoder = .{};
        try expectError(error.BadHttpResponse, dec.feed(bad, &sink));
    }
}

test "http_client: requestWithOptions stops at Content-Length without EOF and rejects gzip Content-Encoding" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const Server = struct {
        listen_fd: posix.socket_t,
        io: std.Io,

        fn run(self: *@This()) void {
            for (0..4) |i| {
                const cfd_raw = std.c.accept(self.listen_fd, null, null);
                if (cfd_raw < 0) return;
                const cfd: posix.socket_t = @intCast(cfd_raw);
                defer _ = std.c.close(cfd);
                var req_buf: [2048]u8 = undefined;
                _ = std.c.read(cfd, &req_buf, req_buf.len);
                if (i == 0) {
                    const resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
                    writeAllFd(cfd, resp) catch {};
                    std.Io.sleep(self.io, .fromMilliseconds(2000), .awake) catch {};
                } else if (i == 3) {
                    const resp = "HTTP/1.1 200 OK\r\n\r\n";
                    writeAllFd(cfd, resp) catch {};
                } else {
                    const resp = "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\n\x1f\x8b";
                    writeAllFd(cfd, resp) catch {};
                }
            }
        }
    };

    const lfd_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(lfd_raw >= 0);
    const lfd: posix.socket_t = @intCast(lfd_raw);
    defer _ = std.c.close(lfd);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(lfd, 4));
    var alen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(lfd, @ptrCast(&addr), &alen));
    const port = std.mem.bigToNative(u16, addr.port);

    var srv: Server = .{ .listen_fd = lfd, .io = io };
    const th = try std.Thread.spawn(.{}, Server.run, .{&srv});
    defer th.join();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    // 1. Content-Length returns immediately without waiting for server EOF sleep.
    const start_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const r = try requestWithOptions(a, io, url, "GET", "/ok", null, "*/*", null, "", null, .{ .recv_timeout_sec = 5 });
    defer r.deinit(a);
    const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - start_ms;
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expectEqualStrings("ok", r.body);
    try std.testing.expect(elapsed_ms < 1000);

    // 2. Non-identity Content-Encoding rejected in both requestWithOptions and postSseStream.
    try expectError(error.UnsupportedContentEncoding, requestWithOptions(a, io, url, "GET", "/gz", null, "*/*", null, "", null, .{ .recv_timeout_sec = 5 }));
    const Sink = struct {
        fn onLine(_: *anyopaque, _: []const u8) anyerror!bool {
            return true;
        }
    };
    var dummy: u8 = 0;
    try expectError(error.UnsupportedContentEncoding, postSseStream(a, io, url, "/sse", null, "{}", null, &dummy, Sink.onLine, .{ .recv_timeout_sec = 5 }));

    // 3. Headers + CRLFCRLF exceeding max_response_bytes returns ResponseTooLarge even when sep <= limit.
    try expectError(error.ResponseTooLarge, requestWithOptions(a, io, url, "GET", "/hdr", null, "*/*", null, "", null, .{ .recv_timeout_sec = 5, .max_response_bytes = 17 }));
}
