//! Pure-Zig MLX-free loopback HTTP/1.1 client & atomic file helper shared by `sushi mcp`
//! and future MCP tool extensions (e.g. Unlimited-SVG).
//!
//! Exposes `CancelSlot` (mutex-protected `{ fd, cancelled, wake_mu, wake_cv }` state) so
//! `sushi mcp`'s `notifications/cancelled` handler and stdin-EOF shutdown can `shutdown(fd, SHUT.RDWR)`
//! AND wake any condvar-blocked tool (e.g. `agent_status(wait_ms=...)`) with 0% idle polling CPU
//! and zero FD-reuse or lost-cancellation TOCTOU races.
const std = @import("std");
const posix = std.posix;

pub const CancelSlot = struct {
    mu: std.Io.Mutex = .init,
    fd: i32 = -1,
    cancelled: bool = false,
    wake_mu: ?*std.Io.Mutex = null,
    wake_cv: ?*std.Io.Condition = null,

    pub fn bind(self: *CancelSlot, io: std.Io, sock: posix.socket_t) !void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.cancelled) return error.Cancelled;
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
        if (self.cancelled) return false;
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
        self.cancelled = true;
        if (self.fd >= 0) {
            _ = std.c.shutdown(self.fd, std.c.SHUT.RDWR);
        }
        const wm = self.wake_mu;
        const wcv = self.wake_cv;
        self.mu.unlock(io);
        if (wm) |m| {
            if (wcv) |cv| {
                m.lockUncancelable(io);
                cv.broadcast(io);
                m.unlock(io);
            }
        }
    }

    pub fn isCancelled(self: *CancelSlot, io: std.Io) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.cancelled;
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
        if (sz_str.len == 0) return error.BadHttpResponse;
        const sz = std.fmt.parseInt(usize, sz_str, 16) catch return error.BadHttpResponse;
        pos = crlf + 2;
        if (sz == 0) {
            saw_terminator = true;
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
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch return error.BadHttpResponse;
        }
    }
    return null;
}

/// Line-by-line `Transfer-Encoding` header inspection (handles arbitrary whitespace and comma-separated codings).
fn hasChunkedTransferEncoding(head: []const u8) bool {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next(); // status line
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "transfer-encoding")) continue;
        var tokens = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
        while (tokens.next()) |tok| {
            if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, tok, " \t"), "chunked")) return true;
        }
    }
    return false;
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

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(allocator);
    var buf: [16384]u8 = undefined;
    while (true) {
        const n = std.c.read(sock, &buf, buf.len);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;
            return error.ConnectionClosed;
        }
        if (n == 0) break;
        const nu: usize = @intCast(n);
        if (nu > opts.max_response_bytes - raw.items.len) return error.ResponseTooLarge;
        try raw.appendSlice(allocator, buf[0..nu]);
    }
    if (cancel_slot) |cs| if (cs.isCancelled(io)) return error.Cancelled;

    const sep = std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.BadHttpResponse;
    const head = raw.items[0..sep];
    const resp_body_raw = raw.items[sep + 4 ..];

    // Parse status code from `HTTP/1.1 200 OK`
    const first_crlf = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
    const status_line = head[0..first_crlf];
    const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.BadHttpResponse;
    const after_sp1 = std.mem.trimStart(u8, status_line[sp1 + 1 ..], " ");
    const sp2 = std.mem.indexOfScalar(u8, after_sp1, ' ') orelse after_sp1.len;
    const status = std.fmt.parseInt(u16, after_sp1[0..sp2], 10) catch return error.BadHttpResponse;

    if (hasChunkedTransferEncoding(head)) {
        const body_out = try decodeChunked(allocator, resp_body_raw);
        return .{ .status = status, .body = body_out };
    }
    if (try parseContentLength(head)) |cl| {
        if (resp_body_raw.len < cl) return error.TruncatedResponse;
        const body_out = try allocator.dupe(u8, resp_body_raw[0..cl]);
        return .{ .status = status, .body = body_out };
    }
    const body_out = try allocator.dupe(u8, resp_body_raw);
    return .{ .status = status, .body = body_out };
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

    try std.testing.expectError(error.UnsupportedUrlScheme, parseHttpUrl("https://127.0.0.1:8080"));
    try std.testing.expectError(error.InvalidUrl, parseHttpUrl("http://:8080"));

    try std.testing.expect(hasChunkedTransferEncoding("HTTP/1.1 200 OK\r\nTransfer-Encoding:  gzip, CHUNKED\r\nContent-Type: text/plain"));
    try std.testing.expect(!hasChunkedTransferEncoding("HTTP/1.1 200 OK\r\nX-Note: transfer-encoding: chunked"));

    var enc: std.ArrayList(u8) = .empty;
    defer enc.deinit(a);
    try appendPercentEncoded(a, &enc, "org/model name\r\n&x=1");
    try std.testing.expectEqualStrings("org%2Fmodel%20name%0D%0A%26x%3D1", enc.items);

    const ok_body = try decodeChunked(a, "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
    defer a.free(ok_body);
    try std.testing.expectEqualStrings("hello world", ok_body);

    try std.testing.expectError(error.BadHttpResponse, decodeChunked(a, "ffffffffffffffff\r\nabc\r\n0\r\n\r\n"));
    try std.testing.expectError(error.BadHttpResponse, decodeChunked(a, "5\r\nhello\r\n"));

    try std.testing.expectError(
        error.InvalidRequestHeader,
        request(a, std.testing.io, "http://127.0.0.1:12345", "GET", "/v1/models?a=1\r\nX-Evil: 1", null, "application/json", null, &.{}, null),
    );
    try std.testing.expectError(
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
    try std.testing.expectError(error.Cancelled, err_res);
}
