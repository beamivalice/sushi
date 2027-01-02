// Unit tests extracted from src/mcp/http_server.zig.
const std = @import("std");
const fast_model = @import("../fast_model.zig");
const http_head = @import("../http_head.zig");
const worker_log = @import("worker_log.zig");
const expectError = @import("../test_expect.zig").expectError;
const posix = std.posix;
const sut = @import("http_server.zig");
const HttpMcpServer = sut.HttpMcpServer;
const isLoopbackHost = sut.isLoopbackHost;
const isLoopbackOrigin = sut.isLoopbackOrigin;
const resolveServeKeys = sut.resolveServeKeys;
const spliceCoordinatorOnline = sut.spliceCoordinatorOnline;
const writeAllSock = sut.writeAllSock;

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_http_server: spliceCoordinatorOnline preserves workers and yields a valid boolean flag" {
    const a = std.testing.allocator;
    inline for (.{ true, false }) |online| {
        const json = try spliceCoordinatorOnline(a, "{\"workers\":[{\"worker_id\":\"w1\",\"name\":\"alice\"}]}", online);
        defer a.free(json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqual(@as(usize, 2), obj.count());
        try std.testing.expectEqual(online, obj.get("coordinator_online").?.bool);
        const workers = obj.get("workers").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), workers.len);
        try std.testing.expectEqualStrings("alice", workers[0].object.get("name").?.string);
        try std.testing.expect(obj.get("worker_id") == null);
    }

    // Empty worker list & surrounding whitespace keep both keys valid.
    const empty_json = try spliceCoordinatorOnline(a, " {\"workers\":[]} ", true);
    defer a.free(empty_json);
    try std.testing.expectEqualStrings("{\"coordinator_online\":true,\"workers\":[]}", empty_json);

    // Empty JSON objects (`{}` / `{ }`), truncated braces, and malformed/empty bodies never emit trailing commas.
    inline for (.{ "{}", "{ }", "{", "{garbage", "workers:[]", "" }) |input| {
        const out = try spliceCoordinatorOnline(a, input, false);
        defer a.free(out);
        try std.testing.expectEqualStrings("{\"coordinator_online\":false}", out);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(false, parsed.value.object.get("coordinator_online").?.bool);
    }
}

test "mcp_http_server: isLoopbackOrigin accepts loopback and rejects remote/smuggled origins" {
    try std.testing.expect(isLoopbackOrigin("http://127.0.0.1:12345"));
    try std.testing.expect(isLoopbackOrigin("http://localhost:12346"));
    try std.testing.expect(isLoopbackOrigin("http://[::1]:8080"));
    try std.testing.expect(isLoopbackOrigin("https://localhost"));
    try std.testing.expect(!isLoopbackOrigin("https://evil.example"));
    try std.testing.expect(!isLoopbackOrigin("http://localhost.evil.example"));
    try std.testing.expect(!isLoopbackOrigin("http://127.0.0.1@evil.example"));
    try std.testing.expect(!isLoopbackOrigin("null"));
}

test "mcp_http_server: isLoopbackHost/Origin enforces strict port digits and case-insensitive localhost, and rejects non-digit Content-Length" {
    try std.testing.expect(isLoopbackHost("LOCALHOST:8080"));
    try std.testing.expect(isLoopbackHost("Localhost"));
    try std.testing.expect(isLoopbackHost("[::1]:65535"));
    try std.testing.expect(isLoopbackOrigin("http://LOCALHOST"));
    try std.testing.expect(isLoopbackOrigin("http://LOCALHOST:8080"));
    try std.testing.expect(isLoopbackOrigin("HTTP://LOCALHOST:8080"));
    try std.testing.expect(isLoopbackOrigin("HTTPS://[::1]:65535"));
    try std.testing.expect(!isLoopbackOrigin("http:// localhost:8080"));
    try std.testing.expect(!isLoopbackOrigin("https://\t127.0.0.1"));
    try std.testing.expect(!isLoopbackHost("localhost:"));
    try std.testing.expect(!isLoopbackHost("localhost:+80"));
    try std.testing.expect(!isLoopbackHost("localhost:8_0"));
    try std.testing.expect(!isLoopbackHost("localhost:0"));
    try std.testing.expect(!isLoopbackHost("localhost:0080"));
    try std.testing.expect(!isLoopbackHost("localhost:65536"));
    try std.testing.expect(!isLoopbackHost("127.0.0.1:+8080"));
    try std.testing.expect(!isLoopbackHost("127.0.0.1:65536"));
    try std.testing.expect(!isLoopbackHost("[::1]:0"));
    try std.testing.expect(!isLoopbackHost("[::1]:65536"));
    try std.testing.expect(!isLoopbackHost("[::1]:+8080"));
    try std.testing.expect(!isLoopbackHost("[::1]:8_0"));
    try std.testing.expectEqual(@as(?usize, 0), http_head.digits("0", 10));
    try std.testing.expectEqual(@as(?usize, 0), http_head.digits("00", 10));
    try std.testing.expectEqual(@as(?usize, null), http_head.digits("99999999999999999999999999999", 10));

    const a = std.testing.allocator;
    const io = std.testing.io;
    const srv = try HttpMcpServer.start(a, io, .{ .listen_port = 0, .sushi_url = "http://127.0.0.1:1" });
    defer srv.stopAndDeinit();
    const p = srv.port();

    for ([_][]const u8{ "+2", "1_0", "-0", "99999999999999999999999999999" }) |bad_cl| {
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {s}\r\n\r\n{{}}", .{ p, bad_cl });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 "));
    }

    // Valid Content-Length: 0 and uppercase Host: LOCALHOST:<port> are accepted.
    {
        const req = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: LOCALHOST:{d}\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
    }
    // Numeric Content-Length exceeding max body returns 413, not 400.
    {
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 99999999\r\n\r\n", .{p});
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 413 "));
    }
    // Non-loopback Host is still rejected even when Origin is loopback.
    {
        const req = "GET /board/messages HTTP/1.1\r\nHost: evil.example\r\nOrigin: http://LOCALHOST:8080\r\n\r\n";
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 403 "));
    }
    // Malformed HTTP heads (whitespace before colon, bare LF, duplicate Host, HTTP/2) are refused 400 by `http_head.check`.
    for ([_][]const u8{
        "GET /board/messages HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n",
        "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1\nX-A: b\r\n\r\n",
        "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n",
        "GET /board/messages HTTP/2\r\nHost: 127.0.0.1\r\n\r\n",
    }) |bad_head| {
        const resp = try sendRawHttp(a, p, bad_head);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 "));
    }
}

fn sendRawHttp(allocator: std.mem.Allocator, port_num: u16, raw_req: []const u8) ![]u8 {
    const s_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (s_raw < 0) return error.SocketFailed;
    const s: posix.socket_t = @intCast(s_raw);
    defer _ = std.c.close(s);

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, port_num),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.connect(s, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.ConnectFailed;
    writeAllSock(s, raw_req);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(s, &buf, buf.len);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            break;
        }
        if (n == 0) break;
        try out.appendSlice(allocator, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(allocator);
}

test "mcp_http_server: POST /mcp tools/list, Origin guard, Bearer auth, notification 202, filesystem-blind default, and clean 0-CPU shutdown" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .auth_key = "s3cr3t-tok",
        .mcp_root = null, // default filesystem-blind mode!
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Missing Authorization header -> 401
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 401 "));
    }

    // 2. Non-loopback Origin, duplicate Origin smuggling, bad Host, and duplicate Content-Length -> 403 / 400.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 403 "));

        // Duplicate Origin: malicious Origin followed by loopback Origin MUST still be 403!
        const dup_orig = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nOrigin: http://127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, p, body.len, body });
        defer a.free(dup_orig);
        const resp_dup = try sendRawHttp(a, p, dup_orig);
        defer a.free(resp_dup);
        try std.testing.expect(std.mem.startsWith(u8, resp_dup, "HTTP/1.1 403 "));

        // Non-loopback Host (DNS rebinding without Origin) -> 403!
        const bad_host = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: rebind.evil.example:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(bad_host);
        const resp_host = try sendRawHttp(a, p, bad_host);
        defer a.free(resp_host);
        try std.testing.expect(std.mem.startsWith(u8, resp_host, "HTTP/1.1 403 "));

        // Duplicate Content-Length -> 400!
        const dup_cl = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body.len, body });
        defer a.free(dup_cl);
        const resp_cl = try sendRawHttp(a, p, dup_cl);
        defer a.free(resp_cl);
        try std.testing.expect(std.mem.startsWith(u8, resp_cl, "HTTP/1.1 400 "));
    }

    // 3. Valid Bearer + loopback Origin: default tools/list exposes ONLY `board` when mcp_root == null
    //    (no `fleet` or `agent_*`, while legacy `chat` still dispatches with files refused!).
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: http://127.0.0.1:12345\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"name\":\"board\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"name\":\"fleet\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "agent_spawn") == null);

        // `fleet` is also rejected on `tools/call` when mcp_root == null!
        const call_fleet = "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"status\"}}}";
        const req_f = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, call_fleet.len, call_fleet });
        defer a.free(req_f);
        const resp_f = try sendRawHttp(a, p, req_f);
        defer a.free(resp_f);
        try std.testing.expect(std.mem.indexOf(u8, resp_f, "-32602") != null);
    }

    // 4. chat with `files` refused when mcp_root == null (filesystem-blind default).
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"hi\",\"files\":[\"a.txt\"]}}}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"isError\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "--mcp-root") != null);
    }

    // 5. Notification -> 202 Accepted with empty body.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 202 "));
    }

    // 6. Wrong method & wrong path -> 405 & 404.
    {
        const req_get = try std.fmt.allocPrint(a, "GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\n\r\n", .{p});
        defer a.free(req_get);
        const resp_get = try sendRawHttp(a, p, req_get);
        defer a.free(resp_get);
        try std.testing.expect(std.mem.startsWith(u8, resp_get, "HTTP/1.1 405 "));

        const req_404 = try std.fmt.allocPrint(a, "POST /other HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer s3cr3t-tok\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_404);
        const resp_404 = try sendRawHttp(a, p, req_404);
        defer a.free(resp_404);
        try std.testing.expect(std.mem.startsWith(u8, resp_404, "HTTP/1.1 404 "));
    }
}

test "mcp_http_server: open idle TCP client socket exits promptly (<1s) on stopAndDeinit" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    // Open a TCP connection and send nothing (idle socket sitting in handleConnection).
    const idle_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(idle_raw >= 0);
    const idle_fd: posix.socket_t = @intCast(idle_raw);
    defer _ = std.c.close(idle_fd);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, p),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.connect(idle_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)));
    std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    try std.testing.expect(dt_ms < 1000);
}

const TestMockSushiSse = struct {
    lfd: posix.socket_t = -1,
    port: u16 = 0,
    stop: std.atomic.Value(bool) = .init(false),
    paused: std.atomic.Value(bool) = .init(false),
    release_pause: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(self: *TestMockSushiSse) !void {
        const raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (raw < 0) return error.SocketFailed;
        const lfd: posix.socket_t = @intCast(raw);
        errdefer _ = std.c.close(lfd);
        _ = std.c.fcntl(lfd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
        var addr: posix.sockaddr.in = .{
            .family = posix.AF.INET,
            .port = 0,
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
        if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;
        var bound: posix.sockaddr.in = undefined;
        var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (std.c.getsockname(lfd, @ptrCast(&bound), &blen) != 0) return error.BindFailed;
        self.lfd = lfd;
        self.port = std.mem.bigToNative(u16, bound.port);
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn shutdown(self: *TestMockSushiSse) void {
        self.release_pause.store(true, .release);
        self.stop.store(true, .release);
        _ = std.c.shutdown(self.lfd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = std.mem.nativeToBig(u16, self.port),
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        _ = std.c.close(self.lfd);
    }

    fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
        var hbuf: [64]u8 = undefined;
        const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
        if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
        return std.c.write(cfd, "\r\n", 2) > 0;
    }

    fn handleClient(self: *TestMockSushiSse, cfd: posix.socket_t) void {
        defer _ = std.c.close(cfd);
        const one: c_int = 1;
        _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));

        var req_buf: [65536]u8 = undefined;
        var total: usize = 0;
        while (total < req_buf.len) {
            const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
            if (n <= 0) break;
            total += @intCast(n);
            if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                const cl = if (http_head.value(req_buf[0..sep], "content-length")) |v| http_head.digits(v, 10) orelse 0 else 0;
                if (total >= sep + 4 + cl) break;
            }
        }
        const req = req_buf[0..total];
        if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
            const body = "{\"data\":[{\"id\":\"mock-sushi\",\"loaded\":true}]}";
            var hbuf: [256]u8 = undefined;
            const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch return;
            _ = std.c.write(cfd, h.ptr, h.len);
            _ = std.c.write(cfd, body.ptr, body.len);
            return;
        }
        const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
        const body = req[sep + 4 ..];
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

        var parsed = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const msgs_v = parsed.value.object.get("messages") orelse return;
        if (msgs_v != .array or msgs_v.array.items.len == 0) return;
        const last_v = msgs_v.array.items[msgs_v.array.items.len - 1];
        if (last_v != .object) return;
        const last = last_v.object;
        const last_role = if (last.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
        const last_txt = if (last.get("content")) |cv| (if (cv == .string) cv.string else "") else "";

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "STALL_FOREVER") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"stalling\"}}]}\n\n");
            self.paused.store(true, .release);
            while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                if (std.c.poll(&pfd, 1, 10) > 0 and (pfd[0].revents & (posix.POLL.HUP | posix.POLL.ERR | posix.POLL.IN)) != 0) {
                    var peek: [1]u8 = undefined;
                    if (std.c.recv(cfd, &peek, 1, posix.MSG.PEEK | posix.MSG.DONTWAIT) == 0) return;
                }
            }
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "RUN_LOG_TOOL") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"checking http logs\"}}]}\n\n");
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"rf1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"sample.txt\\\"}\"}}]}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }
        if (std.mem.eql(u8, last_role, "tool") and std.mem.indexOf(u8, body, "RUN_LOG_TOOL") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"http-log-ready\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        if (std.mem.eql(u8, last_role, "user") and std.mem.indexOf(u8, last_txt, "POST_SILENT") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bp1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@alice silent-from-worker\\\",\\\"notify\\\":false}\"}}]}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }
        if (std.mem.eql(u8, last_role, "tool") and std.mem.indexOf(u8, body, "POST_SILENT") != null) {
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"silent-posted-ok\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
            return;
        }

        const json_text = @import("../text/json_text.zig");
        const reply = std.fmt.allocPrint(std.testing.allocator, "got:{s}", .{last_txt}) catch return;
        defer std.testing.allocator.free(reply);
        const ev = std.fmt.allocPrint(std.testing.allocator, "data: {{\"choices\":[{{\"delta\":{{\"content\":{f}}}}}]}}\n\n", .{json_text.Str{ .s = reply }}) catch return;
        defer std.testing.allocator.free(ev);
        _ = sendChunk(cfd, ev);
        _ = sendChunk(cfd, "data: [DONE]\n\n");
        _ = sendChunk(cfd, "");
    }

    fn run(self: *TestMockSushiSse) void {
        while (!self.stop.load(.acquire)) {
            const cfd = std.c.accept(self.lfd, null, null);
            if (cfd < 0) break;
            if (self.stop.load(.acquire)) {
                _ = std.c.close(cfd);
                break;
            }
            const t = std.Thread.spawn(.{}, handleClient, .{ self, @as(posix.socket_t, @intCast(cfd)) }) catch {
                _ = std.c.close(cfd);
                continue;
            };
            t.detach();
        }
    }
};

test "mcp_http_server: /board/{messages,wait,post,workers} security gates, instant wait wakeup, and end-to-end worker auto-wake" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "board-secret",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Security gates on `/board/*`: missing auth -> 401, bad Origin -> 403, bad Host -> 403.
    {
        const r_unauth = try std.fmt.allocPrint(a, "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
        defer a.free(r_unauth);
        const resp_u = try sendRawHttp(a, p, r_unauth);
        defer a.free(resp_u);
        try std.testing.expect(std.mem.startsWith(u8, resp_u, "HTTP/1.1 401 "));

        const r_orig = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_orig);
        const resp_o = try sendRawHttp(a, p, r_orig);
        defer a.free(resp_o);
        try std.testing.expect(std.mem.startsWith(u8, resp_o, "HTTP/1.1 403 "));

        const r_host = try std.fmt.allocPrint(a, "GET /board/wait?since=0&timeout_ms=10 HTTP/1.1\r\nHost: evil.example:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_host);
        const resp_h = try sendRawHttp(a, p, r_host);
        defer a.free(resp_h);
        try std.testing.expect(std.mem.startsWith(u8, resp_h, "HTTP/1.1 403 "));
    }

    // 2. Validation errors: bad mention -> 400, bad agent -> 400, oversized message -> 413, wrong method -> 405.
    {
        const r_bad_m = try std.fmt.allocPrint(a, "GET /board/wait?mention=BAD%20NAME HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_bad_m);
        const resp_bm = try sendRawHttp(a, p, r_bad_m);
        defer a.free(resp_bm);
        try std.testing.expect(std.mem.startsWith(u8, resp_bm, "HTTP/1.1 400 "));

        const bad_body = "{\"agent\":\"all\",\"text\":\"forbidden\"}";
        const r_bad_a = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_body.len, bad_body });
        defer a.free(r_bad_a);
        const resp_ba = try sendRawHttp(a, p, r_bad_a);
        defer a.free(resp_ba);
        try std.testing.expect(std.mem.startsWith(u8, resp_ba, "HTTP/1.1 400 "));

        const r_big = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: 70000\r\n\r\n", .{p});
        defer a.free(r_big);
        const resp_big = try sendRawHttp(a, p, r_big);
        defer a.free(resp_big);
        try std.testing.expect(std.mem.startsWith(u8, resp_big, "HTTP/1.1 413 "));

        const r_405 = try std.fmt.allocPrint(a, "GET /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(r_405);
        const resp_405 = try sendRawHttp(a, p, r_405);
        defer a.free(resp_405);
        try std.testing.expect(std.mem.startsWith(u8, resp_405, "HTTP/1.1 405 "));
    }

    // 3. Spawn named native worker `alice` via POST /mcp -> listed by GET /board/workers with `flavor: "sushi"`.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"start\",\"model\":\"mock\"}}}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "alice") != null);

        // Wait for initial turn to finish.
        const st0_body = "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_st0 = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st0_body.len, st0_body });
        defer a.free(req_st0);
        const resp_st0 = try sendRawHttp(a, p, req_st0);
        defer a.free(resp_st0);
        try std.testing.expect(std.mem.indexOf(u8, resp_st0, "got:start") != null);

        const req_w = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_w);
        const resp_w = try sendRawHttp(a, p, req_w);
        defer a.free(resp_w);
        try std.testing.expect(std.mem.startsWith(u8, resp_w, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_w, "\"name\":\"alice\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_w, "\"flavor\":\"sushi\"") != null);
    }

    // 4. `POST /board/post` mentioning `@alice` wakes `alice` AND wakes a concurrent `GET /board/wait`!
    {
        const Poster = struct {
            alloc: std.mem.Allocator,
            io: std.Io,
            port: u16,
            fn run(self: @This()) void {
                std.Io.sleep(self.io, .fromMilliseconds(30), .awake) catch {};
                const post_body = "{\"agent\":\"coordinator\",\"text\":\"@alice pivot now\"}";
                const req = std.fmt.allocPrint(self.alloc, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ self.port, post_body.len, post_body }) catch return;
                defer self.alloc.free(req);
                if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                    defer self.alloc.free(resp);
                } else |_| {}
            }
        };
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const pt = try std.Thread.spawn(.{}, Poster.run, .{Poster{ .alloc = a, .io = io, .port = p }});
        defer pt.join();

        const req_wait = try std.fmt.allocPrint(a, "GET /board/wait?since=0&mention=alice&timeout_ms=5000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_wait);
        const resp_wait = try sendRawHttp(a, p, req_wait);
        defer a.free(resp_wait);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        try std.testing.expect(elapsed < 2_000);
        try std.testing.expect(std.mem.startsWith(u8, resp_wait, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_wait, "\"timed_out\":false") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_wait, "@alice pivot now") != null);

        // Confirm `alice` processed the board mention.
        var saw_pivot = false;
        for (0..40) |_| {
            const st_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":200}}}";
            const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
            defer a.free(req_st);
            const resp_st = try sendRawHttp(a, p, req_st);
            defer a.free(resp_st);
            if (std.mem.indexOf(u8, resp_st, "[Board #1 from @coordinator]") != null and
                std.mem.indexOf(u8, resp_st, "@alice pivot now") != null)
            {
                saw_pivot = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        }
        try std.testing.expect(saw_pivot);

        // GET /board/messages returns seq 1.
        const req_m = try std.fmt.allocPrint(a, "GET /board/messages?since=0&limit=10 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer board-secret\r\n\r\n", .{p});
        defer a.free(req_m);
        const resp_m = try sendRawHttp(a, p, req_m);
        defer a.free(resp_m);
        try std.testing.expect(std.mem.startsWith(u8, resp_m, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_m, "\"head\":1") != null);
    }
}

test "mcp_http_server: blocked GET /board/wait exits promptly (<1s) on stopAndDeinit" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    const WaitClient = struct {
        alloc: std.mem.Allocator,
        port: u16,
        done: std.atomic.Value(bool) = .init(false),
        got_cancelled: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const req = std.fmt.allocPrint(self.alloc, "GET /board/wait?since=0&mention=coordinator&timeout_ms=60000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{self.port}) catch return;
            defer self.alloc.free(req);
            if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                defer self.alloc.free(resp);
                if (std.mem.indexOf(u8, resp, "\"cancelled\":true") != null) {
                    self.got_cancelled.store(true, .release);
                }
            } else |_| {}
            self.done.store(true, .release);
        }
    };
    var client = WaitClient{ .alloc = a, .port = p };
    const wt = try std.Thread.spawn(.{}, WaitClient.run, .{&client});
    std.Io.sleep(io, .fromMilliseconds(40), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    wt.join();

    try std.testing.expect(dt_ms < 1000);
    try std.testing.expect(client.done.load(.acquire));
    try std.testing.expect(client.got_cancelled.load(.acquire));
}

test "mcp_http_server: disconnected GET /board/wait client releases server slot promptly (<2.5s)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // Connect and send a 60s wait request, then immediately close the client socket.
    const s_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(s_raw >= 0);
    const s: posix.socket_t = @intCast(s_raw);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, p),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.connect(s, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)));
    const req = try std.fmt.allocPrint(a, "GET /board/wait?since=0&mention=nobody&timeout_ms=60000 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
    defer a.free(req);
    writeAllSock(s, req);

    // Wait briefly until the handler enters waitJsonWithPeer, then close the peer socket.
    for (0..40) |_| {
        srv.conn_mu.lockUncancelable(io);
        const active = srv.active_conns;
        srv.conn_mu.unlock(io);
        if (active > 0) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    _ = std.c.close(s);

    // Server connection slot must drain well before the 60s timeout (<= 1s peer-EOF poll cadence).
    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    var drained = false;
    while (std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0 < 2_500) {
        srv.conn_mu.lockUncancelable(io);
        const active = srv.active_conns;
        srv.conn_mu.unlock(io);
        if (active == 0) {
            drained = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(drained);
}

test "mcp_http_server: stopAndDeinit unblocks in-flight POST /mcp board_wait in <500ms" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
    });
    const p = srv.port();

    const McpWaitClient = struct {
        alloc: std.mem.Allocator,
        port: u16,
        done: std.atomic.Value(bool) = .init(false),
        got_cancelled: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const body = "{\"jsonrpc\":\"2.0\",\"id\":77,\"method\":\"tools/call\",\"params\":{\"name\":\"board_wait\",\"arguments\":{\"since\":0,\"mention\":\"nobody\",\"timeout_ms\":30000}}}";
            const req = std.fmt.allocPrint(
                self.alloc,
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ self.port, body.len, body },
            ) catch return;
            defer self.alloc.free(req);
            if (sendRawHttp(self.alloc, self.port, req)) |resp| {
                defer self.alloc.free(resp);
                if (std.mem.indexOf(u8, resp, "\\\"cancelled\\\":true") != null) {
                    self.got_cancelled.store(true, .release);
                }
            } else |_| {}
            self.done.store(true, .release);
        }
    };

    var client = McpWaitClient{ .alloc = a, .port = p };
    const wt = try std.Thread.spawn(.{}, McpWaitClient.run, .{&client});

    // Wait deterministically until the POST /mcp call is registered in `ctx.active_calls`.
    var registered = false;
    for (0..100) |_| {
        srv.ctx.calls_mu.lockUncancelable(io);
        const n = srv.ctx.active_calls.items.len;
        srv.ctx.calls_mu.unlock(io);
        if (n >= 2) {
            registered = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(registered);
    // Allow handler to enter condvar wait inside `board.waitJson`.
    std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};

    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
    srv.stopAndDeinit();
    const dt_ms = @divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0, std.time.ns_per_ms);
    wt.join();

    try std.testing.expect(dt_ms < 500);
    try std.testing.expect(client.done.load(.acquire));
    try std.testing.expect(client.got_cancelled.load(.acquire));
}

test "mcp_http_server: POST /board/post delivery/notify control, native silent board_post, and POST /board/clear" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "secret",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Spawn `alice` and wait for idle.
    {
        const spawn_a = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"boot\",\"model\":\"mock\"}}}";
        const req_a = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_a.len, spawn_a });
        defer a.free(req_a);
        const resp_a = try sendRawHttp(a, p, req_a);
        defer a.free(resp_a);

        const wait_a = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}";
        const req_wa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_a.len, wait_a });
        defer a.free(req_wa);
        const resp_wa = try sendRawHttp(a, p, req_wa);
        defer a.free(resp_wa);
        try std.testing.expect(std.mem.indexOf(u8, resp_wa, "got:boot") != null);
    }

    // 2. HTTP POST /board/post with `notify: false` records on board without waking idle `alice`, and invalid delivery/notify -> 400.
    {
        const silent1 = "{\"agent\":\"coordinator\",\"text\":\"@alice silent-1\",\"notify\":false}";
        const req1 = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, silent1.len, silent1 });
        defer a.free(req1);
        const resp1 = try sendRawHttp(a, p, req1);
        defer a.free(resp1);
        try std.testing.expect(std.mem.startsWith(u8, resp1, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp1, "\"woken\":0") != null);

        const bad_del = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"delivery\":\"invalid\"}";
        const req_bd = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_del.len, bad_del });
        defer a.free(req_bd);
        const resp_bd = try sendRawHttp(a, p, req_bd);
        defer a.free(resp_bd);
        try std.testing.expect(std.mem.startsWith(u8, resp_bd, "HTTP/1.1 400 "));

        const bad_notif = "{\"agent\":\"coordinator\",\"text\":\"hi\",\"notify\":\"nope\"}";
        const req_bn = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_notif.len, bad_notif });
        defer a.free(req_bn);
        const resp_bn = try sendRawHttp(a, p, req_bn);
        defer a.free(resp_bn);
        try std.testing.expect(std.mem.startsWith(u8, resp_bn, "HTTP/1.1 400 "));
    }

    // 3. Spawn native worker `bob` calling in-process `board_post(notify=false)` mentioning `@alice` -> never wakes `alice`!
    {
        const spawn_b = "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"bob\",\"prompt\":\"POST_SILENT\",\"model\":\"mock\"}}}";
        const req_b = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, spawn_b.len, spawn_b });
        defer a.free(req_b);
        const resp_b = try sendRawHttp(a, p, req_b);
        defer a.free(resp_b);

        const wait_b = "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}";
        const req_wb = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, wait_b.len, wait_b });
        defer a.free(req_wb);
        const resp_wb = try sendRawHttp(a, p, req_wb);
        defer a.free(resp_wb);
        try std.testing.expect(std.mem.indexOf(u8, resp_wb, "silent-posted-ok") != null);

        // Confirm `alice` was NEVER woken (`turns == 1`).
        const st_a = "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":0}}}";
        const req_sa = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_a.len, st_a });
        defer a.free(req_sa);
        const resp_sa = try sendRawHttp(a, p, req_sa);
        defer a.free(resp_sa);
        try std.testing.expect(std.mem.indexOf(u8, resp_sa, "\\\"turns\\\":1") != null);
    }

    // 3b. HTTP `@only-actives` with nobody running delivers nowhere; `@only-idlers` wakes idle peers only.
    {
        const act_body = "{\"agent\":\"coordinator\",\"text\":\"@only-actives http actives check\"}";
        const req_act = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, act_body.len, act_body });
        defer a.free(req_act);
        const resp_act = try sendRawHttp(a, p, req_act);
        defer a.free(resp_act);
        try std.testing.expect(std.mem.startsWith(u8, resp_act, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_act, "\"steered\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_act, "\"woken\":0") != null);

        const idl_body = "{\"agent\":\"coordinator\",\"text\":\"@only-idlers http idlers check\"}";
        const req_idl = try std.fmt.allocPrint(a, "POST /board/post HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, idl_body.len, idl_body });
        defer a.free(req_idl);
        const resp_idl = try sendRawHttp(a, p, req_idl);
        defer a.free(resp_idl);
        try std.testing.expect(std.mem.startsWith(u8, resp_idl, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_idl, "\"woken\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_idl, "\"steered\":0") != null);

        for ([_][]const u8{ "alice", "bob" }) |wid| {
            const st_body = try std.fmt.allocPrint(a, "{{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{{\"name\":\"agent_status\",\"arguments\":{{\"worker_id\":\"{s}\",\"wait_ms\":3000}}}}}}", .{wid});
            defer a.free(st_body);
            const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
            defer a.free(req_st);
            const resp_st = try sendRawHttp(a, p, req_st);
            defer a.free(resp_st);
            try std.testing.expect(std.mem.indexOf(u8, resp_st, "http idlers check") != null);
        }
    }

    // 4. POST /board/clear enforces auth, rejects GET with 405, clears messages, and resets head to 0.
    {
        const req_401 = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_401);
        const r_401 = try sendRawHttp(a, p, req_401);
        defer a.free(r_401);
        try std.testing.expect(std.mem.startsWith(u8, r_401, "HTTP/1.1 401 "));

        const req_405 = try std.fmt.allocPrint(a, "GET /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\n\r\n", .{p});
        defer a.free(req_405);
        const r_405 = try sendRawHttp(a, p, req_405);
        defer a.free(r_405);
        try std.testing.expect(std.mem.startsWith(u8, r_405, "HTTP/1.1 405 "));

        const req_clr = try std.fmt.allocPrint(a, "POST /board/clear HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(req_clr);
        const r_clr = try sendRawHttp(a, p, req_clr);
        defer a.free(r_clr);
        try std.testing.expect(std.mem.startsWith(u8, r_clr, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"cleared\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"head\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_clr, "\"dropped\":4") != null);

        const req_msgs = try std.fmt.allocPrint(a, "GET /board/messages?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret\r\n\r\n", .{p});
        defer a.free(req_msgs);
        const r_msgs = try sendRawHttp(a, p, req_msgs);
        defer a.free(r_msgs);
        try std.testing.expect(std.mem.startsWith(u8, r_msgs, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"head\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_msgs, "\"messages\":[]") != null);
    }
}

test "mcp_http_server: POST /board/workers/abort enforces auth/origin/root/method gates and performs soft-abort + terminate" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Without `--mcp-root`, POST /board/workers/abort returns 403 Forbidden.
    {
        const srv_no_root = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = "abort-key",
        });
        defer srv_no_root.stopAndDeinit();
        const p0 = srv_no_root.port();

        const b0 = "{\"worker_id\":\"w1\"}";
        const r0 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b0.len, b0 });
        defer a.free(r0);
        const resp0 = try sendRawHttp(a, p0, r0);
        defer a.free(resp0);
        try std.testing.expect(std.mem.startsWith(u8, resp0, "HTTP/1.1 403 "));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "abort-key",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 2. Security & method & validation gates: 401, 403 Origin, 405 GET, 400 bad terminate, 404 unknown worker.
    {
        const body = "{\"worker_id\":\"ghost\"}";
        const r401 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "GET /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        const bad_t = "{\"worker_id\":\"ghost\",\"terminate\":\"yes\"}";
        const r400 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_t.len, bad_t });
        defer a.free(r400);
        const resp400 = try sendRawHttp(a, p, r400);
        defer a.free(resp400);
        try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));

        const r404 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 3. Spawn stalled worker, soft-abort via POST /board/workers/abort, then hard-terminate!
    {
        const sp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"staller\",\"prompt\":\"STALL_FOREVER\",\"model\":\"mock\"}}}";
        const r_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp.len, sp });
        defer a.free(r_sp);
        const resp_sp = try sendRawHttp(a, p, r_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        for (0..200) |_| {
            if (mock_sse.paused.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock_sse.paused.load(.acquire));

        const soft_b = "{\"worker_id\":\"staller\",\"terminate\":false}";
        const r_soft = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, soft_b.len, soft_b });
        defer a.free(r_soft);
        const resp_soft = try sendRawHttp(a, p, r_soft);
        defer a.free(resp_soft);
        try std.testing.expect(std.mem.startsWith(u8, resp_soft, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_soft, "\"terminated\":false") != null);

        const st = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"staller\",\"wait_ms\":2000}}}";
        const r_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st.len, st });
        defer a.free(r_st);
        const resp_st = try sendRawHttp(a, p, r_st);
        defer a.free(resp_st);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "\\\"state\\\":\\\"idle\\\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "\\\"aborted\\\":true") != null);

        const term_b = "{\"worker_id\":\"staller\",\"terminate\":true}";
        const r_term = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, term_b.len, term_b });
        defer a.free(r_term);
        const resp_term = try sendRawHttp(a, p, r_term);
        defer a.free(resp_term);
        try std.testing.expect(std.mem.startsWith(u8, resp_term, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_term, "\"terminated\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_term, "\"state\":\"exited\"") != null);

        // Soft-aborting an already-exited worker returns 409 Conflict (not 500 Internal Server Error).
        const r_409 = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer abort-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, soft_b.len, soft_b });
        defer a.free(r_409);
        const resp_409 = try sendRawHttp(a, p, r_409);
        defer a.free(resp_409);
        try std.testing.expect(std.mem.startsWith(u8, resp_409, "HTTP/1.1 409 "));
    }
}

test "mcp_http_server: GET /board/workers/<id>/log auth, 400/404/405 validation, name lookup, live snapshot, and log_path" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Seed workspace file for native `read_file` tool execution.
    {
        var f = try tmp.dir.createFile(io, "sample.txt", .{});
        defer f.close(io);
        var wbuf: [128]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll("const std = @import(\"std\");\n");
        try w.interface.flush();
    }

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);

    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "log-secret",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Security gates + 405 + 404 + 400 invalid category.
    {
        const r401 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "POST /board/workers/w1/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        const r400 = try std.fmt.allocPrint(a, "GET /board/workers/w1/log?category=bogus HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r400);
        const resp400 = try sendRawHttp(a, p, r400);
        defer a.free(resp400);
        try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));

        const r404 = try std.fmt.allocPrint(a, "GET /board/workers/no-such-worker/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 2. Spawn `logbot`, wait for idle, verify `/board/workers` has `log_path` and `/board/workers/logbot/log` returns categorized JSON!
    {
        const sp_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"logbot\",\"prompt\":\"RUN_LOG_TOOL\",\"model\":\"mock\"}}}";
        const req_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp_body.len, sp_body });
        defer a.free(req_sp);
        const resp_sp = try sendRawHttp(a, p, req_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        const st_body = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"logbot\",\"wait_ms\":3000}}}";
        const req_st = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, st_body.len, st_body });
        defer a.free(req_st);
        const resp_st = try sendRawHttp(a, p, req_st);
        defer a.free(resp_st);
        try std.testing.expect(std.mem.indexOf(u8, resp_st, "http-log-ready") != null);

        // `/board/workers` exposes `log_path`.
        const req_ws = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(req_ws);
        const resp_ws = try sendRawHttp(a, p, req_ws);
        defer a.free(resp_ws);
        try std.testing.expect(std.mem.startsWith(u8, resp_ws, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_ws, "\"log_path\":") != null);

        // Lookup by worker NAME with category filter `tool`.
        const req_tool = try std.fmt.allocPrint(a, "GET /board/workers/logbot/log?category=tool&since=0&limit=50 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer log-secret\r\n\r\n", .{p});
        defer a.free(req_tool);
        const resp_tool = try sendRawHttp(a, p, req_tool);
        defer a.free(resp_tool);
        try std.testing.expect(std.mem.startsWith(u8, resp_tool, "HTTP/1.1 200 "));
        const sep = std.mem.indexOf(u8, resp_tool, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, resp_tool[sep + 4 ..], .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("w1", obj.get("worker_id").?.string);
        try std.testing.expectEqualStrings("logbot", obj.get("name").?.string);
        try std.testing.expectEqualStrings("idle", obj.get("state").?.string);
        try std.testing.expect(obj.get("log_path") != null);
        try std.testing.expect(obj.get("live") != null);
        const entries = obj.get("entries").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), entries.len);
        try std.testing.expectEqualStrings("tool_start", entries[0].object.get("kind").?.string);
        try std.testing.expectEqualStrings("sample.txt", entries[0].object.get("summary").?.string);
        try std.testing.expectEqualStrings("tool_end", entries[1].object.get("kind").?.string);
    }
}

test "mcp_http_server: POST /board/workers/max-turns enforces auth/origin/root/method/bounds and updates live budget" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Without `--mcp-root`, POST /board/workers/max-turns returns 403 Forbidden.
    {
        const srv_no_root = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = "mt-key",
        });
        defer srv_no_root.stopAndDeinit();
        const p0 = srv_no_root.port();

        const b0 = "{\"worker\":\"w1\",\"delta\":32}";
        const r0 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b0.len, b0 });
        defer a.free(r0);
        const resp0 = try sendRawHttp(a, p0, r0);
        defer a.free(resp0);
        try std.testing.expect(std.mem.startsWith(u8, resp0, "HTTP/1.1 403 "));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var mock_sse: TestMockSushiSse = .{};
    try mock_sse.start();
    defer mock_sse.shutdown();
    const sushi_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_sse.port});
    defer a.free(sushi_url);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = sushi_url,
        .auth_key = "mt-key",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 2. Security, method, validation & 404 checks.
    {
        const body = "{\"worker\":\"ghost\",\"delta\":32}";
        const r401 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r405 = try std.fmt.allocPrint(a, "GET /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\n\r\n", .{p});
        defer a.free(r405);
        const resp405 = try sendRawHttp(a, p, r405);
        defer a.free(resp405);
        try std.testing.expect(std.mem.startsWith(u8, resp405, "HTTP/1.1 405 "));

        for ([_][]const u8{
            "not-json",
            "{\"worker\":\"ghost\"}",
            "{\"worker\":\"ghost\",\"delta\":0}",
            "{\"worker\":\"ghost\",\"delta\":513}",
            "{\"worker\":\"ghost\",\"max_turns\":0}",
            "{\"worker\":\"ghost\",\"max_turns\":513}",
            "{\"worker\":\"ghost\",\"delta\":16,\"max_turns\":64}",
            "{\"worker\":\"ghost\",\"delta\":16,\"resume\":\"yes\"}",
        }) |bad| {
            const r400 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad.len, bad });
            defer a.free(r400);
            const resp400 = try sendRawHttp(a, p, r400);
            defer a.free(resp400);
            try std.testing.expect(std.mem.startsWith(u8, resp400, "HTTP/1.1 400 "));
        }

        const r404 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(r404);
        const resp404 = try sendRawHttp(a, p, r404);
        defer a.free(resp404);
        try std.testing.expect(std.mem.startsWith(u8, resp404, "HTTP/1.1 404 "));
    }

    // 3. Spawn worker, top-up live while running, then terminate and verify 409 Conflict.
    {
        const sp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"topper\",\"prompt\":\"STALL_FOREVER\",\"model\":\"mock\",\"max_turns\":16}}}";
        const r_sp = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, sp.len, sp });
        defer a.free(r_sp);
        const resp_sp = try sendRawHttp(a, p, r_sp);
        defer a.free(resp_sp);
        try std.testing.expect(std.mem.startsWith(u8, resp_sp, "HTTP/1.1 200 "));

        for (0..200) |_| {
            if (mock_sse.paused.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock_sse.paused.load(.acquire));

        const up_b = "{\"worker\":\"topper\",\"delta\":32}";
        const r_up = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, up_b.len, up_b });
        defer a.free(r_up);
        const resp_up = try sendRawHttp(a, p, r_up);
        defer a.free(resp_up);
        try std.testing.expect(std.mem.startsWith(u8, resp_up, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"turn_budget\":48") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"max_turns\":48") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_up, "\"resumed\":false") != null);

        // Terminate, then verify 409 Conflict on exited worker.
        const term_b = "{\"worker_id\":\"topper\",\"terminate\":true}";
        const r_term = try std.fmt.allocPrint(a, "POST /board/workers/abort HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, term_b.len, term_b });
        defer a.free(r_term);
        const resp_term = try sendRawHttp(a, p, r_term);
        defer a.free(resp_term);
        try std.testing.expect(std.mem.startsWith(u8, resp_term, "HTTP/1.1 200 "));

        const r_409 = try std.fmt.allocPrint(a, "POST /board/workers/max-turns HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer mt-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, up_b.len, up_b });
        defer a.free(r_409);
        const resp_409 = try sendRawHttp(a, p, r_409);
        defer a.free(resp_409);
        try std.testing.expect(std.mem.startsWith(u8, resp_409, "HTTP/1.1 409 "));
    }
}

test "mcp_http_server: ST-1 separates inbound admin/auth key from upstream api key across all 4 key combinations" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Empty strings normalize to null so an empty --admin-key never shadows --api-key.
    {
        const k = resolveServeKeys("INFER_KEY", "");
        try std.testing.expectEqualStrings("INFER_KEY", k.auth_key.?);
        try std.testing.expectEqualStrings("INFER_KEY", k.upstream_api_key.?);
        const k2 = resolveServeKeys("", "ADMIN_KEY");
        try std.testing.expectEqualStrings("ADMIN_KEY", k2.auth_key.?);
        try std.testing.expect(k2.upstream_api_key == null);
    }

    const Case = struct {
        api_key: ?[]const u8,
        admin_key: ?[]const u8,
        expect_no_auth: []const u8,
        expect_infer_auth: []const u8,
        expect_admin_auth: []const u8,
        expect_upstream: ?[]const u8,
    };
    const cases = [_]Case{
        // 1. Neither --api-key nor --admin-key: open loopback, no upstream key.
        .{
            .api_key = null,
            .admin_key = null,
            .expect_no_auth = "HTTP/1.1 200 ",
            .expect_infer_auth = "HTTP/1.1 200 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = null,
        },
        // 2. --api-key only: inbound requires INFER_KEY, upstream receives INFER_KEY.
        .{
            .api_key = "INFER_KEY",
            .admin_key = null,
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 200 ",
            .expect_admin_auth = "HTTP/1.1 401 ",
            .expect_upstream = "INFER_KEY",
        },
        // 3. --admin-key only: inbound requires ADMIN_KEY (no bypass!), upstream stays null (never leaks ADMIN_KEY).
        .{
            .api_key = null,
            .admin_key = "ADMIN_KEY",
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 401 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = null,
        },
        // 4. Split --api-key + --admin-key: inbound rejects INFER_KEY (401) and accepts ADMIN_KEY (200);
        //    upstream ServerCtx/WorkerPool receives only INFER_KEY (never ADMIN_KEY).
        .{
            .api_key = "INFER_KEY",
            .admin_key = "ADMIN_KEY",
            .expect_no_auth = "HTTP/1.1 401 ",
            .expect_infer_auth = "HTTP/1.1 401 ",
            .expect_admin_auth = "HTTP/1.1 200 ",
            .expect_upstream = "INFER_KEY",
        },
    };

    const ping_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}";
    for (cases) |c| {
        const keys = resolveServeKeys(c.api_key, c.admin_key);
        const srv = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = keys.auth_key,
            .upstream_api_key = keys.upstream_api_key,
        });
        defer srv.stopAndDeinit();
        const p = srv.port();

        // Verify ServerCtx & WorkerPool received only upstream_api_key (never ADMIN_KEY).
        if (c.expect_upstream) |exp| {
            try std.testing.expectEqualStrings(exp, srv.ctx.api_key.?);
            try std.testing.expectEqualStrings(exp, srv.ctx.pool.api_key.?);
        } else {
            try std.testing.expect(srv.ctx.api_key == null);
            try std.testing.expect(srv.ctx.pool.api_key == null);
        }

        const Probe = struct { hdr: []const u8, expect: []const u8 };
        const dup_auth_expect: []const u8 = if (keys.auth_key != null) "HTTP/1.1 401 " else "HTTP/1.1 200 ";
        const probes = [_]Probe{
            .{ .hdr = "", .expect = c.expect_no_auth },
            .{ .hdr = "Authorization: Bearer INFER_KEY\r\n", .expect = c.expect_infer_auth },
            .{ .hdr = "Authorization: Bearer ADMIN_KEY\r\n", .expect = c.expect_admin_auth },
            .{ .hdr = "Authorization: Bearer ADMIN_KEY\r\nAuthorization: Bearer ADMIN_KEY\r\n", .expect = dup_auth_expect },
        };
        for (probes) |pr| {
            // Check POST /mcp
            const req_mcp = try std.fmt.allocPrint(
                a,
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n{s}Content-Length: {d}\r\n\r\n{s}",
                .{ p, pr.hdr, ping_body.len, ping_body },
            );
            defer a.free(req_mcp);
            const resp_mcp = try sendRawHttp(a, p, req_mcp);
            defer a.free(resp_mcp);
            try std.testing.expect(std.mem.startsWith(u8, resp_mcp, pr.expect));

            // Check GET /board/messages
            const req_board = try std.fmt.allocPrint(
                a,
                "GET /board/messages HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n{s}\r\n",
                .{ p, pr.hdr },
            );
            defer a.free(req_board);
            const resp_board = try sendRawHttp(a, p, req_board);
            defer a.free(resp_board);
            try std.testing.expect(std.mem.startsWith(u8, resp_board, pr.expect));
        }
    }
}

test "mcp_http_server: 1.10 fleet endpoints (namer/suggest, spawn, enriched workers, compact, pause/resume, abort-all, delete, legacy_tools)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "pkg", .default_dir);
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Loopback mock Sushi chat server that finishes each turn cleanly.
    const lfd_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(lfd_raw >= 0);
    const lfd: posix.socket_t = @intCast(lfd_raw);
    defer _ = std.c.close(lfd);
    const one: c_int = 1;
    _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var baddr: posix.sockaddr.in = .{ .family = posix.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(lfd, @ptrCast(&baddr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(lfd, 16));
    var bound: posix.sockaddr.in = undefined;
    var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(lfd, @ptrCast(&bound), &blen));
    const mock_port = std.mem.bigToNative(u16, bound.port);

    const MockChat = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                var pfd = [_]posix.pollfd{.{ .fd = self.lfd, .events = posix.POLL.IN, .revents = 0 }};
                if (std.c.poll(&pfd, 1, 20) <= 0) continue;
                const cfd_raw = std.c.accept(self.lfd, null, null);
                if (cfd_raw < 0) continue;
                const cfd: posix.socket_t = @intCast(cfd_raw);
                defer _ = std.c.close(cfd);
                var buf: [8192]u8 = undefined;
                _ = std.c.read(cfd, &buf, buf.len);
                const sse =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" ++
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":20}}\n\n" ++
                    "data: [DONE]\n\n";
                var hdr_buf: [256]u8 = undefined;
                const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{sse.len}) catch continue;
                writeAllSock(cfd, hdr);
                writeAllSock(cfd, sse);
            }
        }
    };
    var mock = MockChat{ .lfd = lfd };
    const mock_t = try std.Thread.spawn(.{}, MockChat.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        mock_t.join();
    }
    const mock_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_port});
    defer a.free(mock_url);

    // Mock server hooks toggling loaded model availability & fast_model status.
    const HookState = struct {
        has_loaded: std.atomic.Value(bool) = .init(false),
        fn fastStatus(_: ?*anyopaque, cfg_buf: []u8, act_buf: []u8) fast_model.FastModelResolution {
            const c = "Fast-Mini-4bpw";
            @memcpy(cfg_buf[0..c.len], c);
            @memcpy(act_buf[0..c.len], c);
            return .{ .configured = cfg_buf[0..c.len], .active = act_buf[0..c.len], .mode = .explicit_loaded };
        }
        fn resolveLoaded(raw_ctx: ?*anyopaque, req_id: ?[]const u8, out_buf: []u8) sut.LoadedModelQuery {
            const st: *@This() = @ptrCast(@alignCast(raw_ctx.?));
            if (!st.has_loaded.load(.acquire)) {
                return if (req_id != null) .model_not_loaded else .no_model_loaded;
            }
            const loaded_id = "Primary-Loaded-4bpw";
            if (req_id) |r| {
                if (!std.mem.eql(u8, r, loaded_id)) return .model_not_loaded;
            }
            @memcpy(out_buf[0..loaded_id.len], loaded_id);
            return .{ .ok = .{ .id = out_buf[0..loaded_id.len], .max_context_tokens = 65_536 } };
        }
        fn defaults(_: ?*anyopaque) sut.BoardSpawnDefaults {
            return .{ .compact_threshold_pct = 88, .max_turns = 48, .access_mode = .read_only };
        }
    };
    var hstate = HookState{};

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = mock_url,
        .auth_key = "fleet-key",
        .mcp_root = root_real,
        .server_hooks = .{
            .ctx = &hstate,
            .fast_model_status = sut.ServerHooks.wrapFastModelStatus(HookState.fastStatus),
            .resolve_loaded_model = sut.ServerHooks.wrapResolveLoadedModel(HookState.resolveLoaded),
            .board_defaults = sut.ServerHooks.wrapBoardDefaults(HookState.defaults),
        },
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 1. Default tools/list with mcp_root exposes EXACTLY the 2 lean tools: `board` and `fleet`.
    {
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        const sep = std.mem.indexOf(u8, resp, "\r\n\r\n").?;
        var parsed = try std.json.parseFromSlice(std.json.Value, a, resp[sep + 4 ..], .{});
        defer parsed.deinit();
        const tools = parsed.value.object.get("result").?.object.get("tools").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), tools.len);
        try std.testing.expectEqualStrings("board", tools[0].object.get("name").?.string);
        try std.testing.expectEqualStrings("fleet", tools[1].object.get("name").?.string);
    }

    // 2. GET /board/namer/suggest: enforces auth/origin/method and is non-consuming.
    var suggested_owned: []u8 = undefined;
    {
        const r401 = try std.fmt.allocPrint(a, "GET /board/namer/suggest HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{p});
        defer a.free(r401);
        const resp401 = try sendRawHttp(a, p, r401);
        defer a.free(resp401);
        try std.testing.expect(std.mem.startsWith(u8, resp401, "HTTP/1.1 401 "));

        const r403 = try std.fmt.allocPrint(a, "GET /board/namer/suggest HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(r403);
        const resp403 = try sendRawHttp(a, p, r403);
        defer a.free(resp403);
        try std.testing.expect(std.mem.startsWith(u8, resp403, "HTTP/1.1 403 "));

        const r200 = try std.fmt.allocPrint(a, "GET /board/namer/suggest HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(r200);
        const resp1 = try sendRawHttp(a, p, r200);
        defer a.free(resp1);
        const resp2 = try sendRawHttp(a, p, r200);
        defer a.free(resp2);
        try std.testing.expect(std.mem.startsWith(u8, resp1, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.startsWith(u8, resp2, "HTTP/1.1 200 "));
        const b1 = resp1[std.mem.indexOf(u8, resp1, "\r\n\r\n").? + 4 ..];
        const b2 = resp2[std.mem.indexOf(u8, resp2, "\r\n\r\n").? + 4 ..];
        var p1 = try std.json.parseFromSlice(std.json.Value, a, b1, .{});
        defer p1.deinit();
        var p2 = try std.json.parseFromSlice(std.json.Value, a, b2, .{});
        defer p2.deinit();
        const n1 = p1.value.object.get("name").?.string;
        const n2 = p2.value.object.get("name").?.string;
        try std.testing.expect(std.mem.endsWith(u8, n1, "-1"));
        try std.testing.expect(std.mem.endsWith(u8, n2, "-1"));
        suggested_owned = try a.dupe(u8, n2);
    }
    defer a.free(suggested_owned);

    // 3. POST /board/workers/spawn: 409 when 0 models loaded, 409 when requested model unloaded, 400 on bad params!
    {
        const b_no_model = "{\"prompt\":\"audit codebase\"}";
        const req = try std.fmt.allocPrint(a, "POST /board/workers/spawn HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, b_no_model.len, b_no_model });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 409 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "no_model_loaded") != null);
    }
    hstate.has_loaded.store(true, .release);
    {
        const b_unloaded = "{\"prompt\":\"audit\",\"model\":\"Other-Unloaded\"}";
        const req = try std.fmt.allocPrint(a, "POST /board/workers/spawn HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, b_unloaded.len, b_unloaded });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 409 "));
        try std.testing.expect(std.mem.indexOf(u8, resp, "model_not_loaded") != null);
    }
    for ([_][]const u8{
        "{\"prompt\":\"x\",\"access\":\"read_only\",\"worktree\":true}",
        "{\"prompt\":\"x\",\"cwd\":\"../outside\"}",
        "{\"prompt\":\"x\",\"max_turns\":0}",
        "{\"prompt\":\"x\",\"max_turns\":257}",
        "{\"prompt\":\"x\",\"compact_threshold_pct\":49}",
        "{\"prompt\":\"x\",\"compact_threshold_pct\":99}",
    }) |bad_body| {
        const req = try std.fmt.allocPrint(a, "POST /board/workers/spawn HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bad_body.len, bad_body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 "));
    }

    // 4. Valid spawn uses loaded default model + server.board defaults + posts initial brief to board as @<name>!
    {
        const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"check pkg\",\"name\":\"{s}\",\"cwd\":\"pkg\"}}", .{suggested_owned});
        defer a.free(body);
        const req = try std.fmt.allocPrint(a, "POST /board/workers/spawn HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        const jb = resp[std.mem.indexOf(u8, resp, "\r\n\r\n").? + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, jb, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(suggested_owned, parsed.value.object.get("name").?.string);
        try std.testing.expectEqualStrings("Primary-Loaded-4bpw", parsed.value.object.get("model").?.string);
        try std.testing.expectEqualStrings("read_only", parsed.value.object.get("access_mode").?.string);
        try std.testing.expectEqualStrings("pkg", parsed.value.object.get("cwd_rel").?.string);
        try std.testing.expectEqual(@as(i64, 65_536), parsed.value.object.get("max_context_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 88), parsed.value.object.get("compact_threshold_pct").?.integer);
    }

    // Wait for worker turn to finish, then verify board message was posted as `@<name> check pkg`.
    {
        const st = try srv.ctx.pool.status(suggested_owned, 3000, 10, null);
        defer a.free(st);
        const r_msgs = try std.fmt.allocPrint(a, "GET /board/messages?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(r_msgs);
        const resp_m = try sendRawHttp(a, p, r_msgs);
        defer a.free(resp_m);
        try std.testing.expect(std.mem.indexOf(u8, resp_m, suggested_owned) != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_m, "check pkg") != null);
        // Because the brief was posted BEFORE `launch()`, worker's initial board cursor already includes it!
        const w_spawned = srv.ctx.pool.findWorker(suggested_owned) orelse return error.TestUnexpectedResult;
        defer w_spawned.release();
        try std.testing.expect(w_spawned.native.?.last_seen_board_seq >= 1);
    }

    // 5. GET /board/workers returns enriched top-level `fast_model` + `workspace_root` + enriched per-worker telemetry!
    {
        const req = try std.fmt.allocPrint(a, "GET /board/workers HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(req);
        const resp = try sendRawHttp(a, p, req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 "));
        const jb = resp[std.mem.indexOf(u8, resp, "\r\n\r\n").? + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, jb, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings(root_real, obj.get("workspace_root").?.string);
        const fm = obj.get("fast_model").?.object;
        try std.testing.expectEqualStrings("Fast-Mini-4bpw", fm.get("configured").?.string);
        try std.testing.expectEqualStrings("Fast-Mini-4bpw", fm.get("active").?.string);
        try std.testing.expectEqualStrings("explicit_loaded", fm.get("mode").?.string);
        const w0 = obj.get("workers").?.array.items[0].object;
        try std.testing.expectEqualStrings("Primary-Loaded-4bpw", w0.get("model").?.string);
        try std.testing.expectEqualStrings("read_only", w0.get("access_mode").?.string);
        try std.testing.expectEqualStrings("pkg", w0.get("cwd_rel").?.string);
        try std.testing.expectEqual(@as(i64, 65_536), w0.get("max_context_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 88), w0.get("compact_threshold_pct").?.integer);
        try std.testing.expect(w0.get("ctx_pct") != null);
        try std.testing.expect(w0.get("compactions") != null);
        try std.testing.expect(w0.get("compacting") != null);
        try std.testing.expect(w0.get("stall_sec") != null);
    }

    // 6. Pause, compact, delete-refused-while-paused (409), resume (via /pause resume:true), abort-all, delete ended!
    {
        const bp = try std.fmt.allocPrint(a, "{{\"worker_id\":\"{s}\"}}", .{suggested_owned});
        defer a.free(bp);
        const r_pause = try std.fmt.allocPrint(a, "POST /board/workers/pause HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bp.len, bp });
        defer a.free(r_pause);
        const resp_p = try sendRawHttp(a, p, r_pause);
        defer a.free(resp_p);
        try std.testing.expect(std.mem.startsWith(u8, resp_p, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_p, "\"paused\":true") != null);

        const r_compact = try std.fmt.allocPrint(a, "POST /board/workers/compact HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bp.len, bp });
        defer a.free(r_compact);
        const resp_c = try sendRawHttp(a, p, r_compact);
        defer a.free(resp_c);
        try std.testing.expect(std.mem.startsWith(u8, resp_c, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_c, "\"queued\":true") != null);

        // Delete refuses paused worker with 409 Conflict!
        const r_del_active = try std.fmt.allocPrint(a, "POST /board/workers/delete HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bp.len, bp });
        defer a.free(r_del_active);
        const resp_da = try sendRawHttp(a, p, r_del_active);
        defer a.free(resp_da);
        try std.testing.expect(std.mem.startsWith(u8, resp_da, "HTTP/1.1 409 "));

        // Ergonomic resume via POST /board/workers/pause with resume:true
        const bres = try std.fmt.allocPrint(a, "{{\"worker_id\":\"{s}\",\"resume\":true}}", .{suggested_owned});
        defer a.free(bres);
        const r_res = try std.fmt.allocPrint(a, "POST /board/workers/pause HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bres.len, bres });
        defer a.free(r_res);
        const resp_res = try sendRawHttp(a, p, r_res);
        defer a.free(resp_res);
        try std.testing.expect(std.mem.startsWith(u8, resp_res, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_res, "\"resumed\":true") != null);

        // Dedicated POST /board/workers/resume endpoint: 409 when not paused, 200 after pause, 401/403/405 gated!
        const st_wait = try srv.ctx.pool.status(suggested_owned, 3000, 10, null);
        defer a.free(st_wait);
        const r_res_409 = try std.fmt.allocPrint(a, "POST /board/workers/resume HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bp.len, bp });
        defer a.free(r_res_409);
        const resp_r409 = try sendRawHttp(a, p, r_res_409);
        defer a.free(resp_r409);
        try std.testing.expect(std.mem.startsWith(u8, resp_r409, "HTTP/1.1 409 "));

        const resp_p2 = try sendRawHttp(a, p, r_pause);
        defer a.free(resp_p2);
        try std.testing.expect(std.mem.startsWith(u8, resp_p2, "HTTP/1.1 200 "));

        const resp_r200 = try sendRawHttp(a, p, r_res_409);
        defer a.free(resp_r200);
        try std.testing.expect(std.mem.startsWith(u8, resp_r200, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_r200, "\"resumed\":true") != null);

        const r_res_401 = try std.fmt.allocPrint(a, "POST /board/workers/resume HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, bp.len, bp });
        defer a.free(r_res_401);
        const resp_r401 = try sendRawHttp(a, p, r_res_401);
        defer a.free(resp_r401);
        try std.testing.expect(std.mem.startsWith(u8, resp_r401, "HTTP/1.1 401 "));

        const r_res_405 = try std.fmt.allocPrint(a, "GET /board/workers/resume HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(r_res_405);
        const resp_r405 = try sendRawHttp(a, p, r_res_405);
        defer a.free(resp_r405);
        try std.testing.expect(std.mem.startsWith(u8, resp_r405, "HTTP/1.1 405 "));

        // Emergency stop all via POST /board/workers/abort-all
        const r_ab = try std.fmt.allocPrint(a, "POST /board/workers/abort-all HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: 0\r\n\r\n", .{p});
        defer a.free(r_ab);
        const resp_ab = try sendRawHttp(a, p, r_ab);
        defer a.free(resp_ab);
        try std.testing.expect(std.mem.startsWith(u8, resp_ab, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_ab, "\"aborted\":1") != null);

        // Bulk delete ended workers while keeping board messages intact!
        const b_end = "{\"target\":\"ended\"}";
        const r_del = try std.fmt.allocPrint(a, "POST /board/workers/delete HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\nContent-Length: {d}\r\n\r\n{s}", .{ p, b_end.len, b_end });
        defer a.free(r_del);
        const resp_del = try sendRawHttp(a, p, r_del);
        defer a.free(resp_del);
        try std.testing.expect(std.mem.startsWith(u8, resp_del, "HTTP/1.1 200 "));
        try std.testing.expect(std.mem.indexOf(u8, resp_del, "\"deleted\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp_del, "\"remaining\":0") != null);

        // Board messages are still intact after deleting workers!
        const r_msgs2 = try std.fmt.allocPrint(a, "GET /board/messages?since=0 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer fleet-key\r\n\r\n", .{p});
        defer a.free(r_msgs2);
        const resp_m2 = try sendRawHttp(a, p, r_msgs2);
        defer a.free(resp_m2);
        try std.testing.expect(std.mem.indexOf(u8, resp_m2, "check pkg") != null);
    }

    // 7. legacy_tools=true advertises legacy tools in tools/list.
    {
        const leg_srv = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = mock_url,
            .mcp_root = null,
            .legacy_tools = true,
        });
        defer leg_srv.stopAndDeinit();
        const body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}";
        const req = try std.fmt.allocPrint(a, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ leg_srv.port(), body.len, body });
        defer a.free(req);
        const resp = try sendRawHttp(a, leg_srv.port(), req);
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"board_post\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"list_models\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"agent_spawn\"") == null);
    }
}

test "mcp/http_server: stopAndDeinit cancels in-flight POST /board/workers/spawn probing a stalled upstream immediately" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Blackhole upstream server that accepts `/v1/models` and never writes a response.
    const lfd_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(lfd_raw >= 0);
    const lfd: posix.socket_t = @intCast(lfd_raw);
    defer _ = std.c.close(lfd);
    const one: c_int = 1;
    _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var laddr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(lfd, @ptrCast(&laddr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(lfd, 8));
    var bound: posix.sockaddr.in = undefined;
    var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(lfd, @ptrCast(&bound), &blen));
    const bh_port = std.mem.bigToNative(u16, bound.port);

    const Blackhole = struct {
        lfd: posix.socket_t,
        accepted: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),
        io: std.Io,
        fn run(self: *@This()) void {
            while (!self.release.load(.acquire)) {
                var fds = [_]posix.pollfd{.{ .fd = self.lfd, .events = posix.POLL.IN, .revents = 0 }};
                const rc = std.c.poll(&fds, fds.len, 20);
                if (rc <= 0) continue;
                if ((fds[0].revents & posix.POLL.IN) == 0) continue;
                const cfd_raw = std.c.accept(self.lfd, null, null);
                if (cfd_raw < 0) return;
                const cfd: posix.socket_t = @intCast(cfd_raw);
                defer _ = std.c.close(cfd);
                self.accepted.store(true, .release);
                while (!self.release.load(.acquire)) {
                    std.Io.sleep(self.io, .fromMilliseconds(10), .real) catch {};
                }
                return;
            }
        }
    };
    var bh: Blackhole = .{ .lfd = lfd, .io = io };
    const bh_th = try std.Thread.spawn(.{}, Blackhole.run, .{&bh});
    defer {
        bh.release.store(true, .release);
        bh_th.join();
    }

    const bh_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{bh_port});
    defer a.free(bh_url);
    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = bh_url,
        .mcp_root = root_real,
    });
    var stopped = false;
    defer if (!stopped) srv.stopAndDeinit();

    const Client = struct {
        a: std.mem.Allocator,
        port: u16,
        resp: ?[]u8 = null,
        fn run(c: *@This()) void {
            const body = "{\"prompt\":\"hang test\"}";
            const req = std.fmt.allocPrint(c.a, "POST /board/workers/spawn HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ c.port, body.len, body }) catch return;
            defer c.a.free(req);
            c.resp = sendRawHttp(c.a, c.port, req) catch null;
        }
    };
    var cl: Client = .{ .a = a, .port = srv.port() };
    const cl_th = try std.Thread.spawn(.{}, Client.run, .{&cl});
    var cl_joined = false;
    defer {
        if (!cl_joined) cl_th.join();
        if (cl.resp) |resp| a.free(resp);
    }

    // Wait until the spawn handler's `/v1/models` probe actually hits the stalled blackhole upstream.
    var waits: usize = 0;
    while (!bh.accepted.load(.acquire) and waits < 500) : (waits += 1) {
        std.Io.sleep(io, .fromMilliseconds(5), .real) catch {};
    }
    try std.testing.expect(bh.accepted.load(.acquire));

    const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    srv.stopAndDeinit();
    stopped = true;
    const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
    // Must cancel the in-flight `/v1/models` probe immediately (< 1000ms), never wait out the 3000ms recv timeout.
    try std.testing.expect(elapsed_ms < 1000);

    cl_th.join();
    cl_joined = true;
    if (cl.resp) |resp| {
        try std.testing.expect(std.mem.indexOf(u8, resp, "503 Service Unavailable") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "no_model_loaded") == null);
    }
}

test "mcp/http_server: external register/heartbeat/merged workers/log/pause/abort/delete over HTTP" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    const post = struct {
        fn call(alloc: std.mem.Allocator, port_num: u16, method: []const u8, path: []const u8, body: []const u8) ![]u8 {
            const req = if (body.len == 0 and std.mem.eql(u8, method, "DELETE"))
                try std.fmt.allocPrint(alloc, "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{ method, path, port_num })
            else
                try std.fmt.allocPrint(alloc, "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ method, path, port_num, body.len, body });
            defer alloc.free(req);
            return sendRawHttp(alloc, port_num, req);
        }
    }.call;

    // Register, duplicate rejection.
    {
        const resp = try post(a, p, "POST", "/board/workers/external/register", "{\"name\":\"ext-http\",\"model\":\"demo/ext-1\",\"access_mode\":\"full_access\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "200 OK") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"flavor\":\"external\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"worker_id\":\"ext-1\"") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/external/register", "{\"name\":\"ext-http\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "409 Conflict") != null);
    }
    // Heartbeat with telemetry + log entries.
    {
        const resp = try post(a, p, "POST", "/board/workers/external/ext-1/heartbeat", "{\"state\":\"running\",\"turns\":2,\"tool_calls\":3,\"prompt_tokens\":900,\"context_tokens\":4000,\"max_context_tokens\":16000,\"thinking_text\":\"working\",\"logs\":[{\"turn\":1,\"category\":\"thinking\",\"kind\":\"thinking\",\"text\":\"step one\"}]}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "200 OK") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"commands\":[]") != null);
    }
    // Merged into GET /board/workers with native row shape.
    {
        const resp = try post(a, p, "GET", "/board/workers", "");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"name\":\"ext-http\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"flavor\":\"external\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"ctx_pct\":25") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"turn_budget\":96") != null);
    }
    // Log drawer endpoint.
    {
        const resp = try post(a, p, "GET", "/board/workers/ext-1/log", "");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "200 OK") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"flavor\":\"external\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "step one") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"thinking_text\"") != null);
    }
    // Unknown ext id log -> 404; unknown heartbeat -> 404.
    {
        const resp = try post(a, p, "GET", "/board/workers/ext-999/log", "");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "404 Not Found") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/external/ext-999/heartbeat", "{}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "404 Not Found") != null);
    }
    // Pause (queued) then heartbeat drains it; resume same way.
    {
        const resp = try post(a, p, "POST", "/board/workers/pause", "{\"worker_id\":\"ext-1\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"command\":\"pause\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"state\":\"paused\"") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/external/ext-1/heartbeat", "{\"state\":\"paused\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"command\":\"pause\"") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/resume", "{\"worker_id\":\"ext-1\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"command\":\"resume\"") != null);
    }
    // Delete refuses live worker; abort queues exit; then delete succeeds.
    {
        const resp = try post(a, p, "POST", "/board/workers/delete", "{\"worker_id\":\"ext-1\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "409 Conflict") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/abort", "{\"worker_id\":\"ext-1\",\"terminate\":true}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"command\":\"abort\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"state\":\"exited\"") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/external/ext-1/heartbeat", "{}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"command\":\"abort\"") != null);
    }
    {
        const resp = try post(a, p, "POST", "/board/workers/delete", "{\"worker_id\":\"ext-1\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"deleted\":1") != null);
    }
    // DELETE route (unregister + drop) on a fresh worker.
    {
        const resp = try post(a, p, "POST", "/board/workers/external/register", "{\"name\":\"ext-del\"}");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"worker_id\":\"ext-2\"") != null);
    }
    {
        const resp = try post(a, p, "DELETE", "/board/workers/external/ext-2", "");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "200 OK") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"deleted\":1") != null);
    }
    {
        const resp = try post(a, p, "GET", "/board/workers/ext-2/log", "");
        defer a.free(resp);
        try std.testing.expect(std.mem.indexOf(u8, resp, "404 Not Found") != null);
    }
}

test "mcp http_server: GET and POST /board/workers/external/log return 405 (use DELETE)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .mcp_root = root,
    });
    defer srv.stopAndDeinit();

    const registered = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"external\"}");
    defer registered.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), registered.status_code);

    for ([_][]const u8{ "GET", "POST" }) |method| {
        const req = try std.fmt.allocPrint(a, "{s} /board/workers/external/log HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 0\r\n\r\n", .{ method, srv.port() });
        defer a.free(req);
        const resp = try sendRawHttp(a, srv.port(), req);
        defer a.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 405 Method Not Allowed\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "use DELETE") != null);
    }
}

test "mcp/http_server: external path extractors" {
    try std.testing.expectEqualStrings("ext-7", sut.extractExternalWorkerId("/board/workers/external/ext-7").?);
    try std.testing.expectEqualStrings("ext-7", sut.extractExternalHeartbeatId("/board/workers/external/ext-7/heartbeat").?);
    try std.testing.expect(sut.extractExternalHeartbeatId("/board/workers/external/register") == null);
    try std.testing.expect(sut.extractExternalWorkerId("/board/workers/external/register") != null); // id == "register" (guarded by route order)
    try std.testing.expect(sut.extractExternalWorkerId("/board/workers/external/") == null);
    try std.testing.expect(sut.extractExternalWorkerId("/board/workers/external/a/b") == null);
}

test "mcp/http_server: external handlers isolate response allocator, enforce auth/405/root, support abort-all & max-turns" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Without `--mcp-root`, external register/heartbeat/delete all fail with 403 Forbidden.
    {
        const srv_no_root = try HttpMcpServer.start(a, io, .{
            .listen_port = 0,
            .sushi_url = "http://127.0.0.1:1",
            .auth_key = "ext-secret",
        });
        defer srv_no_root.stopAndDeinit();
        const p0 = srv_no_root.port();
        const b = "{\"name\":\"ext-blocked\"}";
        const r_no_auth = try std.fmt.allocPrint(a, "POST /board/workers/external/register HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b.len, b });
        defer a.free(r_no_auth);
        const resp_401 = try sendRawHttp(a, p0, r_no_auth);
        defer a.free(resp_401);
        try std.testing.expect(std.mem.startsWith(u8, resp_401, "HTTP/1.1 401 "));

        const r_no_root = try std.fmt.allocPrint(a, "POST /board/workers/external/register HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer ext-secret\r\nContent-Length: {d}\r\n\r\n{s}", .{ p0, b.len, b });
        defer a.free(r_no_root);
        const resp_403 = try sendRawHttp(a, p0, r_no_root);
        defer a.free(resp_403);
        try std.testing.expect(std.mem.startsWith(u8, resp_403, "HTTP/1.1 403 "));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .auth_key = "ext-secret",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();
    const p = srv.port();

    // 2. Method & Origin gates on external routes: POST /board/workers/external/<id> must return 405 (never fall through to /mcp).
    {
        const bad_post = try std.fmt.allocPrint(a, "POST /board/workers/external/ext-1 HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer ext-secret\r\nContent-Length: 2\r\n\r\n{{}}", .{p});
        defer a.free(bad_post);
        const r_405_post = try sendRawHttp(a, p, bad_post);
        defer a.free(r_405_post);
        try std.testing.expect(std.mem.startsWith(u8, r_405_post, "HTTP/1.1 405 "));

        const bad_del_hb = try std.fmt.allocPrint(a, "DELETE /board/workers/external/ext-1/heartbeat HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer ext-secret\r\n\r\n", .{p});
        defer a.free(bad_del_hb);
        const r_405_hb = try sendRawHttp(a, p, bad_del_hb);
        defer a.free(r_405_hb);
        try std.testing.expect(std.mem.startsWith(u8, r_405_hb, "HTTP/1.1 405 "));

        const bad_origin = try std.fmt.allocPrint(a, "POST /board/workers/external/register HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer ext-secret\r\nContent-Length: 18\r\n\r\n{{\"name\":\"ext-bad\"}}", .{p});
        defer a.free(bad_origin);
        const r_403_orig = try sendRawHttp(a, p, bad_origin);
        defer a.free(r_403_orig);
        try std.testing.expect(std.mem.startsWith(u8, r_403_orig, "HTTP/1.1 403 "));
    }

    // 3. Distinct request allocator test: every direct handler invoked by `server.zig` must allocate its
    //    `BoardHttpResponse` strictly with the passed `req_alloc` (NOT `srv.allocator`) and leak zero bytes.
    var req_gpa: std.heap.DebugAllocator(.{}) = .init;
    defer std.testing.expect(req_gpa.deinit() == .ok) catch @panic("external handler leaked or mismatched allocator");
    const ra = req_gpa.allocator();

    // Register validation: invalid state and max_turns=0 return 400.
    {
        const bad_st = srv.handleBoardWorkerExternalRegister(ra, "{\"name\":\"ext-x\",\"state\":\"bogus\"}");
        defer bad_st.deinit(ra);
        try std.testing.expectEqual(@as(u16, 400), bad_st.status_code);

        const bad_mt = srv.handleBoardWorkerExternalRegister(ra, "{\"name\":\"ext-x\",\"max_turns\":0}");
        defer bad_mt.deinit(ra);
        try std.testing.expectEqual(@as(u16, 400), bad_mt.status_code);
    }

    // Register ext-a and ext-b using distinct `ra`.
    {
        const r1 = srv.handleBoardWorkerExternalRegister(ra, "{\"name\":\"ext-a\",\"model\":\"m/a\",\"max_turns\":10}");
        defer r1.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), r1.status_code);
        try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"worker_id\":\"ext-1\"") != null);

        const r2 = srv.handleBoardWorkerExternalRegister(ra, "{\"name\":\"ext-b\",\"model\":\"m/b\",\"state\":\"idle\"}");
        defer r2.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), r2.status_code);
    }

    // Heartbeat, max-turns, pause, resume, log, workers with distinct `ra`.
    {
        const hb = srv.handleBoardWorkerExternalHeartbeat(ra, "ext-1", "{\"turns\":2,\"active_sec\":12}");
        defer hb.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), hb.status_code);

        const mt = srv.handleBoardWorkerMaxTurns(ra, "{\"worker\":\"ext-b\",\"delta\":5,\"resume\":true}");
        defer mt.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), mt.status_code);
        try std.testing.expect(std.mem.indexOf(u8, mt.body, "\"turn_budget\":101") != null);
        try std.testing.expect(std.mem.indexOf(u8, mt.body, "\"resumed\":true") != null);

        const ps = srv.handleBoardWorkerPause(ra, "{\"worker_id\":\"ext-1\"}");
        defer ps.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), ps.status_code);

        const rs = srv.handleBoardWorkerResume(ra, "{\"worker_id\":\"ext-1\"}");
        defer rs.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), rs.status_code);

        const ws = srv.handleBoardWorkers(ra);
        defer ws.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), ws.status_code);
        try std.testing.expect(std.mem.indexOf(u8, ws.body, "\"name\":\"ext-a\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, ws.body, "\"name\":\"ext-b\"") != null);

        const lg = srv.handleBoardWorkerLog(ra, "ext-1", "since=0&limit=10");
        defer lg.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), lg.status_code);
    }

    // `abort-all` aborts BOTH active external workers and queues `.abort` on each!
    {
        const aa = srv.handleBoardWorkerAbortAll(ra);
        defer aa.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), aa.status_code);
        try std.testing.expect(std.mem.indexOf(u8, aa.body, "\"aborted\":2") != null);

        const hb1 = srv.handleBoardWorkerExternalHeartbeat(ra, "ext-1", "{}");
        defer hb1.deinit(ra);
        try std.testing.expect(std.mem.indexOf(u8, hb1.body, "\"command\":\"abort\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, hb1.body, "\"state\":\"exited\"") != null);
    }

    // Name reuse after exit: registering a new `ext-a` shadows the exited `ext-a` on name lookups!
    {
        const r3 = srv.handleBoardWorkerExternalRegister(ra, "{\"name\":\"ext-a\",\"model\":\"m/a2\"}");
        defer r3.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), r3.status_code);
        try std.testing.expect(std.mem.indexOf(u8, r3.body, "\"worker_id\":\"ext-3\"") != null);

        const ps_live = srv.handleBoardWorkerPause(ra, "{\"worker_id\":\"ext-a\"}");
        defer ps_live.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), ps_live.status_code);
        try std.testing.expect(std.mem.indexOf(u8, ps_live.body, "\"worker_id\":\"ext-3\"") != null);

        const ab_live = srv.handleBoardWorkerAbort(ra, "{\"worker_id\":\"ext-a\"}");
        defer ab_live.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), ab_live.status_code);
        try std.testing.expect(std.mem.indexOf(u8, ab_live.body, "\"worker_id\":\"ext-3\"") != null);
    }

    // External DELETE and bulk ended delete both free strictly via `ra`.
    {
        const del_ext = srv.handleBoardWorkerExternalDelete(ra, "ext-3", "");
        defer del_ext.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), del_ext.status_code);
        try std.testing.expect(std.mem.indexOf(u8, del_ext.body, "\"deleted\":1") != null);

        const del_ended = srv.handleBoardWorkerDelete(ra, "{\"target\":\"ended\"}");
        defer del_ended.deinit(ra);
        try std.testing.expectEqual(@as(u16, 200), del_ended.status_code);
        try std.testing.expect(std.mem.indexOf(u8, del_ended.body, "\"deleted\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, del_ended.body, "\"remaining\":0") != null);
    }
}

test "hunt repro: mcp/http_server native worker named ext-* must not be hijacked to external registry 404" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();

    // Spawn a valid NATIVE worker whose name happens to start with "ext-" (allowed by isValidWorkerName).
    const spawn_json = try srv.ctx.pool.spawn(.{
        .prompt = "quick check",
        .name = "ext-native",
        .model = "mock-model",
    }, null);
    defer a.free(spawn_json);
    try std.testing.expect(std.mem.indexOf(u8, spawn_json, "\"name\":\"ext-native\"") != null);

    // HTTP worker-control and log endpoints must route "ext-native" to the native pool, NOT 404 in ext_workers.
    const log_resp = srv.handleBoardWorkerLog(a, "ext-native", "since=0&limit=10");
    defer log_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_resp.status_code);

    const mt_resp = srv.handleBoardWorkerMaxTurns(a, "{\"worker\":\"ext-native\",\"delta\":5}");
    defer mt_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), mt_resp.status_code);

    const pause_resp = srv.handleBoardWorkerPause(a, "{\"worker_id\":\"ext-native\"}");
    defer pause_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), pause_resp.status_code);

    const resume_resp = srv.handleBoardWorkerResume(a, "{\"worker_id\":\"ext-native\"}");
    defer resume_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), resume_resp.status_code);

    const abort_resp = srv.handleBoardWorkerAbort(a, "{\"worker_id\":\"ext-native\",\"terminate\":true}");
    defer abort_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), abort_resp.status_code);

    // Ended native worker named ext-* still routes to native for log (200) and pause/max-turns (409, not 404).
    const ended_log = srv.handleBoardWorkerLog(a, "ext-native", "since=0&limit=10");
    defer ended_log.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), ended_log.status_code);

    const ended_pause = srv.handleBoardWorkerPause(a, "{\"worker_id\":\"ext-native\"}");
    defer ended_pause.deinit(a);
    try std.testing.expectEqual(@as(u16, 409), ended_pause.status_code);

    const del_resp = srv.handleBoardWorkerDelete(a, "{\"target\":\"ext-native\"}");
    defer del_resp.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), del_resp.status_code);
}

test "mcp/http_server: isExternalTarget routing precedence across native and external ids and names" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const srv = try HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:1",
        .mcp_root = root_real,
    });
    defer srv.stopAndDeinit();

    // 1. Live native worker "ext-shared" blocks registering a colliding live external worker (409),
    //    and exact native id "w1" still resolves natively.
    const nat_j = try srv.ctx.pool.spawn(.{
        .prompt = "quick check",
        .name = "ext-shared",
        .model = "mock-model",
    }, null);
    defer a.free(nat_j);
    try std.testing.expect(std.mem.indexOf(u8, nat_j, "\"worker_id\":\"w1\"") != null);

    const ext_dup = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-shared\",\"model\":\"m/ext\",\"max_turns\":30}");
    defer ext_dup.deinit(a);
    try std.testing.expectEqual(@as(u16, 409), ext_dup.status_code);

    const log_live_name = srv.handleBoardWorkerLog(a, "ext-shared", "since=0&limit=10");
    defer log_live_name.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_live_name.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_live_name.body, "\"worker_id\":\"w1\"") != null);

    // 2. Once native "ext-shared" (w1) exits, registering external "ext-shared" (ext-1) succeeds,
    //    and live external "ext-shared" (ext-1) wins by name across all 6 handlers instead of the
    //    ended native row. Spawning a colliding live native "ext-shared" is rejected.
    const term_nat = srv.handleBoardWorkerAbort(a, "{\"worker_id\":\"w1\",\"terminate\":true}");
    defer term_nat.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), term_nat.status_code);

    const ext_r1 = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-shared\",\"model\":\"m/ext\",\"max_turns\":30}");
    defer ext_r1.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), ext_r1.status_code);
    try std.testing.expect(std.mem.indexOf(u8, ext_r1.body, "\"worker_id\":\"ext-1\"") != null);

    try expectError(error.DuplicateWorkerName, srv.ctx.pool.spawn(.{
        .prompt = "collide",
        .name = "ext-shared",
        .model = "mock-model",
    }, null));

    const log_ext_id = srv.handleBoardWorkerLog(a, "ext-1", "since=0&limit=10");
    defer log_ext_id.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_ext_id.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_ext_id.body, "\"worker_id\":\"ext-1\"") != null);

    const log_after = srv.handleBoardWorkerLog(a, "ext-shared", "since=0&limit=10");
    defer log_after.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_after.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_after.body, "\"worker_id\":\"ext-1\"") != null);

    const mt_after = srv.handleBoardWorkerMaxTurns(a, "{\"worker\":\"ext-shared\",\"delta\":5}");
    defer mt_after.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), mt_after.status_code);
    try std.testing.expect(std.mem.indexOf(u8, mt_after.body, "\"worker_id\":\"ext-1\"") != null);

    const pause_after = srv.handleBoardWorkerPause(a, "{\"worker_id\":\"ext-shared\"}");
    defer pause_after.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), pause_after.status_code);
    try std.testing.expect(std.mem.indexOf(u8, pause_after.body, "\"worker_id\":\"ext-1\"") != null);

    const resume_after = srv.handleBoardWorkerResume(a, "{\"worker_id\":\"ext-shared\"}");
    defer resume_after.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), resume_after.status_code);
    try std.testing.expect(std.mem.indexOf(u8, resume_after.body, "\"worker_id\":\"ext-1\"") != null);

    const del_live_ext = srv.handleBoardWorkerDelete(a, "{\"target\":\"ext-shared\"}");
    defer del_live_ext.deinit(a);
    try std.testing.expectEqual(@as(u16, 409), del_live_ext.status_code);

    const abort_ext = srv.handleBoardWorkerAbort(a, "{\"worker_id\":\"ext-shared\"}");
    defer abort_ext.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), abort_ext.status_code);
    try std.testing.expect(std.mem.indexOf(u8, abort_ext.body, "\"worker_id\":\"ext-1\"") != null);

    // 3. Exact native id ("w1", even exited) rejects registering external worker named "w1" (409)
    //    and continues routing natively.
    const ext_w1 = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"w1\",\"model\":\"m/w1\"}");
    defer ext_w1.deinit(a);
    try std.testing.expectEqual(@as(u16, 409), ext_w1.status_code);

    const log_w1 = srv.handleBoardWorkerLog(a, "w1", "since=0&limit=10");
    defer log_w1.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_w1.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_w1.body, "\"worker_id\":\"w1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, log_w1.body, "\"flavor\":\"external\"") == null);

    // 4. Exact external id ("ext-1", even exited) rejects spawning native worker named "ext-1"
    //    and continues routing externally.
    try expectError(error.DuplicateWorkerName, srv.ctx.pool.spawn(.{
        .prompt = "quick check",
        .name = "ext-1",
        .model = "mock-model",
    }, null));

    const log_ext1 = srv.handleBoardWorkerLog(a, "ext-1", "since=0&limit=10");
    defer log_ext1.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_ext1.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_ext1.body, "\"flavor\":\"external\"") != null);

    // 5. Once external "ext-shared" is also exited (including lazily via TTL), ended native "ext-shared" (w1) wins ties.
    const log_both_exited = srv.handleBoardWorkerLog(a, "ext-shared", "since=0&limit=10");
    defer log_both_exited.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_both_exited.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_both_exited.body, "\"worker_id\":\"w1\"") != null);

    const ext_stale = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-shared\",\"ttl_ms\":1000}");
    defer ext_stale.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), ext_stale.status_code);
    try std.testing.expect(std.mem.indexOf(u8, ext_stale.body, "\"worker_id\":\"ext-2\"") != null);
    {
        const reg = srv.extRegistry();
        reg.mu.lockUncancelable(io);
        reg.workers.items[reg.workers.items.len - 1].last_heartbeat_ms -= 5_000;
        reg.mu.unlock(io);
    }
    const log_stale_ext = srv.handleBoardWorkerLog(a, "ext-shared", "since=0&limit=10");
    defer log_stale_ext.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), log_stale_ext.status_code);
    try std.testing.expect(std.mem.indexOf(u8, log_stale_ext.body, "\"worker_id\":\"w1\"") != null);

    // 6. HTTP heartbeat preserves explicit turn_budget alongside max_turns and reports error status before TTL expiry.
    const ext_r4 = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-telemetry\",\"max_turns\":96,\"ttl_ms\":60000}");
    defer ext_r4.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), ext_r4.status_code);

    const hb_tb = srv.handleBoardWorkerExternalHeartbeat(
        a,
        "ext-3",
        "{\"state\":\"error\",\"last_error\":\"boom\",\"turn_budget\":20,\"max_turns\":96}",
    );
    defer hb_tb.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), hb_tb.status_code);

    const board_ws = srv.handleBoardWorkers(a);
    defer board_ws.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), board_ws.status_code);
    try std.testing.expect(std.mem.indexOf(u8, board_ws.body, "\"name\":\"ext-telemetry\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, board_ws.body, "\"state\":\"error\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, board_ws.body, "\"last_error\":\"boom\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, board_ws.body, "\"turn_budget\":20") != null);
    try std.testing.expect(std.mem.indexOf(u8, board_ws.body, "\"max_turns\":96") != null);
}

test "http_server: external mention delivery, read_only default, compact_threshold_pct and max_turns validation" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_real = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const srv = try sut.HttpMcpServer.start(a, io, .{
        .listen_port = 0,
        .sushi_url = "http://127.0.0.1:9",
        .mcp_root = root_real,
        .auth_key = "test-secret",
    });
    defer srv.stopAndDeinit();

    // Omitted access_mode defaults to read_only.
    const r_ro = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-ping\"}");
    defer r_ro.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), r_ro.status_code);
    try std.testing.expect(std.mem.indexOf(u8, r_ro.body, "\"access_mode\":\"read_only\"") != null);

    // Invalid compact_threshold_pct and max_turns > 256 are rejected with 400.
    const r_bad_pct = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-pct\",\"compact_threshold_pct\":200}");
    defer r_bad_pct.deinit(a);
    try std.testing.expectEqual(@as(u16, 400), r_bad_pct.status_code);

    const hb_bad_pct = srv.handleBoardWorkerExternalHeartbeat(a, "ext-ping", "{\"compact_threshold_pct\":49}");
    defer hb_bad_pct.deinit(a);
    try std.testing.expectEqual(@as(u16, 400), hb_bad_pct.status_code);

    const hb_neg_pct = srv.handleBoardWorkerExternalHeartbeat(a, "ext-ping", "{\"compact_threshold_pct\":-1}");
    defer hb_neg_pct.deinit(a);
    try std.testing.expectEqual(@as(u16, 400), hb_neg_pct.status_code);

    const hb_str_pct = srv.handleBoardWorkerExternalHeartbeat(a, "ext-ping", "{\"compact_threshold_pct\":\"200\"}");
    defer hb_str_pct.deinit(a);
    try std.testing.expectEqual(@as(u16, 400), hb_str_pct.status_code);

    const r_bad_mt = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-mt\",\"max_turns\":257}");
    defer r_bad_mt.deinit(a);
    try std.testing.expectEqual(@as(u16, 400), r_bad_mt.status_code);

    // TTL-expired external worker cannot revive via heartbeat after a live native worker takes its name.
    const r_rev = srv.handleBoardWorkerExternalRegister(a, "{\"name\":\"ext-rev\",\"ttl_ms\":1000}");
    defer r_rev.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), r_rev.status_code);
    {
        const reg = srv.extRegistry();
        reg.mu.lockUncancelable(io);
        reg.workers.items[reg.workers.items.len - 1].last_heartbeat_ms -= 5000;
        reg.mu.unlock(io);
    }
    const nat_rev = try srv.ctx.pool.spawn(.{
        .prompt = "quick check",
        .name = "ext-rev",
        .model = "mock-model",
    }, null);
    defer a.free(nat_rev);
    const hb_rev = srv.handleBoardWorkerExternalHeartbeat(a, "ext-rev", "{\"state\":\"running\"}");
    defer hb_rev.deinit(a);
    try std.testing.expectEqual(@as(u16, 409), hb_rev.status_code);

    // Both handleBoardPost and board_hooks.postFn deliver @mentions to registered external workers.
    const p1 = srv.handleBoardPost(a, "{\"agent\":\"coordinator\",\"text\":\"@ext-ping from-http\"}");
    defer p1.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), p1.status_code);
    try std.testing.expect(std.mem.indexOf(u8, p1.body, "\"steered\":1") != null);

    const hooks = srv.ctx.pool.board_hooks.?;
    const p2 = try hooks.postFn(hooks.ctx, a, "alice", "@ext-ping from-hook", .auto);
    defer a.free(p2);
    try std.testing.expect(std.mem.indexOf(u8, p2, "\"steered\":1") != null);

    const hb = srv.handleBoardWorkerExternalHeartbeat(a, "ext-ping", "{}");
    defer hb.deinit(a);
    try std.testing.expectEqual(@as(u16, 200), hb.status_code);
    try std.testing.expect(std.mem.indexOf(u8, hb.body, "from-http") != null);
    try std.testing.expect(std.mem.indexOf(u8, hb.body, "from-hook") != null);
}
