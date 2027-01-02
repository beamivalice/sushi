// Unit tests extracted from src/mcp/stdio.zig.
const std = @import("std");
const builtin = @import("builtin");
const json_text = @import("../text/json_text.zig");
const mcp_http = @import("http_client.zig");
const worker_tools = @import("worker_tools.zig");
const posix = std.posix;
const sut = @import("stdio.zig");
const expectError = @import("../test_expect.zig").expectError;
const ChatMessage = sut.ChatMessage;
const MAX_SESSION_MESSAGES = sut.MAX_SESSION_MESSAGES;
const MaxTurnsParse = sut.MaxTurnsParse;
const McpOptions = sut.McpOptions;
const Responder = sut.Responder;
const ServerCtx = sut.ServerCtx;
const minimal_tools = sut.minimal_tools;
const minimal_direct_tools = sut.minimal_direct_tools;
const builtin_tools = sut.builtin_tools;
const direct_only_tools = sut.direct_only_tools;
const dispatchJsonRpcLineSync = sut.dispatchJsonRpcLineSync;
const formatToolsListJson = sut.formatToolsListJson;
const parseMaxTurnsArg = sut.parseMaxTurnsArg;
const parseOptions = sut.parseOptions;
const readConfinedFilesBlock = sut.readConfinedFilesBlock;
const run = sut.run;
const runWithFiles = sut.runWithFiles;

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_stdio: agent_spawn max_turns argument validation (0 and 257 rejected, 1..256 accepted)" {
    const a = std.testing.allocator;

    // Default: argument omitted -> `null` (worker falls back to 96).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.ok, std.meta.activeTag(res));
        try std.testing.expectEqual(@as(?u64, null), res.ok);
    }

    // Explicit `null` also means "use the default".
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"max_turns\":null}", .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(@as(?u64, null), res.ok);
    }

    // Valid bounds are accepted.
    for ([_][]const u8{ "{\"max_turns\":1}", "{\"max_turns\":96}", "{\"max_turns\":256}" }) |body| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.ok, std.meta.activeTag(res));
        try std.testing.expect(res.ok.? >= 1 and res.ok.? <= 256);
    }

    // 0 and 257 (and wrong types) are rejected.
    for ([_][]const u8{
        "{\"max_turns\":0}",
        "{\"max_turns\":257}",
        "{\"max_turns\":-1}",
        "{\"max_turns\":\"96\"}",
        "{\"max_turns\":true}",
    }) |body| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const res = parseMaxTurnsArg(parsed.value.object);
        try std.testing.expectEqual(MaxTurnsParse.err, std.meta.activeTag(res));
        try std.testing.expectEqualStrings("'max_turns' must be an integer in 1..256", res.err);
    }

    // The advertised `agent_spawn` schema exposes the `max_turns` knob.
    for (&builtin_tools) |td| {
        if (!std.mem.eql(u8, td.name, "agent_spawn")) continue;
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"max_turns\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"maximum\":256") != null);
        try std.testing.expect(std.mem.indexOf(u8, td.input_schema_json, "\"default\":96") != null);
    }
}

test "mcp_stdio: parseOptions supports space and equals flags and rejects removed --agent" {
    const argv1 = [_][]const u8{ "--url", "http://127.0.0.1:9090", "--root", "/tmp", "--api-key", "secret" };
    const opts1 = try parseOptions(&argv1);
    try std.testing.expectEqualStrings("http://127.0.0.1:9090", opts1.url);
    try std.testing.expectEqualStrings("/tmp", opts1.root.?);
    try std.testing.expectEqualStrings("secret", opts1.api_key.?);

    const argv2 = [_][]const u8{ "--url=http://127.0.0.1:7777", "--root=/var/tmp" };
    const opts2 = try parseOptions(&argv2);
    try std.testing.expectEqualStrings("http://127.0.0.1:7777", opts2.url);
    try std.testing.expectEqualStrings("/var/tmp", opts2.root.?);

    const argv_removed = [_][]const u8{ "--agent", "omp" };
    try expectError(error.InvalidArgument, parseOptions(&argv_removed));
}

test "mcp_stdio: unregisterCall by pointer isolates duplicate request ids and cancelCall cancels all matches" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    var s1: mcp_http.CancelSlot = .{};
    var s2: mcp_http.CancelSlot = .{};
    try ctx.registerCall("42", &s1);
    try ctx.registerCall("42", &s2);

    // Unregistering s2 must NOT remove s1 (and vice versa).
    ctx.unregisterCall(&s2);
    try std.testing.expectEqual(@as(usize, 1), ctx.active_calls.items.len);
    try std.testing.expectEqual(&s1, ctx.active_calls.items[0].slot);

    try ctx.registerCall("42", &s2);
    ctx.cancelCall("42");
    try std.testing.expect(s1.isCancelled(io));
    try std.testing.expect(s2.isCancelled(io));
    ctx.unregisterCall(&s1);
    ctx.unregisterCall(&s2);
}

fn readLineFromFd(allocator: std.mem.Allocator, fd: posix.fd_t) !?[]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var ch: [1]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &ch, 1);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) {
            if (buf.items.len == 0) return null;
            return try buf.toOwnedSlice(allocator);
        }
        if (ch[0] == '\n') return try buf.toOwnedSlice(allocator);
        if (ch[0] != '\r') try buf.append(allocator, ch[0]);
    }
}

fn writeLineToFd(fd: posix.fd_t, line: []const u8) !void {
    var off: usize = 0;
    while (off < line.len) {
        const n = std.c.write(fd, line[off..].ptr, line.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.WriteFailed;
        }
        off += @intCast(n);
    }
    const nl = "\n";
    _ = std.c.write(fd, nl.ptr, 1);
}

fn expectContains(haystack: []const u8, needle: []const u8, label: []const u8) !void {
    if (std.mem.indexOf(u8, haystack, needle) == null) {
        std.debug.print("\n[mcp_stdio test FAIL {s}] expected substring '{s}' in:\n{s}\n", .{ label, needle, haystack });
        return error.TestUnexpectedResult;
    }
}

test "mcp_stdio: end-to-end loopback HTTP tools, stateful session_id, confined files, JSON-RPC 2.0 notifications, cancellation, and EOF shutdown" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Create a workspace file for confined `files` testing.
    {
        var f = try tmp.dir.createFile(io, "notes.txt", .{});
        defer f.close(io);
        var wbuf: [128]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll("hello-from-workspace-file");
        try w.interface.flush();
    }

    // Start a loopback mock Sushi HTTP server handling `/v1/models`, `/props`, `/metrics.json` (404),
    // and `/v1/chat/completions` (both non-streaming `chat` and streaming native workers).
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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const MockHttp = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        slow_entered: std.atomic.Value(bool) = .init(false),
        release_slow: std.atomic.Value(bool) = .init(false),

        fn sendHttp(cfd: posix.socket_t, status: []const u8, body: []const u8) void {
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len }) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (body.len > 0) _ = std.c.write(cfd, body.ptr, body.len);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                var buf: [16384]u8 = undefined;
                var total: usize = 0;
                while (total < buf.len) {
                    const n = std.c.read(cfd, buf[total..].ptr, buf.len - total);
                    if (n <= 0) break;
                    total += @intCast(n);
                    if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n")) |sep| {
                        var cl: usize = 0;
                        if (std.ascii.findIgnoreCase(buf[0..sep], "content-length:")) |ci| {
                            const rest = buf[ci + "content-length:".len .. sep];
                            const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                            cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                        }
                        if (total >= sep + 4 + cl) break;
                    }
                }
                const req = buf[0..total];
                if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
                    sendHttp(cfd, "200 OK", "{\"data\":[{\"id\":\"test-chat\",\"loaded\":true,\"state\":\"loaded\",\"max_model_len\":65536,\"capabilities\":[\"chat\"],\"reasoning_efforts\":[\"off\",\"high\"]}]}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "GET /props ")) {
                    sendHttp(cfd, "200 OK", "{\"default_generation_settings\":{\"n_ctx\":65536},\"total_slots\":1}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "GET /metrics.json ")) {
                    sendHttp(cfd, "404 Not Found", "{\"detail\":\"disabled\"}");
                    _ = std.c.close(cfd);
                } else if (std.mem.startsWith(u8, req, "POST /v1/chat/completions ")) {
                    const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse 0;
                    const body = if (sep > 0) req[sep + 4 ..] else "";
                    if (std.mem.indexOf(u8, body, "SLOW_CANCEL") != null) {
                        self.slow_entered.store(true, .release);
                        while (!self.release_slow.load(.acquire) and !self.stop.load(.acquire)) {
                            std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                        }
                        _ = std.c.close(cfd);
                        continue;
                    }
                    var parsed_b = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch {
                        sendHttp(cfd, "400 Bad Request", "{}");
                        _ = std.c.close(cfd);
                        continue;
                    };
                    defer parsed_b.deinit();
                    const msgs = parsed_b.value.object.get("messages").?.array.items;
                    const is_stream = if (parsed_b.value.object.get("stream")) |sv| (sv == .bool and sv.bool) else false;
                    if (is_stream) {
                        const last_txt = if (msgs.len > 0 and msgs[msgs.len - 1] == .object)
                            (if (msgs[msgs.len - 1].object.get("content")) |cv| (if (cv == .string) cv.string else "") else "")
                        else
                            "";
                        const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        _ = std.c.write(cfd, sse_hdr.ptr, sse_hdr.len);
                        var ev_buf: [512]u8 = undefined;
                        const ev = std.fmt.bufPrint(&ev_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":\"agent-ok:{s}\"}}}}]}}\n\ndata: [DONE]\n\n", .{last_txt}) catch "";
                        _ = std.c.write(cfd, ev.ptr, ev.len);
                        _ = std.c.close(cfd);
                        continue;
                    }
                    const has_file = std.mem.indexOf(u8, body, "hello-from-workspace-file") != null;
                    var reply_buf: [512]u8 = undefined;
                    const reply = std.fmt.bufPrint(
                        &reply_buf,
                        "{{\"model\":\"test-chat\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"msgs={d};file={s}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":4,\"total_tokens\":16}}}}",
                        .{ msgs.len, if (has_file) "yes" else "no" },
                    ) catch "{}";
                    sendHttp(cfd, "200 OK", reply);
                    _ = std.c.close(cfd);
                } else {
                    sendHttp(cfd, "404 Not Found", "{}");
                    _ = std.c.close(cfd);
                }
            }
        }
    };

    var mock_http = MockHttp{ .lfd = listen_fd };
    const http_thread = try std.Thread.spawn(.{}, MockHttp.run, .{&mock_http});
    defer {
        mock_http.stop.store(true, .release);
        mock_http.release_slow.store(true, .release);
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
        http_thread.join();
    }

    // Create OS pipes for stdin & stdout of `runWithFiles` (mark CLOEXEC so spawned agent children
    // never inherit the test harness pipe ends and prevent EOF detection!).
    var in_fds: [2]posix.fd_t = undefined;
    var out_fds: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&in_fds));
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&out_fds));
    for ([_]posix.fd_t{ in_fds[0], in_fds[1], out_fds[0], out_fds[1] }) |fd| {
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
    }
    defer _ = std.c.close(out_fds[0]);

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    const ServerRunner = struct {
        alloc: std.mem.Allocator,
        io: std.Io,
        opts: McpOptions,
        in_fd: posix.fd_t,
        out_fd: posix.fd_t,
        fn run(self: @This()) void {
            const inf: std.Io.File = .{ .handle = self.in_fd, .flags = .{ .nonblocking = false } };
            const outf: std.Io.File = .{ .handle = self.out_fd, .flags = .{ .nonblocking = false } };
            defer _ = std.c.close(self.in_fd);
            defer _ = std.c.close(self.out_fd);
            runWithFiles(self.alloc, self.io, self.opts, &builtin_tools, inf, outf) catch {};
        }
    };

    const srv_thread = try std.Thread.spawn(.{}, ServerRunner.run, .{ServerRunner{
        .alloc = a,
        .io = io,
        .opts = .{ .url = url, .root = root_real },
        .in_fd = in_fds[0],
        .out_fd = out_fds[1],
    }});
    var stdin_closed = false;
    var srv_joined = false;
    defer {
        if (!stdin_closed) _ = std.c.close(in_fds[1]);
        if (!srv_joined) srv_thread.join();
    }

    // 1. Notifications (omitted "id") produce ZERO response; initialize + tools/list respond with their IDs.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}");
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{}}");
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":9007199254740993.0,\"method\":\"initialize\",\"params\":{}}");
    const r1 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r1);
    try expectContains(r1, "\"id\":9007199254740993.0,", "notification_suppressed");
    try expectContains(r1, "\"sushi-mcp\"", "initialize");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}");
    const r2 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r2);
    for ([_][]const u8{ "list_models", "server_status", "chat", "board_post", "board_read", "board_wait", "agent_spawn", "agent_steer", "agent_follow_up", "agent_status", "agent_abort", "agent_set_max_turns" }) |tn| {
        try expectContains(r2, tn, "tools/list");
    }

    // Non-object `arguments` returns JSON-RPC -32602.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":\"not-an-object\"}}");
    const r21 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r21);
    try expectContains(r21, "-32602", "non_object_arguments");

    // Missing `method` on a JSON-RPC request with `id` MUST return -32600 (Invalid Request), never silently drop!
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":210}");
    const r210 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r210);
    try expectContains(r210, "-32600", "missing_method_code");
    try expectContains(r210, "\"id\":210", "missing_method_id");

    // Strict `agent_status` argument validation rejects non-integer / out-of-range `wait_ms` & `max_events`.
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":211,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":\"bad\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":212,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":-1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":213,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"wait_ms\":99999}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":214,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":\"bad\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":215,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":216,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"max_events\":65}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":217,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":123}}}",
    }) |req_bad| {
        try writeLineToFd(in_fds[1], req_bad);
        const r_bad = (try readLineFromFd(a, out_fds[0])).?;
        defer a.free(r_bad);
        try expectContains(r_bad, "\"isError\":true", "agent_status_strict_arg");
    }

    // Empty `messages: []` without `prompt` returns clean tool error.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"messages\":[]}}}");
    const r22 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r22);
    try expectContains(r22, "\"isError\":true", "empty_messages");

    // 2. list_models + server_status (tolerating 404 on /metrics.json)
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"list_models\",\"arguments\":{}}}");
    const r3 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r3);
    try expectContains(r3, "test-chat", "list_models:model");
    try expectContains(r3, "\"isError\":false", "list_models:ok");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"server_status\",\"arguments\":{}}}");
    const r4 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r4);
    try expectContains(r4, "reachable", "server_status:reachable");
    try expectContains(r4, "65536", "server_status:props");
    try expectContains(r4, "\"isError\":false", "server_status:ok");

    // 3. Stateful session_id chat with confined file + follow-up turn verifying history accumulation.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"session_id\":\"s1\",\"system\":\"be terse\",\"prompt\":\"turn1\",\"files\":[\"notes.txt\"]}}}");
    const r5 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r5);
    try expectContains(r5, "msgs=2;file=yes", "chat:turn1");

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"session_id\":\"s1\",\"prompt\":\"turn2\"}}}");
    const r6 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r6);
    try expectContains(r6, "msgs=4;file=yes", "chat:turn2");

    // Stateless chat (no session_id) sends only the single new prompt with no prior history.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":60,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"stateless\"}}}");
    const r60 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r60);
    try expectContains(r60, "msgs=1;file=no", "chat:stateless");

    // 4. Path escape in `files` MUST be refused.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"leak\",\"files\":[\"../etc/passwd\"]}}}");
    const r7 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r7);
    try expectContains(r7, "\"isError\":true", "chat:escape_refused");

    // 5. Mid-flight `notifications/cancelled` aborts blocked chat request cleanly.
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"chat\",\"arguments\":{\"prompt\":\"SLOW_CANCEL\"}}}");
    while (!mock_http.slow_entered.load(.acquire)) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":8}}");
    const r8 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r8);
    try expectContains(r8, "Cancelled", "chat:cancelled");
    mock_http.release_slow.store(true, .release);

    // 6. Spawn a native Sushi worker via MCP, poll `agent_status(wait_ms=3000)`, then close stdin EOF
    //    to verify clean shutdown stops all workers with zero leaks!
    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"hello-mcp\"}}}");
    const r9 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r9);
    try expectContains(r9, "\"isError\":false", "agent_spawn:ok");
    try expectContains(r9, "w1", "agent_spawn:w1");
    try std.testing.expect(std.mem.indexOf(u8, r9, "\\\"pid\\\"") == null);

    try writeLineToFd(in_fds[1], "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"w1\",\"wait_ms\":3000}}}");
    const r10 = (try readLineFromFd(a, out_fds[0])).?;
    defer a.free(r10);
    try expectContains(r10, "agent-ok:hello-mcp", "agent_status:text");
    try expectContains(r10, "idle", "agent_status:idle");

    // Close stdin -> triggers EOF shutdown & cleanup of all workers.
    _ = std.c.close(in_fds[1]);
    stdin_closed = true;
    while (try readLineFromFd(a, out_fds[0])) |extra| a.free(extra);
    srv_thread.join();
    srv_joined = true;
}

test "mcp_stdio: board_post, board_read, board_wait, cancel, agent_spawn(name) wake, and agent_steer(interrupt)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Loopback mock Sushi SSE server echoing last user message (and pausing when prompt contains "STALL_FOR_STEER").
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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const BoardMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        paused: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
            var hbuf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
            if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
            return std.c.write(cfd, "\r\n", 2) > 0;
        }

        fn handle(self: *@This(), cfd: posix.socket_t) void {
            defer _ = std.c.close(cfd);
            const one_v: c_int = 1;
            _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one_v), @sizeOf(c_int));
            var req_buf: [65536]u8 = undefined;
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
            const req = req_buf[0..total];
            const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
            const body = req[sep + 4 ..];
            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

            var parsed = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch return;
            defer parsed.deinit();
            const msgs = parsed.value.object.get("messages").?.array.items;
            const last_txt = if (msgs.len > 0 and msgs[msgs.len - 1] == .object)
                (if (msgs[msgs.len - 1].object.get("content")) |cv| (if (cv == .string) cv.string else "") else "")
            else
                "";

            if (std.mem.indexOf(u8, last_txt, "STALL_FOR_STEER") != null) {
                _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"stalling\"}}]}\n\n");
                self.paused.store(true, .release);
                while (!self.release.load(.acquire) and !self.stop.load(.acquire)) {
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

            const reply = std.fmt.allocPrint(std.testing.allocator, "got:{s}", .{last_txt}) catch return;
            defer std.testing.allocator.free(reply);
            const ev = std.fmt.allocPrint(std.testing.allocator, "data: {{\"choices\":[{{\"delta\":{{\"content\":{f}}}}}]}}\n\n", .{json_text.Str{ .s = reply }}) catch return;
            defer std.testing.allocator.free(ev);
            _ = sendChunk(cfd, ev);
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                if (self.stop.load(.acquire)) {
                    _ = std.c.close(cfd);
                    break;
                }
                const t = std.Thread.spawn(.{}, handle, .{ self, @as(posix.socket_t, @intCast(cfd)) }) catch {
                    _ = std.c.close(cfd);
                    continue;
                };
                t.detach();
            }
        }
    };

    var mock = BoardMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, BoardMockSrv.run, .{&mock});
    defer {
        mock.release.store(true, .release);
        mock.stop.store(true, .release);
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

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();

    // 1. Spawn a named worker `alice` via MCP `agent_spawn` and wait for initial turn to settle idle.
    var cs: mcp_http.CancelSlot = .{};
    const spawn_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"alice\",\"prompt\":\"boot\",\"model\":\"mock\"}}}",
        &cs,
    )).?;
    defer a.free(spawn_resp);
    try expectContains(spawn_resp, "\\\"name\\\":\\\"alice\\\"", "spawn:name");

    const st0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st0);
    try expectContains(st0, "got:boot", "status:boot");

    // 2. Post `@alice` via MCP `board_post` -> wakes idle `alice` (`woken: 1`) and stores seq 1.
    const post_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice please verify\"}}}",
        &cs,
    )).?;
    defer a.free(post_resp);
    try expectContains(post_resp, "\\\"seq\\\":1", "board_post:seq");
    try expectContains(post_resp, "\\\"woken\\\":1", "board_post:woken");

    const st1 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st1);
    try expectContains(st1, "got:[Board #1 from @coordinator]", "status:woken_by_board_hdr");
    try expectContains(st1, "@alice please verify", "status:woken_by_board_body");

    // 3. `board_read` returns seq 1.
    const read_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"board_read\",\"arguments\":{\"since\":0,\"limit\":10}}}",
        &cs,
    )).?;
    defer a.free(read_resp);
    try expectContains(read_resp, "\\\"head\\\":1", "board_read:head");
    try expectContains(read_resp, "@alice please verify", "board_read:text");

    // 4. `board_wait` wakes immediately on a concurrent post mentioning `coordinator`.
    const Poster = struct {
        ctx: *ServerCtx,
        fn run(self: @This()) void {
            std.Io.sleep(self.ctx.io, .fromMilliseconds(25), .awake) catch {};
            if (self.ctx.postToBoardWithMode(self.ctx.allocator, "alice", "@coordinator verified!", .auto)) |j| {
                self.ctx.allocator.free(j);
            } else |_| {}
        }
    };
    const pt = try std.Thread.spawn(.{}, Poster.run, .{Poster{ .ctx = &ctx }});
    defer pt.join();

    const wait_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"board_wait\",\"arguments\":{\"since\":1,\"mention\":\"coordinator\",\"timeout_ms\":5000}}}",
        &cs,
    )).?;
    defer a.free(wait_resp);
    try expectContains(wait_resp, "\\\"timed_out\\\":false", "board_wait:no_timeout");
    try expectContains(wait_resp, "@coordinator verified!", "board_wait:text");

    // 5. Validation errors return clean MCP tool errors (`isError: true`).
    const bad_agent = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"all\",\"text\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_agent);
    try expectContains(bad_agent, "\"isError\":true", "board_post:bad_agent");

    // 6. Silent delivery (`notify: false` and `delivery: "none"`) records on board without waking idle `alice`,
    //    and invalid `delivery`/`notify` returns clean MCP tool errors.
    const silent_notify = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice final summary\",\"notify\":false}}}",
        &cs,
    )).?;
    defer a.free(silent_notify);
    try expectContains(silent_notify, "\"isError\":false", "board_post:notify_false_ok");
    try expectContains(silent_notify, "\\\"woken\\\":0", "board_post:notify_false_no_wake");
    try expectContains(silent_notify, "\\\"steered\\\":0", "board_post:notify_false_no_steer");

    const silent_delivery = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@alice archive\",\"delivery\":\"none\"}}}",
        &cs,
    )).?;
    defer a.free(silent_delivery);
    try expectContains(silent_delivery, "\"isError\":false", "board_post:delivery_none_ok");
    try expectContains(silent_delivery, "\\\"woken\\\":0", "board_post:delivery_none_no_wake");

    const bad_delivery = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"hi\",\"delivery\":\"bogus\"}}}",
        &cs,
    )).?;
    defer a.free(bad_delivery);
    try expectContains(bad_delivery, "\"isError\":true", "board_post:bad_delivery");

    const bad_notify = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"hi\",\"notify\":\"false\"}}}",
        &cs,
    )).?;
    defer a.free(bad_notify);
    try expectContains(bad_notify, "\"isError\":true", "board_post:bad_notify");

    // Confirm `tools/list` advertises `delivery`/`notify` on `board_post`, `board_clear`,
    // `interrupt` on `agent_steer`, and omits removed `omp`/`pi` agent enum.
    const list_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/list\"}",
        &cs,
    )).?;
    defer a.free(list_resp);
    try expectContains(list_resp, "\"delivery\"", "tools/list:board_post_delivery");
    try expectContains(list_resp, "\"notify\"", "tools/list:board_post_notify");
    try expectContains(list_resp, "@only-actives", "tools/list:board_post_only_actives");
    try expectContains(list_resp, "@only-idlers", "tools/list:board_post_only_idlers");
    try expectContains(list_resp, "\"board_clear\"", "tools/list:board_clear");
    try expectContains(list_resp, "\"interrupt\"", "tools/list:agent_steer_interrupt");
    try std.testing.expect(std.mem.indexOf(u8, list_resp, "\"omp\"") == null);

    // 7. `agent_steer` with `interrupt: true` aborts a stalled turn immediately and runs the steer;
    //    invalid `interrupt` type returns clean tool error.
    const bad_int = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":120,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_steer\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"hi\",\"interrupt\":\"yes\"}}}",
        &cs,
    )).?;
    defer a.free(bad_int);
    try expectContains(bad_int, "\"isError\":true", "agent_steer:bad_interrupt");

    const stall_fu = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":121,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_follow_up\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"STALL_FOR_STEER\"}}}",
        &cs,
    )).?;
    defer a.free(stall_fu);
    for (0..200) |_| {
        if (mock.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(mock.paused.load(.acquire));

    // 6b. State-filtered group broadcasts: `@only-actives` reaches running workers
    // only, `@only-idlers` idle workers only; the sender is always skipped and the
    // reserved group names are refused as senders. `alice` is stalled-running above.
    const bad_group_agent = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":30,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"only-idlers\",\"text\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_group_agent);
    try expectContains(bad_group_agent, "\"isError\":true", "board_post:group_agent_refused");

    const spawn_bob = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":31,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"bob\",\"prompt\":\"boot-bob\",\"model\":\"mock\"}}}",
        &cs,
    )).?;
    defer a.free(spawn_bob);
    try expectContains(spawn_bob, "\"isError\":false", "only_groups:spawn_bob");
    const st_bob0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":32,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_bob0);
    try expectContains(st_bob0, "\\\"state\\\":\\\"idle\\\"", "only_groups:bob_idle");

    // `@only-actives` steers stalled-running `alice` only; idle `bob` never wakes.
    const act_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":33,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@only-actives heads-up\"}}}",
        &cs,
    )).?;
    defer a.free(act_resp);
    try expectContains(act_resp, "\\\"steered\\\":1", "only_groups:actives_steered");
    try expectContains(act_resp, "\\\"woken\\\":0", "only_groups:actives_no_wake");
    const st_bob1 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":34,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\"}}}",
        &cs,
    )).?;
    defer a.free(st_bob1);
    try expectContains(st_bob1, "\\\"state\\\":\\\"idle\\\"", "only_groups:bob_still_idle");
    try std.testing.expect(std.mem.indexOf(u8, st_bob1, "heads-up") == null);

    // `@only-idlers` wakes idle `bob` only; running `alice` gains no second steer.
    const idl_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":35,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"@only-idlers free req\"}}}",
        &cs,
    )).?;
    defer a.free(idl_resp);
    try expectContains(idl_resp, "\\\"woken\\\":1", "only_groups:idlers_woken");
    try expectContains(idl_resp, "\\\"steered\\\":0", "only_groups:idlers_no_steer");
    const st_bob2 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":36,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"bob\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_bob2);
    try expectContains(st_bob2, "@only-idlers free req", "only_groups:bob_got_idlers_post");
    const st_alice_q = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":37,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\"}}}",
        &cs,
    )).?;
    defer a.free(st_alice_q);
    try expectContains(st_alice_q, "\\\"queued_steers\\\":1", "only_groups:alice_one_steer");

    // Sender self-skip: running `alice` posting `@only-actives` reaches nobody.
    const self_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":38,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"alice\",\"text\":\"@only-actives selfcheck\"}}}",
        &cs,
    )).?;
    defer a.free(self_resp);
    try expectContains(self_resp, "\\\"steered\\\":0", "only_groups:self_no_steer");
    try expectContains(self_resp, "\\\"woken\\\":0", "only_groups:self_no_wake");

    const int_steer = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":122,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_steer\",\"arguments\":{\"worker_id\":\"alice\",\"message\":\"urgent-pivot\",\"interrupt\":true}}}",
        &cs,
    )).?;
    defer a.free(int_steer);
    try expectContains(int_steer, "\\\"interrupted\\\":true", "agent_steer:interrupted");

    const st_piv = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":123,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"alice\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_piv);
    try expectContains(st_piv, "got:urgent-pivot", "agent_steer:pivot_result");

    // 8. Missing `method` on `dispatchJsonRpcLineSync` preserves `id` with JSON-RPC -32600.
    const no_meth = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":124}", &cs)).?;
    defer a.free(no_meth);
    try expectContains(no_meth, "-32600", "sync:missing_method_code");
    try expectContains(no_meth, "\"id\":124", "sync:missing_method_id");

    // 9. `board_clear` drops all messages and resets head to 0.
    const clear_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"board_clear\",\"arguments\":{}}}",
        &cs,
    )).?;
    defer a.free(clear_resp);
    try expectContains(clear_resp, "\\\"cleared\\\":true", "board_clear:cleared");
    try expectContains(clear_resp, "\\\"head\\\":0", "board_clear:head");
    try expectContains(clear_resp, "\\\"dropped\\\":7", "board_clear:dropped");
}

test "mcp_stdio: agent_spawn calls board_post in-process to wake a peer worker" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const PeerMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        caller_turn: std.atomic.Value(u32) = .init(0),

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

                var req_buf: [65536]u8 = undefined;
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
                const req = req_buf[0..total];
                if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
                    const body = "{\"data\":[{\"id\":\"mock-sushi\",\"loaded\":true}]}";
                    var hbuf: [256]u8 = undefined;
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                    _ = std.c.write(cfd, h.ptr, h.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                    continue;
                }
                const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse continue;
                const body = req[sep + 4 ..];
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);

                if (std.mem.indexOf(u8, body, "You are @peer") != null) {
                    if (std.mem.indexOf(u8, body, "PING_FROM_CALLER") != null) {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"peer-woken-ok\"}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"peer-boot-ok\"}}]}\n\n");
                    }
                } else {
                    const ct = self.caller_turn.fetchAdd(1, .acq_rel);
                    if (ct == 0) {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bp1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@peer PING_FROM_CALLER\\\"}\"}}]}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"caller-posted-ok\"}}]}\n\n");
                    }
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = PeerMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, PeerMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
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

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Spawn idle `@peer` native sushi worker and wait for it to finish boot.
    const sp_peer = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"peer\",\"prompt\":\"boot\"}}}",
        &cs,
    )).?;
    defer a.free(sp_peer);
    try expectContains(sp_peer, "\\\"flavor\\\":\\\"sushi\\\"", "spawn_peer:flavor");

    const st_peer0 = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"peer\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_peer0);
    try expectContains(st_peer0, "peer-boot-ok", "peer:boot");

    // 2. Spawn `@caller` native sushi worker which invokes `board_post` in-process mentioning `@peer`!
    const sp_caller = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"caller\",\"prompt\":\"ping peer\"}}}",
        &cs,
    )).?;
    defer a.free(sp_caller);

    const st_caller = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"caller\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st_caller);
    try expectContains(st_caller, "caller-posted-ok", "caller:done");

    // 3. `@peer` was woken automatically by `@caller`'s in-process `board_post` and processed the mention!
    var peer_woken = false;
    for (0..40) |_| {
        const st_peer1 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"peer\",\"wait_ms\":200}}}",
            &cs,
        )).?;
        defer a.free(st_peer1);
        if (std.mem.indexOf(u8, st_peer1, "peer-woken-ok") != null) {
            peer_woken = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(peer_woken);
}

test "mcp_stdio: agent_log inspects worker logs by id/name, filters categories, and exposes live stream snapshot" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Confirm `agent_log` is registered in `builtin_tools` and NOT in `direct_only_tools`.
    {
        const full_list = try formatToolsListJson(a, &builtin_tools);
        defer a.free(full_list);
        try expectContains(full_list, "\"agent_log\"", "builtin_tools:agent_log");

        const direct_list = try formatToolsListJson(a, direct_only_tools);
        defer a.free(direct_list);
        try std.testing.expect(std.mem.indexOf(u8, direct_list, "\"agent_log\"") == null);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Loopback mock Sushi SSE server that pauses mid-thinking, then streams assistant text + tool call, then completes!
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

    const LogMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        release_think: std.atomic.Value(bool) = .init(false),
        release_asst: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),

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
                var req_buf: [32768]u8 = undefined;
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
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                const t = self.turn.fetchAdd(1, .acq_rel);
                if (t == 0) {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Deep live thought\"}}]}\n\n");
                    while (!self.release_think.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Partial stream\"}}]}\n\n");
                    while (!self.release_asst.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo diff-ok\\\"}\"}}]}}]}\n\n");
                } else {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Finished review\"}}]}\n\n");
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = LogMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, LogMockSrv.run, .{&mock});
    defer {
        mock.release_think.store(true, .release);
        mock.release_asst.store(true, .release);
        mock.stop.store(true, .release);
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

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    const sp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"rev\",\"prompt\":\"review pr\",\"model\":\"mock\",\"access\":\"full_access\"}}}",
        &cs,
    )).?;
    defer a.free(sp);

    // Stage 0: Poll `agent_log` until `live.thinking_text` appears, and confirm `agent_status` exposes `thinking_preview`!
    var saw_live_thinking = false;
    for (0..100) |_| {
        const lg0 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\"}}}",
            &cs,
        )).?;
        defer a.free(lg0);
        if (std.mem.indexOf(u8, lg0, "\\\"thinking_text\\\":\\\"Deep live thought\\\"") != null) {
            saw_live_thinking = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    }
    try std.testing.expect(saw_live_thinking);

    const st_mid = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"rev\",\"wait_ms\":0}}}",
        &cs,
    )).?;
    defer a.free(st_mid);
    try expectContains(st_mid, "\\\"thinking_preview\\\":\\\"Deep live thought\\\"", "agent_status:thinking_preview");

    // Stage 1: Release thinking gate so live assistant text streams, then verify `live.assistant_text` & `streaming_text`!
    mock.release_think.store(true, .release);
    var saw_live_asst = false;
    for (0..100) |_| {
        const lg = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\"}}}",
            &cs,
        )).?;
        defer a.free(lg);
        if (std.mem.indexOf(u8, lg, "\\\"assistant_text\\\":\\\"Partial stream\\\"") != null) {
            saw_live_asst = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    }
    try std.testing.expect(saw_live_asst);

    // Stage 2: Release assistant gate -> executes bash tool + finishes turn 2.
    mock.release_asst.store(true, .release);

    const wait_idle = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"rev\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(wait_idle);
    try expectContains(wait_idle, "Finished review", "agent_status:finished");

    // Category filter (`thinking` and `tool`) + lookup by id `w1` + error handling.
    const think_log = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"w1\",\"category\":\"thinking\"}}}",
        &cs,
    )).?;
    defer a.free(think_log);
    try expectContains(think_log, "\"isError\":false", "agent_log:thinking_ok");
    try expectContains(think_log, "Deep live thought", "agent_log:thinking_text");

    const tool_log = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":51,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"w1\",\"category\":\"tool\"}}}",
        &cs,
    )).?;
    defer a.free(tool_log);
    try expectContains(tool_log, "echo diff-ok", "agent_log:tool_args");

    const bad_cat = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"rev\",\"category\":\"nope\"}}}",
        &cs,
    )).?;
    defer a.free(bad_cat);
    try expectContains(bad_cat, "\"isError\":true", "agent_log:bad_category");

    const unknown_w = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_log\",\"arguments\":{\"worker_id\":\"ghost\"}}}",
        &cs,
    )).?;
    defer a.free(unknown_w);
    try expectContains(unknown_w, "\"isError\":true", "agent_log:unknown_worker");
}

test "mcp_stdio: agent_spawn sampling params (valid accepted, invalid bounds rejected, fields reach the request body)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Minimal loopback mock Sushi SSE server: replies "ok" and records the last request body.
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
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const SamplingMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        last_body: [32768]u8 = undefined,
        last_body_len: usize = 0,
        mu: std.Io.Mutex = .init,

        fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
            var hbuf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
            if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
            return std.c.write(cfd, "\r\n", 2) > 0;
        }

        fn handle(self: *@This(), cfd: posix.socket_t) void {
            defer _ = std.c.close(cfd);
            var req_buf: [65536]u8 = undefined;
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
            const req = req_buf[0..total];
            const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
            const body = req[sep + 4 ..];
            self.mu.lockUncancelable(std.testing.io);
            self.last_body_len = @min(body.len, self.last_body.len);
            @memcpy(self.last_body[0..self.last_body_len], body[0..self.last_body_len]);
            self.mu.unlock(std.testing.io);

            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;
            _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n");
            _ = sendChunk(cfd, "data: [DONE]\n\n");
            _ = sendChunk(cfd, "");
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                if (self.stop.load(.acquire)) {
                    _ = std.c.close(cfd);
                    break;
                }
                self.handle(@intCast(cfd));
            }
        }
    };

    var mock = SamplingMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, SamplingMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        // Wake the blocked `accept` with a throwaway connection so the mock thread can exit.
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

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Invalid bounds / wrong types are rejected BEFORE any spawn (clean tool errors).
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":-0.1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":2.1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_p\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_p\":1.5}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":-1}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":10001}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"min_p\":1.5}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"max_tokens\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"max_tokens\":1000001}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"temperature\":\"hot\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"prompt\":\"p\",\"top_k\":1.5}}}",
    }) |bad_req| {
        const resp = (try dispatchJsonRpcLineSync(&ctx, bad_req, &cs)).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_spawn:sampling_rejected");
        try expectContains(resp, "must be", "agent_spawn:sampling_message");
    }

    // 2. Valid sampling args are accepted and reach the outgoing chat request body.
    const ok_resp = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":20,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"sampler\",\"prompt\":\"hi\",\"model\":\"mock\",\"temperature\":0.6,\"top_p\":0.95,\"top_k\":32,\"min_p\":0.02,\"max_tokens\":512}}}",
        &cs,
    )).?;
    defer a.free(ok_resp);
    try expectContains(ok_resp, "\"isError\":false", "agent_spawn:sampling_ok");

    const st = (try dispatchJsonRpcLineSync(
        &ctx,
        "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"sampler\",\"wait_ms\":3000}}}",
        &cs,
    )).?;
    defer a.free(st);
    try expectContains(st, "ok", "agent_status:sampling_turn");

    mock.mu.lockUncancelable(io);
    defer mock.mu.unlock(io);
    const body = mock.last_body[0..mock.last_body_len];
    try expectContains(body, "\"temperature\":0.6", "body:temperature");
    try expectContains(body, "\"top_p\":0.95", "body:top_p");
    try expectContains(body, "\"top_k\":32", "body:top_k");
    try expectContains(body, "\"min_p\":0.02", "body:min_p");
    try expectContains(body, "\"max_tokens\":512", "body:max_tokens");
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "mcp_stdio: readConfinedFilesBlock refuses a FIFO without blocking" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const fifo_path = try std.fs.path.join(a, &.{ root_real, "pipe" });
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    try std.testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o644));

    var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"files\":[\"pipe\"]}", .{});
    defer parsed.deinit();
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(a);
    try expectError(
        error.InvalidFiles,
        readConfinedFilesBlock(a, io, root_real, parsed.value.object.get("files").?, &err_buf),
    );
    try std.testing.expect(std.mem.indexOf(u8, err_buf.items, "not a regular file") != null);
}

test "mcp_stdio: commitSessionTurn refuses a partial turn at MAX_SESSION_MESSAGES" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    ctx.sessions_mu.lockUncancelable(io);
    const id_copy = try a.dupe(u8, "s1");
    try ctx.sessions.append(a, .{ .id = id_copy });
    const s = &ctx.sessions.items[0];
    for (0..MAX_SESSION_MESSAGES - 1) |_| {
        const rc = try a.dupe(u8, "user");
        const cc = try a.dupe(u8, "x");
        try s.messages.append(a, .{ .role = rc, .content = cc });
    }
    ctx.sessions_mu.unlock(io);

    const msgs = [_]ChatMessage{.{ .role = @constCast("user"), .content = @constCast("hi") }};
    try expectError(error.SessionFull, ctx.commitSessionTurn("s1", &msgs, "reply"));
    // No partial mutation: the session still holds exactly the pre-turn messages.
    try std.testing.expectEqual(MAX_SESSION_MESSAGES - 1, ctx.sessions.items[0].messages.items.len);
}

test "mcp_stdio: commitSessionTurn is atomic and leak-free on OOM for new and existing sessions" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const delta = [_]ChatMessage{
        .{ .role = @constCast("system"), .content = @constCast("sys") },
        .{ .role = @constCast("user"), .content = @constCast("hello") },
    };

    // 1. New session OOM sweep: every failing allocation leaves 0 sessions and 0 leaked bytes.
    const needed_new = blk: {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        const start_idx = fa.alloc_index;
        const n = try ctx.commitSessionTurn("s-new", &delta, "reply");
        try std.testing.expectEqual(@as(usize, 3), n);
        break :blk fa.alloc_index - start_idx;
    };
    try std.testing.expect(needed_new >= 6);
    for (0..needed_new) |offset| {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        fa.fail_index = fa.alloc_index + offset;
        try expectError(error.OutOfMemory, ctx.commitSessionTurn("s-new", &delta, "reply"));
        try std.testing.expectEqual(@as(usize, 0), ctx.sessions.items.len);
    }

    // 2. Existing session OOM sweep: every failing allocation keeps prior message count exact.
    const needed_existing = blk: {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        _ = try ctx.commitSessionTurn("s-ex", delta[1..], "first");
        const start_idx = fa.alloc_index;
        const n = try ctx.commitSessionTurn("s-ex", &delta, "second");
        try std.testing.expectEqual(@as(usize, 5), n);
        break :blk fa.alloc_index - start_idx;
    };
    try std.testing.expect(needed_existing >= 6);
    for (0..needed_existing) |offset| {
        var fa = std.testing.FailingAllocator.init(a, .{});
        var ctx = try ServerCtx.init(fa.allocator(), io, "http://127.0.0.1:1", ".", null, &builtin_tools, false, null);
        defer ctx.deinit();
        _ = try ctx.commitSessionTurn("s-ex", delta[1..], "first");
        fa.fail_index = fa.alloc_index + offset;
        try expectError(error.OutOfMemory, ctx.commitSessionTurn("s-ex", &delta, "second"));
        try std.testing.expectEqual(@as(usize, 1), ctx.sessions.items.len);
        try std.testing.expectEqual(@as(usize, 2), ctx.sessions.items[0].messages.items.len);
    }
}

test "mcp_stdio: agent_set_max_turns validates bounds, mutual exclusion, worker_id alias, live update, and exited error" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const raw_fd = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (raw_fd < 0) return error.SocketFailed;
    const listen_fd: posix.socket_t = @intCast(raw_fd);
    defer _ = std.c.close(listen_fd);
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
    if (std.c.listen(listen_fd, 8) != 0) return error.ListenFailed;
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    if (std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len) != 0) return error.BindFailed;
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const QuickMockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd_raw = std.c.accept(self.lfd, null, null);
                if (cfd_raw < 0) break;
                const cfd: posix.socket_t = @intCast(cfd_raw);
                defer _ = std.c.close(cfd);
                if (self.stop.load(.acquire)) break;
                if (comptime builtin.os.tag.isDarwin()) {
                    const nosig: c_int = 1;
                    _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&nosig), @sizeOf(c_int));
                }
                var req_buf: [65536]u8 = undefined;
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
                const sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
                    "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n";
                _ = std.c.write(cfd, sse.ptr, sse.len);
            }
        }
    };

    var mock = QuickMockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, QuickMockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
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

    var ctx = try ServerCtx.init(a, io, url, root_real, null, &builtin_tools, true, null);
    defer ctx.deinit();
    var cs: mcp_http.CancelSlot = .{};

    // 1. Validation rejects missing worker, mutual exclusion, out-of-range 0/513, and bad types.
    for ([_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\"}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":16,\"max_turns\":64}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":513}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"max_turns\":0}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"max_turns\":513}}}",
        "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"w1\",\"delta\":16,\"resume\":\"yes\"}}}",
    }) |bad_req| {
        const resp = (try dispatchJsonRpcLineSync(&ctx, bad_req, &cs)).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_set_max_turns:bad_arg");
    }

    // Unknown worker returns WorkerNotFound error.
    {
        const resp = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"ghost\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(resp);
        try expectContains(resp, "\"isError\":true", "agent_set_max_turns:not_found");
        try expectContains(resp, "WorkerNotFound", "agent_set_max_turns:not_found_tag");
    }

    // 2. Spawn worker (`max_turns = 12`), wait for idle, update via `worker` (`delta`) and `worker_id` alias (`max_turns` + `resume`).
    {
        const sp = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"budgetee\",\"prompt\":\"hi\",\"model\":\"mock\",\"max_turns\":12}}}",
            &cs,
        )).?;
        defer a.free(sp);
        try expectContains(sp, "\"isError\":false", "agent_set_max_turns:spawn");

        const st = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"budgetee\",\"wait_ms\":3000}}}",
            &cs,
        )).?;
        defer a.free(st);
        try expectContains(st, "idle", "agent_set_max_turns:idle1");

        // Update via `worker` + `delta` (12 -> 44, no resume).
        const up1 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"budgetee\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(up1);
        try expectContains(up1, "\"isError\":false", "agent_set_max_turns:up1_ok");
        try expectContains(up1, "\\\"turn_budget\\\":44", "agent_set_max_turns:up1_budget");
        try expectContains(up1, "\\\"max_turns\\\":44", "agent_set_max_turns:up1_max");
        try expectContains(up1, "\\\"resumed\\\":false", "agent_set_max_turns:up1_no_resume");

        // Update via `worker_id` alias + explicit `max_turns: 200` + `resume: true`.
        const up2 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker_id\":\"budgetee\",\"max_turns\":200,\"resume\":true}}}",
            &cs,
        )).?;
        defer a.free(up2);
        try expectContains(up2, "\"isError\":false", "agent_set_max_turns:up2_ok");
        try expectContains(up2, "\\\"turn_budget\\\":200", "agent_set_max_turns:up2_budget");
        try expectContains(up2, "\\\"max_turns\\\":200", "agent_set_max_turns:up2_max");
        try expectContains(up2, "\\\"resumed\\\":true", "agent_set_max_turns:up2_resumed");

        // Wait for resumed turn to settle to idle, terminate worker, and confirm exited error.
        const st2 = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"budgetee\",\"wait_ms\":3000}}}",
            &cs,
        )).?;
        defer a.free(st2);
        try expectContains(st2, "idle", "agent_set_max_turns:idle2");

        const term = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_abort\",\"arguments\":{\"worker_id\":\"budgetee\",\"terminate\":true}}}",
            &cs,
        )).?;
        defer a.free(term);
        try expectContains(term, "\"isError\":false", "agent_set_max_turns:term");

        const after_exit = (try dispatchJsonRpcLineSync(
            &ctx,
            "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_set_max_turns\",\"arguments\":{\"worker\":\"budgetee\",\"delta\":32}}}",
            &cs,
        )).?;
        defer a.free(after_exit);
        try expectContains(after_exit, "\"isError\":true", "agent_set_max_turns:exited_err");
        try expectContains(after_exit, "WorkerNotRunning", "agent_set_max_turns:exited_tag");
    }
}

test "mcp_stdio: dispatchJsonRpcLineSync never drops a JSON-RPC request id into null on OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const req = "{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"tools/call\",\"params\":{\"name\":\"board_read\",\"arguments\":{}}}";
    var saw_ok = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
        defer ctx.deinit();

        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        ctx.allocator = fa.allocator();
        defer ctx.allocator = a;

        var cs: mcp_http.CancelSlot = .{};
        if (dispatchJsonRpcLineSync(&ctx, req, &cs)) |resp_opt| {
            // A request with an id MUST NOT return null (notification / 202 Accepted) on OOM!
            const resp = resp_opt orelse return error.TestUnexpectedResult;
            defer fa.allocator().free(resp);
            try expectContains(resp, "\"id\":42", "oom_id_preserved");
            saw_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try std.testing.expect(saw_ok and fail_idx >= 2);

    // Notifications must still return null (never an error response).
    {
        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
        defer ctx.deinit();
        var cs: mcp_http.CancelSlot = .{};
        try std.testing.expectEqual(@as(?[]u8, null), try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}", &cs));
        try std.testing.expectEqual(@as(?[]u8, null), try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"method\":\"custom/notify\"}", &cs));
    }

    // Stdio mode fallback: when a Responder never emits (e.g. OOM inside a tool handler),
    // sendFallbackInternalError writes a valid JSON-RPC -32603 line with zero heap allocations,
    // preserving both short and long (>512 byte) JSON-RPC ids intact.
    {
        var pfd: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&pfd));
        const rfd = pfd[0];
        const wfd = pfd[1];
        defer _ = std.c.close(rfd);
        const wfile: std.Io.File = .{ .handle = wfd, .flags = .{ .nonblocking = false } };

        var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, wfile);
        defer ctx.deinit();

        var long_id_buf: [650]u8 = undefined;
        long_id_buf[0] = '"';
        @memset(long_id_buf[1 .. long_id_buf.len - 1], 'x');
        long_id_buf[long_id_buf.len - 1] = '"';
        const long_id = long_id_buf[0..];

        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        ctx.allocator = fa.allocator();
        defer ctx.allocator = a;

        var replied = false;
        const resp: Responder = .{ .ctx = &ctx, .id_json = "99", .replied = &replied };
        resp.sendToolText("cannot allocate under OOM", false);
        try std.testing.expect(!replied);
        resp.sendFallbackInternalError();
        try std.testing.expect(replied);

        var long_replied = false;
        const long_resp: Responder = .{ .ctx = &ctx, .id_json = long_id, .replied = &long_replied };
        long_resp.sendFallbackInternalError();
        try std.testing.expect(long_replied);
        _ = std.c.close(wfd);

        const line = (try readLineFromFd(a, rfd)) orelse return error.TestUnexpectedResult;
        defer a.free(line);
        try expectContains(line, "\"id\":99", "fallback_id");
        try expectContains(line, "\"code\":-32603", "fallback_code");

        const long_line = (try readLineFromFd(a, rfd)) orelse return error.TestUnexpectedResult;
        defer a.free(long_line);
        try expectContains(long_line, long_id, "fallback_long_id");
        try expectContains(long_line, "\"code\":-32603", "fallback_long_code");
        var parsed = try std.json.parseFromSlice(std.json.Value, a, long_line, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(long_id[1 .. long_id.len - 1], parsed.value.object.get("id").?.string);
    }
}

test "mcp_stdio: 1.10 minimal 2-tool interface (board + fleet) schemas, worker isolation, all actions, and legacy dispatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. CLI flag parsing for `--mcp-legacy-tools`.
    {
        const opts_default = try parseOptions(&.{ "--url", "http://127.0.0.1:12345" });
        try std.testing.expect(!opts_default.legacy_tools);
        const opts_legacy = try parseOptions(&.{ "--url", "http://127.0.0.1:12345", "--mcp-legacy-tools" });
        try std.testing.expect(opts_legacy.legacy_tools);
    }

    // 2. Default tools/list exposes EXACTLY 2 lean tools (`board`, `fleet`); direct-only exposes ONLY `board`.
    {
        const full_json = try formatToolsListJson(a, &minimal_tools);
        defer a.free(full_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, full_json, .{});
        defer parsed.deinit();
        const tools = parsed.value.object.get("tools").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), tools.len);
        try std.testing.expectEqualStrings("board", tools[0].object.get("name").?.string);
        try std.testing.expectEqualStrings("fleet", tools[1].object.get("name").?.string);

        const direct_json = try formatToolsListJson(a, minimal_direct_tools);
        defer a.free(direct_json);
        var dp = try std.json.parseFromSlice(std.json.Value, a, direct_json, .{});
        defer dp.deinit();
        const dtools = dp.value.object.get("tools").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), dtools.len);
        try std.testing.expectEqualStrings("board", dtools[0].object.get("name").?.string);

        // Hard security invariant: native worker OpenAI tool schemas NEVER expose `fleet`!
        var worker_schema: std.ArrayList(u8) = .empty;
        defer worker_schema.deinit(a);
        try worker_tools.appendToolsJson(a, &worker_schema, worker_tools.ToolAllowlist.parse(null, true));
        try std.testing.expect(std.mem.indexOf(u8, worker_schema.items, "\"fleet\"") == null);
    }

    // 3. Spin up loopback mock server answering `/v1/models` and `/v1/chat/completions`.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var baddr: posix.sockaddr.in = .{ .family = posix.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&baddr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound: posix.sockaddr.in = undefined;
    var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound), &blen));
    const mock_port = std.mem.bigToNative(u16, bound.port);

    const MockSrv = struct {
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
                const n = std.c.read(cfd, &buf, buf.len);
                const req = if (n > 0) buf[0..@intCast(n)] else "";
                if (std.mem.indexOf(u8, req, "GET /v1/models") != null) {
                    const body = "{\"object\":\"list\",\"data\":[{\"id\":\"mock-4bpw\",\"loaded\":true,\"max_model_len\":65536}]}";
                    var hbuf: [256]u8 = undefined;
                    const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                } else {
                    const sse =
                        "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n" ++
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":600,\"completion_tokens\":10}}\n\n" ++
                        "data: [DONE]\n\n";
                    var hbuf: [256]u8 = undefined;
                    const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{sse.len}) catch continue;
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    _ = std.c.write(cfd, sse.ptr, sse.len);
                }
            }
        }
    };
    var mock = MockSrv{ .lfd = listen_fd };
    const mt = try std.Thread.spawn(.{}, MockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        mt.join();
    }
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{mock_port});
    defer a.free(url);

    // 4. `fleet` is strictly rejected when `allow_files == false`.
    {
        var restricted = try ServerCtx.init(a, io, url, "", null, minimal_direct_tools, false, null);
        defer restricted.deinit();
        var cs: mcp_http.CancelSlot = .{};
        const r = (try dispatchJsonRpcLineSync(&restricted, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"status\"}}}", &cs)).?;
        defer a.free(r);
        try expectContains(r, "-32602", "restricted_fleet_refused");
    }

    // 5. Full `board` + `fleet` 2-tool dispatch + backwards-compatible legacy tool dispatch on minimal ServerCtx!
    var ctx = try ServerCtx.init(a, io, url, root_real, null, &minimal_tools, true, null);
    defer ctx.deinit();
    ctx.attachBoardHooks();
    var cs: mcp_http.CancelSlot = .{};

    // `board` post x3 -> `board` read with `seqs: [1, 3]` -> `board` wait with `mentions_only: true`.
    {
        const p1 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"post\",\"agent\":\"alice\",\"text\":\"first\"}}}", &cs)).?;
        defer a.free(p1);
        try expectContains(p1, "\"isError\":false", "board:post1");
        const p2 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"post\",\"agent\":\"bob\",\"text\":\"second\"}}}", &cs)).?;
        defer a.free(p2);
        try expectContains(p2, "\"isError\":false", "board:post2");
        const p3 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"post\",\"agent\":\"alice\",\"text\":\"@coordinator third\"}}}", &cs)).?;
        defer a.free(p3);
        try expectContains(p3, "\"isError\":false", "board:post3");

        const r_seqs = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"read\",\"seqs\":[1,3]}}}", &cs)).?;
        defer a.free(r_seqs);
        try expectContains(r_seqs, "\"isError\":false", "board:read_seqs");
        try expectContains(r_seqs, "first", "board:read_seqs_1");
        try expectContains(r_seqs, "third", "board:read_seqs_3");
        try std.testing.expect(std.mem.indexOf(u8, r_seqs, "second") == null);

        const r_wait = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"wait\",\"since\":0,\"mentions_only\":true,\"timeout_ms\":100}}}", &cs)).?;
        defer a.free(r_wait);
        try expectContains(r_wait, "\"isError\":false", "board:wait");
        try expectContains(r_wait, "\\\"timed_out\\\":false", "board:wait_woke_on_coordinator");

        // Empty `agent: ""` or `mention: ""` with `mentions_only: true` MUST default to `@coordinator`
        // (and NOT fall back to waking on arbitrary non-coordinator posts)!
        const p4 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":51,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"post\",\"agent\":\"bob\",\"text\":\"no mention here\"}}}", &cs)).?;
        defer a.free(p4);
        const w_empty_agent = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":52,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"wait\",\"since\":3,\"mentions_only\":true,\"agent\":\"\",\"timeout_ms\":30}}}", &cs)).?;
        defer a.free(w_empty_agent);
        try expectContains(w_empty_agent, "\\\"timed_out\\\":true", "board:wait_empty_agent_filters");
        const w_empty_mention = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":53,\"method\":\"tools/call\",\"params\":{\"name\":\"board\",\"arguments\":{\"action\":\"wait\",\"since\":3,\"mentions_only\":true,\"mention\":\"\",\"timeout_ms\":30}}}", &cs)).?;
        defer a.free(w_empty_mention);
        try expectContains(w_empty_mention, "\\\"timed_out\\\":true", "board:wait_empty_mention_filters");
    }

    // `fleet` models, spawn (with explicit model discovering max_model_len=65536), status, steer, budget, compact, pause, resume, log, abort, delete!
    {
        const fm = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"models\"}}}", &cs)).?;
        defer a.free(fm);
        try expectContains(fm, "\"isError\":false", "fleet:models");
        try expectContains(fm, "mock-4bpw", "fleet:models_id");

        const fsp = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"spawn\",\"name\":\"scout\",\"model\":\"mock-4bpw\",\"prompt\":\"scan\",\"preset\":\"researcher\",\"compact_at\":85}}}", &cs)).?;
        defer a.free(fsp);
        try expectContains(fsp, "\"isError\":false", "fleet:spawn");
        try expectContains(fsp, "read_only", "fleet:spawn_ro");

        const fst = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"status\",\"target\":\"scout\",\"wait_ms\":3000}}}", &cs)).?;
        defer a.free(fst);
        try expectContains(fst, "\"isError\":false", "fleet:status");
        try expectContains(fst, "\\\"max_context_tokens\\\":65536", "fleet:spawn_discovered_max_ctx");

        const fstr = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"steer\",\"target\":\"scout\",\"text\":\"continue\"}}}", &cs)).?;
        defer a.free(fstr);
        try expectContains(fstr, "\"isError\":false", "fleet:steer");
        const fst2 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":131,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"status\",\"target\":\"scout\",\"wait_ms\":3000}}}", &cs)).?;
        defer a.free(fst2);

        const fbud = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"budget\",\"target\":\"scout\",\"delta\":16}}}", &cs)).?;
        defer a.free(fbud);
        try expectContains(fbud, "\"isError\":false", "fleet:budget");

        const fpau = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"pause\",\"target\":\"scout\"}}}", &cs)).?;
        defer a.free(fpau);
        try expectContains(fpau, "\\\"paused\\\":true", "fleet:pause");

        const fcmp = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"compact\",\"target\":\"scout\"}}}", &cs)).?;
        defer a.free(fcmp);
        try expectContains(fcmp, "\\\"queued\\\":true", "fleet:compact");

        const fres = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"resume\",\"target\":\"scout\"}}}", &cs)).?;
        defer a.free(fres);
        try expectContains(fres, "\\\"resumed\\\":true", "fleet:resume");
        const fst3 = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":171,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"status\",\"target\":\"scout\",\"wait_ms\":3000}}}", &cs)).?;
        defer a.free(fst3);

        const flog = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":18,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"log\",\"target\":\"scout\",\"limit\":20}}}", &cs)).?;
        defer a.free(flog);
        try expectContains(flog, "\"isError\":false", "fleet:log");

        // Delete refuses live worker; abort target="all" terminates it; delete target="ended" removes it!
        const fdel_err = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":19,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"delete\",\"target\":\"scout\"}}}", &cs)).?;
        defer a.free(fdel_err);
        try expectContains(fdel_err, "\"isError\":true", "fleet:delete_active_refused");

        const fab = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":20,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"abort\",\"target\":\"all\"}}}", &cs)).?;
        defer a.free(fab);
        try expectContains(fab, "\\\"aborted\\\":1", "fleet:abort_all");

        const fdel = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"fleet\",\"arguments\":{\"action\":\"delete\",\"target\":\"ended\"}}}", &cs)).?;
        defer a.free(fdel);
        try expectContains(fdel, "\\\"deleted\\\":1", "fleet:delete_ended");
    }

    // 6. Legacy tool names (`board_post`, `agent_spawn`, `agent_status`, `agent_abort`) STILL dispatch cleanly
    //    even when ServerCtx advertises ONLY the 2-tool `minimal_tools` surface!
    {
        const leg_post = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":30,\"method\":\"tools/call\",\"params\":{\"name\":\"board_post\",\"arguments\":{\"agent\":\"coordinator\",\"text\":\"legacy ok\"}}}", &cs)).?;
        defer a.free(leg_post);
        try expectContains(leg_post, "\"isError\":false", "legacy:board_post");

        const leg_sp = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":31,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_spawn\",\"arguments\":{\"name\":\"legw\",\"prompt\":\"hi\",\"model\":\"mock-4bpw\"}}}", &cs)).?;
        defer a.free(leg_sp);
        try expectContains(leg_sp, "\"isError\":false", "legacy:agent_spawn");

        const leg_st = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":32,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_status\",\"arguments\":{\"worker_id\":\"legw\",\"wait_ms\":3000}}}", &cs)).?;
        defer a.free(leg_st);
        try expectContains(leg_st, "\"isError\":false", "legacy:agent_status");

        const leg_ab = (try dispatchJsonRpcLineSync(&ctx, "{\"jsonrpc\":\"2.0\",\"id\":33,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_abort\",\"arguments\":{\"worker_id\":\"legw\",\"terminate\":true}}}", &cs)).?;
        defer a.free(leg_ab);
        try expectContains(leg_ab, "\"isError\":false", "legacy:agent_abort");
    }
}

test "stdio: JSON-RPC echoes exact numeric ID tokens" {
    const a = std.testing.allocator;
    var ctx = try ServerCtx.init(a, std.testing.io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    var slot: mcp_http.CancelSlot = .{};
    inline for (.{ "1e-400", "0", "9007199254740993.0", "9007199254740992.0", "1.5", "1e2", "-0.0", "99999999999999999999999" }) |id| {
        const request = "{\"jsonrpc\":\"2.0\",\"id\":" ++ id ++ ",\"method\":\"ping\"}";
        const response = (try dispatchJsonRpcLineSync(&ctx, request, &slot)).?;
        defer a.free(response);
        try expectContains(response, "\"id\":" ++ id ++ ",", "ping");
    }
}

test "stdio: formatJsonRpcId rejects nonfinite floats and malformed number tokens" {
    const a = std.testing.allocator;
    for ([_]std.json.Value{
        .{ .float = std.math.inf(f64) },
        .{ .float = std.math.nan(f64) },
        .{ .number_string = "01" },
        .{ .number_string = "1e+" },
    }) |value| {
        const id = try sut.formatJsonRpcId(a, value);
        defer a.free(id);
        try std.testing.expectEqualStrings("null", id);
    }
}

test "stdio: notifications/cancelled isolates distinct numeric request IDs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = try ServerCtx.init(a, io, "http://127.0.0.1:1", "/tmp", null, &builtin_tools, false, null);
    defer ctx.deinit();

    inline for (.{ .{ "1e-400", "0" }, .{ "1.5", "2.5" } }) |pair| {
        const target = try sut.formatJsonRpcId(a, .{ .number_string = pair[0] });
        defer a.free(target);
        const other = try sut.formatJsonRpcId(a, .{ .number_string = pair[1] });
        defer a.free(other);
        var first: mcp_http.CancelSlot = .{};
        var second: mcp_http.CancelSlot = .{};
        try ctx.registerCall(target, &first);
        defer ctx.unregisterCall(&first);
        try ctx.registerCall(other, &second);
        defer ctx.unregisterCall(&second);

        var slot: mcp_http.CancelSlot = .{};
        const notification = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":" ++ pair[0] ++ "}}";
        const response = try dispatchJsonRpcLineSync(&ctx, notification, &slot);
        try std.testing.expect(response == null);
        try std.testing.expect(first.isCancelled(io));
        try std.testing.expect(!second.isCancelled(io));
    }
}
