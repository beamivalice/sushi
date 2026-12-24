//! Local-only web-tools HTTP bridge (`POST /v1/tools`) extracted from
//! `server.zig`. Shares the REPL tool pack's confinement rules and adds a
//! strict loopback + Origin guard for the embedded browser chat page.
//!
//! Strictly MLX-free and host-tier (`src/tests_host.zig`).
const std = @import("std");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const http_head = @import("http_head.zig");
const server_state = @import("server_state.zig");
const repl_tools = @import("repl_tools.zig");

/// The browser orchestrates calls; this local-only bridge shares the REPL's restrictions.
pub fn handleWebTools(allocator: std.mem.Allocator, stream: *http_conn.Conn, headers: []const u8, body: []const u8) !void {
    if (!std.mem.eql(u8, http_head.requestLine(headers).method, "POST")) {
        return http_conn.sendMethodNotAllowed(allocator, stream, "/v1/tools", "POST");
    }
    var origin_it = http_head.fields(headers, "origin");
    const origin = origin_it.next() orelse "";
    const duplicate_origin = origin_it.next() != null;
    if (duplicate_origin or !http_conn.peerIsLoopback(stream) or !http.isLoopbackHost(server_state.shared().listen_host) or
        !http.originMatches(origin, server_state.shared().listen_host, server_state.shared().listen_port))
    {
        return http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "Tools require this Mac's chat page Origin and a loopback server bind", 403);
    }
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Expected a JSON object", 400);
    defer parsed.deinit();
    if (parsed.value != .object) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Expected a JSON object", 400);
    const cwd = try std.Io.Dir.cwd().realPathFileAlloc(stream.io, ".", allocator);
    defer allocator.free(cwd);
    const directory = parsed.value.object.get("directory");
    if (directory) |d| {
        if (d != .string or !std.fs.path.isAbsolute(d.string))
            return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Directory must be an absolute folder path", 400);
    }
    const root = switch (try repl_tools.changeRoot(allocator, stream.io, cwd, cwd, if (directory) |d| d.string else cwd)) {
        .ok => |path| path,
        .missing => |reason| return http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found_error", reason, 404),
        .refused => |reason| return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400),
    };
    defer allocator.free(root);
    if (parsed.value.object.get("browse")) |browse| {
        if (browse != .bool) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Browse must be a boolean", 400);
        if (browse.bool) return sendWebToolFolders(allocator, stream, root);
    }
    const vision = if (parsed.value.object.get("vision")) |v| blk: {
        if (v != .bool) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Vision must be a boolean", 400);
        break :blk v.bool;
    } else false;
    if (parsed.value.object.get("write")) |w| {
        if (w != .bool) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Write must be a boolean", 400);
    }
    const writable = if (parsed.value.object.get("write")) |w| w.bool else false;
    const name = parsed.value.object.get("name");
    if (name == null) {
        const defs = try std.json.parseFromSlice(std.json.Value, allocator, repl_tools.definitionsJson(vision, writable), .{});
        defer defs.deinit();
        const json = try std.json.Stringify.valueAlloc(allocator, .{ .tools = defs.value, .root = root, .edit_default = server_state.shared().g_web_edit }, .{});
        defer allocator.free(json);
        return http_conn.sendResponse(stream, "200 OK", "application/json", json);
    }
    const args = parsed.value.object.get("arguments");
    if (name.? != .string or args == null or args.? != .string)
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Tool name and arguments must be strings", 400);
    const result = try repl_tools.run(.{ .allocator = allocator, .io = stream.io, .root = root, .vision = vision, .writable = writable }, name.?.string, args.?.string);
    defer result.deinit(allocator);
    const json = try std.json.Stringify.valueAlloc(allocator, result, .{});
    defer allocator.free(json);
    try http_conn.sendResponse(stream, "200 OK", "application/json", json);
}

/// Explicit folder-picker navigation, separate from the model's confined file tools.
fn sendWebToolFolders(allocator: std.mem.Allocator, stream: *http_conn.Conn, root: []const u8) !void {
    var dir = std.Io.Dir.openDirAbsolute(stream.io, root, .{ .iterate = true }) catch |err|
        return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", try repl_tools.folderOpenRefusal(err), 400);
    defer dir.close(stream.io);
    var directories = std.ArrayList([]u8).empty;
    defer {
        for (directories.items) |name| allocator.free(name);
        directories.deinit(allocator);
    }
    var iterator = dir.iterate();
    var truncated = false;
    while (iterator.next(stream.io) catch return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Cannot read this folder", 400)) |entry| {
        if (entry.kind != .directory or entry.name.len == 0 or entry.name[0] == '.' or repl_tools.isSecretName(entry.name)) continue;
        if (directories.items.len == 1000) {
            truncated = true;
            break;
        }
        const name = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(name);
        try directories.append(allocator, name);
    }
    std.mem.sortUnstable([]u8, directories.items, {}, struct {
        fn less(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    const json = try std.json.Stringify.valueAlloc(allocator, .{
        .root = root,
        .parent = std.fs.path.dirname(root) orelse root,
        .directories = directories.items,
        .truncated = truncated,
    }, .{});
    defer allocator.free(json);
    try http_conn.sendResponse(stream, "200 OK", "application/json", json);
}

// ── Tests (MLX-free, host tier) ──

fn invokeWebToolsForTest(origin: []const u8, body: []const u8) ![]u8 {
    const a = std.testing.allocator;
    const headers = try std.fmt.allocPrint(a, "POST /v1/tools HTTP/1.1\r\nOrigin: {s}\r\n", .{origin});
    defer a.free(headers);
    var sv: [2]std.posix.fd_t = undefined;
    if (std.c.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
    defer _ = std.c.close(sv[1]);
    var conn: http_conn.Conn = undefined;
    http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .loopback(0) } } }, std.testing.io);
    try handleWebTools(a, &conn, headers, body);
    _ = std.c.close(sv[0]);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    var buf: [16 * 1024]u8 = undefined;
    while (true) {
        const n = std.c.read(sv[1], &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(a, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(a);
}

test "web tools: list, confined execution, and browser origin guard" {
    const t = std.testing;
    const old_host = server_state.shared().listen_host;
    const old_port = server_state.shared().listen_port;
    defer {
        server_state.shared().listen_host = old_host;
        server_state.shared().listen_port = old_port;
    }
    server_state.shared().listen_host = "127.0.0.1";
    server_state.shared().listen_port = 12345;
    const Case = struct { origin: []const u8, body: []const u8, status: []const u8, contains: []const u8, lacks: []const u8 = "" };
    const write_call = "{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"../outside.md\\\",\\\"content\\\":\\\"x\\\"}\",\"write\":true}";
    const cases = [_]Case{
        .{ .origin = "http://localhost:12345", .body = "{}", .status = "200 OK", .contains = "web_search" },
        .{ .origin = "http://evil.test", .body = "{}", .status = "403 Forbidden", .contains = "Origin" },
        .{ .origin = "null", .body = "{}", .status = "403 Forbidden", .contains = "Origin" },
        .{ .origin = "http://localhost:12345", .body = "[]", .status = "400 Bad Request", .contains = "object" },
        .{ .origin = "http://localhost:12345", .body = "{\"browse\":true}", .status = "200 OK", .contains = "directories" },
        .{ .origin = "http://localhost:12345", .body = "{\"directory\":3}", .status = "400 Bad Request", .contains = "absolute" },
        .{ .origin = "http://localhost:12345", .body = "{\"directory\":\"/sushi-folder-does-not-exist\"}", .status = "404 Not Found", .contains = "no such folder" },
        .{ .origin = "http://localhost:12345", .body = "{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"../outside\\\"}\"}", .status = "200 OK", .contains = "refused" },
        .{ .origin = "http://localhost:12345", .body = "{\"name\":\"exec\",\"arguments\":\"{}\"}", .status = "200 OK", .contains = "unknown tool" },
        .{ .origin = "http://localhost:12345", .body = write_call, .status = "200 OK", .contains = "outside the folder" },
        .{ .origin = "http://localhost:12345", .body = "{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/hosts\\\",\\\"old_string\\\":\\\"a\\\",\\\"new_string\\\":\\\"b\\\"}\",\"write\":true}", .status = "200 OK", .contains = "outside the folder" },
        .{ .origin = "http://localhost:12345", .body = "{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"x.md\\\",\\\"content\\\":\\\"x\\\"}\"}", .status = "200 OK", .contains = "writing files is off" },
        .{ .origin = "http://localhost:12345", .body = "{}", .status = "200 OK", .contains = "\"edit_default\":false", .lacks = "write_file" },
        .{ .origin = "http://localhost:12345", .body = "{\"write\":true,\"vision\":true}", .status = "200 OK", .contains = "edit_file" },
        .{ .origin = "http://localhost:12345", .body = "{\"write\":\"yes\"}", .status = "400 Bad Request", .contains = "boolean" },
        .{ .origin = "http://evil.test", .body = write_call, .status = "403 Forbidden", .contains = "Origin" },
    };
    const old_edit = server_state.shared().g_web_edit;
    defer server_state.shared().g_web_edit = old_edit;
    for ([_]bool{ false, true }) |edit_default| {
        server_state.shared().g_web_edit = edit_default;
        const extra = [_]Case{.{ .origin = "http://localhost:12345", .body = "{}", .status = "200 OK", .contains = if (edit_default) "\"edit_default\":true" else "\"edit_default\":false", .lacks = "write_file" }};
        for (if (edit_default) &extra else &cases) |c| {
            const response = try invokeWebToolsForTest(c.origin, c.body);
            defer t.allocator.free(response);
            try t.expect(std.mem.indexOf(u8, response, c.status) != null);
            try t.expect(std.mem.indexOf(u8, http.responseBody(response), c.contains) != null);
            if (c.lacks.len > 0) try t.expect(std.mem.indexOf(u8, http.responseBody(response), c.lacks) == null);
        }
    }
}

test "web tools: the folder picker names why a folder will not open, and only a missing one is a 404" {
    const t = std.testing;
    const io = t.io;
    const old_host = server_state.shared().listen_host;
    const old_port = server_state.shared().listen_port;
    defer {
        server_state.shared().listen_host = old_host;
        server_state.shared().listen_port = old_port;
    }
    server_state.shared().listen_host = "127.0.0.1";
    server_state.shared().listen_port = 12345;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "Models/beamster");
    try tmp.dir.createDirPath(io, "locked");
    try tmp.dir.writeFile(io, .{ .sub_path = "notes.txt", .data = "hi\n" });
    try tmp.dir.setFilePermissions(io, "locked", .fromMode(0o000), .{});
    defer tmp.dir.setFilePermissions(io, "locked", .fromMode(0o755), .{}) catch {};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const Case = struct { sub: []const u8, status: []const u8, contains: []const u8 };
    for ([_]Case{
        .{ .sub = "Models/", .status = "200 OK", .contains = "\"directories\":[\"beamster\"]" },
        .{ .sub = "locked", .status = "400 Bad Request", .contains = "no permission to read this folder" },
        .{ .sub = "notes.txt", .status = "400 Bad Request", .contains = "not a folder" },
        .{ .sub = "missing", .status = "404 Not Found", .contains = "no such folder" },
    }) |c| {
        const body = try std.fmt.allocPrint(t.allocator, "{{\"browse\":true,\"directory\":\"{s}/{s}\"}}", .{ base, c.sub });
        defer t.allocator.free(body);
        const response = try invokeWebToolsForTest("http://localhost:12345", body);
        defer t.allocator.free(response);
        try t.expect(std.mem.indexOf(u8, response, c.status) != null);
        try t.expect(std.mem.indexOf(u8, http.responseBody(response), c.contains) != null);
    }
}

test "M-11: handleWebTools rejects non-POST methods such as OPTIONS without executing tools" {
    const t = std.testing;
    const old_host = server_state.shared().listen_host;
    const old_port = server_state.shared().listen_port;
    defer {
        server_state.shared().listen_host = old_host;
        server_state.shared().listen_port = old_port;
    }
    server_state.shared().listen_host = "127.0.0.1";
    server_state.shared().listen_port = 12345;
    for ([_][]const u8{ "OPTIONS", "GET" }) |method| {
        const headers = try std.fmt.allocPrint(t.allocator, "{s} /v1/tools HTTP/1.1\r\nOrigin: http://localhost:12345\r\n", .{method});
        defer t.allocator.free(headers);
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .loopback(0) } } }, t.io);
        try handleWebTools(t.allocator, &conn, headers, "{\"browse\":true}");
        _ = std.c.close(sv[0]);
        var out = std.ArrayList(u8).empty;
        defer out.deinit(t.allocator);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(t.allocator, buf[0..@intCast(n)]);
        }
        try t.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 405 "));
        try t.expect(std.mem.indexOf(u8, http.responseBody(out.items), "directories") == null);
    }
}

test "web tools: duplicate Origin headers fail closed regardless of case or loopback prefix" {
    const t = std.testing;
    const old_host = server_state.shared().listen_host;
    const old_port = server_state.shared().listen_port;
    defer {
        server_state.shared().listen_host = old_host;
        server_state.shared().listen_port = old_port;
    }
    server_state.shared().listen_host = "127.0.0.1";
    server_state.shared().listen_port = 12345;
    for ([_][]const u8{
        "POST /v1/tools HTTP/1.1\r\nOrigin: http://127.0.0.1:12345\r\nOrigin: https://evil.example\r\n\r\n",
        "POST /v1/tools HTTP/1.1\r\nOrigin:\t http://localhost:12345 \t\r\nORIGIN: http://localhost:12345\r\n\r\n",
        "POST /v1/tools HTTP/1.1\r\norigin: http://127.0.0.1:12345\r\nOrIgIn: \r\n\r\n",
    }) |headers| {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .loopback(0) } } }, t.io);
        try handleWebTools(t.allocator, &conn, headers, "{}");
        _ = std.c.close(sv[0]);
        var out = std.ArrayList(u8).empty;
        defer out.deinit(t.allocator);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(t.allocator, buf[0..@intCast(n)]);
        }
        try t.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 403 "));
        try t.expect(std.mem.indexOf(u8, http.responseBody(out.items), "Origin") != null);
    }
}
