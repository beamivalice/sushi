//! Pure-Zig MLX-free loopback HTTP/1.1 client & atomic file helper shared by `sushi mcp`,
//! `sushi svg`, and `repl_tools.image_to_svg`.
//!
//! Exposes an optional `CancelSlot` (`std.atomic.Value(i32)` storing the live socket fd) so
//! callers like `sushi mcp`'s `notifications/cancelled` handler can `std.posix.shutdown(fd, .both)`
//! from the reader thread to abort an in-flight GPU trace within milliseconds.
const std = @import("std");
const posix = std.posix;

pub const CancelSlot = struct {
    fd: std.atomic.Value(i32) = .init(-1),

    pub fn bind(self: *CancelSlot, sock: posix.socket_t) void {
        self.fd.store(@intCast(sock), .release);
    }

    pub fn clear(self: *CancelSlot) void {
        self.fd.store(-1, .release);
    }

    pub fn cancel(self: *CancelSlot) void {
        const fd = self.fd.load(.acquire);
        if (fd >= 0) {
            _ = std.c.shutdown(fd, std.c.SHUT.RDWR);
        }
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
    return .{ .host = host, .port = port, .base_path = base_path };
}

/// Sniffs raster image MIME type from magic bytes (falls back to `image/png` if unknown).
pub fn sniffImageMime(bytes: []const u8) []const u8 {
    if (bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a })) return "image/png";
    if (bytes.len >= 3 and bytes[0] == 0xff and bytes[1] == 0xd8 and bytes[2] == 0xff) return "image/jpeg";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP")) return "image/webp";
    if (bytes.len >= 6 and (std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a"))) return "image/gif";
    if (bytes.len >= 2 and bytes[0] == 'B' and bytes[1] == 'M') return "image/bmp";
    return "image/png";
}

pub const HttpResponse = struct {
    status: u16,
    body: []u8,

    pub fn deinit(self: HttpResponse, allocator: std.mem.Allocator) void {
        allocator.free(self.body);
    }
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
        if (n < 0) return error.ConnectionClosed;
        if (n == 0) return error.ConnectionClosed;
        off += @intCast(n);
    }
}

fn decodeChunked(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse break;
        const size_line = std.mem.trim(u8, raw[pos..crlf], " \t");
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const sz = std.fmt.parseInt(usize, size_line[0..semi], 16) catch return error.BadHttpResponse;
        pos = crlf + 2;
        if (sz == 0) break;
        if (pos + sz > raw.len) return error.BadHttpResponse;
        try out.appendSlice(allocator, raw[pos .. pos + sz]);
        pos += sz;
        if (pos + 2 <= raw.len and raw[pos] == '\r' and raw[pos + 1] == '\n') pos += 2;
    }
    return out.toOwnedSlice(allocator);
}

/// Sends a single HTTP/1.1 request (`Connection: close`) over TCP to `base_url` + `path_and_query`.
pub fn request(
    allocator: std.mem.Allocator,
    base_url: []const u8,
    method: []const u8,
    path_and_query: []const u8,
    content_type: ?[]const u8,
    accept: []const u8,
    api_key: ?[]const u8,
    body: []const u8,
    cancel_slot: ?*CancelSlot,
) !HttpResponse {
    const u = try parseHttpUrl(base_url);
    const ip4 = parseIp4(u.host) orelse return error.UnsupportedHost;

    const sock_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (sock_raw < 0) return error.SocketFailed;
    const sock: posix.socket_t = @intCast(sock_raw);
    defer _ = std.c.close(sock);

    if (cancel_slot) |cs| cs.bind(sock);
    defer if (cancel_slot) |cs| cs.clear();

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, u.port),
        .addr = @bitCast(ip4),
    };
    if (std.c.connect(sock, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) {
        return error.ConnectionRefused;
    }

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

    try writeAllFd(sock, hdr.items);
    if (body.len > 0) try writeAllFd(sock, body);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(allocator);
    var buf: [16384]u8 = undefined;
    const max_resp_bytes: usize = 64 * 1024 * 1024;
    while (true) {
        const n = std.c.read(sock, &buf, buf.len);
        if (n < 0) return error.ConnectionClosed;
        if (n == 0) break;
        if (raw.items.len + @as(usize, @intCast(n)) > max_resp_bytes) return error.ResponseTooLarge;
        try raw.appendSlice(allocator, buf[0..@intCast(n)]);
    }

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

    const is_chunked = std.ascii.findIgnoreCase(head, "transfer-encoding: chunked") != null;
    const body_out = if (is_chunked)
        try decodeChunked(allocator, resp_body_raw)
    else
        try allocator.dupe(u8, resp_body_raw);
    return .{ .status = status, .body = body_out };
}

/// Writes `content` atomically to `abs_path` via sibling `.tmp` + `rename`, creating parent directories if needed.
pub fn writeFileAtomic(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(abs_path)) |dir_name| {
        if (dir_name.len > 0) {
            std.Io.Dir.createDirAbsolute(io, dir_name, .default_dir) catch |err| switch (err) {
                error.PathAlreadyExists => {},
                else => {},
            };
        }
    }
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.sushi-tmp.{d}", .{ abs_path, std.Io.Timestamp.now(io, .real).toNanoseconds() });
    defer allocator.free(tmp_path);

    {
        var f = try std.Io.Dir.createFileAbsolute(io, tmp_path, .{ .truncate = true });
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
    const tmp_z = try allocator.dupeSentinel(u8, tmp_path, 0);
    defer allocator.free(tmp_z);
    const dst_z = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(dst_z);
    if (std.c.rename(tmp_z.ptr, dst_z.ptr) != 0) {
        std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};
        return error.RenameFailed;
    }
}

pub const TraceOptions = struct {
    base_url: []const u8,
    api_key: ?[]const u8 = null,
    image_path: []const u8,
    output_path: []const u8,
    model: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    seed: ?u64 = null,
    cancel_slot: ?*CancelSlot = null,
};

/// Reads `opts.image_path`, POSTs raw image bytes to `POST /v1/svg/trace`, atomically writes the
/// resulting SVG to `opts.output_path`, and returns a short human/agent summary string (owned).
pub fn traceImageToFile(allocator: std.mem.Allocator, io: std.Io, opts: TraceOptions) ![]u8 {
    var f = try std.Io.Dir.openFileAbsolute(io, opts.image_path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    if (stat.size == 0) return error.EmptyImage;
    if (stat.size > 32 * 1024 * 1024) return error.ImageTooLarge;
    const img_bytes = try allocator.alloc(u8, @intCast(stat.size));
    defer allocator.free(img_bytes);
    var rbuf: [8192]u8 = undefined;
    var r = f.reader(io, &rbuf);
    try r.interface.readSliceAll(img_bytes);

    var path_q: std.ArrayList(u8) = .empty;
    defer path_q.deinit(allocator);
    try path_q.appendSlice(allocator, "/v1/svg/trace");
    var sep: u8 = '?';
    if (opts.model) |m| if (m.len > 0) {
        try path_q.print(allocator, "{c}model={s}", .{ sep, m });
        sep = '&';
    };
    if (opts.max_tokens) |mt| {
        try path_q.print(allocator, "{c}max_tokens={d}", .{ sep, mt });
        sep = '&';
    }
    if (opts.temperature) |temp| {
        try path_q.print(allocator, "{c}temperature={d:.3}", .{ sep, temp });
        sep = '&';
    }
    if (opts.seed) |sd| {
        try path_q.print(allocator, "{c}seed={d}", .{ sep, sd });
    }

    const resp = try request(
        allocator,
        opts.base_url,
        "POST",
        path_q.items,
        sniffImageMime(img_bytes),
        "application/json",
        opts.api_key,
        img_bytes,
        opts.cancel_slot,
    );
    defer resp.deinit(allocator);

    if (resp.status != 200) {
        return std.fmt.allocPrint(allocator, "error: /v1/svg/trace returned HTTP {d}: {s}", .{
            resp.status,
            resp.body[0..@min(resp.body.len, 256)],
        });
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, resp.body, .{}) catch
        return std.fmt.allocPrint(allocator, "error: /v1/svg/trace returned invalid JSON", .{});
    defer parsed.deinit();
    if (parsed.value != .object) return std.fmt.allocPrint(allocator, "error: /v1/svg/trace response was not an object", .{});

    const svg_v = parsed.value.object.get("svg") orelse return std.fmt.allocPrint(allocator, "error: /v1/svg/trace response missing svg", .{});
    if (svg_v != .string) return std.fmt.allocPrint(allocator, "error: /v1/svg/trace svg field was not a string", .{});
    try writeFileAtomic(allocator, io, opts.output_path, svg_v.string);

    const view_box = if (parsed.value.object.get("viewBox")) |v| (if (v == .string) v.string else "0 0 1024 1024") else "0 0 1024 1024";
    const valid = if (parsed.value.object.get("valid_xml")) |v| (v == .bool and v.bool) else false;
    const truncated = if (parsed.value.object.get("truncated")) |v| (v == .bool and v.bool) else false;
    const elem_count: i64 = if (parsed.value.object.get("element_count")) |v| (if (v == .integer) v.integer else 0) else 0;
    const model_name = if (parsed.value.object.get("model")) |v| (if (v == .string) v.string else "unlimited_svg") else "unlimited_svg";
    return std.fmt.allocPrint(
        allocator,
        "wrote {s} ({d} bytes, {d} SVG elements, viewBox=\"{s}\", valid_xml={}, truncated={}, model={s})",
        .{ opts.output_path, svg_v.string.len, elem_count, view_box, valid, truncated, model_name },
    );
}

test "svg_http_client: parseHttpUrl and sniffImageMime" {
    const u = try parseHttpUrl("http://127.0.0.1:8080/");
    try std.testing.expectEqualStrings("127.0.0.1", u.host);
    try std.testing.expectEqual(@as(u16, 8080), u.port);
    try std.testing.expectEqualStrings("", u.base_path);

    try std.testing.expectEqualStrings("image/png", sniffImageMime(&.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a }));
    try std.testing.expectEqualStrings("image/jpeg", sniffImageMime(&.{ 0xff, 0xd8, 0xff, 0xe0 }));
    try std.testing.expectEqualStrings("image/webp", sniffImageMime("RIFF\x00\x00\x00\x00WEBP"));
}
