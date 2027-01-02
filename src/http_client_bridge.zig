//! Sole owner of `std.http.Client` / `std.crypto.tls` HTTP client calls bridged from
//! `host_cli_ops.o` (`cli.zig`, `repl_tools.zig`, `bench.zig`, `launch.zig`) into `host_http.o`.
//!
//! Keeping all `std.http.Client` instantiations inside `host_http.o` (`update.zig`,
//! `pack_update.zig`, and this bridge) prevents Zig/LLVM from duplicating ~379 KB of
//! `std.crypto.tls` codegen into `host_cli_ops.o`, `mcp.o`, or `server_api.o`.
const std = @import("std");
const http_head = @import("http_head.zig");
const wft = @import("web_fetch_types.zig");

/// Execute a single buffered HTTP GET or POST request (non-keep-alive), enforcing
/// `opts.max_body_bytes` during streaming and never following redirects when `authorization` is set.
pub fn fetch(allocator: std.mem.Allocator, io: std.Io, opts: wft.FetchOptions) anyerror!wft.FetchResponse {
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var body_out: wft.BoundedAllocatingWriter = .init(allocator, opts.max_body_bytes);
    errdefer body_out.deinit();

    const method: std.http.Method = switch (opts.method) {
        .GET => .GET,
        .POST => .POST,
    };

    const res = client.fetch(.{
        .location = .{ .url = opts.url },
        .method = method,
        .payload = opts.payload,
        .keep_alive = false,
        .redirect_behavior = if (opts.unhandled_redirects or opts.authorization != null) .unhandled else @fromBackingInt(@intCast(3)),
        .headers = .{
            .content_type = if (opts.content_type) |ct| .{ .override = ct } else .default,
            .authorization = if (opts.authorization) |auth| .{ .override = auth } else .omit,
        },
        .response_writer = &body_out.writer,
    }) catch |err| {
        if (body_out.exceeded) return error.StreamTooLong;
        if (body_out.oom) return error.OutOfMemory;
        return err;
    };
    if (body_out.exceeded or body_out.written().len > opts.max_body_bytes) return error.StreamTooLong;
    const owned = try body_out.toOwnedSlice();
    return .{
        .status = @backingInt(res.status),
        .body = owned,
    };
}

/// Execute a streaming JSON POST request (used by `cli.zig` REPL and `--prompt`),
/// invoking `cb.on_head` with the HTTP status + optional trimmed `x-sushi-effort-notice`
/// header, then streaming each raw socket chunk immediately via `cb.on_chunk`.
pub fn streamPost(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    body: []const u8,
    authorization: ?[]const u8,
    cb: wft.StreamPostCallbacks,
) anyerror!void {
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var req = try client.request(.POST, try std.Uri.parse(url), .{
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
            .authorization = if (authorization) |v| .{ .override = v } else .omit,
        },
    });
    defer req.deinit();

    req.transfer_encoding = .{ .content_length = body.len };
    var request_body = try req.sendBodyUnflushed(&.{});
    try request_body.writer.writeAll(body);
    try request_body.end();
    try req.connection.?.flush();

    var head_buffer: [8192]u8 = undefined;
    var response = try req.receiveHead(&head_buffer);

    var notice: []const u8 = "";
    if (response.head.status == .ok) {
        var it = response.head.iterateHeaders();
        while (it.next()) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "x-sushi-effort-notice")) continue;
            const trimmed = std.mem.trim(u8, h.value, " \t");
            if (trimmed.len > 0) notice = trimmed;
            break;
        }
    }
    if (!cb.on_head(cb.ctx, @backingInt(response.head.status), notice.ptr, notice.len)) return;

    var read_buffer: [64 * 1024]u8 = undefined;
    const r = response.reader(&read_buffer);
    while (true) {
        if (r.bufferedLen() == 0) {
            r.fillMore() catch |err| switch (err) {
                error.EndOfStream => break,
                error.ReadFailed => return response.bodyErr() orelse error.ReadFailed,
            };
        }
        const chunk = r.buffered();
        if (chunk.len == 0) break;
        const keep_going = cb.on_chunk(cb.ctx, chunk.ptr, chunk.len);
        r.tossBuffered();
        if (!keep_going) break;
    }
}

/// Only true redirect status codes (301, 302, 303, 307, 308) require a `Location` header;
/// `304 Not Modified` (and other 3xx statuses) must not be treated as redirects.
pub fn isRedirectStatus(status: std.http.Status) bool {
    return switch (status) {
        .moved_permanently, .found, .see_other, .temporary_redirect, .permanent_redirect => true,
        else => false,
    };
}

/// Concatenated RFC 1952 §2.2 multi-member gzip reader over `std.compress.flate.Decompress`.
/// Loops across subsequent `0x1f 0x8b` members without modifying Zig stdlib.
pub const MultiGzipReader = struct {
    input: *std.Io.Reader,
    window_buf: []u8,
    flate: std.compress.flate.Decompress,
    reader: std.Io.Reader,

    const vtable: std.Io.Reader.VTable = .{
        .stream = stream,
    };

    pub fn init(input: *std.Io.Reader, window_buf: []u8) MultiGzipReader {
        return .{
            .input = input,
            .window_buf = window_buf,
            .flate = .init(input, .gzip, window_buf),
            .reader = .{
                .vtable = &vtable,
                .buffer = &.{},
                .seek = 0,
                .end = 0,
            },
        };
    }

    fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *MultiGzipReader = @alignCast(@fieldParentPtr("reader", r));
        while (true) {
            return self.flate.reader.stream(w, limit) catch |err| switch (err) {
                error.EndOfStream => {
                    const magic = self.input.peek(2) catch |pe| switch (pe) {
                        error.EndOfStream => {
                            const rem = self.input.buffered();
                            if (rem.len == 1 and rem[0] == 0x1f) return error.ReadFailed;
                            return error.EndOfStream;
                        },
                        error.ReadFailed => return error.ReadFailed,
                    };
                    if (magic[0] != 0x1f or magic[1] != 0x8b) return error.EndOfStream;
                    self.flate = .init(self.input, .gzip, self.window_buf);
                    continue;
                },
                error.ReadFailed, error.WriteFailed => |e| return e,
            };
        }
    }
};

/// Handle an HTTP response head (redirects, 204/304 bodiless statuses, multi-member gzip,
/// deflate/zstd/identity). Split from `webHop` so loopback unit tests exercise it directly.
pub fn handleWebResponse(
    allocator: std.mem.Allocator,
    url: []const u8,
    response: *std.http.Client.Response,
    max_bytes: usize,
    hops_left: usize,
) !wft.Hop {
    const status = response.head.status;
    if (isRedirectStatus(status)) {
        const location = response.head.location orelse return .{ .done = try wft.failText(allocator, "error: {s} redirected without a Location", .{url}) };
        if (hops_left == 0) return .{ .done = try wft.failText(allocator, "error: more than {d} redirects from {s}", .{ wft.max_redirects, url }) };
        const next = try http_head.resolveUrl(allocator, url, location) orelse
            return .{ .done = try wft.failText(allocator, "refused: {s} redirected to a non-http location", .{url}) };
        return .{ .redirect = next };
    }
    const content_type = response.head.content_type;
    const content_encoding = response.head.content_encoding;
    if (status == .not_modified or status == .no_content) {
        var empty: std.Io.Reader = .fixed(&.{});
        return wft.readHopBody(allocator, url, @backingInt(status), content_type, &empty, response, max_bytes);
    }
    const decompress_buffer: []u8 = switch (content_encoding) {
        .identity => &.{},
        .zstd => try allocator.alloc(u8, std.compress.zstd.default_window_len),
        .deflate, .gzip => try allocator.alloc(u8, std.compress.flate.max_window_len),
        .compress => return .{ .done = try wft.failText(allocator, "error: {s} uses an unsupported compression", .{url}) },
    };
    defer allocator.free(decompress_buffer);
    var transfer_buffer: [64]u8 = undefined;
    if (content_encoding == .gzip) {
        const raw_reader = response.reader(&transfer_buffer);
        var gzip_reader: MultiGzipReader = .init(raw_reader, decompress_buffer);
        return wft.readHopBody(allocator, url, @backingInt(status), content_type, &gzip_reader.reader, response, max_bytes);
    }
    var decompress: std.http.Decompress = undefined;
    const reader = response.readerDecompressing(&transfer_buffer, &decompress, decompress_buffer);
    return wft.readHopBody(allocator, url, @backingInt(status), content_type, reader, response, max_bytes);
}

fn webHop(client: *std.http.Client, allocator: std.mem.Allocator, url: []const u8, max_bytes: usize, hops_left: usize) !wft.Hop {
    if (try wft.urlRefusal(allocator, client.io, url)) |msg| return .{ .done = .{ .fail = msg } };
    const uri = std.Uri.parse(url) catch unreachable;
    var req = client.request(.GET, uri, .{
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{
            .user_agent = .{ .override = wft.user_agent },
            .accept_encoding = .{ .override = "gzip, deflate" },
        },
        .extra_headers = &.{
            .{ .name = "accept", .value = "text/html,application/xhtml+xml,text/plain;q=0.9,image/*;q=0.8,*/*;q=0.5" },
            .{ .name = "accept-language", .value = "en" },
        },
    }) catch |err| return .{ .done = try wft.failText(allocator, "error: could not connect to {s} ({t})", .{ url, err }) };
    defer req.deinit();
    const peer = wft.peerClass(req.connection.?.stream_reader.stream.socket.handle) orelse .reserved;
    if (peer != .public) return .{ .done = try wft.failText(allocator, "refused: {s} connected to a {t} address", .{ url, peer }) };
    req.sendBodiless() catch |err| return .{ .done = try wft.failText(allocator, "error: request to {s} failed ({t})", .{ url, err }) };
    var response = req.receiveHead(&.{}) catch |err| return .{ .done = try wft.failText(allocator, "error: no response from {s} ({t})", .{ url, err }) };
    return handleWebResponse(allocator, url, &response, max_bytes, hops_left);
}

/// GET with every redirect hop re-checked (verbatim from `repl_tools.webGetFollow`).
/// Errors are OOM or cancelation only.
pub fn webGetFollow(allocator: std.mem.Allocator, io: std.Io, start_url: []const u8, max_bytes: usize) anyerror!wft.WebResult {
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var url = try allocator.dupe(u8, start_url);
    defer allocator.free(url);
    var hops_left: usize = wft.max_redirects;
    while (true) : (hops_left -= 1) {
        switch (try webHop(&client, allocator, url, max_bytes, hops_left)) {
            .done => |r| return r,
            .redirect => |next| {
                allocator.free(url);
                url = next;
            },
        }
    }
}
