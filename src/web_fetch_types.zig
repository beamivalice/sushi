//! Pure SSRF classification, URL refusal, peer-address validation, and bounded HTTP response
//! types shared between `repl_tools.zig` (`host_cli_ops.o`) and `http_client_bridge.zig` (`host_http.o`).
//!
//! Deliberately imports ZERO `std.http.Client` / `std.crypto.tls` so `host_cli_ops.o` stays
//! completely free of TLS codegen.
const std = @import("std");
const err_name = @import("err_name.zig");

pub const HostClass = enum { public, loopback, private, link_local, cgnat, multicast, unspecified, reserved };

pub fn classifyIp4(b: [4]u8) HostClass {
    return switch (b[0]) {
        0 => .unspecified,
        10 => .private,
        127 => .loopback,
        100 => if (b[1] & 0xC0 == 64) .cgnat else .public,
        169 => if (b[1] == 254) .link_local else .public,
        172 => if (b[1] & 0xF0 == 16) .private else .public,
        192 => if (b[1] == 168) .private else if (b[1] == 0 and (b[2] == 0 or b[2] == 2)) .reserved else .public,
        198 => if (b[1] & 0xFE == 18 or (b[1] == 51 and b[2] == 100)) .reserved else .public,
        203 => if (b[1] == 0 and b[2] == 113) .reserved else .public,
        224...239 => .multicast,
        240...255 => .reserved,
        else => .public,
    };
}

pub fn classifyIp6(b: [16]u8) HostClass {
    const zero: [16]u8 = @splat(0);
    // IPv4-mapped, NAT64 and 6to4 carry an IPv4 destination: judge that one.
    if (std.mem.eql(u8, b[0..10], zero[0..10]) and b[10] == 0xff and b[11] == 0xff) return classifyIp4(b[12..16].*);
    if (std.mem.eql(u8, b[0..4], &.{ 0, 0x64, 0xff, 0x9b }) and std.mem.eql(u8, b[4..12], zero[4..12])) return classifyIp4(b[12..16].*);
    if (b[0] == 0x20 and b[1] == 0x02) return classifyIp4(b[2..6].*);
    if (std.mem.eql(u8, b[0..15], zero[0..15])) return if (b[15] == 1) .loopback else if (b[15] == 0) .unspecified else .reserved;
    if (b[0] == 0xff) return .multicast;
    if (b[0] == 0xfe and b[1] & 0xc0 == 0x80) return .link_local;
    if (b[0] == 0xfe and b[1] & 0xc0 == 0xc0) return .private;
    if (b[0] & 0xfe == 0xfc) return .private;
    // Special-use / non-globally-reachable blocks inside 2000::/3:
    // - 2001::/32 (Teredo), 2001:2::/48 (benchmarking), 2001:10::/28 (ORCHIDv1),
    //   2001:20::/28 (ORCHIDv2), 2001:30::/28 (DRIP), 2001:db8::/32 (documentation),
    //   3fff::/20 (documentation, RFC 9637).
    if (b[0] == 0x20 and b[1] == 0x01) {
        if (b[2] == 0x0d and b[3] == 0xb8) return .reserved;
        if (b[2] == 0x00) {
            if (b[3] == 0x00) return .reserved;
            if (b[3] == 0x02 and b[4] == 0x00 and b[5] == 0x00) return .reserved;
            const hi = b[3] & 0xf0;
            if (hi == 0x10 or hi == 0x20 or hi == 0x30) return .reserved;
        }
    }
    if (b[0] == 0x3f and b[1] == 0xff and (b[2] & 0xf0) == 0x00) return .reserved;
    if (b[0] & 0xe0 != 0x20) return .reserved;
    return .public;
}

pub fn classifyAddress(a: std.Io.net.IpAddress) HostClass {
    return switch (a) {
        .ip4 => |v| classifyIp4(v.bytes),
        .ip6 => |v| classifyIp6(v.bytes),
    };
}

/// Names that resolve on the local network by convention, whatever DNS says.
pub fn hostNameRefused(host: []const u8) bool {
    const h = std.mem.trimEnd(u8, host, ".");
    if (h.len == 0 or std.ascii.eqlIgnoreCase(h, "localhost")) return true;
    for ([_][]const u8{ ".localhost", ".local", ".internal", ".home.arpa" }) |suffix|
        if (std.ascii.endsWithIgnoreCase(h, suffix)) return true;
    return false;
}

pub const user_agent = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
pub const max_redirects = 5;

pub const WebPage = struct {
    status: u16,
    content_type: []u8,
    body: []u8,
    /// Where the last redirect landed.
    url: []u8,
    truncated: bool,

    pub fn deinit(p: WebPage, allocator: std.mem.Allocator) void {
        allocator.free(p.content_type);
        allocator.free(p.body);
        allocator.free(p.url);
    }
};

/// `fail` is the owned tool-result text for the model.
pub const WebResult = union(enum) {
    page: WebPage,
    fail: []u8,

    pub fn deinit(r: WebResult, allocator: std.mem.Allocator) void {
        switch (r) {
            .page => |p| p.deinit(allocator),
            .fail => |f| allocator.free(f),
        }
    }
};

pub fn failText(allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !WebResult {
    return .{ .fail = try std.fmt.allocPrint(allocator, fmt, args) };
}

/// Addresses a host name maps to, at most `out.len`; tests substitute fixed ones so none touches the network.
pub const Resolver = *const fn (io: std.Io, name: std.Io.net.HostName, out: []std.Io.net.IpAddress) anyerror!usize;

pub fn resolveHost(io: std.Io, name: std.Io.net.HostName, out: []std.Io.net.IpAddress) anyerror!usize {
    var lookup_buf: [32]std.Io.net.HostName.LookupResult = undefined;
    var queue: std.Io.Queue(std.Io.net.HostName.LookupResult) = .init(&lookup_buf);
    try name.lookup(io, &queue, .{ .port = 0 });
    var n: usize = 0;
    while (queue.getOne(io)) |r| switch (r) {
        .address => |addr| if (n < out.len) {
            out[n] = addr;
            n += 1;
        },
        .canonical_name => {},
    } else |_| {}
    return n;
}

/// Why `url` may not be fetched, or null. Resolves the host: every address
/// it maps to must be public.
pub fn urlRefusal(allocator: std.mem.Allocator, io: std.Io, url: []const u8) !?[]u8 {
    return urlRefusalWith(allocator, io, url, resolveHost);
}

pub fn urlRefusalWith(allocator: std.mem.Allocator, io: std.Io, url: []const u8, resolve: Resolver) !?[]u8 {
    const uri = std.Uri.parse(url) catch return try allocator.dupe(u8, "refused: not a valid URL");
    if (!std.ascii.eqlIgnoreCase(uri.scheme, "http") and !std.ascii.eqlIgnoreCase(uri.scheme, "https"))
        return try allocator.dupe(u8, "refused: only http and https URLs can be fetched");
    if (uri.user != null or uri.password != null) return try allocator.dupe(u8, "refused: URLs carrying credentials are not fetched");
    var host_buf: [std.Io.net.HostName.max_len]u8 = undefined;
    const host_raw = (uri.host orelse return try allocator.dupe(u8, "refused: the URL has no host")).toRaw(&host_buf) catch
        return try allocator.dupe(u8, "refused: the host name is too long");
    const host = std.mem.trim(u8, host_raw, "[]");
    if (hostNameRefused(host)) return try std.fmt.allocPrint(allocator, "refused: {s} is a local network name", .{host});
    if (std.Io.net.IpAddress.parse(host, 0)) |addr| {
        const class = classifyAddress(addr);
        if (class != .public) return try std.fmt.allocPrint(allocator, "refused: {s} is a {t} address", .{ host, class });
        return null;
    } else |_| {}
    const name = std.Io.net.HostName.init(host) catch return try std.fmt.allocPrint(allocator, "refused: {s} is not a valid host name", .{host});
    var addrs: [32]std.Io.net.IpAddress = undefined;
    const n = resolve(io, name, &addrs) catch |err| return try std.fmt.allocPrint(allocator, "error: could not resolve {s} ({t})", .{ host, err });
    if (n == 0) return try std.fmt.allocPrint(allocator, "error: could not resolve {s}", .{host});
    for (addrs[0..n]) |addr| {
        const class = classifyAddress(addr);
        if (class != .public) return try std.fmt.allocPrint(allocator, "refused: {s} resolves to a {t} address", .{ host, class });
    }
    return null;
}

/// The address the socket actually reached, so a DNS answer that changed
/// between the check and the connect is still caught.
pub fn peerClass(handle: std.posix.socket_t) ?HostClass {
    var storage: std.posix.sockaddr.storage = undefined;
    var len: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.storage);
    std.posix.getpeername(handle, @ptrCast(&storage), &len) catch return null;
    const family = @as(*const std.posix.sockaddr, @ptrCast(&storage)).family;
    if (family == std.posix.AF.INET) {
        const in: *const std.posix.sockaddr.in = @ptrCast(@alignCast(&storage));
        return classifyIp4(@bitCast(in.addr));
    }
    if (family == std.posix.AF.INET6) {
        const in6: *const std.posix.sockaddr.in6 = @ptrCast(@alignCast(&storage));
        return classifyIp6(in6.addr);
    }
    return null;
}

pub const Hop = union(enum) { done: WebResult, redirect: []u8 };

pub fn readHopBody(
    allocator: std.mem.Allocator,
    url: []const u8,
    status: u16,
    raw_content_type: ?[]const u8,
    reader: *std.Io.Reader,
    err_source: anytype,
    max_bytes: usize,
) !Hop {
    var committed = false;
    const content_type = try allocator.dupe(u8, raw_content_type orelse "");
    defer if (!committed) allocator.free(content_type);
    var body = std.ArrayList(u8).empty;
    defer if (!committed) body.deinit(allocator);
    var truncated = false;
    reader.appendRemaining(allocator, &body, .limited(max_bytes)) catch |err| switch (err) {
        error.StreamTooLong => truncated = true,
        error.OutOfMemory => return error.OutOfMemory,
        error.ReadFailed => {
            const why = if (err_source.bodyErr()) |e| @errorName(e) else "read failed";
            return .{ .done = try failText(allocator, "error: reading {s} failed ({s})", .{ url, why }) };
        },
    };
    const final_url = try allocator.dupe(u8, url);
    errdefer allocator.free(final_url);
    const owned_body = try body.toOwnedSlice(allocator);
    committed = true;
    return .{ .done = .{ .page = .{
        .status = status,
        .content_type = content_type,
        .body = owned_body,
        .url = final_url,
        .truncated = truncated,
    } } };
}

/// Request options for `http_client_bridge.fetch` (`host_cli_ops.o` -> `host_http.o`).
pub const FetchMethod = enum(u8) { GET, POST };

pub const FetchOptions = struct {
    method: FetchMethod = .GET,
    url: []const u8,
    payload: ?[]const u8 = null,
    content_type: ?[]const u8 = null,
    authorization: ?[]const u8 = null,
    unhandled_redirects: bool = false,
    max_body_bytes: usize = 64 * 1024 * 1024,
};

pub const FetchResponse = struct {
    status: u16,
    body: []u8,

    pub fn deinit(self: FetchResponse, allocator: std.mem.Allocator) void {
        allocator.free(self.body);
    }
};

/// C-ABI-safe streaming POST callbacks (`cli.zig` REPL & `--prompt` -> `http_client_bridge.streamPost`).
/// Returning `false` aborts streaming immediately; the caller stores any local error in `ctx`.
pub const StreamPostCallbacks = extern struct {
    ctx: *anyopaque,
    on_head: *const fn (ctx: *anyopaque, status: u16, notice_ptr: [*]const u8, notice_len: usize) callconv(.c) bool,
    on_chunk: *const fn (ctx: *anyopaque, chunk_ptr: [*]const u8, chunk_len: usize) callconv(.c) bool,
};

comptime {
    err_name.assertNoRawErrors(StreamPostCallbacks);
}

/// Streaming bounded `std.Io.Writer` that enforces `max_bytes` during writes and
/// `writableSliceGreedy` / `rebase` calls (used by `std.Io.net.Stream.Reader.streamImpl`)
/// before allocating past `max_bytes + 1` (the single probe byte lets EOF-delimited
/// responses of exact length `max_bytes` detect EOF cleanly without false `StreamTooLong`).
pub const BoundedAllocatingWriter = struct {
    allocator: std.mem.Allocator,
    max_bytes: usize,
    exceeded: bool = false,
    oom: bool = false,
    writer: std.Io.Writer,

    const vtable: std.Io.Writer.VTable = .{
        .drain = drain,
        .flush = std.Io.Writer.noopFlush,
        .rebase = rebase,
    };

    pub fn init(allocator: std.mem.Allocator, max_bytes: usize) BoundedAllocatingWriter {
        return .{
            .allocator = allocator,
            .max_bytes = max_bytes,
            .writer = .{
                .vtable = &vtable,
                .buffer = &.{},
            },
        };
    }

    pub fn deinit(self: *BoundedAllocatingWriter) void {
        if (self.writer.buffer.len > 0) {
            self.allocator.free(self.writer.buffer);
            self.writer.buffer = &.{};
        }
        self.writer.end = 0;
    }

    pub fn written(self: *const BoundedAllocatingWriter) []const u8 {
        return self.writer.buffer[0..self.writer.end];
    }

    pub fn toOwnedSlice(self: *BoundedAllocatingWriter) std.mem.Allocator.Error![]u8 {
        const old = self.writer.buffer;
        const len = self.writer.end;
        if (len == 0) {
            if (old.len > 0) self.allocator.free(old);
            self.writer.buffer = &.{};
            self.writer.end = 0;
            return &.{};
        }
        if (old.len == len) {
            self.writer.buffer = &.{};
            self.writer.end = 0;
            return old;
        }
        if (self.allocator.remap(old, len)) |shrunk| {
            self.writer.buffer = &.{};
            self.writer.end = 0;
            return shrunk;
        }
        const copy = try self.allocator.alloc(u8, len);
        @memcpy(copy, old[0..len]);
        self.allocator.free(old);
        self.writer.buffer = &.{};
        self.writer.end = 0;
        return copy;
    }

    fn probeCap(self: *const BoundedAllocatingWriter) usize {
        return std.math.add(usize, self.max_bytes, 1) catch self.max_bytes;
    }

    fn ensureCapacityCapped(self: *BoundedAllocatingWriter, required: usize, cap: usize) std.Io.Writer.Error!void {
        if (self.writer.buffer.len >= required) return;
        const target = @min(std.ArrayList(u8).growCapacity(required), cap);
        const new_buf = if (self.writer.buffer.len == 0)
            self.allocator.alloc(u8, target) catch {
                self.oom = true;
                return error.WriteFailed;
            }
        else
            self.allocator.realloc(self.writer.buffer, target) catch {
                self.oom = true;
                return error.WriteFailed;
            };
        self.writer.buffer = new_buf;
    }

    fn rebase(w: *std.Io.Writer, preserve: usize, minimum_len: usize) std.Io.Writer.Error!void {
        const self: *BoundedAllocatingWriter = @fieldParentPtr("writer", w);
        if (w.end > self.max_bytes) {
            self.exceeded = true;
            return error.WriteFailed;
        }
        const cap = self.probeCap();
        const need_preserve = std.math.add(usize, preserve, minimum_len) catch {
            self.exceeded = true;
            return error.WriteFailed;
        };
        const need_unused = std.math.add(usize, w.end, minimum_len) catch {
            self.exceeded = true;
            return error.WriteFailed;
        };
        const required = @max(need_preserve, need_unused);
        if (required > cap) {
            self.exceeded = true;
            return error.WriteFailed;
        }
        try self.ensureCapacityCapped(required, cap);
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *BoundedAllocatingWriter = @fieldParentPtr("writer", w);
        if (w.end > self.max_bytes) {
            self.exceeded = true;
            return error.WriteFailed;
        }
        if (data.len == 0) return 0;

        var total: usize = 0;
        for (data[0 .. data.len - 1]) |chunk| {
            total = std.math.add(usize, total, chunk.len) catch {
                self.exceeded = true;
                return error.WriteFailed;
            };
        }
        const pattern = data[data.len - 1];
        if (splat > 0 and pattern.len > 0) {
            const splat_bytes = std.math.mul(usize, pattern.len, splat) catch {
                self.exceeded = true;
                return error.WriteFailed;
            };
            total = std.math.add(usize, total, splat_bytes) catch {
                self.exceeded = true;
                return error.WriteFailed;
            };
        }
        const room = self.max_bytes - w.end;
        if (total > room) {
            self.exceeded = true;
            return error.WriteFailed;
        }
        if (total == 0) return 0;

        try self.ensureCapacityCapped(w.end + total, self.max_bytes);
        for (data[0 .. data.len - 1]) |chunk| {
            @memcpy(w.buffer[w.end..][0..chunk.len], chunk);
            w.end += chunk.len;
        }
        if (splat > 0 and pattern.len > 0) {
            if (pattern.len == 1) {
                @memset(w.buffer[w.end..][0..splat], pattern[0]);
                w.end += splat;
            } else {
                for (0..splat) |_| {
                    @memcpy(w.buffer[w.end..][0..pattern.len], pattern);
                    w.end += pattern.len;
                }
            }
        }
        return total;
    }
};
