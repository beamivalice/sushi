//! Device-matrix JSON topology loader, TCP coordinator side-channel, and formation options.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../../log.zig");
const common = @import("common.zig");
const c = common.c;
const MAX_PEERS = common.MAX_PEERS;
const RING_MAX_CONNS = common.RING_MAX_CONNS;
const DEFAULT_CONNECT_INITIAL_WAIT_MS = common.DEFAULT_CONNECT_INITIAL_WAIT_MS;
const DEFAULT_CONNECT_MAX_WAIT_MS = common.DEFAULT_CONNECT_MAX_WAIT_MS;
const DEFAULT_FORMATION_DEADLINE_MS = common.DEFAULT_FORMATION_DEADLINE_MS;
const FailureState = common.FailureState;

// ── Device Matrix JSON Parsing ─────────────────────────────────────────────

pub const DeviceMatrix = struct {
    allocator: std.mem.Allocator,
    size: usize,
    /// `[src * size + dst]` slice of owned device names (empty for diagonal/null).
    cells: [][]const []const u8,

    pub fn deinit(self: *DeviceMatrix) void {
        for (self.cells) |cell| {
            for (cell) |name| self.allocator.free(name);
            self.allocator.free(cell);
        }
        self.allocator.free(self.cells);
        self.* = undefined;
    }

    pub fn at(self: *const DeviceMatrix, src: usize, dst: usize) []const []const u8 {
        return self.cells[src * self.size + dst];
    }

    pub fn isValidMesh(self: *const DeviceMatrix) bool {
        if (self.size < 2 or self.size > MAX_PEERS) return false;
        var min_wires: usize = std.math.maxInt(usize);
        var max_wires: usize = 0;
        for (0..self.size) |i| {
            for (0..self.size) |j| {
                const c_len = self.at(i, j).len;
                if (i == j) {
                    if (c_len != 0) return false;
                } else {
                    if (c_len == 0) return false;
                    min_wires = @min(min_wires, c_len);
                    max_wires = @max(max_wires, c_len);
                }
            }
        }
        return min_wires >= 1 and min_wires != std.math.maxInt(usize) and max_wires <= RING_MAX_CONNS;
    }

    pub fn meshWires(self: *const DeviceMatrix) usize {
        var min_wires: usize = std.math.maxInt(usize);
        for (0..self.size) |i| {
            for (0..self.size) |j| {
                if (i != j) min_wires = @min(min_wires, self.at(i, j).len);
            }
        }
        return if (min_wires == std.math.maxInt(usize)) 0 else min_wires;
    }

    pub fn isValidRing(self: *const DeviceMatrix, rank: usize) bool {
        if (self.size < 2 or self.size > MAX_PEERS or rank >= self.size) return false;
        const left = (rank + self.size - 1) % self.size;
        const right = (rank + 1) % self.size;
        const nl = self.at(rank, left).len;
        const nr = self.at(rank, right).len;
        if (nl == 0 or nl != nr or nl > RING_MAX_CONNS) return false;
        for (0..self.size) |r| {
            const l = (r + self.size - 1) % self.size;
            const rt = (r + 1) % self.size;
            if (self.at(r, l).len != nl or self.at(r, rt).len != nl) return false;
            for (0..self.size) |j| {
                if (j != l and j != rt and self.at(r, j).len != 0) return false;
            }
        }
        return true;
    }
};

pub fn parseDevicesJson(allocator: std.mem.Allocator, raw: []const u8) !DeviceMatrix {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return error.JacclInvalidDevicesJson;
    defer parsed.deinit();
    if (parsed.value != .array) return error.JacclInvalidDevicesJson;
    const rows = parsed.value.array.items;
    const n = rows.len;
    if (n < 2 or n > MAX_PEERS) return error.JacclInvalidDevicesJson;

    const cells = try allocator.alloc([]const []const u8, n * n);
    var filled: usize = 0;
    errdefer {
        for (cells[0..filled]) |cell| {
            for (cell) |name| allocator.free(name);
            allocator.free(cell);
        }
        allocator.free(cells);
    }

    for (rows, 0..) |row_val, i| {
        if (row_val != .array or row_val.array.items.len != n) return error.JacclInvalidDevicesJson;
        for (row_val.array.items, 0..) |entry, j| {
            const idx = i * n + j;
            switch (entry) {
                .null => {
                    if (i != j) {
                        // Off-diagonal null is allowed for ring topologies.
                    }
                    cells[idx] = try allocator.alloc([]const u8, 0);
                    filled += 1;
                },
                .string => |s| {
                    if (i == j or s.len == 0) return error.JacclInvalidDevicesJson;
                    const arr = try allocator.alloc([]const u8, 1);
                    errdefer allocator.free(arr);
                    arr[0] = try allocator.dupe(u8, s);
                    cells[idx] = arr;
                    filled += 1;
                },
                .array => |arr_val| {
                    if (i == j or arr_val.items.len == 0) return error.JacclInvalidDevicesJson;
                    const arr = try allocator.alloc([]const u8, arr_val.items.len);
                    var made: usize = 0;
                    errdefer {
                        for (arr[0..made]) |s| allocator.free(s);
                        allocator.free(arr);
                    }
                    for (arr_val.items, 0..) |elem, k| {
                        if (elem != .string or elem.string.len == 0) return error.JacclInvalidDevicesJson;
                        arr[k] = try allocator.dupe(u8, elem.string);
                        made += 1;
                    }
                    cells[idx] = arr;
                    filled += 1;
                },
                else => return error.JacclInvalidDevicesJson,
            }
        }
    }

    return .{ .allocator = allocator, .size = n, .cells = cells };
}

fn readRegularDevicesFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len) return error.JacclDevicesFileError;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.JacclDevicesFileError;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.JacclDevicesFileError;
    if ((@as(u32, @intCast(st.mode)) & std.posix.S.IFMT) != std.posix.S.IFREG) return error.JacclDevicesFileError;
    const limit: usize = 1 << 20;
    if (st.size < 0 or @as(u64, @intCast(st.size)) > limit) return error.JacclDevicesFileError;
    const buf = try allocator.alloc(u8, @intCast(st.size));
    errdefer allocator.free(buf);
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.JacclDevicesFileError;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return buf;
    const shrunk = try allocator.realloc(buf, len);
    return shrunk;
}

pub fn loadDevicesJson(allocator: std.mem.Allocator, spec: []const u8) !DeviceMatrix {
    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len > 0 and trimmed[0] == '[') {
        return parseDevicesJson(allocator, trimmed);
    }
    const raw = try readRegularDevicesFile(allocator, trimmed);
    defer allocator.free(raw);
    return parseDevicesJson(allocator, raw);
}

// ── TCP Coordinator (SideChannel) ──────────────────────────────────────────

/// The clock every formation deadline is an instant on.
pub fn monotonicMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

pub fn sleepMs(ms: i64) void {
    if (ms <= 0) return;
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.sleep(io, .fromMilliseconds(ms), .real) catch {};
}

pub fn parseHostPort(allocator: std.mem.Allocator, addr: []const u8) !struct { ip_z: [:0]u8, port: u16 } {
    const colon = std.mem.lastIndexOfScalar(u8, addr, ':') orelse return error.JacclInvalidCoordinator;
    const host = std.mem.trim(u8, addr[0..colon], "[] \t");
    const port_str = std.mem.trim(u8, addr[colon + 1 ..], " \t\r\n");
    const port = std.fmt.parseInt(u16, port_str, 10) catch return error.JacclInvalidCoordinator;
    const ip_z = try allocator.allocSentinel(u8, host.len, 0);
    @memcpy(ip_z, host);
    return .{ .ip_z = ip_z, .port = port };
}

fn bindToSubnet(sock: c_int, dst: *const c.struct_sockaddr_in) void {
    var ifap: ?*c.struct_ifaddrs = null;
    if (c.getifaddrs(&ifap) != 0) return;
    defer if (ifap) |p| c.freeifaddrs(p);

    const dst_ip: u32 = dst.sin_addr.s_addr;
    var cur = ifap;
    while (cur) |ifa| : (cur = ifa.ifa_next) {
        const addr = ifa.ifa_addr orelse continue;
        const mask = ifa.ifa_netmask orelse continue;
        if (addr.*.sa_family != c.AF_INET or mask.*.sa_family != c.AF_INET) continue;
        const sin: *const c.struct_sockaddr_in = @ptrCast(@alignCast(addr));
        const smask: *const c.struct_sockaddr_in = @ptrCast(@alignCast(mask));
        if (smask.sin_addr.s_addr == 0) continue;
        if ((sin.sin_addr.s_addr & smask.sin_addr.s_addr) == (dst_ip & smask.sin_addr.s_addr)) {
            var local: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            local.sin_len = @sizeOf(c.struct_sockaddr_in);
            local.sin_family = c.AF_INET;
            local.sin_port = 0;
            local.sin_addr = sin.sin_addr;
            _ = c.bind(sock, @ptrCast(&local), @sizeOf(c.struct_sockaddr_in));
            return;
        }
    }
}

pub fn setNonBlocking(sock: c_int) !void {
    const flags = std.c.fcntl(sock, std.c.F.GETFL);
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    if (flags < 0 or std.c.fcntl(sock, std.c.F.SETFL, flags | nonblock) < 0) return error.JacclTcpError;
}

fn pollFd(sock: c_int, events: c_short, deadline_ms: i64, cap_ms: ?i64, cancel: ?*const std.atomic.Value(bool), out_errno: ?*c_int) !void {
    const cap_deadline_ms: i64 = if (cap_ms) |cm| monotonicMs() + cm else 0;
    while (true) {
        if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
        var timeout: c_int = -1;
        const now = monotonicMs();
        if (deadline_ms > 0) {
            const left = deadline_ms - now;
            if (left <= 0) return error.JacclCoordinatorTimeout;
            timeout = @intCast(@min(left, std.math.maxInt(c_int)));
        }
        if (cap_ms != null) {
            const left = cap_deadline_ms - now;
            if (left <= 0) return error.JacclTcpTimeout;
            const capped: c_int = @intCast(@min(left, std.math.maxInt(c_int)));
            timeout = if (timeout < 0) capped else @min(timeout, capped);
        }
        if (cancel != null) {
            timeout = if (timeout < 0) 50 else @min(timeout, 50);
        }
        var pfd = [_]c.struct_pollfd{.{ .fd = sock, .events = events, .revents = 0 }};
        const rc = c.poll(&pfd, 1, timeout);
        if (rc < 0) {
            const err_no = std.c._errno().*;
            if (err_no == @backingInt(std.c.E.INTR)) continue;
            if (out_errno) |ep| ep.* = err_no;
            return error.JacclTcpError;
        }
        if (rc == 0) {
            if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
            const after = monotonicMs();
            if (deadline_ms > 0 and after >= deadline_ms) return error.JacclCoordinatorTimeout;
            if (cap_ms != null and after >= cap_deadline_ms) return error.JacclTcpTimeout;
            continue;
        }
        return;
    }
}

pub fn finishConnect(sock: c_int, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    try pollFd(sock, c.POLLOUT, deadline_ms, 10_000, cancel, null);
    var err_code: c_int = 0;
    var err_len: c.socklen_t = @sizeOf(c_int);
    if (c.getsockopt(sock, c.SOL_SOCKET, c.SO_ERROR, &err_code, &err_len) != 0) {
        return error.JacclTcpError;
    }
    if (err_code != 0) return error.JacclTcpConnectFailed;
}

/// One non-blocking connect attempt: the connected socket, or null when the peer is not there yet or the wait
/// for it ended (the caller's retry loop then reads the cancel and the deadline).
fn connectOnce(dst: *const c.struct_sockaddr_in, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !?c_int {
    const s = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (s < 0) return error.JacclTcpError;
    errdefer _ = c.close(s);
    // Never a blocking connect: a peer that drops the SYN would hold it past the deadline and a cancel.
    try setNonBlocking(s);
    bindToSubnet(s, dst);
    if (c.connect(s, @ptrCast(dst), @sizeOf(c.struct_sockaddr_in)) == 0) return s;
    const e = std.c._errno().*;
    if (e == @backingInt(std.c.E.INPROGRESS) or e == @backingInt(std.c.E.INTR)) {
        if (finishConnect(s, deadline_ms, cancel)) |_| return s else |_| {}
    }
    _ = c.close(s);
    return null;
}

/// The next connection on a non-blocking listener; one that went away between the poll and the accept is skipped.
fn acceptPeer(listen_sock: c_int, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !c_int {
    while (true) {
        try pollFd(listen_sock, c.POLLIN, deadline_ms, null, cancel, null);
        const peer_sock = c.accept(listen_sock, null, null);
        if (peer_sock >= 0) return peer_sock;
        const e = std.c._errno().*;
        if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN) or e == @backingInt(std.c.E.CONNABORTED)) continue;
        return error.JacclTcpAcceptFailed;
    }
}

fn setNoSigpipe(sock: c_int) void {
    if (comptime builtin.os.tag.isDarwin()) {
        const on: c_int = 1;
        _ = std.posix.system.setsockopt(sock, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, @ptrCast(&on), @sizeOf(c_int));
    }
}

fn tcpSendAll(sock: c_int, buf: []const u8, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool), out_errno: ?*c_int) !void {
    const send_flags: c_int = if (comptime !builtin.os.tag.isDarwin() and @hasDecl(c, "MSG_NOSIGNAL")) c.MSG_NOSIGNAL else 0;
    var sent: usize = 0;
    while (sent < buf.len) {
        try pollFd(sock, c.POLLOUT, deadline_ms, null, cancel, out_errno);
        const n = c.send(sock, buf[sent..].ptr, buf.len - sent, send_flags);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            if (out_errno) |ep| ep.* = e;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        sent += @intCast(n);
    }
}

fn tcpRecvAll(sock: c_int, buf: []u8, deadline_ms: i64, cancel: ?*const std.atomic.Value(bool), out_errno: ?*c_int) !void {
    var got: usize = 0;
    while (got < buf.len) {
        try pollFd(sock, c.POLLIN, deadline_ms, null, cancel, out_errno);
        const n = c.recv(sock, buf[got..].ptr, buf.len - got, 0);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            if (out_errno) |ep| ep.* = e;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        got += @intCast(n);
    }
}

pub fn sleepCancelableMs(ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    var rem = ms;
    while (rem > 0) {
        if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
        const step = if (cancel != null) @min(rem, 50) else rem;
        sleepMs(step);
        rem -= step;
    }
    if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
}

/// `JacclCancelled` once the cancel is latched, `JacclCoordinatorTimeout` from `deadline_ms` on (0: no deadline).
fn formationLive(deadline_ms: i64, cancel: ?*const std.atomic.Value(bool)) !void {
    if (cancel) |flag| if (flag.load(.acquire)) return error.JacclCancelled;
    if (deadline_ms > 0 and monotonicMs() >= deadline_ms) return error.JacclCoordinatorTimeout;
}

/// Rank 0 calls `ready` once its listener is open and before it waits for any other rank, on the forming
/// thread, and never for a formation that is already cancelled or out of time.
pub const Listening = struct {
    ctx: *anyopaque,
    ready: *const fn (ctx: *anyopaque) callconv(.c) void,
};

pub const ConnectOptions = struct {
    initial_wait_ms: i64 = DEFAULT_CONNECT_INITIAL_WAIT_MS,
    max_wait_ms: i64 = DEFAULT_CONNECT_MAX_WAIT_MS,
    cancel: ?*const std.atomic.Value(bool) = null,
    listening: ?Listening = null,
    /// `monotonicMs` instant the connect or accept ends at, taken as given in place of a `timeout_ms` window.
    deadline_at_ms: ?i64 = null,
};

pub fn reportListening(opts: ConnectOptions, deadline_ms: i64) !void {
    try formationLive(deadline_ms, opts.cancel);
    if (opts.listening) |l| l.ready(l.ctx);
}

pub const TcpSideChannel = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    sockets: []c_int,
    timeout_ms: i64,
    io_timeout_ms: i64 = 0,
    /// Monotonic instant every exchange ends at while a formation is in flight; 0 once the group is formed.
    form_deadline_ms: i64 = 0,
    cancel: ?*const std.atomic.Value(bool) = null,
    failure: ?*FailureState = null,
    error_logged: bool = false,

    pub fn init(allocator: std.mem.Allocator, rank: usize, size: usize, coord_addr: []const u8, timeout_ms: i64) !TcpSideChannel {
        return initWithOptions(allocator, rank, size, coord_addr, timeout_ms, .{});
    }

    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        rank: usize,
        size: usize,
        coord_addr: []const u8,
        timeout_ms: i64,
        opts: ConnectOptions,
    ) !TcpSideChannel {
        if (size < 2 or size > MAX_PEERS or rank >= size) return error.JacclInvalidRank;
        const hp = try parseHostPort(allocator, coord_addr);
        defer allocator.free(hp.ip_z);

        const deadline_ms: i64 = if (opts.deadline_at_ms) |d|
            @max(d, 1)
        else if (timeout_ms > 0)
            monotonicMs() +| timeout_ms
        else
            0;
        try formationLive(deadline_ms, opts.cancel);
        const sockets = try allocator.alloc(c_int, size - 1);
        @memset(sockets, -1);
        errdefer {
            for (sockets) |s| if (s >= 0) {
                _ = c.close(s);
            };
            allocator.free(sockets);
        }

        const one: c_int = 1;
        if (rank == 0) {
            const listen_sock = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            if (listen_sock < 0) return error.JacclTcpError;
            defer _ = c.close(listen_sock);

            // Accepted sockets inherit this: no exchange with a peer ever blocks past its deadline.
            try setNonBlocking(listen_sock);
            _ = c.setsockopt(listen_sock, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
            _ = c.setsockopt(listen_sock, c.SOL_SOCKET, c.SO_REUSEPORT, &one, @sizeOf(c_int));

            var addr: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            addr.sin_len = @sizeOf(c.struct_sockaddr_in);
            addr.sin_family = c.AF_INET;
            addr.sin_port = std.mem.nativeToBig(u16, hp.port);
            if (std.mem.eql(u8, hp.ip_z, "0.0.0.0") or hp.ip_z.len == 0) {
                addr.sin_addr.s_addr = 0;
            } else if (c.inet_pton(c.AF_INET, hp.ip_z.ptr, &addr.sin_addr) != 1) {
                return error.JacclInvalidCoordinator;
            }
            if (c.bind(listen_sock, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) != 0) {
                return error.JacclTcpBindFailed;
            }
            if (c.listen(listen_sock, 16) != 0) {
                return error.JacclTcpListenFailed;
            }
            try reportListening(opts, deadline_ms);

            // Unauthenticated coordinator: bound each peer's 4-byte rank read and drop
            // silent/invalid/duplicate connections without aborting formation.
            const peer_rank_timeout_ms: i64 = 2000;
            var accepted: usize = 0;
            while (accepted < size - 1) {
                try formationLive(deadline_ms, opts.cancel);
                const peer_sock = try acceptPeer(listen_sock, deadline_ms, opts.cancel);
                _ = c.setsockopt(peer_sock, c.SOL_SOCKET, c.SO_KEEPALIVE, &one, @sizeOf(c_int));
                setNoSigpipe(peer_sock);
                var peer_rank_i32: i32 = -1;
                const peer_deadline_ms = if (deadline_ms > 0)
                    @min(deadline_ms, monotonicMs() +| peer_rank_timeout_ms)
                else
                    monotonicMs() +| peer_rank_timeout_ms;
                tcpRecvAll(peer_sock, std.mem.asBytes(&peer_rank_i32), peer_deadline_ms, opts.cancel, null) catch |err| {
                    _ = c.close(peer_sock);
                    if (err == error.JacclCancelled) return err;
                    if (err == error.JacclCoordinatorTimeout or err == error.JacclTcpClosed or err == error.JacclTcpError) {
                        try formationLive(deadline_ms, opts.cancel);
                        continue;
                    }
                    return err;
                };
                if (peer_rank_i32 <= 0 or peer_rank_i32 >= @as(i32, @intCast(size))) {
                    _ = c.close(peer_sock);
                    continue;
                }
                const idx: usize = @intCast(peer_rank_i32 - 1);
                if (sockets[idx] >= 0) {
                    _ = c.close(peer_sock);
                    continue;
                }
                sockets[idx] = peer_sock;
                accepted += 1;
            }
        } else {
            var dst: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            dst.sin_len = @sizeOf(c.struct_sockaddr_in);
            dst.sin_family = c.AF_INET;
            dst.sin_port = std.mem.nativeToBig(u16, hp.port);
            if (c.inet_pton(c.AF_INET, hp.ip_z.ptr, &dst.sin_addr) != 1) {
                return error.JacclInvalidCoordinator;
            }

            const max_wait = @max(@as(i64, 1), opts.max_wait_ms);
            var wait_ms: i64 = @min(@max(@as(i64, 1), opts.initial_wait_ms), max_wait);
            // Retry across the full coordinator deadline window (aligned with rank 0's accept window).
            const connected_sock = while (true) {
                if (try connectOnce(&dst, deadline_ms, opts.cancel)) |s| break s;
                if (deadline_ms > 0) {
                    const rem = deadline_ms - monotonicMs();
                    if (rem <= 0) return error.JacclCoordinatorTimeout;
                    try sleepCancelableMs(@min(wait_ms, rem), opts.cancel);
                } else {
                    try sleepCancelableMs(wait_ms, opts.cancel);
                }
                wait_ms = @min(wait_ms * 2, max_wait);
            };
            _ = c.setsockopt(connected_sock, c.SOL_SOCKET, c.SO_KEEPALIVE, &one, @sizeOf(c_int));
            setNoSigpipe(connected_sock);
            sockets[0] = connected_sock;
            const my_rank: i32 = @intCast(rank);
            try tcpSendAll(connected_sock, std.mem.asBytes(&my_rank), deadline_ms, opts.cancel, null);
        }

        return .{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .sockets = sockets,
            .timeout_ms = timeout_ms,
            .cancel = opts.cancel,
        };
    }

    pub fn deinit(self: *TcpSideChannel) void {
        for (self.sockets) |s| if (s >= 0) {
            _ = c.close(s);
        };
        self.allocator.free(self.sockets);
        self.* = undefined;
    }

    /// Non-blocking check whether any peer TCP side-channel socket has closed or errored.
    pub fn isPeerClosed(self: *const TcpSideChannel) bool {
        for (self.sockets) |sock| {
            if (sock < 0) continue;
            var pfd = [_]c.struct_pollfd{.{ .fd = sock, .events = c.POLLIN, .revents = 0 }};
            const rc = c.poll(&pfd, 1, 0);
            if (rc < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return true;
            }
            if (rc > 0) {
                if ((pfd[0].revents & (c.POLLERR | c.POLLHUP | c.POLLNVAL)) != 0) return true;
                if ((pfd[0].revents & c.POLLIN) != 0) {
                    var b: u8 = 0;
                    const n = c.recv(sock, &b, 1, c.MSG_PEEK | c.MSG_DONTWAIT);
                    if (n == 0) return true;
                    if (n < 0) {
                        const e = std.c._errno().*;
                        if (e != @backingInt(std.c.E.INTR) and e != @backingInt(std.c.E.AGAIN)) return true;
                    }
                }
            }
        }
        return false;
    }

    fn logIoError(self: *TcpSideChannel, op: []const u8, peer_rank: usize, err: anyerror, err_no: c_int) void {
        if (err == error.JacclCancelled) return;
        const should_log = if (self.failure) |f| f.claimFirstLog() else !self.error_logged;
        self.error_logged = true;
        if (!should_log) return;
        if (err == error.JacclTcpError) {
            log.err("[jaccl] side-channel {s} failed (rank {d}/{d}, peer={d}): {s} errno={d}\n", .{
                op, self.rank, self.size, peer_rank, @errorName(err), err_no,
            });
        } else {
            log.err("[jaccl] side-channel {s} failed (rank {d}/{d}, peer={d}): {s}\n", .{
                op, self.rank, self.size, peer_rank, @errorName(err),
            });
        }
    }

    /// Gathers `src[0..n_bytes]` from every rank into `dst[0 .. size * n_bytes]`.
    pub fn allGather(self: *TcpSideChannel, src: []const u8, dst: []u8) !void {
        const n = src.len;
        if (dst.len < self.size * n) return error.JacclBufferTooSmall;
        const eff_timeout = if (self.io_timeout_ms > 0) self.io_timeout_ms else self.timeout_ms;
        const own_ms: i64 = if (eff_timeout > 0) monotonicMs() + eff_timeout else 0;
        const forming = self.form_deadline_ms > 0 and (own_ms == 0 or self.form_deadline_ms < own_ms);
        const deadline_ms = if (forming) self.form_deadline_ms else own_ms;
        var err_no: c_int = 0;
        if (self.rank == 0) {
            @memcpy(dst[0..n], src);
            for (1..self.size) |r| {
                tcpRecvAll(self.sockets[r - 1], dst[r * n ..][0..n], deadline_ms, self.cancel, &err_no) catch |e| {
                    self.logIoError("recv", r, e, err_no);
                    return e;
                };
            }
            for (1..self.size) |r| {
                tcpSendAll(self.sockets[r - 1], dst[0 .. self.size * n], deadline_ms, self.cancel, &err_no) catch |e| {
                    self.logIoError("send", r, e, err_no);
                    return e;
                };
            }
        } else {
            tcpSendAll(self.sockets[0], src, deadline_ms, self.cancel, &err_no) catch |e| {
                self.logIoError("send", 0, e, err_no);
                return e;
            };
            tcpRecvAll(self.sockets[0], dst[0 .. self.size * n], deadline_ms, self.cancel, &err_no) catch |e| {
                self.logIoError("recv", 0, e, err_no);
                return e;
            };
        }
    }

    /// Ends the formation window. An exchange that finished after a cancel or past the deadline formed nothing.
    pub fn endFormation(self: *TcpSideChannel) !void {
        try formationLive(self.form_deadline_ms, self.cancel);
        self.form_deadline_ms = 0;
    }

    pub fn barrier(self: *TcpSideChannel) !void {
        var in_v: u32 = 0;
        var out_buf: [MAX_PEERS * 4]u8 = undefined;
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
    }
};

pub const FormOptions = struct {
    /// Budget for the whole formation, counted from its start: connect or accept, the destination exchange
    /// and the barriers.
    deadline_ms: i64 = DEFAULT_FORMATION_DEADLINE_MS,
    /// `monotonicMs` instant the formation ends at, in place of `deadline_ms`: a caller that spent part of its
    /// own budget before forming hands over what is left and no new window.
    deadline_at_ms: ?i64 = null,
    /// Caller-owned, so another thread can `cancel()` the formation and later the group's waits.
    /// A cancel pending at entry refuses the formation; the group never frees it.
    failure: ?*FailureState = null,
    listening: ?Listening = null,
    /// The caller has exchanges of its own to fit inside the same deadline and ends the formation with
    /// `JacclGroup.commit`; until then every side-channel exchange ends at that deadline.
    commit_later: bool = false,
};

pub const Formation = struct {
    failure: *FailureState,
    owns_failure: bool,
    deadline_ms: i64,
    connect: ConnectOptions,

    pub fn begin(allocator: std.mem.Allocator, opts: FormOptions) !Formation {
        const failure = opts.failure orelse try allocator.create(FailureState);
        if (opts.failure) |f| f.clearFailure() else failure.* = .{};
        // A follower retries often enough to meet a leader that starts listening late in a short budget.
        const now_ms = monotonicMs();
        // Never 0 or less, which the waits read as no deadline at all.
        const end_ms = @max(opts.deadline_at_ms orelse now_ms +| opts.deadline_ms, 1);
        const max_wait = std.math.clamp(@divTrunc(end_ms - now_ms, 32), 5, DEFAULT_CONNECT_MAX_WAIT_MS);
        return .{
            .failure = failure,
            .owns_failure = opts.failure == null,
            .deadline_ms = end_ms,
            .connect = .{
                .initial_wait_ms = @min(DEFAULT_CONNECT_INITIAL_WAIT_MS, max_wait),
                .max_wait_ms = max_wait,
                .cancel = &failure.cancelled,
                .listening = opts.listening,
                .deadline_at_ms = end_ms,
            },
        };
    }

    pub fn abandon(self: Formation, allocator: std.mem.Allocator) void {
        if (self.owns_failure) allocator.destroy(self.failure);
    }

    pub fn sideChannel(self: Formation, allocator: std.mem.Allocator, rank: usize, size: usize, coord_addr: []const u8) !TcpSideChannel {
        var sc = try TcpSideChannel.initWithOptions(allocator, rank, size, coord_addr, 0, self.connect);
        sc.form_deadline_ms = self.deadline_ms;
        sc.failure = self.failure;
        return sc;
    }
};
