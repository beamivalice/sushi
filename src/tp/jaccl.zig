//! Direct Zig JACCL TB5 RDMA engine (zero MLX, zero C++).
//! Mirrors MLX JACCL MeshGroup, RingGroup, TcpSideChannel, and ibverbs UC transport
//! with native subnet-bound TCP coordinator, EINTR/deadline handling, and JACCL_ORDERED_RS=1.
const std = @import("std");
const log = @import("../log.zig");

pub const c = @import("ibv_shim");

pub const MAX_PEERS: usize = 8;
pub const RING_MAX_CONNS: usize = 4;
pub const PIPELINE: usize = 2;
pub const RECV_POOL: usize = 4;
pub const NUM_BUFFERS: usize = 2;
pub const BUFFER_SIZES: usize = 8;
pub const FRAME_SIZE: usize = 4096;
pub const MAX_BUFFER_SIZE: usize = FRAME_SIZE << (BUFFER_SIZES - 1); // 524288
pub const MAX_SEND_WR: u32 = 32;
pub const MAX_RECV_WR: u32 = 32;
pub const SEND_WR: u64 = 1;
pub const RECV_WR: u64 = 2;
pub const MESH_RS_MIN_BYTES: usize = 32 * 1024;
pub const MESH_MULTI_WIRE_MIN_BYTES: usize = 512 * 1024;
pub const STALL_CHECK_POLLS: u64 = 1024;
pub const STALL_QUERY_NS: i64 = 100 * std.time.ns_per_ms;
pub const DEFAULT_COORD_DEADLINE_MS: i64 = 1_200_000;

pub const DType = enum {
    f32,
    bf16,
    f16,
    u32,
    u8,

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .f32, .u32 => 4,
            .bf16, .f16 => 2,
            .u8 => 1,
        };
    }
};

pub inline fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub inline fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const bias: u32 = 0x7fff +% ((u >> 16) & 1);
    return @truncate((u +% bias) >> 16);
}

pub fn reduceCopySlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    @memcpy(dst_bytes[0..src_bytes.len], src_bytes);
    _ = dt;
}

pub fn reduceAddSlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    switch (dt) {
        .f32 => {
            const s: [*]const f32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            for (0..n) |i| d[i] += s[i];
        },
        .u32 => {
            const s: [*]const u32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            for (0..n) |i| d[i] +%= s[i];
        },
        .bf16 => {
            const s: [*]const u16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum_inplace(s, d, src_bytes.len / 2);
        },
        .f16 => {
            const s: [*]const f16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 2;
            for (0..n) |i| d[i] = @floatCast(@as(f32, d[i]) + @as(f32, s[i]));
        },
        .u8 => {
            for (src_bytes, dst_bytes) |s, *d| d.* +%= s;
        },
    }
}

pub fn reduceAddTwoSlice(comptime dt: DType, a_bytes: []const u8, b_bytes: []const u8, dst_bytes: []u8) void {
    switch (dt) {
        .f32 => {
            const a: [*]const f32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            const Vec4 = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= n) : (i += 4) {
                const av = @as(*align(1) const Vec4, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec4, @ptrCast(b + i)).*;
                @as(*align(1) Vec4, @ptrCast(d + i)).* = av + bv;
            }
            while (i < n) : (i += 1) d[i] = a[i] + b[i];
        },
        .u32 => {
            const a: [*]const u32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            for (0..n) |i| d[i] = a[i] +% b[i];
        },
        .bf16 => {
            const a: [*]const u16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum2(a, b, d, a_bytes.len / 2);
        },
        .f16 => {
            const a: [*]const f16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 2;
            for (0..n) |i| d[i] = @floatCast(@as(f32, a[i]) + @as(f32, b[i]));
        },
        .u8 => {
            for (a_bytes, b_bytes, dst_bytes) |a, b, *d| d.* = a +% b;
        },
    }
}

pub fn bufferSizeFromMessage(msg_bytes: usize) struct { sz: usize, bytes: usize } {
    var k: usize = BUFFER_SIZES - 1;
    while (k > 0) : (k -= 1) {
        const bytes = FRAME_SIZE << @intCast(k);
        if (msg_bytes >= bytes) return .{ .sz = k, .bytes = bytes };
    }
    return .{ .sz = 0, .bytes = FRAME_SIZE };
}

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
        for (0..self.size) |i| {
            for (0..self.size) |j| {
                const c_len = self.at(i, j).len;
                if (i == j) {
                    if (c_len != 0) return false;
                } else {
                    if (c_len == 0) return false;
                    min_wires = @min(min_wires, c_len);
                }
            }
        }
        return min_wires >= 1 and min_wires != std.math.maxInt(usize);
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

pub fn loadDevicesJson(allocator: std.mem.Allocator, spec: []const u8) !DeviceMatrix {
    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len > 0 and trimmed[0] == '[') {
        return parseDevicesJson(allocator, trimmed);
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = std.Io.Dir.cwd().readFileAlloc(io, trimmed, allocator, .limited(1 << 20)) catch return error.JacclDevicesFileError;
    defer allocator.free(raw);
    return parseDevicesJson(allocator, raw);
}

// ── TCP Coordinator (SideChannel) ──────────────────────────────────────────

fn monotonicMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

fn sleepMs(ms: i64) void {
    if (ms <= 0) return;
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.sleep(io, .fromMilliseconds(ms), .real) catch {};
}

fn parseHostPort(allocator: std.mem.Allocator, addr: []const u8) !struct { ip_z: [:0]u8, port: u16 } {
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

fn pollFd(sock: c_int, events: c_short, deadline_ms: i64, cap_ms: ?i64) !void {
    while (true) {
        var timeout: c_int = -1;
        if (deadline_ms > 0) {
            const left = deadline_ms - monotonicMs();
            if (left <= 0) return error.JacclCoordinatorTimeout;
            timeout = @intCast(@min(left, if (cap_ms) |cm| cm else left));
        } else if (cap_ms) |cm| {
            timeout = @intCast(cm);
        }
        var pfd = [_]c.struct_pollfd{.{ .fd = sock, .events = events, .revents = 0 }};
        const rc = c.poll(&pfd, 1, timeout);
        if (rc < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.JacclTcpError;
        }
        if (rc == 0) {
            if (deadline_ms > 0 and monotonicMs() >= deadline_ms) return error.JacclCoordinatorTimeout;
            if (cap_ms != null) return error.JacclTcpTimeout;
            continue;
        }
        return;
    }
}

fn finishConnect(sock: c_int, deadline_ms: i64) !void {
    try pollFd(sock, c.POLLOUT, deadline_ms, 10_000);
    var err_code: c_int = 0;
    var err_len: c.socklen_t = @sizeOf(c_int);
    if (c.getsockopt(sock, c.SOL_SOCKET, c.SO_ERROR, &err_code, &err_len) != 0) {
        return error.JacclTcpError;
    }
    if (err_code != 0) return error.JacclTcpConnectFailed;
}

fn tcpSendAll(sock: c_int, buf: []const u8, deadline_ms: i64) !void {
    var sent: usize = 0;
    while (sent < buf.len) {
        if (deadline_ms > 0) try pollFd(sock, c.POLLOUT, deadline_ms, null);
        const n = c.send(sock, buf[sent..].ptr, buf.len - sent, 0);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        sent += @intCast(n);
    }
}

fn tcpRecvAll(sock: c_int, buf: []u8, deadline_ms: i64) !void {
    var got: usize = 0;
    while (got < buf.len) {
        if (deadline_ms > 0) try pollFd(sock, c.POLLIN, deadline_ms, null);
        const n = c.recv(sock, buf[got..].ptr, buf.len - got, 0);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @backingInt(std.c.E.INTR) or e == @backingInt(std.c.E.AGAIN)) continue;
            return error.JacclTcpError;
        }
        if (n == 0) return error.JacclTcpClosed;
        got += @intCast(n);
    }
}

pub const TcpSideChannel = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    sockets: []c_int,
    deadline_ms: i64,

    pub fn init(allocator: std.mem.Allocator, rank: usize, size: usize, coord_addr: []const u8, timeout_ms: i64) !TcpSideChannel {
        const hp = try parseHostPort(allocator, coord_addr);
        defer allocator.free(hp.ip_z);

        const deadline_ms: i64 = if (timeout_ms > 0) monotonicMs() + timeout_ms else 0;
        const sockets = try allocator.alloc(c_int, size - 1);
        @memset(sockets, -1);
        errdefer {
            for (sockets) |s| if (s >= 0) {
                _ = c.close(s);
            };
            allocator.free(sockets);
        }

        if (rank == 0) {
            const listen_sock = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            if (listen_sock < 0) return error.JacclTcpError;
            defer _ = c.close(listen_sock);

            const one: c_int = 1;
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

            for (0..size - 1) |_| {
                try pollFd(listen_sock, c.POLLIN, deadline_ms, null);
                var peer_sock: c_int = -1;
                while (true) {
                    peer_sock = c.accept(listen_sock, null, null);
                    if (peer_sock >= 0) break;
                    if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                    return error.JacclTcpAcceptFailed;
                }
                errdefer _ = c.close(peer_sock);
                var peer_rank_i32: i32 = -1;
                try tcpRecvAll(peer_sock, std.mem.asBytes(&peer_rank_i32), deadline_ms);
                if (peer_rank_i32 <= 0 or peer_rank_i32 >= @as(i32, @intCast(size))) return error.JacclInvalidRank;
                const idx: usize = @intCast(peer_rank_i32 - 1);
                if (sockets[idx] >= 0) return error.JacclDuplicateRank;
                sockets[idx] = peer_sock;
            }
        } else {
            var dst: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            dst.sin_len = @sizeOf(c.struct_sockaddr_in);
            dst.sin_family = c.AF_INET;
            dst.sin_port = std.mem.nativeToBig(u16, hp.port);
            if (c.inet_pton(c.AF_INET, hp.ip_z.ptr, &dst.sin_addr) != 1) {
                return error.JacclInvalidCoordinator;
            }

            var wait_ms: i64 = 20;
            var connected_sock: c_int = -1;
            var attempt: usize = 0;
            while (attempt < 20) : (attempt += 1) {
                if (deadline_ms > 0 and monotonicMs() >= deadline_ms) return error.JacclCoordinatorTimeout;
                const s = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
                if (s < 0) return error.JacclTcpError;
                bindToSubnet(s, &dst);
                const rc = c.connect(s, @ptrCast(&dst), @sizeOf(c.struct_sockaddr_in));
                if (rc == 0) {
                    connected_sock = s;
                    break;
                }
                const e = std.c._errno().*;
                if (e == @backingInt(std.c.E.INTR)) {
                    if (finishConnect(s, deadline_ms)) |_| {
                        connected_sock = s;
                        break;
                    } else |_| {}
                }
                _ = c.close(s);
                if (attempt + 1 < 20) {
                    const sleep_for = if (deadline_ms > 0) @min(wait_ms, @max(@as(i64, 1), deadline_ms - monotonicMs())) else wait_ms;
                    sleepMs(sleep_for);
                    wait_ms = @min(wait_ms * 2, 1000);
                }
            }
            if (connected_sock < 0) return error.JacclTcpConnectFailed;
            sockets[0] = connected_sock;
            const my_rank: i32 = @intCast(rank);
            try tcpSendAll(connected_sock, std.mem.asBytes(&my_rank), deadline_ms);
        }

        return .{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .sockets = sockets,
            .deadline_ms = deadline_ms,
        };
    }

    pub fn deinit(self: *TcpSideChannel) void {
        for (self.sockets) |s| if (s >= 0) {
            _ = c.close(s);
        };
        self.allocator.free(self.sockets);
        self.* = undefined;
    }

    /// Gathers `src[0..n_bytes]` from every rank into `dst[0 .. size * n_bytes]`.
    pub fn allGather(self: *TcpSideChannel, src: []const u8, dst: []u8) !void {
        const n = src.len;
        if (dst.len < self.size * n) return error.JacclBufferTooSmall;
        if (self.rank == 0) {
            @memcpy(dst[0..n], src);
            for (1..self.size) |r| {
                try tcpRecvAll(self.sockets[r - 1], dst[r * n ..][0..n], self.deadline_ms);
            }
            for (1..self.size) |r| {
                try tcpSendAll(self.sockets[r - 1], dst[0 .. self.size * n], self.deadline_ms);
            }
        } else {
            try tcpSendAll(self.sockets[0], src, self.deadline_ms);
            try tcpRecvAll(self.sockets[0], dst[0 .. self.size * n], self.deadline_ms);
        }
    }

    pub fn barrier(self: *TcpSideChannel) !void {
        var in_v: u32 = 0;
        var out_buf: [MAX_PEERS * 4]u8 = undefined;
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
        try self.allGather(std.mem.asBytes(&in_v), out_buf[0 .. self.size * 4]);
    }
};

// ── RDMA SharedBuffer & Connection ─────────────────────────────────────────

const MrSlot = struct {
    pd: *c.ibv_shim_pd,
    mr: *c.ibv_shim_mr,
    lkey: u32,
};

pub const SharedBuffer = struct {
    data: [*]u8,
    num_bytes: usize,
    mrs: [MAX_PEERS]MrSlot = undefined,
    mr_count: usize = 0,

    pub fn init(num_bytes: usize) !SharedBuffer {
        const ps_raw = c.sysconf(c._SC_PAGESIZE);
        const page_size: usize = if (ps_raw > 0) @intCast(ps_raw) else 16384;
        var raw: ?*anyopaque = null;
        if (std.c.posix_memalign(&raw, page_size, @max(num_bytes, 1)) != 0 or raw == null) {
            return error.OutOfMemory;
        }
        const ptr: [*]u8 = @ptrCast(raw.?);
        @memset(ptr[0..@max(num_bytes, 1)], 0);
        return .{ .data = ptr, .num_bytes = num_bytes };
    }

    pub fn deinit(self: *SharedBuffer) void {
        for (self.mrs[0..self.mr_count]) |slot| {
            _ = c.ibv_shim_dereg_mr(slot.mr);
        }
        std.c.free(self.data);
        self.* = undefined;
    }

    pub fn registerPd(self: *SharedBuffer, pd: *c.ibv_shim_pd) !void {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return;
        }
        if (self.mr_count >= MAX_PEERS) return error.JacclTooManyPds;
        var info: c.ibv_shim_mr_info = undefined;
        const mr = c.ibv_shim_reg_mr(pd, self.data, self.num_bytes, &info) orelse return error.JacclRegMrFailed;
        self.mrs[self.mr_count] = .{ .pd = pd, .mr = mr, .lkey = info.lkey };
        self.mr_count += 1;
    }

    pub fn lkeyFor(self: *const SharedBuffer, pd: *const c.ibv_shim_pd) u32 {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return slot.lkey;
        }
        unreachable;
    }
};

pub const FailureState = struct {
    failed: std.atomic.Value(bool) = .init(false),
};

pub const ArrivedRecv = struct {
    slot: u8,
    byte_len: u32,
};

pub const Connection = struct {
    ctx: ?*c.ibv_shim_context = null,
    pd: ?*c.ibv_shim_pd = null,
    cq: ?*c.ibv_shim_cq = null,
    qp: ?*c.ibv_shim_qp = null,
    src: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest),
    has_src: bool = false,
    failure: ?*FailureState = null,
    empty_polls: u64 = 0,
    stall_start_ns: i64 = 0,
    last_query_ns: i64 = 0,
    recv_pool: [RECV_POOL]SharedBuffer = undefined,
    recv_pool_len: usize = 0,
    arrived: [RECV_POOL]ArrivedRecv = undefined,
    arrived_head: usize = 0,
    arrived_len: usize = 0,
    pending_sends: usize = 0,

    pub fn openDeviceByName(name: []const u8) !Connection {
        if (c.ibv_shim_init() != 0) return error.JacclRdmaUnavailable;
        var num_devs: c_int = 0;
        const list = c.ibv_shim_get_device_list(&num_devs) orelse return error.JacclRdmaUnavailable;
        defer c.ibv_shim_free_device_list(list);

        var i: usize = 0;
        const n: usize = @intCast(@max(num_devs, 0));
        while (i < n) : (i += 1) {
            const dev = list[i] orelse continue;
            const dname_c = c.ibv_shim_get_device_name(dev) orelse continue;
            const dname = std.mem.span(dname_c);
            if (std.mem.eql(u8, dname, name)) {
                const ctx = c.ibv_shim_open_device(dev) orelse return error.JacclDeviceOpenFailed;
                return .{ .ctx = ctx };
            }
        }
        return error.JacclDeviceNotFound;
    }

    pub fn deinit(self: *Connection) void {
        if (self.qp) |qp| _ = c.ibv_shim_destroy_qp(qp);
        if (self.cq) |cq| _ = c.ibv_shim_destroy_cq(cq);
        for (self.recv_pool[0..self.recv_pool_len]) |*b| b.deinit();
        self.recv_pool_len = 0;
        if (self.pd) |pd| _ = c.ibv_shim_dealloc_pd(pd);
        if (self.ctx) |ctx| _ = c.ibv_shim_close_device(ctx);
        self.* = .{};
    }

    pub fn allocPdCqQp(self: *Connection) !void {
        const ctx = self.ctx orelse return;
        self.pd = c.ibv_shim_alloc_pd(ctx) orelse return error.JacclAllocPdFailed;
        self.cq = c.ibv_shim_create_cq(ctx, @intCast(MAX_SEND_WR + MAX_RECV_WR)) orelse return error.JacclCreateCqFailed;
        self.qp = c.ibv_shim_create_qp(ctx, self.pd.?, self.cq.?, MAX_SEND_WR, MAX_RECV_WR) orelse return error.JacclCreateQpFailed;
    }

    pub fn allocRecvPool(self: *Connection) !void {
        const pd = self.pd orelse return;
        if (self.recv_pool_len == RECV_POOL) return;
        for (self.recv_pool_len..RECV_POOL) |i| {
            self.recv_pool[i] = try SharedBuffer.init(MAX_BUFFER_SIZE);
            errdefer self.recv_pool[i].deinit();
            try self.recv_pool[i].registerPd(pd);
            self.recv_pool_len += 1;
        }
    }

    pub fn qpInit(self: *Connection) !void {
        const qp = self.qp orelse return;
        if (c.ibv_shim_qp_init(qp, 1) != 0) return error.JacclQpInitFailed;
    }

    pub fn postRecvBytes(self: *Connection, slot: usize, byte_len: usize) !void {
        if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
        const buf = &self.recv_pool[slot];
        if (byte_len > buf.num_bytes) return error.JacclRecvTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        if (c.ibv_shim_post_recv(self.qp.?, (RECV_WR << 16) | slot, @intFromPtr(buf.data), @intCast(byte_len), lkey) != 0) {
            if (self.failure) |f| f.failed.store(true, .release);
            return error.JacclPostRecvFailed;
        }
    }

    pub fn postRecvSlot(self: *Connection, slot: usize) !void {
        return self.postRecvBytes(slot, self.recv_pool[slot].num_bytes);
    }

    pub fn postInitialRecvs(self: *Connection) !void {
        if (self.qp == null) return;
        for (0..self.recv_pool_len) |slot| {
            try self.postRecvSlot(slot);
        }
    }

    pub fn queryDest(self: *Connection) !c.ibv_shim_dest {
        const ctx = self.ctx orelse return std.mem.zeroes(c.ibv_shim_dest);
        const qp = self.qp orelse return std.mem.zeroes(c.ibv_shim_dest);
        if (!self.has_src) {
            if (c.ibv_shim_query_dest(ctx, qp, 1, 7, &self.src) != 0) return error.JacclQueryDestFailed;
            self.has_src = true;
        }
        return self.src;
    }

    pub fn qpRtrRts(self: *Connection, dst: *const c.ibv_shim_dest) !void {
        const qp = self.qp orelse return;
        if (!self.has_src) _ = try self.queryDest();
        if (c.ibv_shim_qp_rtr(qp, dst, 1, self.src.sgid_index) != 0) return error.JacclQpRtrFailed;
        if (c.ibv_shim_qp_rts(qp, self.src.psn) != 0) return error.JacclQpRtsFailed;
    }

    pub fn postSendBytes(self: *Connection, buf: *const SharedBuffer, byte_len: usize, wr_id: u64) !void {
        if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
        if (byte_len > buf.num_bytes) return error.JacclSendTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        if (c.ibv_shim_post_send(self.qp.?, wr_id, @intFromPtr(buf.data), @intCast(byte_len), lkey) != 0) {
            if (self.failure) |f| f.failed.store(true, .release);
            return error.JacclPostSendFailed;
        }
        self.pending_sends += 1;
    }

    pub fn postSend(self: *Connection, buf: *const SharedBuffer, wr_id: u64) !void {
        return self.postSendBytes(buf, buf.num_bytes, wr_id);
    }

    fn nowNs() i64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
    }

    pub fn pollEvents(self: *Connection, send_buf_done: ?*[PIPELINE]usize) !usize {
        if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
        const cq = self.cq orelse return 0;
        var wcs: [64]c.ibv_shim_wc = undefined;
        const n_raw = c.ibv_shim_poll_cq(cq, @intCast(wcs.len), &wcs);
        if (n_raw > 0) {
            const n: usize = @intCast(n_raw);
            for (wcs[0..n]) |wc| {
                if (wc.status != 0) {
                    log.warn("[jaccl] wc error status={d} opcode={d} wr_id=0x{x} byte_len={d} qp_num={d} pending_sends={d} arrived_len={d}\n", .{
                        wc.status, wc.opcode, wc.wr_id, wc.byte_len, wc.qp_num, self.pending_sends, self.arrived_len,
                    });
                    if (self.failure) |f| f.failed.store(true, .release);
                    return error.JacclWcError;
                }
                const work_type = wc.wr_id >> 16;
                if (work_type == SEND_WR) {
                    if (self.pending_sends == 0) return error.JacclUnexpectedSendWc;
                    self.pending_sends -= 1;
                    if (send_buf_done) |done| {
                        const b: usize = @intCast((wc.wr_id >> 8) & 0xff);
                        done[b] += 1;
                    }
                } else if (work_type == RECV_WR) {
                    if (self.arrived_len >= RECV_POOL) return error.JacclRecvQueueOverflow;
                    const tail = (self.arrived_head + self.arrived_len) % RECV_POOL;
                    self.arrived[tail] = .{
                        .slot = @intCast(wc.wr_id & 0xff),
                        .byte_len = wc.byte_len,
                    };
                    self.arrived_len += 1;
                }
            }
            self.empty_polls = 0;
            return n;
        } else if (n_raw < 0) {
            if (self.failure) |f| f.failed.store(true, .release);
            return error.JacclPollFailed;
        }
        self.empty_polls += 1;
        if (self.empty_polls >= STALL_CHECK_POLLS) {
            const now = nowNs();
            if (self.empty_polls == STALL_CHECK_POLLS) {
                self.stall_start_ns = now;
                self.last_query_ns = now;
            } else if (now - self.last_query_ns >= STALL_QUERY_NS) {
                self.last_query_ns = now;
                if (c.ibv_shim_qp_in_error(self.qp.?) == 1) {
                    if (self.failure) |f| f.failed.store(true, .release);
                    return error.JacclQpErrorState;
                }
            }
        }
        return 0;
    }

    pub fn popArrived(self: *Connection) ?ArrivedRecv {
        if (self.arrived_len == 0) return null;
        const item = self.arrived[self.arrived_head];
        self.arrived_head = (self.arrived_head + 1) % RECV_POOL;
        self.arrived_len -= 1;
        return item;
    }
};

// ── MeshGroup ──────────────────────────────────────────────────────────────

pub const MeshGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_wires: usize,
    ordered_rs: bool,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    /// `[wire][peer]` (peer == rank has ctx == null).
    conns: [][]Connection,
    /// `[wire][PIPELINE]` each `MAX_BUFFER_SIZE`, registered to all peer PDs on `wire`.
    send_buffers: [][]SharedBuffer,
    /// `[wire][PIPELINE * size]` (empty when size == 2), `[b * size + peer]` registered to `conns[wire][peer].pd`.
    scatter_send_buffers: [][]SharedBuffer,
    /// `[wire]` each `PIPELINE * MAX_BUFFER_SIZE`.
    staging_mem: [][]u8,
    /// Per-wire 2-slot send rotation for `allReduceTwoRankSingleChunk` so local SEND completion overlaps with next op.
    two_rank_send_slot: [RING_MAX_CONNS]usize = @splat(0),
    two_rank_slot_busy: [RING_MAX_CONNS][PIPELINE]bool = @splat(@splat(false)),

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8, ordered_rs: bool) !MeshGroup {
        if (!matrix.isValidMesh()) return error.JacclInvalidMesh;
        const size = matrix.size;
        const n_wires = matrix.meshWires();

        var sc = try TcpSideChannel.init(allocator, rank, size, coord_addr, DEFAULT_COORD_DEADLINE_MS);
        errdefer sc.deinit();

        const conns = try allocator.alloc([]Connection, n_wires);
        var conns_made: usize = 0;
        errdefer {
            for (conns[0..conns_made]) |wire| {
                for (wire) |*cn| cn.deinit();
                allocator.free(wire);
            }
            allocator.free(conns);
        }

        const send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var bufs_made: usize = 0;
        errdefer {
            for (send_buffers[0..bufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(send_buffers);
        }

        const scatter_send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var sbufs_made: usize = 0;
        errdefer {
            for (scatter_send_buffers[0..sbufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(scatter_send_buffers);
        }

        const staging_mem = try allocator.alloc([]u8, n_wires);
        var stage_made: usize = 0;
        errdefer {
            for (staging_mem[0..stage_made]) |sm| allocator.free(sm);
            allocator.free(staging_mem);
        }

        for (0..n_wires) |w| {
            const wire = try allocator.alloc(Connection, size);
            var peers_made: usize = 0;
            errdefer {
                for (wire[0..peers_made]) |*cn| cn.deinit();
                allocator.free(wire);
            }
            for (0..size) |p| {
                if (p == rank) {
                    wire[p] = .{};
                } else {
                    const dev_name = matrix.at(rank, p)[w];
                    wire[p] = try Connection.openDeviceByName(dev_name);
                    try wire[p].allocPdCqQp();
                    try wire[p].allocRecvPool();
                    try wire[p].qpInit();
                }
                peers_made += 1;
            }
            conns[w] = wire;
            conns_made += 1;

            const mbufs = try allocator.alloc(SharedBuffer, PIPELINE);
            var mb_made: usize = 0;
            errdefer {
                for (mbufs[0..mb_made]) |*b| b.deinit();
                allocator.free(mbufs);
            }
            for (0..PIPELINE) |b| {
                mbufs[b] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                mb_made += 1;
                for (wire) |*cn| if (cn.pd) |pd| try mbufs[b].registerPd(pd);
            }
            send_buffers[w] = mbufs;
            bufs_made += 1;

            if (size > 2) {
                const n_sc_bufs = PIPELINE * size;
                const sbufs = try allocator.alloc(SharedBuffer, n_sc_bufs);
                var sb_made: usize = 0;
                errdefer {
                    for (sbufs[0..sb_made]) |*b| b.deinit();
                    allocator.free(sbufs);
                }
                for (0..PIPELINE) |b| {
                    for (0..size) |p| {
                        const idx = b * size + p;
                        sbufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                        sb_made += 1;
                        if (p != rank) {
                            try sbufs[idx].registerPd(wire[p].pd.?);
                        }
                    }
                }
                scatter_send_buffers[w] = sbufs;
            } else {
                scatter_send_buffers[w] = try allocator.alloc(SharedBuffer, 0);
            }
            sbufs_made += 1;

            staging_mem[w] = try allocator.alloc(u8, PIPELINE * MAX_BUFFER_SIZE);
            stage_made += 1;
        }

        // Exchange destinations across all ranks via coordinator.
        const dest_count = n_wires * size;
        const local_dests = try allocator.alloc(c.ibv_shim_dest, dest_count);
        defer allocator.free(local_dests);
        for (0..n_wires) |w| {
            for (0..size) |p| {
                local_dests[w * size + p] = try conns[w][p].queryDest();
            }
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * dest_count);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_wires) |w| {
            for (0..size) |p| {
                if (p == rank) continue;
                const peer_dest = &all_dests[p * dest_count + w * size + rank];
                try conns[w][p].qpRtrRts(peer_dest);
            }
        }

        try sc.barrier();

        const failure_state = try allocator.create(FailureState);
        failure_state.* = .{};

        const self = MeshGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_wires = n_wires,
            .ordered_rs = ordered_rs,
            .side_channel = sc,
            .failure = failure_state,
            .conns = conns,
            .send_buffers = send_buffers,
            .scatter_send_buffers = scatter_send_buffers,
            .staging_mem = staging_mem,
        };
        for (self.conns) |wire| {
            for (wire) |*cn| cn.failure = failure_state;
        }
        return self;
    }

    pub fn deinit(self: *MeshGroup) void {
        for (0..self.n_wires) |w| self.drainWireSends(w) catch {};
        for (self.staging_mem) |sm| self.allocator.free(sm);
        self.allocator.free(self.staging_mem);
        for (self.scatter_send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.scatter_send_buffers);
        for (self.send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.send_buffers);
        for (self.conns) |wire| {
            for (wire) |*cn| cn.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.conns);
        self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    fn sendBuf(self: *MeshGroup, w: usize, buff: usize) *SharedBuffer {
        return &self.send_buffers[w][buff];
    }

    fn scatterSendBuf(self: *MeshGroup, w: usize, buff: usize, peer: usize) *SharedBuffer {
        return &self.scatter_send_buffers[w][buff * self.size + peer];
    }

    fn postSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        const b = self.sendBuf(w, buff);
        const wr_id = (SEND_WR << 16) | (@as(u64, buff) << 8);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(b, byte_len, wr_id | p);
        }
    }

    fn scatterPostSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        const wr_id = (SEND_WR << 16) | (@as(u64, buff) << 8);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(self.scatterSendBuf(w, buff, p), byte_len, wr_id | p);
        }
    }

    fn pollAll(self: *MeshGroup, w: usize, send_buf_done: ?*[PIPELINE]usize) !void {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            _ = try self.conns[w][p].pollEvents(send_buf_done);
        }
    }

    fn anyPendingSends(self: *MeshGroup, w: usize) bool {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            if (self.conns[w][p].pending_sends > 0) return true;
        }
        return false;
    }

    fn drainWireSends(self: *MeshGroup, w: usize) !void {
        while (self.anyPendingSends(w)) {
            var done: [PIPELINE]usize = @splat(0);
            try self.pollAll(w, &done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }
    }

    pub fn allSum(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const total_bytes = count * elem_b;
        if (self.n_wires > 1 and total_bytes >= MESH_MULTI_WIRE_MIN_BYTES) {
            try self.allSumMultiWire(dt, in_ptr, out_ptr, count);
            return;
        }
        try self.allSumWire(dt, 0, in_ptr, out_ptr, count);
    }

    fn allSumMultiWire(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const per_wire = (count + self.n_wires - 1) / self.n_wires;
        var threads: [RING_MAX_CONNS]std.Thread = undefined;
        var errs: [RING_MAX_CONNS]?anyerror = @splat(null);
        var launched: usize = 0;

        for (1..self.n_wires) |w| {
            const start = w * per_wire;
            if (start >= count) break;
            const c_w = @min(per_wire, count - start);
            const Ctx = struct {
                grp: *MeshGroup,
                wire: usize,
                ip: [*]const u8,
                op: [*]u8,
                cnt: usize,
                err_out: *?anyerror,
                fn run(ctx: @This()) void {
                    ctx.grp.allSumWire(dt, ctx.wire, ctx.ip, ctx.op, ctx.cnt) catch |e| {
                        ctx.err_out.* = e;
                    };
                }
            };
            threads[launched] = try std.Thread.spawn(.{}, Ctx.run, .{Ctx{
                .grp = self,
                .wire = w,
                .ip = in_ptr + start * elem_b,
                .op = out_ptr + start * elem_b,
                .cnt = c_w,
                .err_out = &errs[launched],
            }});
            launched += 1;
        }
        const c0 = @min(per_wire, count);
        var main_err: ?anyerror = null;
        self.allSumWire(dt, 0, in_ptr, out_ptr, c0) catch |e| {
            main_err = e;
        };
        for (0..launched) |i| threads[i].join();
        if (main_err) |e| return e;
        for (errs[0..launched]) |maybe_e| if (maybe_e) |e| return e;
    }

    fn allSumWire(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const n_bytes = count * elem_b;
        if (self.size == 2 and n_bytes <= MAX_BUFFER_SIZE) {
            try self.allReduceTwoRankSingleChunk(dt, w, in_ptr, out_ptr, count);
        } else if (self.size > 2 and n_bytes > MESH_RS_MIN_BYTES) {
            try self.allReduceScatterGather(dt, w, in_ptr, out_ptr, count);
        } else {
            try self.allReduceDirect(dt, w, in_ptr, out_ptr, count);
        }
    }

    fn allReduceTwoRankSingleChunk(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const byte_len = count * elem_b;
        const xfer_bytes = std.mem.alignForward(usize, byte_len, 64);
        const peer: usize = 1 - self.rank;
        const conn = &self.conns[w][peer];

        const b = self.two_rank_send_slot[w];
        while (self.two_rank_slot_busy[w][b]) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }

        try conn.postRecvBytes(0, xfer_bytes);
        const send_buf = self.sendBuf(w, b);
        @memcpy(send_buf.data[0..byte_len], in_ptr[0..byte_len]);
        try conn.postSendBytes(send_buf, xfer_bytes, (SEND_WR << 16) | (@as(u64, b) << 8) | peer);
        self.two_rank_slot_busy[w][b] = true;
        self.two_rank_send_slot[w] = (b + 1) % PIPELINE;

        var arrived = false;
        while (!arrived) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
            if (conn.popArrived()) |arr| {
                arrived = true;
                const recv_slice = conn.recv_pool[arr.slot].data[0..byte_len];
                const send_slice = send_buf.data[0..byte_len];
                const dst_slice = out_ptr[0..byte_len];
                if (self.rank == 0) {
                    reduceAddTwoSlice(dt, send_slice, recv_slice, dst_slice);
                } else {
                    reduceAddTwoSlice(dt, recv_slice, send_slice, dst_slice);
                }
            }
        }
    }

    fn allReduceDirect(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        try self.drainWireSends(w);
        const elem_b = dt.elemBytes();
        const chunk_bytes = (bufferSizeFromMessage(count * elem_b).bytes / elem_b) * elem_b;
        const n_per_chunk = chunk_bytes / elem_b;
        const total_chunks = (count + n_per_chunk - 1) / n_per_chunk;
        const num_peers = self.size - 1;

        var completed_send: [PIPELINE]usize = @splat(0);
        var send_busy: [PIPELINE]bool = @splat(false);
        var posted_recvs: [MAX_PEERS]usize = @splat(0);
        var consumed: [MAX_PEERS]usize = @splat(0);
        var sent_chunks: usize = 0;
        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            for (0..initial_recvs) |slot| {
                try self.conns[w][p].postRecvBytes(slot, chunk_bytes);
                posted_recvs[p] += 1;
            }
        }

        var buff: usize = 0;
        while (sent_chunks < total_chunks and buff < PIPELINE) : (buff += 1) {
            const off = sent_chunks * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            const src_slice = in_ptr[off * elem_b ..][0..byte_len];
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], src_slice);
            @memcpy(self.sendBuf(w, buff).data[0..byte_len], src_slice);
            try self.postSendAllBytes(w, buff, chunk_bytes);
            send_busy[buff] = true;
            sent_chunks += 1;
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, &completed_send);
            for (0..PIPELINE) |b| {
                if (send_busy[b] and completed_send[b] == num_peers) {
                    send_busy[b] = false;
                    completed_send[b] = 0;
                }
            }

            while (reduce_chunk < total_chunks) {
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];
                const b = reduce_chunk % PIPELINE;

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][b * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                    const next_chunk = reduce_chunk + PIPELINE;
                    if (next_chunk < total_chunks) {
                        const off = next_chunk * n_per_chunk;
                        const next_elems = @min(n_per_chunk, count - off);
                        @memcpy(
                            self.staging_mem[w][b * MAX_BUFFER_SIZE ..][0 .. next_elems * elem_b],
                            in_ptr[off * elem_b ..][0 .. next_elems * elem_b],
                        );
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                    consumed[reduce_rank] += 1;
                    if (posted_recvs[reduce_rank] < total_chunks) {
                        try self.conns[w][reduce_rank].postRecvBytes(arr.slot, chunk_bytes);
                        posted_recvs[reduce_rank] += 1;
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }

            while (sent_chunks < total_chunks) {
                const b = sent_chunks % PIPELINE;
                if (send_busy[b]) break;
                var peers_ready = true;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    if (sent_chunks >= consumed[p] + PIPELINE) {
                        peers_ready = false;
                        break;
                    }
                }
                if (!peers_ready) break;
                const off = sent_chunks * n_per_chunk;
                const elems = @min(n_per_chunk, count - off);
                const byte_len = elems * elem_b;
                @memcpy(self.sendBuf(w, b).data[0..byte_len], in_ptr[off * elem_b ..][0..byte_len]);
                try self.postSendAllBytes(w, b, chunk_bytes);
                send_busy[b] = true;
                sent_chunks += 1;
            }
        }
    }

    fn sumScatter(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        if (self.ordered_rs) {
            try self.sumScatterOrdered(dt, w, in_ptr, out_ptr, count, stride_elems);
        } else {
            try self.sumScatterUnordered(dt, w, in_ptr, out_ptr, count, stride_elems);
        }
    }

    fn sumScatterOrdered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const chunk_bytes = (bufferSizeFromMessage(count * elem_b).bytes / elem_b) * elem_b;
        const n_per_chunk = chunk_bytes / elem_b;
        const total_chunks = (count + n_per_chunk - 1) / n_per_chunk;
        const num_peers = self.size - 1;

        var completed_send: [PIPELINE]usize = @splat(0);
        var send_busy: [PIPELINE]bool = @splat(false);
        var posted_recvs: [MAX_PEERS]usize = @splat(0);
        var consumed: [MAX_PEERS]usize = @splat(0);
        var sent_chunks: usize = 0;
        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            for (0..initial_recvs) |slot| {
                try self.conns[w][p].postRecvBytes(slot, chunk_bytes);
                posted_recvs[p] += 1;
            }
        }

        var buff: usize = 0;
        while (sent_chunks < total_chunks and buff < PIPELINE) : (buff += 1) {
            const off = sent_chunks * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], our_chunk[off * elem_b ..][0..byte_len]);
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
            send_busy[buff] = true;
            sent_chunks += 1;
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, &completed_send);
            for (0..PIPELINE) |b| {
                if (send_busy[b] and completed_send[b] == num_peers) {
                    send_busy[b] = false;
                    completed_send[b] = 0;
                }
            }

            while (reduce_chunk < total_chunks) {
                const b = reduce_chunk % PIPELINE;
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][b * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                    const next_chunk = reduce_chunk + PIPELINE;
                    if (next_chunk < total_chunks) {
                        const off = next_chunk * n_per_chunk;
                        const next_elems = @min(n_per_chunk, count - off);
                        @memcpy(
                            self.staging_mem[w][b * MAX_BUFFER_SIZE ..][0 .. next_elems * elem_b],
                            our_chunk[off * elem_b ..][0 .. next_elems * elem_b],
                        );
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                    consumed[reduce_rank] += 1;
                    if (posted_recvs[reduce_rank] < total_chunks) {
                        try self.conns[w][reduce_rank].postRecvBytes(arr.slot, chunk_bytes);
                        posted_recvs[reduce_rank] += 1;
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }

            while (sent_chunks < total_chunks) {
                const b = sent_chunks % PIPELINE;
                if (send_busy[b]) break;
                var peers_ready = true;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    if (sent_chunks >= consumed[p] + PIPELINE) {
                        peers_ready = false;
                        break;
                    }
                }
                if (!peers_ready) break;
                const off = sent_chunks * n_per_chunk;
                const elems = @min(n_per_chunk, count - off);
                const byte_len = elems * elem_b;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    const src = in_ptr + (p * stride_elems + off) * elem_b;
                    @memcpy(self.scatterSendBuf(w, b, p).data[0..byte_len], src[0..byte_len]);
                }
                try self.scatterPostSendAllBytes(w, b, chunk_bytes);
                send_busy[b] = true;
                sent_chunks += 1;
            }
        }
    }

    fn sumScatterUnordered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const chunk_bytes = (bufferSizeFromMessage(count * elem_b).bytes / elem_b) * elem_b;
        const n_per_chunk = chunk_bytes / elem_b;
        const total_chunks = (count + n_per_chunk - 1) / n_per_chunk;
        const num_peers = self.size - 1;

        var completed_send: [PIPELINE]usize = @splat(0);
        var send_busy: [PIPELINE]bool = @splat(false);
        var posted_recvs: [MAX_PEERS]usize = @splat(0);
        var consumed: [MAX_PEERS]usize = @splat(0);
        var sent_chunks: usize = 0;
        var write_off: [MAX_PEERS]usize = @splat(0);

        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            for (0..initial_recvs) |slot| {
                try self.conns[w][p].postRecvBytes(slot, chunk_bytes);
                posted_recvs[p] += 1;
            }
        }

        var buff: usize = 0;
        while (sent_chunks < total_chunks and buff < PIPELINE) : (buff += 1) {
            const off = sent_chunks * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
            send_busy[buff] = true;
            sent_chunks += 1;
        }

        @memcpy(out_ptr[0 .. count * elem_b], our_chunk[0 .. count * elem_b]);

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < count) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, &completed_send);
            for (0..PIPELINE) |b| {
                if (send_busy[b] and completed_send[b] == num_peers) {
                    send_busy[b] = false;
                    completed_send[b] = 0;
                }
            }

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < count) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const elems = @min(n_per_chunk, count - write_off[p]);
                    const byte_len = elems * elem_b;
                    reduceAddSlice(dt, self.conns[w][p].recv_pool[arr.slot].data[0..byte_len], out_ptr[write_off[p] * elem_b ..][0..byte_len]);
                    write_off[p] += elems;
                    consumed[p] += 1;
                    if (posted_recvs[p] < total_chunks) {
                        try self.conns[w][p].postRecvBytes(arr.slot, chunk_bytes);
                        posted_recvs[p] += 1;
                    }
                }
            }

            while (sent_chunks < total_chunks) {
                const b = sent_chunks % PIPELINE;
                if (send_busy[b]) break;
                var peers_ready = true;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    if (sent_chunks >= consumed[p] + PIPELINE) {
                        peers_ready = false;
                        break;
                    }
                }
                if (!peers_ready) break;
                const off = sent_chunks * n_per_chunk;
                const elems = @min(n_per_chunk, count - off);
                const byte_len = elems * elem_b;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    const src = in_ptr + (p * stride_elems + off) * elem_b;
                    @memcpy(self.scatterSendBuf(w, b, p).data[0..byte_len], src[0..byte_len]);
                }
                try self.scatterPostSendAllBytes(w, b, chunk_bytes);
                send_busy[b] = true;
                sent_chunks += 1;
            }
        }
    }

    fn allReduceScatterGather(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const chunk = count / self.size;
        const base = chunk * self.size;
        if (chunk > 0) {
            const shard = out_ptr + self.rank * chunk * elem_b;
            try self.sumScatter(dt, w, in_ptr, shard, chunk, chunk);
            try self.allGatherWire(w, shard, out_ptr, chunk * elem_b, chunk * elem_b);
        }
        if (base < count) {
            try self.allReduceDirect(dt, w, in_ptr + base * elem_b, out_ptr + base * elem_b, count - base);
        }
    }

    pub fn allGather(self: *MeshGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        if (n_bytes == 0) return;
        try self.allGatherWire(0, in_ptr, out_ptr, n_bytes, n_bytes);
    }

    fn allGatherWire(self: *MeshGroup, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize, stride: usize) !void {
        try self.drainWireSends(w);
        const our_data = out_ptr + self.rank * stride;
        if (in_ptr != our_data) {
            @memcpy(our_data[0..n_bytes], in_ptr[0..n_bytes]);
        }

        const n_chunk = bufferSizeFromMessage(n_bytes).bytes;
        const total_chunks = (n_bytes + n_chunk - 1) / n_chunk;
        const num_peers = self.size - 1;

        var completed_send: [PIPELINE]usize = @splat(0);
        var send_busy: [PIPELINE]bool = @splat(false);
        var posted_recvs: [MAX_PEERS]usize = @splat(0);
        var consumed: [MAX_PEERS]usize = @splat(0);
        var sent_chunks: usize = 0;
        var write_off: [MAX_PEERS]usize = @splat(0);

        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            for (0..initial_recvs) |slot| {
                try self.conns[w][p].postRecvBytes(slot, n_chunk);
                posted_recvs[p] += 1;
            }
        }

        var buff: usize = 0;
        while (sent_chunks < total_chunks and buff < PIPELINE) : (buff += 1) {
            const off = sent_chunks * n_chunk;
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(self.sendBuf(w, buff).data[0..len], our_data[off..][0..len]);
            try self.postSendAllBytes(w, buff, n_chunk);
            send_busy[buff] = true;
            sent_chunks += 1;
        }

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < n_bytes) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, &completed_send);
            for (0..PIPELINE) |b| {
                if (send_busy[b] and completed_send[b] == num_peers) {
                    send_busy[b] = false;
                    completed_send[b] = 0;
                }
            }

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < n_bytes) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const len = @min(n_chunk, n_bytes - write_off[p]);
                    @memcpy(out_ptr[p * stride + write_off[p] ..][0..len], self.conns[w][p].recv_pool[arr.slot].data[0..len]);
                    write_off[p] += len;
                    consumed[p] += 1;
                    if (posted_recvs[p] < total_chunks) {
                        try self.conns[w][p].postRecvBytes(arr.slot, n_chunk);
                        posted_recvs[p] += 1;
                    }
                }
            }

            while (sent_chunks < total_chunks) {
                const b = sent_chunks % PIPELINE;
                if (send_busy[b]) break;
                var peers_ready = true;
                for (0..self.size) |p| {
                    if (p == self.rank) continue;
                    if (sent_chunks >= consumed[p] + PIPELINE) {
                        peers_ready = false;
                        break;
                    }
                }
                if (!peers_ready) break;
                const off = sent_chunks * n_chunk;
                const len = @min(n_chunk, n_bytes - off);
                @memcpy(self.sendBuf(w, b).data[0..len], our_data[off..][0..len]);
                try self.postSendAllBytes(w, b, n_chunk);
                send_busy[b] = true;
                sent_chunks += 1;
            }
        }
    }

    pub fn sendTo(self: *MeshGroup, in_ptr: [*]const u8, n_bytes: usize, dst: usize) !void {
        if (n_bytes == 0 or dst == self.rank) return;
        try self.drainWireSends(0);
        const n_chunk = bufferSizeFromMessage(n_bytes).bytes;
        const total_chunks = (n_bytes + n_chunk - 1) / n_chunk;
        const acks_expected: usize = if (total_chunks > 1) (total_chunks - 1) / PIPELINE else 0;
        var acks_posted: usize = 0;
        if (acks_posted < acks_expected) {
            try self.conns[0][dst].postRecvBytes(0, FRAME_SIZE);
            acks_posted += 1;
        }
        var completed: [PIPELINE]usize = @splat(0);
        var off: usize = 0;
        var chunk_idx: usize = 0;

        while (off < n_bytes) : (chunk_idx += 1) {
            if (chunk_idx > 0 and chunk_idx % PIPELINE == 0) {
                while (self.conns[0][dst].arrived_len == 0) {
                    _ = try self.conns[0][dst].pollEvents(&completed);
                }
                const ack = self.conns[0][dst].popArrived().?;
                if (acks_posted < acks_expected) {
                    try self.conns[0][dst].postRecvBytes(ack.slot, FRAME_SIZE);
                    acks_posted += 1;
                }
            }
            const len = @min(n_chunk, n_bytes - off);
            const b = chunk_idx % PIPELINE;
            while (self.conns[0][dst].pending_sends >= PIPELINE) {
                _ = try self.conns[0][dst].pollEvents(&completed);
            }
            @memcpy(self.sendBuf(0, b).data[0..len], in_ptr[off..][0..len]);
            try self.conns[0][dst].postSendBytes(self.sendBuf(0, b), n_chunk, (SEND_WR << 16) | (@as(u64, b) << 8) | dst);
            off += len;
        }
        while (self.conns[0][dst].pending_sends > 0) {
            _ = try self.conns[0][dst].pollEvents(&completed);
        }
    }

    pub fn recvFrom(self: *MeshGroup, out_ptr: [*]u8, n_bytes: usize, src: usize) !void {
        if (n_bytes == 0 or src == self.rank) return;
        try self.drainWireSends(0);
        const n_chunk = bufferSizeFromMessage(n_bytes).bytes;
        const total_chunks = (n_bytes + n_chunk - 1) / n_chunk;
        var posted_recvs: usize = 0;
        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..initial_recvs) |slot| {
            try self.conns[0][src].postRecvBytes(slot, n_chunk);
            posted_recvs += 1;
        }
        var completed: [PIPELINE]usize = @splat(0);
        var off: usize = 0;
        var chunk_idx: usize = 0;

        while (off < n_bytes) : (chunk_idx += 1) {
            while (self.conns[0][src].arrived_len == 0) {
                _ = try self.conns[0][src].pollEvents(&completed);
            }
            const arr = self.conns[0][src].popArrived().?;
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(out_ptr[off..][0..len], self.conns[0][src].recv_pool[arr.slot].data[0..len]);
            if (posted_recvs < total_chunks) {
                try self.conns[0][src].postRecvBytes(arr.slot, n_chunk);
                posted_recvs += 1;
            }
            off += len;
            if ((chunk_idx + 1) % PIPELINE == 0 and off < n_bytes) {
                while (self.conns[0][src].pending_sends > 0) {
                    _ = try self.conns[0][src].pollEvents(&completed);
                }
                self.sendBuf(0, 0).data[0] = 1;
                try self.conns[0][src].postSendBytes(self.sendBuf(0, 0), FRAME_SIZE, (SEND_WR << 16) | src);
            }
        }
        while (self.conns[0][src].pending_sends > 0) {
            _ = try self.conns[0][src].pollEvents(&completed);
        }
    }
};

// ── RingGroup ──────────────────────────────────────────────────────────────

pub const RingGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_conns: usize,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    left: []Connection,
    right: []Connection,
    /// `[buff * 2 * n_conns + dir * n_conns + wire]` (dir: 0=right/send_to_right, 1=left/send_to_left), each `MAX_BUFFER_SIZE`.
    send_buffers: []SharedBuffer,

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8) !RingGroup {
        if (!matrix.isValidRing(rank)) return error.JacclInvalidRing;
        const size = matrix.size;
        const left_rank = (rank + size - 1) % size;
        const right_rank = (rank + 1) % size;
        const n_conns = matrix.at(rank, right_rank).len;

        var sc = try TcpSideChannel.init(allocator, rank, size, coord_addr, DEFAULT_COORD_DEADLINE_MS);
        errdefer sc.deinit();

        const left = try allocator.alloc(Connection, n_conns);
        var l_made: usize = 0;
        errdefer {
            for (left[0..l_made]) |*cn| cn.deinit();
            allocator.free(left);
        }
        const right = try allocator.alloc(Connection, n_conns);
        var r_made: usize = 0;
        errdefer {
            for (right[0..r_made]) |*cn| cn.deinit();
            allocator.free(right);
        }

        for (0..n_conns) |w| {
            left[w] = try Connection.openDeviceByName(matrix.at(rank, left_rank)[w]);
            try left[w].allocPdCqQp();
            try left[w].allocRecvPool();
            try left[w].qpInit();
            l_made += 1;
            right[w] = try Connection.openDeviceByName(matrix.at(rank, right_rank)[w]);
            try right[w].allocPdCqQp();
            try right[w].allocRecvPool();
            try right[w].qpInit();
            r_made += 1;
        }

        const total_bufs = NUM_BUFFERS * 2 * n_conns;
        const send_bufs = try allocator.alloc(SharedBuffer, total_bufs);
        var sb_made: usize = 0;
        errdefer {
            for (send_bufs[0..sb_made]) |*b| b.deinit();
            allocator.free(send_bufs);
        }

        for (0..NUM_BUFFERS) |b| {
            for (0..2) |dir| {
                for (0..n_conns) |w| {
                    const idx = b * 2 * n_conns + dir * n_conns + w;
                    const send_pd = if (dir == 0) right[w].pd.? else left[w].pd.?;
                    send_bufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                    sb_made += 1;
                    try send_bufs[idx].registerPd(send_pd);
                }
            }
        }

        const local_dests = try allocator.alloc(c.ibv_shim_dest, 2 * n_conns);
        defer allocator.free(local_dests);
        for (0..n_conns) |w| {
            local_dests[w] = try left[w].queryDest();
            local_dests[n_conns + w] = try right[w].queryDest();
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * 2 * n_conns);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_conns) |w| {
            const peer_right_for_our_left = &all_dests[left_rank * 2 * n_conns + n_conns + w];
            const peer_left_for_our_right = &all_dests[right_rank * 2 * n_conns + w];
            try left[w].qpRtrRts(peer_right_for_our_left);
            try right[w].qpRtrRts(peer_left_for_our_right);
        }
        try sc.barrier();

        const failure_state = try allocator.create(FailureState);
        failure_state.* = .{};

        const self = RingGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_conns = n_conns,
            .side_channel = sc,
            .failure = failure_state,
            .left = left,
            .right = right,
            .send_buffers = send_bufs,
        };
        for (self.left) |*cn| cn.failure = failure_state;
        for (self.right) |*cn| cn.failure = failure_state;
        return self;
    }

    pub fn deinit(self: *RingGroup) void {
        for (self.send_buffers) |*b| b.deinit();
        self.allocator.free(self.send_buffers);
        for (self.right) |*cn| cn.deinit();
        self.allocator.free(self.right);
        for (self.left) |*cn| cn.deinit();
        self.allocator.free(self.left);
        self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    fn sBuf(self: *RingGroup, buff: usize, dir: usize, w: usize) *SharedBuffer {
        return &self.send_buffers[buff * 2 * self.n_conns + dir * self.n_conns + w];
    }

    /// Ring step-by-step reduce-scatter + all-gather over wire 0 (left/right).
    pub fn allSum(self: *RingGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const chunk_elems = (count + self.size - 1) / self.size;
        const total_padded = chunk_elems * self.size;
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;

        if (in_ptr != out_ptr) {
            @memcpy(out_ptr[0 .. count * elem_b], in_ptr[0 .. count * elem_b]);
        }

        // Phase 1: Reduce-scatter (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, true);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }

        // Phase 2: All-gather (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    fn ringExchange(
        self: *RingGroup,
        send_off_elems: usize,
        recv_off_elems: usize,
        chunk_elems: usize,
        total_elems: usize,
        _: usize,
        elem_b: usize,
        src_ptr: [*]const u8,
        dst_ptr: [*]u8,
        comptime dt: DType,
        comptime reduce: bool,
    ) !void {
        const s_elems = if (send_off_elems < total_elems) @min(chunk_elems, total_elems - send_off_elems) else 0;
        const r_elems = if (recv_off_elems < total_elems) @min(chunk_elems, total_elems - recv_off_elems) else 0;
        const max_bytes = @max(s_elems, r_elems) * elem_b;
        if (max_bytes == 0) return;

        const step_bytes = (bufferSizeFromMessage(chunk_elems * elem_b).bytes / elem_b) * elem_b;
        var off_b: usize = 0;
        while (off_b < max_bytes) : (off_b += step_bytes) {
            const s_len = if (off_b < s_elems * elem_b) @min(step_bytes, s_elems * elem_b - off_b) else 0;
            const r_len = if (off_b < r_elems * elem_b) @min(step_bytes, r_elems * elem_b - off_b) else 0;
            const s_xfer = if (s_len > 0) @max(FRAME_SIZE, std.mem.alignForward(usize, s_len, FRAME_SIZE)) else 0;
            const r_xfer = if (r_len > 0) @max(FRAME_SIZE, std.mem.alignForward(usize, r_len, FRAME_SIZE)) else 0;
            if (r_len > 0) {
                try self.left[0].postRecvBytes(0, r_xfer);
            }
            if (s_len > 0) {
                @memcpy(self.sBuf(0, 0, 0).data[0..s_len], src_ptr[send_off_elems * elem_b + off_b ..][0..s_len]);
                try self.right[0].postSendBytes(self.sBuf(0, 0, 0), s_xfer, (SEND_WR << 16) | 2);
            }
            var recv_done = r_len == 0;
            while (!recv_done or self.right[0].pending_sends > 0) {
                if (!recv_done) {
                    _ = try self.left[0].pollEvents(null);
                    if (self.left[0].popArrived()) |arr| {
                        const dst_slice = dst_ptr[recv_off_elems * elem_b + off_b ..][0..r_len];
                        const rec_slice = self.left[0].recv_pool[arr.slot].data[0..r_len];
                        if (reduce) reduceAddSlice(dt, rec_slice, dst_slice) else @memcpy(dst_slice, rec_slice);
                        recv_done = true;
                    }
                }
                if (self.right[0].pending_sends > 0) {
                    _ = try self.right[0].pollEvents(null);
                }
            }
        }
    }

    pub fn allGather(self: *RingGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        if (n_bytes == 0) return;
        const our = out_ptr + self.rank * n_bytes;
        if (in_ptr != our) @memcpy(our[0..n_bytes], in_ptr[0..n_bytes]);
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * n_bytes, recv_chunk * n_bytes, n_bytes, self.size * n_bytes, self.size * n_bytes, 1, out_ptr, out_ptr, .u8, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    pub fn sendBytes(self: *RingGroup, in_ptr: [*]const u8, n_bytes: usize, dst: usize) !void {
        _ = dst;
        if (n_bytes == 0) return;
        const n_chunk = bufferSizeFromMessage(n_bytes).bytes;
        const total_chunks = (n_bytes + n_chunk - 1) / n_chunk;
        const acks_expected: usize = if (total_chunks > 1) (total_chunks - 1) / PIPELINE else 0;
        var acks_posted: usize = 0;
        if (acks_posted < acks_expected) {
            try self.right[0].postRecvBytes(0, FRAME_SIZE);
            acks_posted += 1;
        }
        var off: usize = 0;
        var chunk_idx: usize = 0;
        while (off < n_bytes) : (chunk_idx += 1) {
            if (chunk_idx > 0 and chunk_idx % PIPELINE == 0) {
                while (self.right[0].arrived_len == 0) _ = try self.right[0].pollEvents(null);
                const ack = self.right[0].popArrived().?;
                if (acks_posted < acks_expected) {
                    try self.right[0].postRecvBytes(ack.slot, FRAME_SIZE);
                    acks_posted += 1;
                }
            }
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(self.sBuf(0, 0, 0).data[0..len], in_ptr[off..][0..len]);
            try self.right[0].postSendBytes(self.sBuf(0, 0, 0), n_chunk, (SEND_WR << 16) | 1);
            while (self.right[0].pending_sends > 0) _ = try self.right[0].pollEvents(null);
            off += len;
        }
    }

    pub fn recvBytes(self: *RingGroup, out_ptr: [*]u8, n_bytes: usize, src: usize) !void {
        _ = src;
        if (n_bytes == 0) return;
        const n_chunk = bufferSizeFromMessage(n_bytes).bytes;
        const total_chunks = (n_bytes + n_chunk - 1) / n_chunk;
        var posted_recvs: usize = 0;
        const initial_recvs = @min(total_chunks, RECV_POOL);
        for (0..initial_recvs) |slot| {
            try self.left[0].postRecvBytes(slot, n_chunk);
            posted_recvs += 1;
        }
        var off: usize = 0;
        var chunk_idx: usize = 0;
        while (off < n_bytes) : (chunk_idx += 1) {
            while (self.left[0].arrived_len == 0) _ = try self.left[0].pollEvents(null);
            const arr = self.left[0].popArrived().?;
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(out_ptr[off..][0..len], self.left[0].recv_pool[arr.slot].data[0..len]);
            if (posted_recvs < total_chunks) {
                try self.left[0].postRecvBytes(arr.slot, n_chunk);
                posted_recvs += 1;
            }
            off += len;
            if ((chunk_idx + 1) % PIPELINE == 0 and off < n_bytes) {
                self.sBuf(0, 1, 0).data[0] = 1;
                try self.left[0].postSendBytes(self.sBuf(0, 1, 0), FRAME_SIZE, (SEND_WR << 16) | 2);
                while (self.left[0].pending_sends > 0) _ = try self.left[0].pollEvents(null);
            }
        }
    }
};

// ── Unified JacclGroup Public API ──────────────────────────────────────────

pub const JacclGroup = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    world_size: u32,
    backend: union(enum) {
        mesh: MeshGroup,
        ring: RingGroup,
    },

    pub fn init(
        allocator: std.mem.Allocator,
        rank: u32,
        world_size: u32,
        ibv_devices_json: []const u8,
        coord_addr: []const u8,
        ordered_rs: bool,
    ) !JacclGroup {
        var matrix = try loadDevicesJson(allocator, ibv_devices_json);
        defer matrix.deinit();

        if (world_size > 0 and matrix.size != world_size) return error.JacclWorldSizeMismatch;
        if (rank >= matrix.size) return error.JacclInvalidRank;

        const force_ring = blk: {
            if (std.c.getenv("JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            if (std.c.getenv("MLX_JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            break :blk false;
        };

        if (!force_ring and matrix.isValidMesh()) {
            const m = try MeshGroup.init(allocator, rank, &matrix, coord_addr, ordered_rs);
            log.info("[jaccl] direct Zig mesh initialized: rank {d}/{d}, wires={d}, ordered_rs={}\n", .{ rank, matrix.size, m.n_wires, ordered_rs });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .mesh = m },
            };
        }
        if (matrix.isValidRing(rank)) {
            const r = try RingGroup.init(allocator, rank, &matrix, coord_addr);
            log.info("[jaccl] direct Zig ring initialized: rank {d}/{d}, conns={d}\n", .{ rank, matrix.size, r.n_conns });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .ring = r },
            };
        }
        return error.JacclNoValidTopology;
    }

    pub fn deinit(self: *JacclGroup) void {
        switch (self.backend) {
            .mesh => |*m| m.deinit(),
            .ring => |*r| r.deinit(),
        }
        self.* = undefined;
    }

    pub fn sideAllGather(self: *JacclGroup, src: []const u8, dst: []u8) !void {
        switch (self.backend) {
            .mesh => |*m| try m.side_channel.allGather(src, dst),
            .ring => |*r| try r.side_channel.allGather(src, dst),
        }
    }

    pub fn allSum(self: *JacclGroup, dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        switch (dt) {
            inline else => |c_dt| switch (self.backend) {
                .mesh => |*m| try m.allSum(c_dt, in_ptr, out_ptr, count),
                .ring => |*r| try r.allSum(c_dt, in_ptr, out_ptr, count),
            },
        }
    }

    pub fn allSumF32(self: *JacclGroup, in_ptr: [*]const f32, out_ptr: [*]f32, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.f32, ip, op, count),
            .ring => |*r| try r.allSum(.f32, ip, op, count),
        }
    }

    pub fn allSumBF16(self: *JacclGroup, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.bf16, ip, op, count),
            .ring => |*r| try r.allSum(.bf16, ip, op, count),
        }
    }

    pub fn allSumF16(self: *JacclGroup, in_ptr: [*]const f16, out_ptr: [*]f16, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.f16, ip, op, count),
            .ring => |*r| try r.allSum(.f16, ip, op, count),
        }
    }

    pub fn allSumU32(self: *JacclGroup, in_ptr: [*]const u32, out_ptr: [*]u32, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.u32, ip, op, count),
            .ring => |*r| try r.allSum(.u32, ip, op, count),
        }
    }

    pub fn allGather(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        switch (self.backend) {
            .mesh => |*m| try m.allGather(in_ptr, out_ptr, elem_bytes),
            .ring => |*r| try r.allGather(in_ptr, out_ptr, elem_bytes),
        }
    }

    /// Broadcasts `buf[0..bytes]` from `root` to every rank in place.
    /// Uses zero-and-allSumU32 (in-place when 4-byte aligned & multiple of 4; chunked stack-aligned otherwise)
    /// so every rank/topology (`mesh` and `ring`, `world_size` 2..8, any byte count) stays symmetric and drop-free.
    pub fn broadcast(self: *JacclGroup, buf: [*]u8, bytes: usize, root: u32) !void {
        if (bytes == 0) return;
        if (bytes % 4 == 0 and (@intFromPtr(buf) & 3) == 0) {
            const words: [*]u32 = @ptrCast(@alignCast(buf));
            const count = bytes / 4;
            if (self.rank != root) @memset(words[0..count], 0);
            try self.allSumU32(words, words, count);
            return;
        }
        var off: usize = 0;
        var tmp: [1024]u32 = undefined;
        while (off < bytes) {
            const chunk_bytes = @min(tmp.len * 4, bytes - off);
            const n_words = (chunk_bytes + 3) / 4;
            @memset(tmp[0..n_words], 0);
            if (self.rank == root) {
                @memcpy(std.mem.sliceAsBytes(tmp[0..n_words])[0..chunk_bytes], buf[off..][0..chunk_bytes]);
            }
            try self.allSumU32(&tmp, &tmp, n_words);
            if (self.rank != root) {
                @memcpy(buf[off..][0..chunk_bytes], std.mem.sliceAsBytes(tmp[0..n_words])[0..chunk_bytes]);
            }
            off += chunk_bytes;
        }
    }
};

// ── Tests ──────────────────────────────────────────────────────────────────

test "jaccl: parses TP2, TP4, multi-wire mesh and ring-only JSON topologies" {
    const t = std.testing;
    const a = t.allocator;

    // TP2 mesh
    var m2 = try parseDevicesJson(a, "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]");
    defer m2.deinit();
    try t.expectEqual(@as(usize, 2), m2.size);
    try t.expect(m2.isValidMesh());
    try t.expectEqual(@as(usize, 1), m2.meshWires());
    try t.expectEqualStrings("rdma_en4", m2.at(0, 1)[0]);

    // TP4 multi-wire mesh
    var m4 = try parseDevicesJson(a,
        \\[
        \\  [null, ["rdma_en2", "rdma_en3"], "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", null, "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", "rdma_en4", null]
        \\]
    );
    defer m4.deinit();
    try t.expectEqual(@as(usize, 4), m4.size);
    try t.expect(m4.isValidMesh());
    try t.expectEqual(@as(usize, 1), m4.meshWires());
    try t.expect(!m4.isValidRing(0));

    // Ring-only TP4 (corners null)
    var r4 = try parseDevicesJson(a,
        \\[
        \\  [null, "rdma_en2", null, "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en3", null],
        \\  [null, "rdma_en3", null, "rdma_en4"],
        \\  ["rdma_en5", null, "rdma_en4", null]
        \\]
    );
    defer r4.deinit();
    try t.expect(!r4.isValidMesh());
    try t.expect(r4.isValidRing(0));
    try t.expect(r4.isValidRing(2));

    // Invalid diagonal non-null
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[\"rdma_en4\", \"rdma_en4\"], [\"rdma_en4\", null]]"));
    // Non-square
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[null, \"rdma_en4\"]]"));
}

test "jaccl: bufferSizeFromMessage and bf16 round-trip / sum match MLX bfloat16_t" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), bufferSizeFromMessage(512).sz);
    try t.expectEqual(@as(usize, 4096), bufferSizeFromMessage(512).bytes);
    try t.expectEqual(@as(usize, 1), bufferSizeFromMessage(8192).sz);
    try t.expectEqual(@as(usize, 7), bufferSizeFromMessage(1024 * 1024).sz);
    try t.expectEqual(@as(usize, 524288), bufferSizeFromMessage(1024 * 1024).bytes);

    // 1.0 + 2.5 = 3.5 in bf16
    const a_bits = f32ToBf16(1.0);
    const b_bits = f32ToBf16(2.5);
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(f32ToBf16(bf16ToF32(a_bits) + bf16ToF32(b_bits))), 1e-6);

    var src = [_]u16{ a_bits, f32ToBf16(-1.25) };
    var dst = [_]u16{ b_bits, f32ToBf16(0.5) };
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst));
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(dst[0]), 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.75), bf16ToF32(dst[1]), 1e-6);

    var va: [17]u16 = undefined;
    var vb: [17]u16 = undefined;
    var vo1: [17]u16 = undefined;
    var vo2: [17]u16 = undefined;
    for (0..17) |i| {
        va[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * 1.375 - 5.0);
        vb[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * -0.625 + 2.25);
        vo1[i] = va[i];
    }
    va[16] = 0x7fc1; // NaN
    vo1[16] = 0x7fc1;
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo1));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&va), std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo2));
    for (0..17) |i| {
        const want = f32ToBf16(bf16ToF32(va[i]) + bf16ToF32(vb[i]));
        try t.expectEqual(want, vo1[i]);
        try t.expectEqual(want, vo2[i]);
    }
}

test "jaccl: TcpSideChannel allGather and barrier over loopback" {
    const t = std.testing;
    const a = t.allocator;
    // Pick an ephemeral port by binding then closing, or fixed high port with retry.
    const probe = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try t.expect(probe >= 0);
    const one: c_int = 1;
    _ = c.setsockopt(probe, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa.sin_family = c.AF_INET;
    sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa.sin_port = 0;
    try t.expectEqual(@as(c_int, 0), c.bind(probe, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)));
    var slen: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe, @ptrCast(&sa), &slen));
    const port: u16 = std.mem.bigToNative(u16, sa.sin_port);
    _ = c.close(probe);

    const addr_str = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr_str);

    const PeerCtx = struct {
        addr: []const u8,
        out: [8]u8 = undefined,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            const val: u32 = 0x2222_3333;
            sc.allGather(std.mem.asBytes(&val), &ctx.out) catch |e| {
                ctx.err = e;
                return;
            };
            sc.barrier() catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    var pctx: PeerCtx = .{ .addr = addr_str };
    const th = try std.Thread.spawn(.{}, PeerCtx.run, .{&pctx});
    var sc0 = try TcpSideChannel.init(a, 0, 2, addr_str, 10_000);
    defer sc0.deinit();
    const val0: u32 = 0x1111_4444;
    var out0: [8]u8 = undefined;
    try sc0.allGather(std.mem.asBytes(&val0), &out0);
    try sc0.barrier();
    th.join();
    try t.expect(pctx.err == null);
    try t.expectEqualSlices(u8, &out0, &pctx.out);
    const words0 = std.mem.bytesAsSlice(u32, &out0);
    try t.expectEqual(@as(u32, 0x1111_4444), words0[0]);
    try t.expectEqual(@as(u32, 0x2222_3333), words0[1]);
}

test "jaccl: Connection arrived FIFO wraps across RECV_POOL and ibv_shim_dest exposes sgid_index" {
    const t = std.testing;
    var d: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest);
    d.sgid_index = 2;
    try t.expectEqual(@as(u8, 2), d.sgid_index);

    const half = RECV_POOL / 2;
    var cn: Connection = .{};
    for (0..RECV_POOL) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(64 + i) };
        cn.arrived_len += 1;
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(64 + i)), item.byte_len);
    }
    for (0..half) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(128 + i) };
        cn.arrived_len += 1;
    }
    for (half..RECV_POOL) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(128 + i)), item.byte_len);
    }
    try t.expect(cn.popArrived() == null);
}
