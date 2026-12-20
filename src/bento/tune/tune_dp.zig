//! Full-duplex TB5 TCP Data-Parallel communicator (`SDP2` wire-compatible with `dp_tcp.py`).
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const c = std.c;
const chunk = 16 << 20;
const Sha = std.crypto.hash.sha2.Sha256;
const Fd = c.fd_t;

fn now() f64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}
fn remaining(deadline: f64) !f64 {
    const left = deadline - now();
    if (left <= 0) return error.DpTimeout;
    return left;
}
fn waitFd(fd: Fd, events: i16, deadline: f64) !void {
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
    const ms = @ceil((try remaining(deadline)) * 1000);
    if (try std.posix.poll(&fds, @intFromFloat(@min(ms, 2147483647))) == 0) return error.DpTimeout;
}
fn option(fd: Fd, level: c_int, key: u32, value: anytype) !void {
    if (c.setsockopt(fd, level, key, std.mem.asBytes(&value), @sizeOf(@TypeOf(value))) != 0) return error.SocketOption;
}
fn timeout(fd: Fd, seconds: f64) !void {
    const us: i64 = @intFromFloat(@ceil(seconds * 1e6));
    const tv = c.timeval{ .sec = @divTrunc(us, 1000000), .usec = @intCast(@mod(us, 1000000)) };
    try option(fd, c.SOL.SOCKET, c.SO.RCVTIMEO, tv);
    try option(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, tv);
}
fn configure(fd: Fd) !void {
    try option(fd, c.IPPROTO.TCP, c.TCP.NODELAY, @as(c_int, 1));
    try option(fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, @as(c_int, 1));
    for ([_]u32{ c.SO.SNDBUF, c.SO.RCVBUF }) |key| option(fd, c.SOL.SOCKET, key, @as(c_int, 4 << 20)) catch {};
}
fn socket() !Fd {
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = c.close(fd);
    try configure(fd);
    return fd;
}
fn connect(fd: Fd, addr: *const c.addrinfo, deadline: f64) !void {
    const nonblock: c_int = @bitCast(std.posix.O{ .NONBLOCK = true });
    if (c.fcntl(fd, c.F.SETFL, nonblock) < 0) return error.SocketOption;
    const rc = c.connect(fd, addr.addr.?, addr.addrlen);
    if (rc != 0) {
        if (std.posix.errno(rc) != .INPROGRESS) return error.ConnectFailed;
        try waitFd(fd, std.posix.POLL.OUT, deadline);
        var status: c_int = 0;
        var len: c.socklen_t = @sizeOf(c_int);
        if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, @ptrCast(&status), &len) != 0 or status != 0) return error.ConnectFailed;
    }
    if (c.fcntl(fd, c.F.SETFL, @as(c_int, 0)) < 0) return error.SocketOption;
}
fn send(fd: Fd, bytes: []const u8) !void {
    var pos: usize = 0;
    while (pos < bytes.len) {
        const n = c.send(fd, bytes[pos..].ptr, @min(chunk, bytes.len - pos), 0);
        if (n < 0 and std.posix.errno(n) == .INTR) continue;
        if (n <= 0) return error.SendFailed;
        pos += @intCast(n);
    }
}
fn receive(fd: Fd, bytes: []u8) !void {
    var pos: usize = 0;
    while (pos < bytes.len) {
        const n = c.recv(fd, bytes[pos..].ptr, @min(chunk, bytes.len - pos), 0);
        if (n < 0 and std.posix.errno(n) == .INTR) continue;
        if (n <= 0) return error.ReceiveFailed;
        pos += @intCast(n);
    }
}
fn schemaEntry(schema: *std.ArrayList(u8), a: std.mem.Allocator, i: usize, key: []const u8, dtype: []const u8, len: usize) !void {
    if (!std.unicode.utf8ValidateSlice(key)) return error.InvalidSchema;
    try schema.print(a, "{s}[{f}, \"{s}\", [{d}]]", .{ if (i == 0) "" else ", ", std.json.fmt(key, .{ .escape_unicode = true }), dtype, len });
}

fn header(rank: u32, seq: u64, op: u8, size: u64, schema: []const u8) [57]u8 {
    var h: [57]u8 = undefined;
    @memcpy(h[0..4], "SDP2");
    std.mem.writeInt(u32, h[4..8], rank, .little);
    std.mem.writeInt(u64, h[8..16], seq, .little);
    h[16] = op;
    std.mem.writeInt(u64, h[17..25], size, .little);
    Sha.hash(schema, h[25..57], .{});
    return h;
}

pub fn masterSeparator(master: []const u8) !usize {
    const sep = std.mem.indexOfScalar(u8, master, ':') orelse return error.InvalidDpArgs;
    if (sep == 0 or std.mem.indexOfScalar(u8, master, 0) != null) return error.InvalidDpArgs;
    const port = master[sep + 1 ..];
    for (port) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidDpArgs;
    if ((std.fmt.parseInt(u16, port, 10) catch return error.InvalidDpArgs) == 0) return error.InvalidDpArgs;
    return sep;
}

const Listener = struct {
    fn wait(_: Listener, fd: Fd, deadline: f64) !void {
        try waitFd(fd, std.posix.POLL.IN, deadline);
    }
    fn accept(_: Listener, fd: Fd) !Fd {
        const peer = c.accept(fd, null, null);
        if (peer < 0) return if (std.posix.errno(peer) == .INTR) error.Interrupted else error.AcceptFailed;
        return peer;
    }
};

fn acceptPeer(listener: anytype, fd: Fd, deadline: f64) !Fd {
    while (true) {
        try listener.wait(fd, deadline);
        return listener.accept(fd) catch |err| switch (err) {
            error.Interrupted => continue,
            else => return err,
        };
    }
}

pub const DpGroup = struct {
    allocator: std.mem.Allocator,
    world: u32,
    rank: u32,
    peers: []Fd = &.{},
    seq: u64 = 0,

    pub fn init(a: std.mem.Allocator, world: u32, rank: u32, master: []const u8, timeout_s: f64) !DpGroup {
        if (world < 1 or rank >= world or !(timeout_s > 0 and timeout_s <= 9e12)) return error.InvalidDpArgs;
        var group = DpGroup{ .allocator = a, .world = world, .rank = rank };
        if (world == 1) return group;
        const sep = try masterSeparator(master);
        const port = master[sep + 1 ..];
        const host = try a.dupeSentinel(u8, master[0..sep], 0);
        defer a.free(host);
        const service = try a.dupeSentinel(u8, port, 0);
        defer a.free(service);
        var hints = std.mem.zeroes(c.addrinfo);
        hints.family = c.AF.INET;
        hints.socktype = c.SOCK.STREAM;
        var result: ?*c.addrinfo = null;
        if (@backingInt(c.getaddrinfo(host, service, &hints, &result)) != 0) return error.InvalidDpArgs;
        const addr = result orelse return error.InvalidDpArgs;
        defer c.freeaddrinfo(addr);
        if (rank == 0) {
            const listener = try socket();
            defer _ = c.close(listener);
            try option(listener, c.SOL.SOCKET, c.SO.REUSEADDR, @as(c_int, 1));
            if (c.bind(listener, addr.addr, addr.addrlen) != 0 or c.listen(listener, @intCast(@min(world, 128))) != 0) return error.ListenFailed;
            return acceptGroup(a, world, listener, timeout_s);
        }
        group.peers = try a.alloc(Fd, 1);
        group.peers[0] = -1;
        errdefer group.deinit();
        const deadline = now() + timeout_s;
        var delay: f64 = 0.05;
        while (true) {
            const fd = try socket();
            connect(fd, addr, @min(deadline, now() + 2)) catch {
                _ = c.close(fd);
                const ns: i64 = @intFromFloat(@min(delay, try remaining(deadline)) * 1e9);
                _ = c.nanosleep(&.{ .sec = @divTrunc(ns, 1000000000), .nsec = @mod(ns, 1000000000) }, null);
                delay = @min(1, delay * 2);
                continue;
            };
            group.peers[0] = fd;
            try timeout(fd, try remaining(deadline));
            var hello: [12]u8 = undefined;
            @memcpy(hello[0..4], "SDP2");
            std.mem.writeInt(u32, hello[4..8], world, .big);
            std.mem.writeInt(u32, hello[8..12], rank, .big);
            try send(fd, &hello);
            try group.barrier();
            try timeout(fd, timeout_s);
            return group;
        }
    }

    pub fn initFromListener(a: std.mem.Allocator, world: u32, listener: Fd, timeout_s: f64) !DpGroup {
        if (world < 1 or !(timeout_s > 0 and timeout_s <= 9e12)) return error.InvalidDpArgs;
        if (world == 1) return .{ .allocator = a, .world = 1, .rank = 0 };
        return acceptGroup(a, world, listener, timeout_s);
    }

    fn acceptGroup(a: std.mem.Allocator, world: u32, listener: Fd, seconds: f64) !DpGroup {
        var group = DpGroup{ .allocator = a, .world = world, .rank = 0, .peers = try a.alloc(Fd, world - 1) };
        @memset(group.peers, -1);
        errdefer group.deinit();
        const deadline = now() + seconds;
        for (1..world) |_| {
            const fd = try acceptPeer(Listener{}, listener, deadline);
            errdefer _ = c.close(fd);
            try configure(fd);
            try timeout(fd, try remaining(deadline));
            var hello: [12]u8 = undefined;
            try receive(fd, &hello);
            const r = std.mem.readInt(u32, hello[8..12], .big);
            if (!std.mem.eql(u8, hello[0..4], "SDP2") or std.mem.readInt(u32, hello[4..8], .big) != world or r == 0 or r >= world or group.peers[r - 1] != -1) return error.InvalidHandshake;
            group.peers[r - 1] = fd;
        }
        for (group.peers) |fd| try timeout(fd, try remaining(deadline));
        try group.barrier();
        for (group.peers) |fd| try timeout(fd, seconds);
        return group;
    }

    pub fn deinit(self: *DpGroup) void {
        for (self.peers) |fd| {
            if (fd < 0) continue;
            _ = c.shutdown(fd, c.SHUT.RDWR);
            _ = c.close(fd);
        }
        self.allocator.free(self.peers);
        self.peers = &.{};
    }

    fn frame(self: *DpGroup, op: u8, size: u64, schema: []const u8) !void {
        if (self.peers.len == 0) return error.GroupClosed;
        errdefer self.deinit();
        self.seq += 1;
        const local = header(self.rank, self.seq, op, size, schema);
        if (self.rank != 0) try send(self.peers[0], &local);
        var mismatch = false;
        for (self.peers, 1..) |fd, i| {
            var got: [57]u8 = undefined;
            try receive(fd, &got);
            const expected = header(if (self.rank == 0) @intCast(i) else 0, self.seq, op, size, schema);
            if (!std.mem.eql(u8, &got, &expected)) mismatch = true;
        }
        if (mismatch) {
            if (self.rank == 0) for (self.peers) |other| send(other, &@as([57]u8, @splat(0))) catch {};
            return error.FrameMismatch;
        }
        if (self.rank == 0) for (self.peers) |fd| try send(fd, &local);
    }
    pub fn barrier(self: *DpGroup) !void {
        if (self.world == 1) return;
        try self.frame('B', 0, "[]");
    }
    pub fn broadcastBytes(self: *DpGroup, a: std.mem.Allocator, payload: ?[]const u8) ![]u8 {
        const data = payload orelse "";
        if (self.world == 1) return a.dupe(u8, data);
        try self.frame('D', 0, "[]");
        errdefer self.deinit();
        var len: [8]u8 = undefined;
        if (self.rank != 0) {
            try receive(self.peers[0], &len);
            const out = try a.alloc(u8, std.mem.readInt(u64, &len, .little));
            errdefer a.free(out);
            try receive(self.peers[0], out);
            return out;
        }
        std.mem.writeInt(u64, &len, data.len, .little);
        for (self.peers) |fd| {
            try send(fd, &len);
            try send(fd, data);
        }
        return a.dupe(u8, data);
    }
    pub fn checkEqualBytes(self: *DpGroup, payload: []const u8) !void {
        if (self.world == 1) return;
        const ref = try self.broadcastBytes(self.allocator, payload);
        defer self.allocator.free(ref);
        var mismatch = [_]f64{if (std.mem.eql(u8, ref, payload)) 0 else 1};
        try self.allSumScalarsF64(&mismatch);
        if (mismatch[0] != 0) return error.ValueMismatch;
    }
    pub fn broadcastF32Slices(self: *DpGroup, slices: []const []f32) !void {
        if (self.world == 1) return;
        try self.arrays(f32, 'A', null, slices);
    }
    pub fn allSumScalarsF64(self: *DpGroup, values: []f64) !void {
        if (self.world == 1) return;
        try self.arrays(f64, 'S', &.{"scalars"}, &.{values});
    }
    pub fn allSumU64Slice(self: *DpGroup, values: []u64) !void {
        if (self.world == 1) return;
        try self.arrays(u64, 'S', &.{"array"}, &.{values});
    }
    pub fn allSumF32Slices(self: *DpGroup, names: []const []const u8, slices: []const []f32) !void {
        if (self.world == 1) return;
        try self.arrays(f32, 'S', names, slices);
    }

    fn arrays(self: *DpGroup, comptime T: type, op: u8, names: ?[]const []const u8, slices: []const []T) !void {
        errdefer self.deinit();
        if (names) |keys| if (keys.len != slices.len) return error.InvalidSchema;
        const dtype = switch (T) {
            f32 => "<f4",
            f64 => "<f8",
            u64 => "<u8",
            else => unreachable,
        };
        var schema: std.ArrayList(u8) = .empty;
        defer schema.deinit(self.allocator);
        try schema.append(self.allocator, '[');
        var size: u64 = 0;
        var longest: usize = 0;
        for (slices, 0..) |slice, i| {
            var buf: [24]u8 = undefined;
            const key = if (names) |keys| keys[i] else try std.fmt.bufPrint(&buf, "{d}", .{i});
            try schemaEntry(&schema, self.allocator, i, key, dtype, slice.len);
            size += slice.len * @sizeOf(T);
            longest = @max(longest, slice.len);
        }
        try schema.append(self.allocator, ']');
        try self.frame(op, size, schema.items);
        if (size == 0) return;
        if (op == 'S' and (self.rank == 0 or self.world == 2)) {
            const tmp = try self.allocator.alloc(T, @min(longest, chunk / @sizeOf(T)));
            defer self.allocator.free(tmp);
            if (self.world == 2) {
                var progress = Progress{};
                defer progress.deinit();
                const thread = try std.Thread.spawn(.{}, sender, .{ T, self.peers[0], slices, &progress });
                defer thread.join();
                errdefer _ = c.shutdown(self.peers[0], c.SHUT.RDWR);
                try reduce(T, self.peers[0], slices, tmp, &progress);
                return;
            }
            for (self.peers) |fd| try reduce(T, fd, slices, tmp, null);
        } else if (op == 'S') {
            for (slices) |slice| try send(self.peers[0], std.mem.sliceAsBytes(slice));
        }
        if (self.rank != 0) {
            for (slices) |slice| try receive(self.peers[0], std.mem.sliceAsBytes(slice));
        } else {
            for (self.peers) |fd| {
                for (slices) |slice| try send(fd, std.mem.sliceAsBytes(slice));
            }
        }
    }
};

// In-place duplex must wait for the sender to release each local block before adding to it.
const Progress = struct {
    mutex: c.pthread_mutex_t = .{},
    cond: c.pthread_cond_t = .{},
    sent: usize = 0,
    failed: bool = false,

    fn deinit(self: *Progress) void {
        _ = c.pthread_cond_destroy(&self.cond);
        _ = c.pthread_mutex_destroy(&self.mutex);
    }
    fn publish(self: *Progress, n: usize) void {
        _ = c.pthread_mutex_lock(&self.mutex);
        defer _ = c.pthread_mutex_unlock(&self.mutex);
        self.sent += n;
        self.failed = n == 0;
        _ = c.pthread_cond_signal(&self.cond);
    }
    fn wait(self: *Progress, n: usize) !void {
        _ = c.pthread_mutex_lock(&self.mutex);
        defer _ = c.pthread_mutex_unlock(&self.mutex);
        while (self.sent < n and !self.failed) _ = c.pthread_cond_wait(&self.cond, &self.mutex);
        if (self.failed) return error.SendFailed;
    }
};
fn sender(comptime T: type, fd: Fd, slices: []const []T, progress: *Progress) void {
    for (slices) |slice| {
        var rest = slice;
        while (rest.len != 0) {
            const n = @min(rest.len, chunk / @sizeOf(T));
            send(fd, std.mem.sliceAsBytes(rest[0..n])) catch {
                _ = c.shutdown(fd, c.SHUT.RDWR);
                progress.publish(0);
                return;
            };
            progress.publish(n);
            rest = rest[n..];
        }
    }
}
fn reduce(comptime T: type, fd: Fd, slices: []const []T, tmp: []T, progress: ?*Progress) !void {
    var total: usize = 0;
    for (slices) |slice| {
        var rest = slice;
        while (rest.len != 0) {
            const n = @min(rest.len, tmp.len);
            try receive(fd, std.mem.sliceAsBytes(tmp[0..n]));
            total += n;
            if (progress) |p| try p.wait(total);
            for (rest[0..n], tmp[0..n]) |*x, y| x.* = if (T == u64) x.* +% y else x.* + y;
            rest = rest[n..];
        }
    }
}

test "tune_host: single rank skips transport and rejects invalid timeouts" {
    const t = std.testing;
    var dp = try DpGroup.init(t.allocator, 1, 0, "", 1);
    defer dp.deinit();
    try dp.barrier();
    try dp.allSumF32Slices(&.{}, &.{});
    try expectError(error.InvalidDpArgs, DpGroup.init(t.allocator, 1, 0, "", 0));
}

const TestRank = struct {
    world: u32,
    rank: u32,
    master: []const u8,
    result: anyerror!void = error.Unfinished,

    fn run(self: *TestRank) void {
        self.result = self.worker();
    }
    fn worker(self: *TestRank) !void {
        var group = try DpGroup.init(std.testing.allocator, self.world, self.rank, self.master, 5);
        defer group.deinit();
        try exercise(&group);
    }
    fn exercise(group: *DpGroup) !void {
        const t = std.testing;
        try group.barrier();
        try group.checkEqualBytes("payload");
        try expectError(error.ValueMismatch, group.checkEqualBytes(if (group.rank == 0) "a" else "b"));
        var f = [_]f32{ @floatFromInt(group.rank), -1 };
        try group.broadcastF32Slices(&.{&f});
        try t.expectEqualSlices(f32, &.{ 0, -1 }, &f);
        const n = group.world * (group.world + 1) / 2;
        var s = [_]f64{ @floatFromInt(group.rank + 1), 0.5 };
        try group.allSumScalarsF64(&s);
        try t.expectEqual(@as(f64, @floatFromInt(n)), s[0]);
        var counts = [_]u64{ group.rank + 1, 1 << 35 };
        try group.allSumU64Slice(&counts);
        try t.expectEqual(n, counts[0]);
        try t.expectEqual(@as(u64, group.world) << 35, counts[1]);
        const data = try t.allocator.alloc(f32, if (group.world == 2) (16 << 20) / 4 + 1 else 3);
        defer t.allocator.free(data);
        @memset(data, @floatFromInt(group.rank + 1));
        try group.allSumF32Slices(&.{ "grad", "tail" }, &.{ data, &f });
        try t.expectEqual(@as(f32, @floatFromInt(n)), data[0]);
        try t.expectEqual(data[0], data[data.len - 1]);
        try t.expectEqual(-@as(f32, @floatFromInt(group.world)), f[1]);
        try expectError(error.FrameMismatch, group.allSumF32Slices(&.{if (group.rank == 1) "wrong" else "ok"}, &.{&f}));
    }
};

fn loopback(comptime world: u32) !void {
    const t = std.testing;
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(t.io, .{});
    defer server.deinit(t.io);
    var buf: [64]u8 = undefined;
    const master = try std.fmt.bufPrint(&buf, "127.0.0.1:{d}", .{server.socket.address.getPort()});
    var workers: [world - 1]TestRank = undefined;
    var threads: [world - 1]std.Thread = undefined;
    {
        var started: usize = 0;
        defer for (threads[0..started]) |thread| thread.join();
        for (&workers, &threads, 0..) |*worker, *thread, i| {
            worker.* = .{ .world = world, .rank = world - 1 - @as(u32, @intCast(i)), .master = master };
            thread.* = try std.Thread.spawn(.{}, TestRank.run, .{worker});
            started += 1;
        }
        var group = try DpGroup.initFromListener(t.allocator, world, server.socket.handle, 5);
        defer group.deinit();
        try TestRank.exercise(&group);
    }
    for (workers) |worker| try worker.result;
}

test "tune_host: SDP2 two-rank chunked duplex and schema mismatch" {
    try loopback(2);
}
test "tune_host: SDP2 three-rank hub and schema mismatch" {
    try loopback(3);
}

test "tune_host: SDP2 Python frame with 64-bit sequence and payload" {
    const t = std.testing;
    var schema: std.ArrayList(u8) = .empty;
    defer schema.deinit(t.allocator);
    try schema.append(t.allocator, '[');
    try schemaEntry(&schema, t.allocator, 0, "grad", "<f4", 1 << 32);
    try schema.append(t.allocator, ']');
    const h = header(2, (1 << 32) + 1, 'S', 1 << 34, schema.items);
    try t.expectEqualStrings("53445032020000000100000001000000530000000004000000d02bb17b729fcee8765e78dd7e61033e58243ea09fd10cc212107bb2cf779325", &std.fmt.bytesToHex(h, .lower));
}

test "tune_host: interrupted duplex closes the group and joins its sender" {
    const t = std.testing;
    var pair: [2]Fd = undefined;
    try t.expect(c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &pair) == 0);
    defer _ = c.close(pair[1]);
    var group = DpGroup{ .allocator = t.allocator, .rank = 0, .world = 2, .peers = try t.allocator.dupe(Fd, pair[0..1]) };
    defer group.deinit();
    try option(pair[0], c.SOL.SOCKET, c.SO.NOSIGPIPE, @as(c_int, 1));
    try timeout(pair[0], 0.1);
    try send(pair[1], &header(1, 1, 'S', 1 << 20, "[[\"grad\", \"<f4\", [262144]]]"));
    try t.expectEqual(0, c.shutdown(pair[1], c.SHUT.WR));
    const data = try t.allocator.alloc(f32, 262144);
    defer t.allocator.free(data);
    @memset(data, 1);
    try expectError(error.ReceiveFailed, group.allSumF32Slices(&.{"grad"}, &.{data}));
    try expectError(error.GroupClosed, group.barrier());
}

test "tune_host: interrupted accept rechecks readiness at the original deadline" {
    const Fake = struct {
        waits: usize = 0,
        fn wait(self: *@This(), _: Fd, deadline: f64) !void {
            try std.testing.expectEqual(123, deadline);
            self.waits += 1;
        }
        fn accept(self: *@This(), _: Fd) error{ Interrupted, AcceptFailed }!Fd {
            if (self.waits == 1) return error.Interrupted;
            return 7;
        }
    };
    var fake = Fake{};
    try std.testing.expectEqual(7, try acceptPeer(&fake, 0, 123));
    try std.testing.expectEqual(2, fake.waits);
}
