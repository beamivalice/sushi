//! Host tests of `internal_mode.zig`: every command in every state, the router's own acceptance rule for the mode
//! report, auth, stale attempts, races and quarantine. Standalone: `zig test src/internal_mode_test.zig`.

const std = @import("std");
const err_name = @import("err_name.zig");
const im = @import("internal_mode.zig");
const expectError = @import("test_expect.zig").expectError;
const t = std.testing;

const KEY = "internal-key-0123456789";
const BEARER = "Bearer " ++ KEY;
const WALL: i64 = 1_796_400_000_000;

var mono_now: std.atomic.Value(i64) = .init(50_000);

fn fakeMono(_: *const std.Io) callconv(.c) i64 {
    return mono_now.load(.acquire);
}

fn fakeWall(_: *const std.Io) callconv(.c) i64 {
    return WALL;
}

fn advance(ms: i64) void {
    _ = mono_now.fetchAdd(ms, .acq_rel);
}

fn sleepMs(ms: i64) void {
    std.Io.sleep(t.io, .fromMilliseconds(ms), .awake) catch {};
}

/// Waits for `flag` at most five seconds; the caller names what it waited for.
fn awaitFlag(flag: *const std.atomic.Value(bool)) bool {
    for (0..5000) |_| {
        if (flag.load(.acquire)) return true;
        sleepMs(1);
    }
    return false;
}

const Rig = struct {
    ctl: im.InternalModeController = undefined,
    calls: [32]u8 = undefined,
    n_calls: std.atomic.Value(usize) = .init(0),
    spec: ?im.FormSpec = null,
    coord_buf: [64]u8 = undefined,
    ibv_buf: [512]u8 = undefined,
    start_err: ?im.StartError = null,
    teardown_fails: bool = false,
    /// The callback reports the group formed before it returns, as a synchronous backend would.
    form_inline_peers: ?u8 = null,
    room: ?u64 = 50_000,
    build: []const u8 = "sushi-1.9.0+abc123",
    external_in_flight: std.atomic.Value(u32) = .init(0),
    progress_sum: ?u64 = null,
    hang: std.atomic.Value(bool) = .init(false),
    hung: std.atomic.Value(bool) = .init(false),
    start_hang: std.atomic.Value(bool) = .init(false),
    start_hung: std.atomic.Value(bool) = .init(false),
    in_start: std.atomic.Value(bool) = .init(false),
    /// A teardown callback ran while a start callback was still inside the backend.
    overlapped: std.atomic.Value(bool) = .init(false),
    bg: ?std.Thread = null,

    fn me(ctx: *anyopaque) *Rig {
        return @ptrCast(@alignCast(ctx));
    }

    fn note(r: *Rig, c: u8) void {
        const i = r.n_calls.fetchAdd(1, .acq_rel);
        if (i < r.calls.len) r.calls[i] = c;
    }

    fn trace(r: *Rig) []const u8 {
        return r.calls[0..@min(r.n_calls.load(.acquire), r.calls.len)];
    }

    fn keep(r: *Rig, spec: im.FormSpec) void {
        var s = spec;
        if (spec.coordinator) |c| {
            @memcpy(r.coord_buf[0..c.len], c);
            s.coordinator = r.coord_buf[0..c.len];
        }
        if (spec.ibv_devices) |d| {
            @memcpy(r.ibv_buf[0..d.len], d);
            s.ibv_devices = r.ibv_buf[0..d.len];
        }
        r.spec = s;
    }

    fn start(r: *Rig, tag: u8, spec: im.FormSpec) im.StartError!void {
        r.note(tag);
        r.keep(spec);
        r.in_start.store(true, .release);
        defer r.in_start.store(false, .release);
        if (r.start_hang.load(.acquire)) {
            r.start_hung.store(true, .release);
            while (r.start_hang.load(.acquire)) sleepMs(1);
        }
        if (r.start_err) |e| return e;
        if (r.form_inline_peers) |p| {
            if (!r.ctl.formed(spec.n, p)) return error.Unavailable;
        }
    }

    fn onForm(ctx: *anyopaque, spec: *const im.FormSpec) callconv(.c) err_name.CResult {
        return .from(me(ctx).start('F', spec.*));
    }

    fn onJoin(ctx: *anyopaque, spec: *const im.FormSpec) callconv(.c) err_name.CResult {
        return .from(me(ctx).start('J', spec.*));
    }

    fn teardown(r: *Rig, tag: u8) im.TeardownError!void {
        r.note(tag);
        if (r.in_start.load(.acquire)) r.overlapped.store(true, .release);
        if (r.hang.load(.acquire)) {
            r.hung.store(true, .release);
            while (r.hang.load(.acquire)) sleepMs(1);
        }
        if (r.teardown_fails) return error.TeardownFailed;
    }

    fn onTp1(ctx: *anyopaque, _: u64) callconv(.c) err_name.CResult {
        return .from(me(ctx).teardown('1'));
    }

    fn onAbort(ctx: *anyopaque, _: u64) callconv(.c) err_name.CResult {
        return .from(me(ctx).teardown('A'));
    }

    fn inFlight(ctx: *anyopaque) callconv(.c) u32 {
        return me(ctx).external_in_flight.load(.acquire);
    }

    fn roomMib(ctx: *anyopaque, out: *u64) callconv(.c) bool {
        out.* = me(ctx).room orelse return false;
        return true;
    }

    fn buildId(ctx: *anyopaque, out_len: *usize) callconv(.c) [*]const u8 {
        const b = me(ctx).build;
        out_len.* = b.len;
        return b.ptr;
    }

    fn progress(ctx: *anyopaque, out: *u64) callconv(.c) bool {
        out.* = me(ctx).progress_sum orelse return false;
        return true;
    }

    fn wire(r: *Rig) void {
        mono_now.store(50_000, .release);
        r.ctl = im.InternalModeController.init(t.io, .{
            .ctx = r,
            .onForm = onForm,
            .onJoin = onJoin,
            .onTp1 = onTp1,
            .onAbort = onAbort,
            .inFlight = inFlight,
            .roomMib = roomMib,
            .buildId = buildId,
            .progress = progress,
        });
        r.ctl.key = im.digestKey(KEY);
        r.ctl.now_fn_c = fakeMono;
        r.ctl.wall_fn_c = fakeWall;
        r.ctl.cache_rdma = true;
    }

    fn call(r: *Rig, method: []const u8, path: []const u8, auth: ?[]const u8, body: []const u8) im.Response {
        const S = struct {
            var buf: [im.response_bytes]u8 = undefined;
        };
        return r.ctl.handle(.{ .method = method, .path = path, .authorization = auth, .body = body }, &S.buf);
    }

    fn post(r: *Rig, verb: []const u8, body: []const u8) im.Response {
        var path_buf: [64]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "/v1/internal/{s}", .{verb}) catch unreachable;
        return r.call("POST", path, BEARER, body);
    }

    fn mode(r: *Rig) im.Response {
        return r.call("GET", "/v1/internal/mode", BEARER, "");
    }

    /// Drives the box to `state` at attempt 5 the way a router would.
    fn reach(r: *Rig, state: im.State, role: im.Role) !void {
        switch (state) {
            .idle => return,
            .aborted => {
                try t.expectEqual(@as(u16, 200), r.post("abort", "{\"n\":5}").status);
                return;
            },
            else => {},
        }
        try t.expectEqual(@as(u16, 200), r.post("drain", "{\"n\":5}").status);
        if (state == .draining) return;
        const verb = if (role == .follower) "join" else "form";
        const body = if (role == .follower) "{\"n\":5,\"size\":4,\"rank\":2}" else "{\"n\":5,\"size\":4,\"group\":\"T4\"}";
        try t.expectEqual(@as(u16, 200), r.post(verb, body).status);
        if (state == .forming) return;
        try t.expect(r.ctl.formed(5, 3));
        if (state == .formed) return;
        if (state == .released) {
            try t.expectEqual(@as(u16, 200), r.post("tp1", "{\"n\":5}").status);
            return;
        }
        // releasing (a leader's tp1) or aborting (a follower's abort), held inside the backend's teardown.
        const Bg = struct {
            fn run(rig: *Rig, v: []const u8) void {
                _ = rig.ctl.command(if (v[0] == 't') .tp1 else .abort, .{ .n = 5 });
            }
        };
        r.hang.store(true, .release);
        r.hung.store(false, .release);
        const v: []const u8 = if (state == .releasing) "tp1" else "abort";
        r.bg = try std.Thread.spawn(.{}, Bg.run, .{ r, v });
        try t.expect(awaitFlag(&r.hung));
    }

    /// Waits at most five seconds for the box to report `state`.
    fn awaitState(r: *Rig, state: im.State) bool {
        for (0..5000) |_| {
            if (r.ctl.snapshot().state == state) return true;
            sleepMs(1);
        }
        return false;
    }

    /// Lets a teardown that `reach` left hanging finish.
    fn settle(r: *Rig) void {
        r.hang.store(false, .release);
        if (r.bg) |th| th.join();
        r.bg = null;
    }
};

/// One command on its own thread, for a callback the test holds open.
const Posted = struct {
    th: ?std.Thread = null,
    reply: im.Reply = undefined,

    fn run(self: *Posted, rig: *Rig, cmd: im.Cmd, p: im.Params) void {
        self.reply = rig.ctl.command(cmd, p);
    }

    fn spawn(self: *Posted, rig: *Rig, cmd: im.Cmd, p: im.Params) !void {
        self.th = try std.Thread.spawn(.{}, run, .{ self, rig, cmd, p });
    }

    fn join(self: *Posted) im.Reply {
        if (self.th) |th| th.join();
        self.th = null;
        return self.reply;
    }
};

fn parse(body: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, t.allocator, body, .{});
}

fn expectField(body: []const u8, field: []const u8, want: []const u8) !void {
    const p = try parse(body);
    defer p.deinit();
    const v = p.value.object.get(field) orelse return error.MissingField;
    switch (v) {
        .string => |s| try t.expectEqualStrings(want, s),
        .integer => |i| try t.expectEqual(try std.fmt.parseInt(i64, want, 10), i),
        .bool => |b| try t.expectEqualStrings(want, if (b) "true" else "false"),
        .null => try t.expectEqualStrings(want, "null"),
        else => return error.UnexpectedType,
    }
}

fn oneOf(s: []const u8, set: []const []const u8) bool {
    for (set) |x| if (std.mem.eql(u8, s, x)) return true;
    return false;
}

fn asU64(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    if (x != .integer or x.integer < 0) return null;
    return @intCast(x.integer);
}

/// mlx-router's `valid_mode_report` (src/cluster/internal.rs), plus `tp2`: the router drops a report this refuses
/// and then treats the box as one without the switch.
fn routerAccepts(body: []const u8) !bool {
    const p = try parse(body);
    defer p.deinit();
    if (p.value != .object) return false;
    const o = p.value.object;
    const str = struct {
        fn get(obj: std.json.ObjectMap, k: []const u8) ?[]const u8 {
            const v = obj.get(k) orelse return null;
            return if (v == .string) v.string else null;
        }
    };
    const mode = str.get(o, "mode") orelse return false;
    if (!oneOf(mode, &.{ "tp1", "tp2", "tp4" })) return false;
    const state = str.get(o, "state") orelse return false;
    if (!oneOf(state, &.{ "idle", "draining", "forming", "formed", "releasing", "released", "aborting", "aborted" })) return false;
    const role = str.get(o, "role") orelse return false;
    if (!oneOf(role, &.{ "none", "leader", "follower" })) return false;
    const n = asU64(o.get("n")) orelse return false;
    const high_water = asU64(o.get("high_water")) orelse return false;
    if (asU64(o.get("peers")) == null or asU64(o.get("in_flight")) == null or asU64(o.get("stalled_ms")) == null) return false;
    if (high_water < n) return false;
    for ([_][]const u8{ "quarantined", "admitting" }) |k| {
        const v = o.get(k) orelse return false;
        if (v != .bool) return false;
    }
    if (str.get(o, "failure") == null) return false;
    for ([_][]const u8{ "failure_rank", "progress" }) |k| {
        const v = o.get(k) orelse return false;
        if (v != .null and v != .integer) return false;
    }
    return true;
}

test "no internal key configured: /v1/internal/* does not exist" {
    var r: Rig = .{};
    r.wire();
    r.ctl.key = null;
    try t.expectEqual(@as(u16, 404), r.mode().status);
    try t.expectEqual(@as(u16, 404), r.post("drain", "{\"n\":1}").status);
    try t.expectEqualStrings("", r.trace());
}

test "an empty or blank key file configures no key, so a blank bearer cannot authorize" {
    try t.expect(im.digestKey("") == null);
    try t.expect(im.digestKey("  \n\t") == null);
    var r: Rig = .{};
    r.wire();
    r.ctl.key = im.digestKey(" \n");
    try t.expectEqual(@as(u16, 404), r.call("GET", "/v1/internal/mode", "Bearer ", "").status);
}

test "a missing, wrong, unprefixed or serving key is 401 and changes nothing; the internal key reaches the mode" {
    var r: Rig = .{};
    r.wire();
    try t.expectEqual(@as(u16, 401), r.call("GET", "/v1/internal/mode", null, "").status);
    try t.expectEqual(@as(u16, 401), r.call("GET", "/v1/internal/mode", "Bearer serving-key", "").status);
    try t.expectEqual(@as(u16, 401), r.call("GET", "/v1/internal/mode", KEY, "").status);
    try t.expectEqual(@as(u16, 401), r.call("GET", "/v1/internal/mode", "Bearer " ++ KEY ++ "x", "").status);
    try t.expectEqual(@as(u16, 401), r.call("GET", "/v1/internal/mode", "Bearer " ++ KEY[0 .. KEY.len - 1], "").status);
    try t.expectEqual(@as(u16, 401), r.call("POST", "/v1/internal/drain", "Bearer serving-key", "{\"n\":1}").status);
    try t.expectEqual(@as(u16, 401), r.call("POST", "/v1/internal/abort", null, "{\"n\":9}").status);
    const ok = r.mode();
    try t.expectEqual(@as(u16, 200), ok.status);
    try expectField(ok.body, "state", "idle");
    try expectField(ok.body, "high_water", "0");
    try t.expect(r.ctl.enter());
}

test "the key file's trailing newline does not change the key" {
    var r: Rig = .{};
    r.wire();
    r.ctl.key = im.digestKey(KEY ++ "\n");
    try t.expectEqual(@as(u16, 200), r.mode().status);
}

test "internal health requires its own credential and reports quarantine" {
    var r: Rig = .{};
    r.wire();
    const path = "/v1/internal/health";
    try t.expectEqual(@as(u16, 401), r.call("GET", path, null, "").status);
    try t.expectEqual(@as(u16, 200), r.call("GET", path, BEARER, "").status);
    try t.expectEqual(@as(u16, 405), r.call("POST", path, BEARER, "").status);
    r.ctl.m.quarantine(.teardown);
    try t.expectEqual(@as(u16, 503), r.call("GET", path, BEARER, "").status);
}

test "routes: wrong method is 405, unknown path is 404" {
    var r: Rig = .{};
    r.wire();
    try t.expectEqual(@as(u16, 405), r.call("POST", "/v1/internal/mode", BEARER, "{}").status);
    try t.expectEqual(@as(u16, 405), r.call("GET", "/v1/internal/drain", BEARER, "").status);
    try t.expectEqual(@as(u16, 405), r.call("GET", "/v1/internal/form", BEARER, "").status);
    try t.expectEqual(@as(u16, 404), r.post("reboot", "{\"n\":1}").status);
    try t.expectEqual(@as(u16, 404), r.call("GET", "/v1/internal/", BEARER, "").status);
    try t.expectEqual(@as(u16, 404), r.call("GET", "/v1/chat/completions", BEARER, "").status);
}

test "the idle mode report is the one the router accepts, field for field" {
    var r: Rig = .{};
    r.wire();
    const res = r.mode();
    try t.expectEqual(@as(u16, 200), res.status);
    try t.expect(try routerAccepts(res.body));
    try expectField(res.body, "mode", "tp1");
    try expectField(res.body, "group", "null");
    try expectField(res.body, "size", "1");
    try expectField(res.body, "n", "0");
    try expectField(res.body, "high_water", "0");
    try expectField(res.body, "state", "idle");
    try expectField(res.body, "role", "none");
    try expectField(res.body, "peers", "0");
    try expectField(res.body, "progress", "null");
    try expectField(res.body, "quarantined", "false");
    try expectField(res.body, "admitting", "true");
    try expectField(res.body, "in_flight", "0");
    try expectField(res.body, "stalled_ms", "0");
    try expectField(res.body, "failure", "none");
    try expectField(res.body, "failure_rank", "null");
    try expectField(res.body, "clock_ms", "1796400000000");
    try expectField(res.body, "room_mib", "50000");
    try expectField(res.body, "build_id", "sushi-1.9.0+abc123");
    try expectField(res.body, "cache_rdma", "true");
}

test "a failed memory query renders room_mib null, and a build id is JSON-escaped" {
    var r: Rig = .{};
    r.wire();
    r.room = null;
    r.build = "a\"b\\c";
    const res = r.mode();
    try expectField(res.body, "room_mib", "null");
    try expectField(res.body, "build_id", "a\"b\\c");
}

test "a command needs a positive integer n" {
    var r: Rig = .{};
    r.wire();
    for ([_][]const u8{ "", "{}", "{\"n\":0}", "{\"n\":-1}", "{\"n\":\"7\"}", "not json", "{\"n\":1.5}", "[1]", "{\"n\":null}" }) |b| {
        for ([_][]const u8{ "drain", "form", "tp4", "join", "tp1", "abort" }) |verb| {
            try t.expectEqual(@as(u16, 400), r.post(verb, b).status);
        }
    }
    try expectField(r.mode().body, "state", "idle");
}

test "an oversized body is a 400" {
    var r: Rig = .{};
    r.wire();
    var big: [im.max_body + 64]u8 = undefined;
    @memset(&big, ' ');
    const head = "{\"n\":1}";
    @memcpy(big[0..head.len], head);
    try t.expectEqual(@as(u16, 400), r.post("drain", &big).status);
}

test "a deadline in the past or more than ten seconds out is a 400" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 400), r.post("form", "{\"n\":5,\"deadline_ms\":1796399999999}").status);
    try t.expectEqual(@as(u16, 400), r.post("form", "{\"n\":5,\"deadline_ms\":1796400010001}").status);
    try t.expectEqual(@as(u16, 400), r.post("form", "{\"n\":5,\"deadline_ms\":\"soon\"}").status);
    try t.expectEqual(@as(u16, 400), r.post("form", "{\"n\":5,\"deadline_ms\":-9223372036854775808}").status);
    try t.expectEqual(@as(u16, 400), r.post("join", "{\"n\":5,\"deadline_ms\":9223372036854775807}").status);
    for ([_]i64{ std.math.minInt(i64), std.math.maxInt(i64), WALL, WALL + 10_001 }) |d| {
        const direct = r.ctl.command(.form, .{ .n = 5, .deadline_ms = d });
        try t.expectEqual(@as(u16, 400), direct.status);
        try t.expectEqualStrings("deadline", direct.reason);
    }
    try expectField(r.mode().body, "state", "draining");
    try t.expectEqualStrings("", r.trace());
}

test "a supplied deadline that is past or too far out is a 400 on every command and moves nothing" {
    var r: Rig = .{};
    r.wire();
    for ([_][]const u8{ "drain", "form", "join", "tp1", "abort" }) |verb| {
        for ([_][]const u8{ "{\"n\":3,\"deadline_ms\":1796399999999}", "{\"n\":3,\"deadline_ms\":1796400010001}" }) |body| {
            try t.expectEqual(@as(u16, 400), r.post(verb, body).status);
        }
    }
    const res = r.mode();
    try expectField(res.body, "state", "idle");
    try expectField(res.body, "high_water", "0");
    try expectField(res.body, "admitting", "true");
    try t.expect(r.ctl.enter());
    r.ctl.leave();
    try t.expectEqual(@as(u16, 200), r.post("drain", "{\"n\":3,\"wait_ms\":0,\"deadline_ms\":1796400001900}").status);
}

test "form hands the backend the router's wall-clock deadline, and 1,900 ms from now when it sends none" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), r.post("form", "{\"n\":5,\"size\":2,\"deadline_ms\":1796400001234}").status);
    try t.expectEqual(@as(i64, 1_796_400_001_234), r.spec.?.deadline_epoch_ms);

    var d: Rig = .{};
    d.wire();
    try d.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), d.post("join", "{\"n\":5}").status);
    try t.expectEqual(WALL + 1900, d.spec.?.deadline_epoch_ms);
}

test "form and join carry group, size, rank, coordinator and devices to the backend exactly" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    const body =
        \\{"n":5,"group":"P34","size":2,"rank":0,"coordinator":"10.254.34.3:11444",
        \\ "ibv_devices":[[null,"rdma_en4"],["rdma_en4",null]]}
    ;
    try t.expectEqual(@as(u16, 200), r.post("form", body).status);
    const s = r.spec.?;
    try t.expectEqual(@as(u64, 5), s.n);
    try t.expectEqual(im.Group.P34, s.group.?);
    try t.expectEqual(@as(u8, 2), s.size);
    try t.expectEqual(@as(?u8, 0), s.rank);
    try t.expectEqualStrings("10.254.34.3:11444", s.coordinator.?);
    try t.expectEqualStrings("[[null,\"rdma_en4\"],[\"rdma_en4\",null]]", s.ibv_devices.?);
    try t.expectEqualStrings("F", r.trace());

    var j: Rig = .{};
    j.wire();
    try j.reach(.draining, .none);
    const t4_devs = "[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]";
    try t.expectEqual(@as(u16, 200), j.post("join", "{\"n\":5,\"group\":\"T4\",\"size\":4,\"rank\":2,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"" ++ t4_devs ++ "\"}").status);
    const js = j.spec.?;
    try t.expectEqual(im.Group.T4, js.group.?);
    try t.expectEqual(@as(?u8, 2), js.rank);
    try t.expectEqualStrings("[[null,\"rdma_en2\"],[\"rdma_en2\",null]]", js.ibv_devices.?);
    try t.expectEqualStrings("J", j.trace());
}

test "the tp4 alias means the four-box group led from rank 0, with launch-time coordinator and devices" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), r.post("tp4", "{\"n\":5,\"deadline_ms\":1796400001900}").status);
    const s = r.spec.?;
    try t.expectEqual(@as(u8, 4), s.size);
    try t.expectEqual(im.Group.T4, s.group.?);
    try t.expectEqual(@as(?u8, 0), s.rank);
    try t.expect(s.coordinator == null);
    try t.expect(s.ibv_devices == null);
    try t.expectEqualStrings("F", r.trace());

    var j: Rig = .{};
    j.wire();
    try j.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), j.post("join", "{\"n\":5,\"deadline_ms\":1796400001900}").status);
    try t.expectEqual(@as(u8, 4), j.spec.?.size);
    try t.expect(j.spec.?.rank == null);
}

test "a form or join that names an impossible shape is a 400 and starts nothing" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    const bad = [_]struct { verb: []const u8, body: []const u8 }{
        .{ .verb = "form", .body = "{\"n\":5,\"size\":3}" },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":1}" },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":\"4\"}" },
        .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P56\",\"size\":2}" },
        .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P12\",\"size\":4}" },
        .{ .verb = "form", .body = "{\"n\":5,\"group\":\"T4\",\"size\":2}" },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":2,\"rank\":1}" },
        .{ .verb = "tp4", .body = "{\"n\":5,\"size\":2}" },
        .{ .verb = "join", .body = "{\"n\":5,\"size\":2,\"rank\":0}" },
        .{ .verb = "join", .body = "{\"n\":5,\"size\":2,\"rank\":2}" },
        .{ .verb = "join", .body = "{\"n\":5,\"size\":4,\"rank\":-1}" },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":2,\"coordinator\":7}" },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":2,\"ibv_devices\":7}" },
    };
    for (bad) |b| try t.expectEqual(@as(u16, 400), r.post(b.verb, b.body).status);
    try expectField(r.mode().body, "state", "draining");
    try t.expectEqualStrings("", r.trace());
}

test "drain closes admission and reports drained; the request in flight is never killed" {
    var r: Rig = .{};
    r.wire();
    try t.expect(r.ctl.enter());
    const busy = r.post("drain", "{\"n\":3,\"wait_ms\":10,\"deadline_ms\":1796400001000}");
    try t.expectEqual(@as(u16, 200), busy.status);
    try expectField(busy.body, "ok", "true");
    try expectField(busy.body, "drained", "false");
    try expectField(busy.body, "in_flight", "1");
    try expectField(busy.body, "state", "draining");
    try expectField(busy.body, "admitting", "false");
    try t.expect(!r.ctl.enter());
    r.ctl.leave();
    const again = r.post("drain", "{\"n\":3,\"wait_ms\":10}");
    try t.expectEqual(@as(u16, 200), again.status);
    try expectField(again.body, "drained", "true");
    try expectField(again.body, "in_flight", "0");
    try t.expect(try routerAccepts(again.body));
}

test "drain counts work the server reports through inFlight as well as its own gate" {
    var r: Rig = .{};
    r.wire();
    r.external_in_flight.store(2, .release);
    const res = r.post("drain", "{\"n\":3,\"wait_ms\":5}");
    try expectField(res.body, "drained", "false");
    try expectField(res.body, "in_flight", "2");
    r.external_in_flight.store(0, .release);
    try expectField(r.post("drain", "{\"n\":3,\"wait_ms\":5}").body, "drained", "true");
}

test "drain waits for a request that leaves inside wait_ms" {
    var r: Rig = .{};
    r.wire();
    try t.expect(r.ctl.enter());
    const Leaver = struct {
        fn run(rig: *Rig) void {
            sleepMs(20);
            rig.ctl.leave();
        }
    };
    const th = try std.Thread.spawn(.{}, Leaver.run, .{&r});
    const res = r.post("drain", "{\"n\":3,\"wait_ms\":1000}");
    th.join();
    try expectField(res.body, "drained", "true");
}

test "a drain nobody follows up expires by itself and reopens admission" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    advance(3499);
    try t.expect(!r.ctl.enter());
    advance(1);
    const res = r.mode();
    try expectField(res.body, "state", "aborted");
    try expectField(res.body, "failure", "drain_expired");
    try expectField(res.body, "admitting", "true");
    try t.expect(r.ctl.enter());
    try t.expectEqual(@as(u16, 409), r.post("form", "{\"n\":5}").status);
}

test "form with a request still in flight is refused busy and stays draining" {
    var r: Rig = .{};
    r.wire();
    try t.expect(r.ctl.enter());
    _ = r.post("drain", "{\"n\":5,\"wait_ms\":0}");
    for ([_][]const u8{ "form", "join" }) |verb| {
        const res = r.post(verb, "{\"n\":5}");
        try t.expectEqual(@as(u16, 409), res.status);
        try expectField(res.body, "reason", "busy");
        try expectField(res.body, "state", "draining");
    }
    try t.expectEqualStrings("", r.trace());
}

test "leader: form starts the formation, and the box serves the group only once it reports formed" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    const started = r.post("form", "{\"n\":5,\"group\":\"P12\",\"size\":2}");
    try t.expectEqual(@as(u16, 200), started.status);
    try expectField(started.body, "state", "forming");
    try expectField(started.body, "role", "leader");
    try expectField(started.body, "mode", "tp1");
    try expectField(started.body, "admitting", "false");
    try t.expect(!r.ctl.enter());

    try t.expect(r.ctl.formed(5, 1));
    const res = r.mode();
    try t.expect(try routerAccepts(res.body));
    try expectField(res.body, "mode", "tp2");
    try expectField(res.body, "group", "P12");
    try expectField(res.body, "size", "2");
    try expectField(res.body, "state", "formed");
    try expectField(res.body, "role", "leader");
    try expectField(res.body, "peers", "1");
    try expectField(res.body, "n", "5");
    try expectField(res.body, "admitting", "true");
    try t.expect(r.ctl.enter());
}

test "follower: join forms and never admits public inference" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.formed, .follower);
    const res = r.mode();
    try t.expect(try routerAccepts(res.body));
    try expectField(res.body, "mode", "tp4");
    try expectField(res.body, "group", "null");
    try expectField(res.body, "size", "4");
    try expectField(res.body, "role", "follower");
    try expectField(res.body, "peers", "3");
    try expectField(res.body, "admitting", "false");
    try t.expect(!r.ctl.enter());
    try t.expectEqual(im.Health.ok, r.ctl.health());
}

test "a backend that forms before its callback returns is formed when the reply goes out" {
    var r: Rig = .{};
    r.wire();
    r.form_inline_peers = 3;
    try r.reach(.draining, .none);
    const res = r.post("tp4", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "formed");
    try expectField(res.body, "mode", "tp4");
    try expectField(res.body, "group", "T4");
}

test "a formation that cannot start lands at aborted with the reason, TP1 admitting" {
    const cases = [_]struct { err: im.StartError, failure: []const u8 }{
        .{ .err = error.Listener, .failure = "listener" },
        .{ .err = error.Unavailable, .failure = "other" },
        .{ .err = error.InvalidArgs, .failure = "other" },
    };
    for (cases) |c| {
        var r: Rig = .{};
        r.wire();
        r.start_err = c.err;
        try r.reach(.draining, .none);
        const res = r.post("form", "{\"n\":5,\"size\":2}");
        try t.expectEqual(@as(u16, 502), res.status);
        try expectField(res.body, "ok", "false");
        try expectField(res.body, "reason", c.failure);
        try expectField(res.body, "state", "aborted");
        try expectField(res.body, "failure", c.failure);
        try expectField(res.body, "mode", "tp1");
        try expectField(res.body, "admitting", "true");
        try t.expect(try routerAccepts(res.body));
    }
}

test "a formation that fails later lands at aborted with its reason and the rank it names" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.forming, .leader);
    try t.expect(r.ctl.formationFailed(5, .ready, 3));
    const res = r.mode();
    try expectField(res.body, "state", "aborted");
    try expectField(res.body, "failure", "ready");
    try expectField(res.body, "failure_rank", "3");
    try expectField(res.body, "role", "none");
    try expectField(res.body, "admitting", "true");
    try t.expect(try routerAccepts(res.body));
    try t.expect(!r.ctl.formed(5, 3));
    try expectField(r.mode().body, "state", "aborted");
}

test "F3: abort during a formation cancels it, and a late join or a late formed report publishes nothing" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.forming, .follower);
    const res = r.post("abort", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "aborted");
    try expectField(res.body, "failure", "cancelled");
    try expectField(res.body, "mode", "tp1");
    try expectField(res.body, "admitting", "true");
    try t.expectEqualStrings("JA", r.trace());
    try t.expect(!r.ctl.formed(5, 3));
    const late = r.post("join", "{\"n\":5}");
    try t.expectEqual(@as(u16, 409), late.status);
    try expectField(late.body, "reason", "state");
    try expectField(r.mode().body, "state", "aborted");
    try expectField(r.mode().body, "mode", "tp1");
}

test "F3: abort during a drain reopens admission without touching the backend" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    const res = r.post("abort", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "aborted");
    try t.expect(r.ctl.enter());
    try t.expectEqualStrings("", r.trace());
    try t.expectEqual(@as(u16, 409), r.post("form", "{\"n\":5}").status);
}

test "tp1 tears the group down and the box is TP1 again" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.formed, .leader);
    const res = r.post("tp1", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "released");
    try expectField(res.body, "mode", "tp1");
    try expectField(res.body, "group", "null");
    try expectField(res.body, "size", "1");
    try expectField(res.body, "role", "none");
    try expectField(res.body, "peers", "0");
    try expectField(res.body, "admitting", "true");
    try t.expect(try routerAccepts(res.body));
    try t.expectEqualStrings("F1", r.trace());
    try t.expectEqual(@as(u16, 200), r.post("tp1", "{\"n\":5}").status);
    try t.expectEqualStrings("F1", r.trace());
}

test "a follower whose leader released the group reports released by itself" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.formed, .follower);
    try t.expect(r.ctl.released(5));
    const res = r.mode();
    try expectField(res.body, "state", "released");
    try expectField(res.body, "mode", "tp1");
    try expectField(res.body, "admitting", "true");
    try t.expect(!r.ctl.released(5));
    try t.expectEqualStrings("J", r.trace());
}

test "abort of a formed group: the leader releases, a follower leaves, both end aborted in TP1" {
    var lead: Rig = .{};
    lead.wire();
    try lead.reach(.formed, .leader);
    const lr = lead.post("abort", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), lr.status);
    try expectField(lr.body, "state", "aborted");
    try expectField(lr.body, "failure", "cancelled");
    try expectField(lr.body, "mode", "tp1");
    try expectField(lr.body, "admitting", "true");
    try t.expectEqualStrings("F1", lead.trace());

    var fol: Rig = .{};
    fol.wire();
    try fol.reach(.formed, .follower);
    const fr = fol.post("abort", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), fr.status);
    try expectField(fr.body, "state", "aborted");
    try expectField(fr.body, "mode", "tp1");
    try expectField(fr.body, "admitting", "true");
    try t.expectEqualStrings("JA", fol.trace());
}

test "F15: a teardown that fails quarantines the box and nothing reopens it" {
    const cases = [_]struct { from: im.State, role: im.Role, verb: []const u8, reason: []const u8, to: []const u8 }{
        .{ .from = .formed, .role = .leader, .verb = "tp1", .reason = "release_failed", .to = "released" },
        .{ .from = .formed, .role = .leader, .verb = "abort", .reason = "release_failed", .to = "aborted" },
        .{ .from = .formed, .role = .follower, .verb = "abort", .reason = "abort_failed", .to = "aborted" },
        .{ .from = .forming, .role = .leader, .verb = "abort", .reason = "abort_failed", .to = "aborted" },
    };
    for (cases) |c| {
        var r: Rig = .{};
        r.wire();
        try r.reach(c.from, c.role);
        r.teardown_fails = true;
        const res = r.post(c.verb, "{\"n\":5}");
        try t.expectEqual(@as(u16, 500), res.status);
        try expectField(res.body, "ok", "false");
        try expectField(res.body, "reason", c.reason);
        try expectField(res.body, "state", c.to);
        try expectField(res.body, "quarantined", "true");
        try expectField(res.body, "admitting", "false");
        try expectField(res.body, "failure", "teardown");
        try t.expect(try routerAccepts(res.body));
        try t.expect(!r.ctl.enter());
        try t.expectEqual(im.Health.quarantined, r.ctl.health());
        for ([_][]const u8{ "drain", "form", "join", "tp1", "abort" }) |verb| {
            const again = r.post(verb, "{\"n\":9}");
            try t.expectEqual(@as(u16, 409), again.status);
            try expectField(again.body, "reason", "quarantined");
            try expectField(r.post(verb, "{\"n\":4}").body, "reason", "stale");
        }
        try t.expect(!r.ctl.released(5));
        try t.expect(!r.ctl.formationFailed(5, .cancelled, null));
        try expectField(r.mode().body, "quarantined", "true");
    }
}

test "F15: a formation that never reports past its deadline quarantines the box" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), r.post("form", "{\"n\":5,\"size\":2,\"deadline_ms\":1796400001900}").status);
    advance(2499);
    try expectField(r.mode().body, "quarantined", "false");
    advance(1);
    const res = r.mode();
    try expectField(res.body, "quarantined", "true");
    try expectField(res.body, "admitting", "false");
    try t.expect(!r.ctl.formed(5, 1));
    try expectField(r.mode().body, "state", "forming");
}

test "a longer router deadline moves the formation's unwind limit with it" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), r.post("form", "{\"n\":5,\"size\":2,\"deadline_ms\":1796400008000}").status);
    advance(8599);
    try expectField(r.mode().body, "quarantined", "false");
    try t.expect(r.ctl.formed(5, 1));
    try expectField(r.mode().body, "state", "formed");
}

test "F15: a teardown still running past the unwind limit is seen as quarantine by the mode poll" {
    for ([_]im.State{ .releasing, .aborting }) |state| {
        var r: Rig = .{};
        r.wire();
        defer r.settle();
        try r.reach(state, if (state == .releasing) .leader else .follower);
        const during = r.mode();
        try t.expectEqual(@as(u16, 200), during.status);
        try expectField(during.body, "state", @tagName(state));
        try expectField(during.body, "quarantined", "false");
        try expectField(during.body, "admitting", "false");
        if (state == .aborting) try t.expectEqual(im.Health.aborting, r.ctl.health());
        advance(2500);
        try expectField(r.mode().body, "quarantined", "true");
        r.settle();
        const after = r.mode();
        try expectField(after.body, "quarantined", "true");
        try expectField(after.body, "admitting", "false");
        try t.expect(!r.ctl.enter());
    }
}

test "commands on an attempt that is still tearing down do not start a second teardown" {
    var r: Rig = .{};
    r.wire();
    defer r.settle();
    try r.reach(.releasing, .leader);
    try t.expectEqual(@as(u16, 200), r.post("tp1", "{\"n\":5}").status);
    try t.expectEqual(@as(u16, 200), r.post("abort", "{\"n\":5}").status);
    try t.expectEqual(@as(u16, 409), r.post("drain", "{\"n\":6}").status);
    r.settle();
    try t.expectEqualStrings("F1", r.trace());
    try expectField(r.mode().body, "state", "released");
}

test "F9: a stale n is 409 with the box's high water and never disturbs the newer attempt" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.formed, .leader);
    for ([_][]const u8{ "drain", "form", "tp4", "join", "tp1", "abort" }) |verb| {
        const res = r.post(verb, "{\"n\":4}");
        try t.expectEqual(@as(u16, 409), res.status);
        try expectField(res.body, "ok", "false");
        try expectField(res.body, "reason", "stale");
        try expectField(res.body, "n", "5");
        try expectField(res.body, "high_water", "5");
    }
    try t.expect(!r.ctl.formed(4, 3));
    try t.expect(!r.ctl.formationFailed(4, .other, null));
    try t.expect(!r.ctl.released(4));
    const res = r.mode();
    try expectField(res.body, "state", "formed");
    try expectField(res.body, "mode", "tp4");
    try t.expectEqualStrings("F", r.trace());
}

test "F9: abort of an attempt the box never saw fences it against a delayed drain or join" {
    var r: Rig = .{};
    r.wire();
    const res = r.post("abort", "{\"n\":7}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "aborted");
    try expectField(res.body, "n", "7");
    try expectField(res.body, "high_water", "7");
    try expectField(res.body, "admitting", "true");
    try t.expectEqual(@as(u16, 409), r.post("drain", "{\"n\":7}").status);
    try t.expectEqual(@as(u16, 409), r.post("drain", "{\"n\":6}").status);
    try t.expectEqual(@as(u16, 409), r.post("join", "{\"n\":7}").status);
    try t.expectEqual(@as(u16, 200), r.post("drain", "{\"n\":8}").status);
}

test "F9: a newer abort during a release raises the fence and lets the release finish" {
    var r: Rig = .{};
    r.wire();
    defer r.settle();
    try r.reach(.releasing, .leader);
    const res = r.post("abort", "{\"n\":7}");
    try t.expectEqual(@as(u16, 200), res.status);
    try expectField(res.body, "state", "releasing");
    try expectField(res.body, "n", "5");
    try expectField(res.body, "high_water", "7");
    r.settle();
    try expectField(r.mode().body, "state", "released");
    try t.expectEqual(@as(u16, 409), r.post("drain", "{\"n\":7}").status);
    try t.expectEqual(@as(u16, 200), r.post("drain", "{\"n\":8}").status);
}

test "an abort that arrives while the start callback runs holds its teardown until the start returns" {
    for ([_]im.Cmd{ .form, .join }) |cmd| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.draining, .none);
        r.start_hang.store(true, .release);
        var starter: Posted = .{};
        var aborter: Posted = .{};
        defer _ = aborter.join();
        defer _ = starter.join();
        defer r.start_hang.store(false, .release);
        try starter.spawn(&r, cmd, .{ .n = 5 });
        try t.expect(awaitFlag(&r.start_hung));
        try aborter.spawn(&r, .abort, .{ .n = 5 });
        try t.expect(r.awaitState(.aborting));
        try t.expect(!r.ctl.enter());
        r.start_hang.store(false, .release);
        try t.expectEqual(@as(u16, 200), starter.join().status);
        const res = aborter.join();
        try t.expectEqual(@as(u16, 200), res.status);
        try t.expectEqual(im.State.aborted, res.snap.state);
        try t.expect(!r.overlapped.load(.acquire));
        try t.expectEqualStrings(if (cmd == .form) "FA" else "JA", r.trace());
        try t.expect(r.ctl.enter());
    }
}

test "F15: a start callback still running at the unwind limit quarantines the abort, which never overlaps it" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    r.start_hang.store(true, .release);
    var starter: Posted = .{};
    var aborter: Posted = .{};
    defer _ = aborter.join();
    defer _ = starter.join();
    defer r.start_hang.store(false, .release);
    try starter.spawn(&r, .form, .{ .n = 5 });
    try t.expect(awaitFlag(&r.start_hung));
    try aborter.spawn(&r, .abort, .{ .n = 5 });
    try t.expect(r.awaitState(.aborting));
    advance(2500);
    const res = aborter.join();
    try t.expectEqual(@as(u16, 500), res.status);
    try t.expectEqualStrings("abort_failed", res.reason);
    try t.expect(res.snap.quarantined);
    try t.expectEqualStrings("F", r.trace());
    r.start_hang.store(false, .release);
    _ = starter.join();
    try t.expect(!r.ctl.enter());
    try t.expectEqualStrings("F", r.trace());
}

test "a formation report that arrives during an abort publishes nothing until the teardown returns" {
    const cases = [_]struct { report: im.Failure, teardown_fails: bool, quarantined: bool }{
        .{ .report = .cancelled, .teardown_fails = false, .quarantined = false },
        .{ .report = .deadline, .teardown_fails = true, .quarantined = true },
        .{ .report = .teardown, .teardown_fails = false, .quarantined = true },
    };
    for (cases) |c| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.forming, .follower);
        r.teardown_fails = c.teardown_fails;
        r.hang.store(true, .release);
        var aborter: Posted = .{};
        defer _ = aborter.join();
        defer r.hang.store(false, .release);
        try aborter.spawn(&r, .abort, .{ .n = 5 });
        try t.expect(awaitFlag(&r.hung));
        try t.expectEqual(c.report == .teardown, r.ctl.formationFailed(5, c.report, null));
        try t.expect(!r.ctl.formed(5, 3));
        try t.expect(!r.ctl.released(5));
        const during = r.ctl.snapshot();
        try t.expectEqual(im.State.aborting, during.state);
        try t.expect(!during.admitting);
        try t.expect(!r.ctl.enter());
        r.hang.store(false, .release);
        const res = aborter.join();
        try t.expectEqual(@as(u16, if (c.quarantined) 500 else 200), res.status);
        try t.expectEqual(im.State.aborted, res.snap.state);
        try t.expectEqual(c.quarantined, res.snap.quarantined);
        try t.expectEqual(if (c.quarantined) im.Failure.teardown else im.Failure.cancelled, res.snap.failure);
        try t.expectEqual(!c.quarantined, r.ctl.enter());
    }
}

test "a release report that arrives during the leader's own release publishes nothing until it returns" {
    var r: Rig = .{};
    r.wire();
    defer r.settle();
    try r.reach(.releasing, .leader);
    try t.expect(!r.ctl.released(5));
    try t.expectEqual(im.State.releasing, r.ctl.snapshot().state);
    try t.expect(!r.ctl.enter());
    r.settle();
    try t.expectEqual(im.State.released, r.ctl.snapshot().state);
    try t.expect(r.ctl.enter());
}

test "admission stays closed and no new attempt begins until the start callback has returned" {
    for ([_]bool{ true, false }) |forms| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.draining, .none);
        r.start_hang.store(true, .release);
        var starter: Posted = .{};
        defer _ = starter.join();
        defer r.start_hang.store(false, .release);
        try starter.spawn(&r, .form, .{ .n = 5, .size = 2 });
        try t.expect(awaitFlag(&r.start_hung));
        if (forms) try t.expect(r.ctl.formed(5, 1)) else try t.expect(r.ctl.formationFailed(5, .ready, 1));
        const during = r.mode();
        try expectField(during.body, "state", if (forms) "formed" else "aborted");
        try expectField(during.body, "admitting", "false");
        try t.expect(try routerAccepts(during.body));
        try t.expect(!r.ctl.enter());
        const next = r.post("drain", "{\"n\":6}");
        try t.expectEqual(@as(u16, 409), next.status);
        try expectField(next.body, "reason", if (forms) "state" else "busy");
        try expectField(next.body, "n", "5");
        r.start_hang.store(false, .release);
        try t.expectEqual(@as(u16, 200), starter.join().status);
        try expectField(r.mode().body, "admitting", "true");
        try t.expect(r.ctl.enter());
        r.ctl.leave();
        if (!forms) try t.expectEqual(@as(u16, 200), r.post("drain", "{\"n\":6,\"wait_ms\":0}").status);
    }
}

test "a form repeated while its first start callback still runs is busy, never an early yes" {
    for ([_]?im.StartError{ null, error.Listener }) |fails| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.draining, .none);
        r.start_err = fails;
        r.start_hang.store(true, .release);
        var starter: Posted = .{};
        defer _ = starter.join();
        defer r.start_hang.store(false, .release);
        const same: im.Params = .{ .n = 5, .size = 2 };
        try starter.spawn(&r, .form, same);
        try t.expect(awaitFlag(&r.start_hung));

        // The listener is not known to be open yet: a router that took a yes here would send its joins.
        const early = r.ctl.command(.form, same);
        try t.expectEqual(@as(u16, 409), early.status);
        try t.expectEqualStrings("busy", early.reason);
        try t.expectEqual(im.State.forming, early.snap.state);
        const other = r.ctl.command(.form, .{ .n = 5, .size = 4 });
        try t.expectEqual(@as(u16, 409), other.status);
        try t.expectEqualStrings("conflict", other.reason);

        r.start_hang.store(false, .release);
        try t.expectEqual(@as(u16, if (fails == null) 200 else 502), starter.join().status);
        const late = r.ctl.command(.form, same);
        try t.expectEqual(@as(u16, if (fails == null) 200 else 409), late.status);
        try t.expectEqualStrings(if (fails == null) "" else "state", late.reason);
        try t.expectEqualStrings("F", r.trace());
    }
}

test "F15: a formation whose own rollback failed quarantines the box instead of reopening it" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.forming, .leader);
    try t.expect(r.ctl.formationFailed(5, .teardown, 1));
    const res = r.mode();
    try expectField(res.body, "state", "aborted");
    try expectField(res.body, "failure", "teardown");
    try expectField(res.body, "quarantined", "true");
    try expectField(res.body, "admitting", "false");
    try t.expect(try routerAccepts(res.body));
    try t.expect(!r.ctl.enter());
    try t.expectEqual(im.Health.quarantined, r.ctl.health());
}

test "a repeated form or join is answered again without a second start, and another shape is a conflict" {
    const lead = "{\"n\":5,\"group\":\"P34\",\"size\":2,\"rank\":0,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}";
    const follow = "{\"n\":5,\"group\":\"T4\",\"size\":4,\"rank\":2,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]\"}";
    const Again = struct { verb: []const u8, body: []const u8, same: bool = false };
    const sides = [_]struct { verb: []const u8, body: []const u8, tag: []const u8, again: []const Again }{
        .{ .verb = "form", .body = lead, .tag = "F", .again = &.{
            .{ .verb = "form", .body = lead, .same = true },
            .{ .verb = "form", .body = "{\"n\":5,\"deadline_ms\":1796400009000,\"group\":\"P34\",\"size\":2,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}", .same = true },
            .{ .verb = "join", .body = "{\"n\":5,\"group\":\"P34\",\"size\":2,\"rank\":1,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}" },
            .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P12\",\"size\":2,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}" },
            .{ .verb = "tp4", .body = "{\"n\":5,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}" },
            .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P34\",\"size\":2,\"coordinator\":\"10.254.34.4:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}" },
            .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P34\",\"size\":2,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en4\"],[\"rdma_en4\",null]]}" },
            .{ .verb = "form", .body = "{\"n\":5,\"group\":\"P34\",\"size\":2,\"coordinator\":\"10.254.34.3:11444\"}" },
        } },
        .{ .verb = "form", .body = "{\"n\":5,\"size\":2}", .tag = "F", .again = &.{
            .{ .verb = "form", .body = "{\"n\":5,\"size\":2}", .same = true },
            .{ .verb = "form", .body = "{\"n\":5,\"size\":4}" },
        } },
        .{ .verb = "join", .body = follow, .tag = "J", .again = &.{
            .{ .verb = "join", .body = follow, .same = true },
            .{ .verb = "join", .body = "{\"n\":5,\"group\":\"T4\",\"size\":4,\"rank\":3,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]\"}" },
            .{ .verb = "join", .body = "{\"n\":5,\"group\":\"T4\",\"size\":4,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]\"}" },
            .{ .verb = "tp4", .body = "{\"n\":5,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]\"}" },
        } },
    };
    for (sides) |side| for ([_]bool{ false, true }) |formed| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.draining, .none);
        try t.expectEqual(@as(u16, 200), r.post(side.verb, side.body).status);
        if (formed) try t.expect(r.ctl.formed(5, 1));
        const state: []const u8 = if (formed) "formed" else "forming";
        for (side.again, 0..) |a, i| {
            errdefer std.debug.print("{s} repeat {d} while {s}\n", .{ side.verb, i, state });
            const res = r.post(a.verb, a.body);
            try t.expectEqual(@as(u16, if (a.same) 200 else 409), res.status);
            try expectField(res.body, "reason", if (a.same) "" else "conflict");
            try expectField(res.body, "state", state);
            try expectField(res.body, "n", "5");
            try t.expect(try routerAccepts(res.body));
        }
        try t.expectEqualStrings(side.tag, r.trace());
        try t.expectEqual(WALL + 1900, r.spec.?.deadline_epoch_ms);
    };

    // The other verb with nothing else to tell it apart is still another request.
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    try t.expectEqual(@as(u16, 200), r.ctl.command(.form, .{ .n = 5 }).status);
    const other = r.ctl.command(.join, .{ .n = 5 });
    try t.expectEqual(@as(u16, 409), other.status);
    try t.expectEqualStrings("conflict", other.reason);
    try t.expectEqual(@as(u16, 200), r.ctl.command(.form, .{ .n = 5 }).status);
    try t.expectEqualStrings("F", r.trace());
}

const Row = struct {
    from: im.State,
    role: im.Role = .leader,
    verb: []const u8,
    n: u64,
    status: u16,
    reason: []const u8 = "",
    to: im.State,
};

const table = [_]Row{
    // drain
    .{ .from = .idle, .verb = "drain", .n = 5, .status = 200, .to = .draining },
    .{ .from = .released, .verb = "drain", .n = 6, .status = 200, .to = .draining },
    .{ .from = .aborted, .verb = "drain", .n = 6, .status = 200, .to = .draining },
    .{ .from = .aborted, .verb = "drain", .n = 5, .status = 409, .reason = "state", .to = .aborted },
    .{ .from = .released, .verb = "drain", .n = 5, .status = 409, .reason = "state", .to = .released },
    .{ .from = .draining, .verb = "drain", .n = 5, .status = 200, .to = .draining },
    .{ .from = .draining, .verb = "drain", .n = 6, .status = 409, .reason = "state", .to = .draining },
    .{ .from = .forming, .verb = "drain", .n = 5, .status = 409, .reason = "state", .to = .forming },
    .{ .from = .forming, .verb = "drain", .n = 6, .status = 409, .reason = "state", .to = .forming },
    .{ .from = .formed, .verb = "drain", .n = 6, .status = 409, .reason = "state", .to = .formed },
    // form (leader) and join (follower): only a draining box at the same n
    .{ .from = .draining, .verb = "form", .n = 5, .status = 200, .to = .forming },
    .{ .from = .draining, .verb = "tp4", .n = 5, .status = 200, .to = .forming },
    .{ .from = .draining, .verb = "join", .n = 5, .status = 200, .to = .forming },
    .{ .from = .draining, .verb = "join", .n = 6, .status = 409, .reason = "state", .to = .draining },
    .{ .from = .idle, .verb = "form", .n = 1, .status = 409, .reason = "state", .to = .idle },
    .{ .from = .idle, .verb = "join", .n = 1, .status = 409, .reason = "state", .to = .idle },
    .{ .from = .forming, .verb = "tp4", .n = 5, .status = 200, .to = .forming },
    .{ .from = .forming, .verb = "join", .n = 5, .status = 409, .reason = "conflict", .to = .forming },
    .{ .from = .forming, .verb = "tp4", .n = 6, .status = 409, .reason = "state", .to = .forming },
    .{ .from = .formed, .verb = "tp4", .n = 5, .status = 200, .to = .formed },
    .{ .from = .formed, .verb = "join", .n = 5, .status = 409, .reason = "conflict", .to = .formed },
    .{ .from = .formed, .verb = "tp4", .n = 6, .status = 409, .reason = "state", .to = .formed },
    .{ .from = .released, .verb = "form", .n = 5, .status = 409, .reason = "state", .to = .released },
    .{ .from = .released, .verb = "join", .n = 5, .status = 409, .reason = "state", .to = .released },
    .{ .from = .aborted, .verb = "form", .n = 5, .status = 409, .reason = "state", .to = .aborted },
    .{ .from = .aborted, .verb = "join", .n = 5, .status = 409, .reason = "state", .to = .aborted },
    // tp1
    .{ .from = .formed, .verb = "tp1", .n = 5, .status = 200, .to = .released },
    .{ .from = .formed, .role = .follower, .verb = "tp1", .n = 5, .status = 200, .to = .released },
    .{ .from = .released, .verb = "tp1", .n = 5, .status = 200, .to = .released },
    .{ .from = .aborted, .verb = "tp1", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .formed, .verb = "tp1", .n = 6, .status = 409, .reason = "state", .to = .formed },
    .{ .from = .idle, .verb = "tp1", .n = 1, .status = 409, .reason = "state", .to = .idle },
    .{ .from = .draining, .verb = "tp1", .n = 5, .status = 409, .reason = "state", .to = .draining },
    .{ .from = .forming, .verb = "tp1", .n = 5, .status = 409, .reason = "state", .to = .forming },
    // abort
    .{ .from = .draining, .verb = "abort", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .draining, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
    .{ .from = .forming, .verb = "abort", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .forming, .role = .follower, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
    .{ .from = .formed, .verb = "abort", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .formed, .role = .follower, .verb = "abort", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .formed, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
    .{ .from = .released, .verb = "abort", .n = 5, .status = 200, .to = .released },
    .{ .from = .aborted, .verb = "abort", .n = 5, .status = 200, .to = .aborted },
    .{ .from = .idle, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
    .{ .from = .released, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
    .{ .from = .aborted, .verb = "abort", .n = 7, .status = 200, .to = .aborted },
};

test "the attempt table: every command in every resting and moving state" {
    for (table, 0..) |row, i| {
        errdefer std.debug.print("row {d}: {s} {s} {d}\n", .{ i, @tagName(row.from), row.verb, row.n });
        var r: Rig = .{};
        r.wire();
        try r.reach(row.from, row.role);
        var body_buf: [32]u8 = undefined;
        const body = try std.fmt.bufPrint(&body_buf, "{{\"n\":{d}}}", .{row.n});
        const res = r.post(row.verb, body);
        try t.expectEqual(row.status, res.status);
        try expectField(res.body, "reason", row.reason);
        try expectField(res.body, "ok", if (row.status == 200) "true" else "false");
        try expectField(res.body, "state", @tagName(row.to));
        try t.expect(try routerAccepts(res.body));
    }
}

test "every report along a full up and down cycle is one the router accepts, with n never above high water" {
    var r: Rig = .{};
    r.wire();
    const steps = [_]struct { verb: []const u8, body: []const u8 }{
        .{ .verb = "abort", .body = "{\"n\":3}" },
        .{ .verb = "drain", .body = "{\"n\":4}" },
        .{ .verb = "form", .body = "{\"n\":4,\"group\":\"P34\",\"size\":2}" },
        .{ .verb = "abort", .body = "{\"n\":9}" },
        .{ .verb = "drain", .body = "{\"n\":10}" },
        .{ .verb = "join", .body = "{\"n\":10,\"group\":\"T4\",\"size\":4,\"rank\":2}" },
    };
    for (steps) |s| {
        const res = r.post(s.verb, s.body);
        try t.expectEqual(@as(u16, 200), res.status);
        try t.expect(try routerAccepts(res.body));
        try t.expect(try routerAccepts(r.mode().body));
    }
    try t.expect(r.ctl.formed(10, 3));
    try t.expect(try routerAccepts(r.mode().body));
    try t.expectEqual(@as(u16, 200), r.post("tp1", "{\"n\":10}").status);
    try t.expect(try routerAccepts(r.mode().body));
}

test "F19: one box alternates pair leader and four-box follower through TP1, each with its exact shape" {
    var r: Rig = .{};
    r.wire();
    const p34 = "{\"n\":1,\"group\":\"P34\",\"size\":2,\"rank\":0,\"coordinator\":\"10.254.34.3:11444\",\"ibv_devices\":[[null,\"rdma_en5\"],[\"rdma_en5\",null]]}";
    const t4 = "{\"n\":2,\"group\":\"T4\",\"size\":4,\"rank\":2,\"coordinator\":\"10.254.13.1:11440\",\"ibv_devices\":\"[[null,\\\"rdma_en2\\\"],[\\\"rdma_en2\\\",null]]\"}";
    for (0..3) |round| {
        const base: u64 = @intCast(round * 2);
        var buf: [256]u8 = undefined;
        var drain_buf: [32]u8 = undefined;

        const n_pair = base + 1;
        try t.expectEqual(@as(u16, 200), r.post("drain", try std.fmt.bufPrint(&drain_buf, "{{\"n\":{d}}}", .{n_pair})).status);
        const pair_body = try std.mem.replaceOwned(u8, t.allocator, p34, "\"n\":1", try std.fmt.bufPrint(&buf, "\"n\":{d}", .{n_pair}));
        defer t.allocator.free(pair_body);
        try t.expectEqual(@as(u16, 200), r.post("form", pair_body).status);
        try t.expectEqual(@as(?u8, 0), r.spec.?.rank);
        try t.expectEqual(@as(u8, 2), r.spec.?.size);
        try t.expectEqualStrings("10.254.34.3:11444", r.spec.?.coordinator.?);
        try t.expect(r.ctl.formed(n_pair, 1));
        try expectField(r.mode().body, "mode", "tp2");
        try expectField(r.mode().body, "group", "P34");
        try expectField(r.mode().body, "role", "leader");
        try t.expectEqual(@as(u16, 200), r.post("tp1", try std.fmt.bufPrint(&drain_buf, "{{\"n\":{d}}}", .{n_pair})).status);
        try expectField(r.mode().body, "mode", "tp1");

        const n_four = base + 2;
        try t.expectEqual(@as(u16, 200), r.post("drain", try std.fmt.bufPrint(&drain_buf, "{{\"n\":{d}}}", .{n_four})).status);
        const four_body = try std.mem.replaceOwned(u8, t.allocator, t4, "\"n\":2", try std.fmt.bufPrint(&buf, "\"n\":{d}", .{n_four}));
        defer t.allocator.free(four_body);
        try t.expectEqual(@as(u16, 200), r.post("join", four_body).status);
        try t.expectEqual(@as(?u8, 2), r.spec.?.rank);
        try t.expectEqual(@as(u8, 4), r.spec.?.size);
        try t.expectEqualStrings("10.254.13.1:11440", r.spec.?.coordinator.?);
        try t.expectEqualStrings("[[null,\"rdma_en2\"],[\"rdma_en2\",null]]", r.spec.?.ibv_devices.?);
        try t.expect(r.ctl.formed(n_four, 3));
        try expectField(r.mode().body, "mode", "tp4");
        try expectField(r.mode().body, "group", "T4");
        try expectField(r.mode().body, "role", "follower");
        try t.expect(r.ctl.released(n_four));
        try expectField(r.mode().body, "mode", "tp1");
        try expectField(r.mode().body, "size", "1");
    }
    try t.expectEqualStrings("F1JF1JF1J", r.trace());
}

test "a held request with no progress shows as stalled_ms, and past the limit as unhealthy" {
    var r: Rig = .{};
    r.wire();
    r.progress_sum = 100;
    try expectField(r.mode().body, "progress", "100");
    try expectField(r.mode().body, "stalled_ms", "0");
    try t.expect(r.ctl.enter());
    _ = r.mode();
    advance(1500);
    try expectField(r.mode().body, "stalled_ms", "1500");
    try t.expectEqual(im.Health.ok, r.ctl.health());
    r.progress_sum = 101;
    try expectField(r.mode().body, "stalled_ms", "0");
    advance(im.stall_limit_ms);
    try t.expectEqual(im.Health.stalled, r.ctl.health());
    r.ctl.leave();
    try expectField(r.mode().body, "stalled_ms", "0");
    try t.expectEqual(im.Health.ok, r.ctl.health());
}

test "leave without a matching enter never drives the count below zero" {
    var r: Rig = .{};
    r.wire();
    r.ctl.leave();
    try expectField(r.mode().body, "in_flight", "0");
    try t.expect(r.ctl.enter());
    try expectField(r.mode().body, "in_flight", "1");
}

test "race: once drain reports drained no request is inside, and none gets in until the box is at rest" {
    var r: Rig = .{};
    r.wire();
    const Load = struct {
        stop: std.atomic.Value(bool) = .init(false),
        inside: std.atomic.Value(u32) = .init(0),
        admitted: std.atomic.Value(u64) = .init(0),

        fn run(self: *@This(), rig: *Rig) void {
            while (!self.stop.load(.acquire)) {
                if (!rig.ctl.enter()) {
                    std.Thread.yield() catch {};
                    continue;
                }
                _ = self.inside.fetchAdd(1, .acq_rel);
                _ = self.admitted.fetchAdd(1, .acq_rel);
                std.atomic.spinLoopHint();
                _ = self.inside.fetchSub(1, .acq_rel);
                rig.ctl.leave();
            }
        }
    };
    var load: Load = .{};
    var threads: [4]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, Load.run, .{ &load, &r });
    defer {
        load.stop.store(true, .release);
        for (threads) |th| th.join();
    }
    var before: u64 = 0;
    var n: u64 = 1;
    while (n <= 50) : (n += 1) {
        // Wait for at least one worker to enter while the box is at rest so drain genuinely
        // contends with active load threads instead of finishing before thread startup under load.
        var admitted_one = false;
        for (0..5000) |attempt| {
            if (load.admitted.load(.acquire) > before) {
                admitted_one = true;
                break;
            }
            if (attempt < 64) {
                std.Thread.yield() catch {};
            } else {
                sleepMs(1);
            }
        }
        if (!admitted_one) return error.LoadWorkerAdmissionTimeout;

        var body_buf: [48]u8 = undefined;
        const body = try std.fmt.bufPrint(&body_buf, "{{\"n\":{d},\"wait_ms\":1000}}", .{n});
        const res = r.post("drain", body);
        try t.expectEqual(@as(u16, 200), res.status);
        try expectField(res.body, "drained", "true");
        try t.expectEqual(@as(u32, 0), load.inside.load(.acquire));
        const settled = load.admitted.load(.acquire);
        try t.expectEqual(@as(u16, 200), r.post("form", try std.fmt.bufPrint(&body_buf, "{{\"n\":{d},\"size\":2}}", .{n})).status);
        try t.expectEqual(@as(u32, 0), load.inside.load(.acquire));
        try t.expectEqual(settled, load.admitted.load(.acquire));
        before = settled;
        try t.expectEqual(@as(u16, 200), r.post("abort", try std.fmt.bufPrint(&body_buf, "{{\"n\":{d}}}", .{n})).status);
    }
    try t.expect(load.admitted.load(.acquire) >= 50);
}

test "race: a formation that reports while an abort cancels it ends aborted exactly once" {
    for (0..200) |i| {
        var r: Rig = .{};
        r.wire();
        try r.reach(.forming, .leader);
        const Reporter = struct {
            fn run(rig: *Rig, odd: bool) void {
                if (odd) {
                    _ = rig.ctl.formed(5, 3);
                } else {
                    _ = rig.ctl.formationFailed(5, .deadline, 1);
                }
            }
        };
        const th = try std.Thread.spawn(.{}, Reporter.run, .{ &r, i % 2 == 1 });
        const res = r.post("abort", "{\"n\":5}");
        th.join();
        try t.expectEqual(@as(u16, 200), res.status);
        const end = r.mode();
        try expectField(end.body, "mode", "tp1");
        try expectField(end.body, "admitting", "true");
        try expectField(end.body, "quarantined", "false");
        try expectField(end.body, "state", "aborted");
        try t.expect(r.ctl.enter());
    }
}

test "a formation error maps to the failure tag the router reads" {
    try t.expectEqual(im.Failure.listener, im.Failure.ofFormError(error.JacclTcpBindFailed));
    try t.expectEqual(im.Failure.listener, im.Failure.ofFormError(error.JacclTcpListenFailed));
    try t.expectEqual(im.Failure.deadline, im.Failure.ofFormError(error.JacclCoordinatorTimeout));
    try t.expectEqual(im.Failure.cancelled, im.Failure.ofFormError(error.JacclCancelled));
    try t.expectEqual(im.Failure.teardown, im.Failure.ofFormError(error.TpTeardownFailed));
    try t.expectEqual(im.Failure.other, im.Failure.ofFormError(error.SushiTpConfigMismatch));
}

test "queued formation owns its listener and device strings and charges queue time to the deadline" {
    const Mode = @import("internal_mode.zig");
    var dir = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer dir.deinit();
    var coord = "localhost:3000".*;
    var devs = "rdma0".*;
    const req: Mode.FormSpec = .{ .n = 2, .group = .P34, .coordinator = &coord, .ibv_devices = &devs, .deadline_epoch_ms = 1050 };
    const copy = try req.clone(dir.allocator());
    @memset(&coord, 0);
    @memset(&devs, 0);
    try std.testing.expectEqualStrings("localhost:3000", copy.coordinator.?);
    try std.testing.expectEqualStrings("rdma0", copy.ibv_devices.?);
    try std.testing.expectEqual(Mode.Group.P34, copy.group.?);
    try std.testing.expectEqual(@as(i64, 20), try copy.remainingMs(1030));
    try expectError(error.JacclCoordinatorTimeout, copy.remainingMs(1050));
}

test "tp1 during active leader inference is refused 409 busy without tearing down the group" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.formed, .leader);
    try t.expect(r.ctl.enter());

    const busy_admitted = r.post("tp1", "{\"n\":5}");
    try t.expectEqual(@as(u16, 409), busy_admitted.status);
    try expectField(busy_admitted.body, "reason", "busy");
    try expectField(busy_admitted.body, "state", "formed");
    try expectField(busy_admitted.body, "mode", "tp4");
    try expectField(busy_admitted.body, "quarantined", "false");
    try t.expectEqualStrings("F", r.trace());

    r.ctl.leave();
    r.external_in_flight.store(1, .release);
    const busy_detached = r.post("tp1", "{\"n\":5}");
    try t.expectEqual(@as(u16, 409), busy_detached.status);
    try expectField(busy_detached.body, "reason", "busy");
    try expectField(busy_detached.body, "state", "formed");
    try t.expectEqualStrings("F", r.trace());

    r.external_in_flight.store(0, .release);
    const ok = r.post("tp1", "{\"n\":5}");
    try t.expectEqual(@as(u16, 200), ok.status);
    try expectField(ok.body, "state", "released");
    try expectField(ok.body, "mode", "tp1");
    try t.expectEqualStrings("F1", r.trace());
}

test "HTTP form/join reject ibv_devices filesystem paths and non-private coordinator addresses" {
    var r: Rig = .{};
    r.wire();
    try r.reach(.draining, .none);
    const bad_bodies = [_][]const u8{
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"/tmp/t4.json\"}",
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"/etc/passwd\"}",
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"/dev/stdin\"}",
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"\"}",
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"{}\"}",
        "{\"n\":5,\"size\":2,\"ibv_devices\":\"[not-json\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"0.0.0.0:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"255.255.255.255:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"224.0.0.1:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"8.8.8.8:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"1.1.1.1:443\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"172.15.0.1:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"172.32.0.1:11444\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"127.0.0.1:0\"}",
        "{\"n\":5,\"size\":2,\"coordinator\":\"localhost:11444\"}",
    };
    for (bad_bodies) |body| {
        try t.expectEqual(@as(u16, 400), r.post("form", body).status);
        try t.expectEqual(@as(u16, 400), r.post("join", body).status);
    }
    try t.expectEqualStrings("", r.trace());

    for ([_][]const u8{
        "127.0.0.1:11444",
        "10.254.34.3:11444",
        "172.16.0.1:11444",
        "192.168.1.5:11444",
        "169.254.1.2:11444",
    }) |coord| {
        try t.expect(im.validCoordinator(coord));
    }
}

test "repro: main API-key auth gate fails closed on duplicate credential headers and query params" {
    const http_head = @import("http_head.zig");
    const http_conn = @import("http_conn.zig");

    const dup_heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\nAuthorization: Bearer wrong\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\nAuthorization: Bearer s3cret\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-api-key: s3cret\r\nx-api-key: wrong\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nX-API-KEY: s3cret\r\nx-api-key: s3cret\r\n\r\n",
        "POST /v1beta/models/m:generateContent HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-goog-api-key: s3cret\r\nx-goog-api-key: wrong\r\n\r\n",
        "GET /metrics?api_key=s3cret&api_key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?api%5Fkey=wrong&api_key=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?key=s3cret&key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?api_key=s3cret&api_key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\n\r\n",
    };
    for (dup_heads) |h| {
        const parsed = try http_head.parse(h);
        const target = parsed.request_line.target;
        try t.expect(!http_conn.keyMatches("s3cret", h, target));
        try t.expect(!http_conn.keyMatchesParsed("s3cret", parsed, target));
        try t.expect(!http_conn.requestAuthorized("s3cret", "adm-key", true, true, false, false, h, target));
        try t.expect(!http_conn.requestAuthorizedParsed("s3cret", "adm-key", true, true, false, false, parsed, target));
    }

    const ok_heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-api-key: s3cret\r\n\r\n",
        "POST /v1beta/models/m:generateContent HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-goog-api-key: s3cret\r\n\r\n",
        "GET /metrics?api%5Fkey=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?key=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer wrong\r\nx-api-key: s3cret\r\n\r\n",
    };
    for (ok_heads) |h| {
        const parsed = try http_head.parse(h);
        const target = parsed.request_line.target;
        try t.expect(http_conn.keyMatches("s3cret", h, target));
        try t.expect(http_conn.keyMatchesParsed("s3cret", parsed, target));
        try t.expect(http_conn.requestAuthorized("s3cret", "adm-key", true, true, false, false, h, target));
        try t.expect(http_conn.requestAuthorizedParsed("s3cret", "adm-key", true, true, false, false, parsed, target));
    }
}
