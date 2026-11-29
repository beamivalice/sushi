//! The plan's surface (D97 everywhere): what forward code and engine choke points call.
//! Outside an execution every call here branches on `session.mode` and changes nothing. Pure: host tier.
const std = @import("std");
const trace = @import("plan_trace.zig");

pub const Site = u64;
pub const Recorder = trace.Recorder;
pub const Ref = trace.Ref;
pub const trace_mod = trace;
pub const region = @import("plan_region.zig");
pub const arena_host = @import("arena_host.zig");
pub const sample_arena = @import("sample_arena.zig");
pub const encode_media = @import("encode_media.zig");

pub const Error = error{ OutOfMemory, PlanNeedsLease, PlanEscape };

pub fn siteOf(comptime src: std.builtin.SourceLocation) Site {
    comptime {
        var h = std.hash.Wyhash.init(0);
        std.hash.autoHash(&h, src.line);
        std.hash.autoHash(&h, src.column);
        h.update(src.file);
        return h.final();
    }
}

pub const Mode = enum {
    /// No planned execution: pool allocation.
    off,
    /// A real execution on the pool, recorded for comparison against dry probes.
    real,
    /// Dry mode: no GPU work runs; each `choose` takes the driver's value and each `bound` its `max`.
    dry,
    /// A planned narrow execution (decode, verify, draft, joined, sample) on `core`'s first-fit arena region.
    narrow,
    /// A planned wide execution (prefill chunk, vision encode) on `core`'s first-fit arena region.
    wide,
};

pub const Session = struct {
    mode: Mode = .off,
    recorder: ?*Recorder = null,
    driver: ?*Driver = null,
};

/// The inference thread's session. The engine sets it when a recording or planned execution begins.
pub var session: Session = .{};

/// True while recording (dry or real).
pub fn recording() bool {
    return session.mode == .real or session.mode == .dry;
}

/// True under any planned mode (recording or arena region execution).
pub fn planned() bool {
    return session.mode != .off;
}

/// True while executing on `core`'s first-fit arena region (`.narrow` or `.wide`).
pub fn arenaActive() bool {
    return session.mode == .narrow or session.mode == .wide;
}

/// A structure branch that data decides: `real` during serving/wide/real-record, and the driver's value in dry probes.
pub fn choose(comptime src: std.builtin.SourceLocation, comptime T: type, real: T) T {
    if (session.mode != .dry) return real;
    const site = comptime siteOf(src);
    const driver = session.driver.?;
    return if (T == bool) driver.pick(site, 2) == 1 else (comptime std.enums.values(T))[driver.pick(site, std.enums.values(T).len)];
}

/// Upper bound hint for dry probes: returns `max` in dry mode and `real` everywhere else.
pub fn bound(real: usize, max: usize) usize {
    return if (session.mode == .dry) max else real;
}

/// Drives dry probe passes so every reachable `choose` value is explored.
pub const Driver = struct {
    gpa: std.mem.Allocator,
    sites: std.AutoArrayHashMapUnmanaged(Site, State) = .empty,
    /// Values pinned for the current pass.
    forced: std.AutoHashMapUnmanaged(Site, u32) = .empty,
    /// Choices taken in the current pass, in encounter order.
    trail: std.ArrayList(Choice) = .empty,
    failed: bool = false,

    pub const Choice = struct { site: Site, value: u32 };
    const State = struct {
        values: u32,
        tried: u64 = 0,
        context: []Choice,
    };

    pub fn deinit(d: *Driver) void {
        for (d.sites.values()) |s| d.gpa.free(s.context);
        d.sites.deinit(d.gpa);
        d.forced.deinit(d.gpa);
        d.trail.deinit(d.gpa);
        d.* = undefined;
    }

    /// Value taken at `site` in this pass, out of `values` (at most 64).
    pub fn pick(d: *Driver, site: Site, values: usize) u32 {
        std.debug.assert(values >= 1 and values <= 64);
        for (d.trail.items) |c| if (c.site == site) return c.value;
        const value = d.forced.get(site) orelse 0;
        const got = d.sites.getOrPut(d.gpa, site) catch return d.fail();
        if (!got.found_existing) {
            got.value_ptr.* = .{ .values = @intCast(values), .context = &.{} };
            got.value_ptr.context = d.gpa.dupe(Choice, d.trail.items) catch return d.fail();
        }
        got.value_ptr.tried |= @as(u64, 1) << @intCast(value);
        d.trail.append(d.gpa, .{ .site = site, .value = value }) catch return d.fail();
        return value;
    }

    fn fail(d: *Driver) u32 {
        d.failed = true;
        return 0;
    }

    /// Advances to the next unexplored arm, or returns false once all reachable arms ran.
    pub fn next(d: *Driver) error{OutOfMemory}!bool {
        if (d.failed) return error.OutOfMemory;
        d.trail.clearRetainingCapacity();
        d.forced.clearRetainingCapacity();
        for (d.sites.keys(), d.sites.values()) |site, state| {
            const untried = ~state.tried & (if (state.values == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(state.values)) - 1);
            if (untried == 0) continue;
            for (state.context) |c| try d.forced.put(d.gpa, c.site, c.value);
            try d.forced.put(d.gpa, site, @ctz(untried));
            return true;
        }
        return false;
    }
};

test "outside an execution choose and bound are identity" {
    const t = std.testing;
    const Route = enum { cache, pool_union, spill };
    try t.expectEqual(Mode.off, session.mode);
    try t.expect(!arenaActive());
    try t.expectEqual(Route.pool_union, choose(@src(), Route, .pool_union));
    try t.expectEqual(@as(usize, 900), bound(900, 16));
}

test "dry mode returns bound max while real and arena modes return real size" {
    const t = std.testing;
    session = .{ .mode = .dry };
    defer session = .{};
    try t.expectEqual(@as(usize, 48), bound(3, 48));
    session = .{ .mode = .narrow };
    try t.expect(arenaActive());
    try t.expectEqual(@as(usize, 3), bound(3, 48));
    try t.expectEqual(@as(usize, 49), bound(49, 48));
}

test "the driver explores every reachable arm across nested choices" {
    const t = std.testing;
    const A = enum { plain, routed };
    const B = enum { cache, pool_union, spill };
    var driver: Driver = .{ .gpa = t.allocator };
    defer driver.deinit();
    session = .{ .mode = .dry, .driver = &driver };
    defer session = .{};
    var seen: std.AutoHashMapUnmanaged([3]u8, void) = .empty;
    defer seen.deinit(t.allocator);
    var passes: usize = 0;
    while (true) {
        passes += 1;
        const a = choose(@src(), A, .plain);
        var b: u8 = 9;
        var c: u8 = 9;
        if (a == .routed) for (0..2) |_| {
            const route = choose(@src(), B, .cache);
            b = @intFromEnum(route);
            if (route == .spill) c = @intFromBool(choose(@src(), bool, false));
        };
        try seen.put(t.allocator, .{ @intFromEnum(a), b, c }, {});
        if (!try driver.next()) break;
    }
    for ([_][3]u8{ .{ 0, 9, 9 }, .{ 1, 0, 9 }, .{ 1, 1, 9 }, .{ 1, 2, 0 }, .{ 1, 2, 1 } }) |want| try t.expect(seen.contains(want));
    try t.expectEqual(@as(usize, 5), passes);
}

test "arena_host: WideGuard abort/error releases lease, beginNarrow releases lease, and mount/deinit manage refcounts cleanly" {
    const t = std.testing;
    const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
    var fake_tail: [std.heap.page_size_max * 2]u8 align(std.heap.page_size_max) = undefined;

    const MockPlan = struct {
        pub var session: Session = .{};
    };
    const MockCore = struct {
        pub var holders: u32 = 0;
        pub var tail_bound: bool = false;
        pub var tail_leased: bool = false;
        pub var last_layout: ?region.Layout = null;
        pub var fail_arena_for: bool = false;
        pub var fail_tail_null: bool = false;
        pub var fail_begin_wide: bool = false;
        pub var fail_end_wide: bool = false;
        pub var fail_begin_narrow: bool = false;
        pub var fail_end_narrow: bool = false;
        pub var abort_wide_calls: u32 = 0;
        pub var abort_narrow_calls: u32 = 0;
        pub var tail_slice: []align(std.heap.page_size_max) u8 = undefined;

        fn reset(buf: []align(std.heap.page_size_max) u8) void {
            holders = 0;
            tail_bound = false;
            tail_leased = false;
            last_layout = null;
            fail_arena_for = false;
            fail_tail_null = false;
            fail_begin_wide = false;
            fail_end_wide = false;
            fail_begin_narrow = false;
            fail_end_narrow = false;
            abort_wide_calls = 0;
            abort_narrow_calls = 0;
            tail_slice = buf;
            MockPlan.session = .{};
        }

        pub fn refusing(_: []const u8, e: anytype) @TypeOf(e) {
            return e;
        }
        pub fn arenaFor(l: region.Layout) !void {
            if (fail_arena_for) return error.OutOfMemory;
            if (tail_bound) return refusing("arena resized while tail bound", error.TensorUnsupported);
            holders += 1;
            last_layout = l;
        }
        pub fn arenaRelease() !void {
            if (holders == 0) return refusing("no arena held", error.TensorUnsupported);
            if (tail_bound) return refusing("arena released while tail bound", error.TensorUnsupported);
            if (tail_leased) return refusing("arena released while tail leased", error.TensorUnsupported);
            holders -= 1;
            if (holders == 0) last_layout = null;
        }
        pub fn arenaBindTail() ![]align(std.heap.page_size_max) u8 {
            if (tail_bound) return refusing("arena tail already bound", error.TensorUnsupported);
            if (fail_tail_null or last_layout == null or last_layout.?.keep == null)
                return refusing("arena has no mapped tail", error.TensorUnsupported);
            tail_bound = true;
            return tail_slice;
        }
        pub fn arenaUnbindTail() void {
            tail_bound = false;
        }
        pub fn arenaLeaseHeld() bool {
            return tail_leased;
        }
        pub fn beginWide() !void {
            if (MockPlan.session.mode != .off) return refusing("nested wide", error.TensorUnsupported);
            if (fail_begin_wide) return refusing("injected beginWide failure", error.TensorUnsupported);
            MockPlan.session = .{ .mode = .wide };
        }
        pub fn endWide() !void {
            MockPlan.session = .{};
            if (fail_end_wide) return error.PlanEscape;
        }
        pub fn abortWide() void {
            abort_wide_calls += 1;
            MockPlan.session = .{};
        }
        pub fn beginNarrow() !void {
            if (MockPlan.session.mode != .off) return refusing("nested narrow", error.TensorUnsupported);
            if (fail_begin_narrow) return refusing("injected beginNarrow failure", error.TensorUnsupported);
            MockPlan.session = .{ .mode = .narrow };
        }
        pub fn endNarrow() !void {
            MockPlan.session = .{};
            if (fail_end_narrow) return error.PlanEscape;
        }
        pub fn abortNarrow() void {
            abort_narrow_calls += 1;
            MockPlan.session = .{};
        }
    };
    const MockEngine = struct {
        plan: struct { resident: bool = false } = .{},
        borrow_from: u16 = 0,
        layers: [2]u8 = .{ 0, 0 },
        layer_bytes: u64 = 0,
        aliased_count: usize = 0,
        borrowed: bool = false,
        fail_install: bool = false,
        install_zero: bool = false,
        release_layers_calls: u32 = 0,

        pub fn aliasPlan(self: *const @This(), borrow_from: u16, budget: ?u64) struct { total_bytes: u64 } {
            if (borrow_from >= self.layers.len) return .{ .total_bytes = 0 };
            if (budget) |cap| if (self.layer_bytes > cap) return .{ .total_bytes = 0 };
            return .{ .total_bytes = self.layer_bytes };
        }
        pub fn installAliasedLayers(self: *@This(), _: u16, _: []align(std.heap.page_size_max) u8) !usize {
            if (self.fail_install) {
                self.aliased_count = 1; // simulate partial install before error
                return error.OutOfMemory;
            }
            if (self.install_zero) return 0;
            self.aliased_count = 1;
            return 1;
        }
        pub fn acquireAliasLease(self: *@This()) !void {
            if (MockCore.tail_leased) return;
            self.borrowed = true;
            MockCore.tail_leased = true;
        }
        pub fn releaseAliasLease(self: *@This()) !void {
            // Mirror real core.arenaReturnLease: must not be called while arena execution is still active!
            if (MockPlan.session.mode == .narrow or MockPlan.session.mode == .wide)
                return MockCore.refusing("lease returned inside execution", error.TensorUnsupported);
            MockCore.tail_leased = false;
            self.borrowed = false;
        }
        pub fn releaseAliasedLayers(self: *@This()) void {
            self.release_layers_calls += 1;
            MockCore.tail_leased = false;
            self.aliased_count = 0;
            self.borrowed = false;
        }
    };

    const TestHost = arena_host.Host(MockCore, MockPlan, MockEngine);
    MockCore.reset(&fake_tail);

    // 1. Serving gate: streamed allowed, resident skipped unless force_alias_for_test is set.
    var eng: MockEngine = .{ .layer_bytes = page };
    try t.expectEqual(@as(?*MockEngine, &eng), arena_host.aliasEngineForServingWith(MockEngine, &eng, false));
    eng.plan.resident = true;
    try t.expect(arena_host.aliasEngineForServingWith(MockEngine, &eng, false) == null);
    try t.expectEqual(@as(?*MockEngine, &eng), arena_host.aliasEngineForServingWith(MockEngine, &eng, true));
    eng.plan.resident = false;

    // 2. Mount rollback on installAliasedLayers failure: unaliases partial layers, unbinds tail, AND releases arena refcount.
    var host: TestHost = .{};
    eng.fail_install = true;
    try t.expectError(error.OutOfMemory, host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide));
    try t.expect(!host.has_arena);
    try t.expect(host.alias_engine == null);
    try t.expect(host.keep_g == null);
    try t.expect(!MockCore.tail_bound);
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    try t.expectEqual(@as(u32, 1), eng.release_layers_calls);
    try t.expectEqual(@as(usize, 0), eng.aliased_count);
    eng.fail_install = false;

    // 3. Mount rollback on arenaBindTail refusal: releases arena refcount cleanly.
    MockCore.fail_tail_null = true;
    try t.expectError(error.TensorUnsupported, host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide));
    try t.expect(!host.has_arena);
    try t.expect(!MockCore.tail_bound);
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    MockCore.fail_tail_null = false;

    // 4. Mount with installed == 0 unbinds tail and falls back cleanly to unaliased arena (no stranded Layout.keep).
    eng.install_zero = true;
    try host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide);
    try t.expect(host.has_arena);
    try t.expect(!host.aliased());
    try t.expect(!MockCore.tail_bound);
    try t.expect(host.keep_g == null);
    try t.expect(MockCore.last_layout.?.keep == null);
    try t.expectEqual(@as(u32, 1), MockCore.holders);
    eng.install_zero = false;

    // 5. Re-mount with aliased layers (deinits prior mount cleanly, holder stays 1, tail_bound == true).
    try host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide);
    try t.expect(host.has_arena);
    try t.expect(host.aliased());
    try t.expect(MockCore.tail_bound);
    try t.expectEqual(@as(u32, 1), MockCore.holders);

    // 5b. A second host cannot double-alias the bound tail, and leaves the first host's arena intact.
    var host2: TestHost = .{};
    try t.expectError(error.TensorUnsupported, host2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide));
    try t.expect(!host2.has_arena);
    try t.expect(!host2.aliased());
    try t.expect(MockCore.tail_bound);
    try t.expectEqual(@as(u32, 1), MockCore.holders);

    // 6. beginWide failure in Core unwinds the acquired alias lease.
    MockCore.fail_begin_wide = true;
    try t.expectError(error.TensorUnsupported, host.beginWide());
    try t.expect(!MockCore.tail_leased);
    try t.expect(!eng.borrowed);
    MockCore.fail_begin_wide = false;

    // 7. Mid-wide failure (WideGuard.deinit without finish) calls abortWide AND releases lease!
    {
        var w = try host.beginWide();
        defer w.deinit();
        try t.expect(MockCore.tail_leased);
        try t.expect(eng.borrowed);
        try t.expectEqual(Mode.wide, MockPlan.session.mode);
        // Simulate mid-wide failure by exiting scope without `w.finish()`.
    }
    try t.expectEqual(@as(u32, 1), MockCore.abort_wide_calls);
    try t.expectEqual(Mode.off, MockPlan.session.mode);
    try t.expect(!MockCore.tail_leased);
    try t.expect(!eng.borrowed);

    // 8. WideGuard.finish() error (PlanEscape) also releases the lease!
    MockCore.fail_end_wide = true;
    {
        var w = try host.beginWide();
        defer w.deinit();
        try t.expectError(error.PlanEscape, w.finish());
    }
    try t.expectEqual(@as(u32, 1), MockCore.abort_wide_calls); // did NOT double-abort
    try t.expect(!MockCore.tail_leased);
    try t.expect(!eng.borrowed);
    MockCore.fail_end_wide = false;

    // 9. Successful WideGuard.finish() keeps lease held; beginNarrow() releases it before entering narrow!
    {
        var w = try host.beginWide();
        defer w.deinit();
        try w.finish();
    }
    try t.expect(MockCore.tail_leased);
    try t.expect(eng.borrowed);
    {
        var n = try host.beginNarrow();
        defer n.deinit();
        try t.expect(!MockCore.tail_leased);
        try t.expect(!eng.borrowed);
        try t.expectEqual(Mode.narrow, MockPlan.session.mode);
        // Nested beginWide while narrow is active refuses without touching alias engine.
        try t.expectError(error.TensorUnsupported, host.beginWide());
        try t.expect(!MockCore.tail_leased);
        try t.expect(!eng.borrowed);
        // Abort narrow by leaving scope without finish().
    }
    try t.expectEqual(@as(u32, 1), MockCore.abort_narrow_calls);
    try t.expectEqual(Mode.off, MockPlan.session.mode);

    // 9b. NarrowGuard.finish() error (PlanEscape) disarms guard so defer deinit() does NOT double-abort.
    MockCore.fail_end_narrow = true;
    {
        var n = try host.beginNarrow();
        defer n.deinit();
        try t.expectError(error.PlanEscape, n.finish());
    }
    try t.expectEqual(@as(u32, 1), MockCore.abort_narrow_calls); // did NOT double-abort
    MockCore.fail_end_narrow = false;

    // 9c. beginNarrow() failure in Core still leaves a previously held tail lease cleanly released.
    {
        var w = try host.beginWide();
        defer w.deinit();
        try w.finish();
    }
    try t.expect(MockCore.tail_leased);
    MockCore.fail_begin_narrow = true;
    try t.expectError(error.TensorUnsupported, host.beginNarrow());
    try t.expect(!MockCore.tail_leased);
    try t.expect(!eng.borrowed);
    try t.expectEqual(Mode.off, MockPlan.session.mode);
    MockCore.fail_begin_narrow = false;

    // 9d. WideGuard.abort() followed by defer deinit() is idempotent (only one abortWide).
    {
        var w = try host.beginWide();
        defer w.deinit();
        w.abort();
        w.abort();
    }
    try t.expectEqual(@as(u32, 2), MockCore.abort_wide_calls);
    try t.expect(!MockCore.tail_leased);
    try t.expect(!eng.borrowed);

    // 10. deinit() unaliases and releases arena refcount (and is idempotent).
    host.deinit();
    try t.expect(!host.has_arena);
    try t.expect(!host.aliased());
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    host.deinit();
    try t.expectEqual(@as(u32, 0), MockCore.holders);
}
