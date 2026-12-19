//! The plan's surface (D97 everywhere): what forward code and engine choke points call.
//! Outside an execution every call here branches on `session.mode` and changes nothing. Pure: host tier.
const std = @import("std");
const trace = @import("plan_trace.zig");
const expectError = @import("../../test_expect.zig").expectError;

pub const Site = u64;
pub const Recorder = trace.Recorder;
pub const Ref = trace.Ref;
pub const trace_mod = trace;
pub const region = @import("plan_region.zig");
pub const probe = @import("probe_driver.zig");
pub const DryMakesGuard = probe.DryMakesGuard;
pub const DryStage = probe.DryStage;
pub const runDryPasses = probe.runDryPasses;
pub const dryWarmEligible = probe.dryWarmEligible;
pub const dryWarmEligibleNow = probe.dryWarmEligibleNow;
pub const arena_host = @import("arena_host.zig");
pub const dispatch = @import("dispatch.zig");
pub const cliffs = @import("cliffs.zig");
pub const fixed_ring = @import("fixed_ring.zig");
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

/// Decision for writing into a persistent fixed-ring owner slot (`fixed_ring.writeFixed` / `storeFixed` /
/// `step5_store.writeFixedAt`): while executing inside a transient D97 arena on a Cooler stream, a fixed ring
/// owner MUST neither allocate/reallocate onto the transient arena nor silently CoW a non-sole block onto it
/// (both would outlive `endNarrow`/`endWide`, trigger `error.PlanEscape`, and leave the slot permanently poisoned
/// with `store.escaped = true`).
pub const FixedWriteAction = enum {
    in_place,
    allocate,
    refuse_held,
    refuse_missing_in_arena,
};

pub fn fixedWriteAction(cooler_stream: bool, arena_active: bool, has_matching_buf: bool, is_sole: bool) FixedWriteAction {
    if (!has_matching_buf) {
        return if (cooler_stream and arena_active) .refuse_missing_in_arena else .allocate;
    }
    if (cooler_stream and arena_active and !is_sole) return .refuse_held;
    return .in_place;
}

/// Whether fixed-ring slot selection may pick an unallocated (`null`) slot to materialize on demand.
/// Never allowed while a transient D97 arena is active on a Cooler stream (even if the pool gate is open).
pub fn fixedRingAllowsNull(pool_open: bool, arena_active: bool, refuse_when_held: bool) bool {
    if (arena_active) return false;
    return pool_open or !refuse_when_held;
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
            b = @backingInt(route);
            if (route == .spill) c = @intFromBool(choose(@src(), bool, false));
        };
        try seen.put(t.allocator, .{ @backingInt(a), b, c }, {});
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
        pub const NarrowArena = struct {
            layout: region.Layout = .{},
            bytes: u64 = 0,
            alive: bool = false,
        };

        pub var holders: u32 = 0;
        pub var narrow_pool: [8]NarrowArena = @splat(.{});
        pub var narrow_live: u32 = 0;
        pub var narrow_total_bytes: u64 = 0;
        pub var wide_total_bytes: u64 = 0;
        pub var suspended: bool = false;
        pub var last_narrow_target: ?*NarrowArena = null;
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
            narrow_pool = @splat(.{});
            narrow_live = 0;
            narrow_total_bytes = 0;
            wide_total_bytes = 0;
            suspended = false;
            last_narrow_target = null;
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
        pub fn arenaLayout() ?region.Layout {
            return last_layout;
        }
        pub fn wideArenaTotal() u64 {
            return wide_total_bytes;
        }
        pub fn isSuspended() bool {
            return suspended;
        }
        pub fn narrowArenaBytes(na: *const NarrowArena) u64 {
            return na.bytes;
        }
        pub fn narrowArenaCreate(l: region.Layout) !*NarrowArena {
            const pg: u64 = @max(@import("../pool_class.zig").page_bytes, std.heap.pageSize());
            for (&narrow_pool) |*slot| {
                if (!slot.alive) {
                    const bytes = std.mem.alignForward(u64, @max(l.arenaBytes(), 1), pg);
                    slot.* = .{ .layout = l, .bytes = bytes, .alive = true };
                    narrow_live += 1;
                    narrow_total_bytes += bytes;
                    return slot;
                }
            }
            return error.OutOfMemory;
        }
        pub fn narrowArenaDestroy(na: *NarrowArena) !void {
            if (!na.alive) return refusing("narrow arena already destroyed", error.TensorUnsupported);
            na.alive = false;
            narrow_live -= 1;
            narrow_total_bytes -= na.bytes;
        }
        pub fn arenaFor(l: region.Layout) !void {
            const pg: u64 = @max(@import("../pool_class.zig").page_bytes, std.heap.pageSize());
            if (fail_arena_for) return error.OutOfMemory;
            if (last_layout) |cur| {
                if (l.alignment != cur.alignment or l.guard != cur.guard)
                    return refusing("arena layout mismatch", error.TensorUnsupported);
                if (l.keep != cur.keep) {
                    if (l.keep == null and cur.keep != null and l.g <= cur.g and l.h <= cur.h) {
                        holders += 1;
                        return;
                    }
                    return refusing("arena layout mismatch", error.TensorUnsupported);
                }
                if (l.g <= cur.g and l.h <= cur.h) {
                    holders += 1;
                    return;
                }
                if (tail_bound) return refusing("arena resized while tail bound", error.TensorUnsupported);
                var merged = l;
                merged.g = @max(l.g, cur.g);
                merged.h = @max(l.h, cur.h);
                holders += 1;
                last_layout = merged;
                wide_total_bytes = std.mem.alignForward(u64, @max(merged.arenaBytes(), 1), pg);
                return;
            }
            if (tail_bound) return refusing("arena resized while tail bound", error.TensorUnsupported);
            holders += 1;
            last_layout = l;
            wide_total_bytes = std.mem.alignForward(u64, @max(l.arenaBytes(), 1), pg);
        }
        pub fn arenaRelease() !void {
            if (holders == 0) return refusing("no arena held", error.TensorUnsupported);
            if (holders > 1) {
                holders -= 1;
                return;
            }
            if (tail_bound) return refusing("arena released while tail bound", error.TensorUnsupported);
            if (tail_leased) return refusing("arena released while tail leased", error.TensorUnsupported);
            holders -= 1;
            last_layout = null;
            wide_total_bytes = 0;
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
            if (!tail_leased) if (last_layout) |*l| {
                l.keep = null;
            };
        }
        pub fn wideAllocCheck(ask_bytes: u64) !void {
            if (MockPlan.session.mode != .wide) return refusing("wideAllocCheck outside wide", error.TensorUnsupported);
            const cur = last_layout orelse return refusing("no arena", error.TensorUnsupported);
            const cap = if (tail_leased) cur.g else (cur.keep orelse cur.g);
            if (ask_bytes > cap) {
                if (!tail_leased and cur.keep != null and ask_bytes <= cur.g) return error.PlanNeedsLease;
                return error.WideFull;
            }
        }
        pub fn arenaLeaseHeld() bool {
            return tail_leased;
        }
        pub fn beginWideBand(_: u64) !void {
            if (suspended) return refusing("wide while suspended", error.TensorUnsupported);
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
            if (suspended) return refusing("shared narrow while suspended", error.TensorUnsupported);
            if (MockPlan.session.mode != .off) return refusing("nested narrow", error.TensorUnsupported);
            if (fail_begin_narrow) return refusing("injected beginNarrow failure", error.TensorUnsupported);
            last_narrow_target = null;
            MockPlan.session = .{ .mode = .narrow };
        }
        pub fn beginNarrowOn(na: *NarrowArena) !void {
            if (MockPlan.session.mode != .off) return refusing("nested narrow", error.TensorUnsupported);
            if (fail_begin_narrow) return refusing("injected beginNarrow failure", error.TensorUnsupported);
            last_narrow_target = na;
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
        slabs_alive: bool = true,
        fail_install: bool = false,
        fail_unalias: bool = false,
        install_zero: bool = false,
        acquire_calls: u32 = 0,
        release_calls: u32 = 0,
        release_layers_calls: u32 = 0,
        unalias_to_owned_calls: u32 = 0,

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
            self.borrowed = false;
            self.slabs_alive = true;
            return 1;
        }
        pub fn acquireAliasLease(self: *@This()) !void {
            self.acquire_calls += 1;
            if (MockCore.tail_leased) return;
            self.borrowed = true;
            MockCore.tail_leased = true;
        }
        pub fn releaseAliasLease(self: *@This()) !void {
            self.release_calls += 1;
            // Mirror real core.arenaReturnLease: must not be called while arena execution is still active!
            if (MockPlan.session.mode == .narrow or MockPlan.session.mode == .wide)
                return MockCore.refusing("lease returned inside execution", error.TensorUnsupported);
            MockCore.tail_leased = false;
            self.borrowed = false;
        }
        /// Live co-resident unaliasing: returns lease, allocates owned pool slabs, restores warm layers (`borrowed = false`).
        pub fn unaliasToOwnedPools(self: *@This()) !void {
            if (self.fail_unalias) return error.OutOfMemory;
            self.unalias_to_owned_calls += 1;
            MockCore.tail_leased = false;
            self.aliased_count = 0;
            self.borrowed = false;
            self.slabs_alive = true;
        }
        /// Unload teardown only — matches real `expert_stream.zig:releaseAliasedLayers`: drops slabs and marks `borrowed = true`!
        pub fn releaseAliasedLayers(self: *@This()) void {
            self.release_layers_calls += 1;
            MockCore.tail_leased = false;
            if (self.aliased_count > 0) {
                self.slabs_alive = false;
                self.aliased_count = 0;
                self.borrowed = true;
            }
        }
        pub fn prepareDry(self: *const @This()) !void {
            if (self.borrowed or !self.slabs_alive) return error.ExpertDryBorrowed;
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

    // 2. Mount rollback on installAliasedLayers failure: unaliases partial layers, unbinds tail, destroys narrow arena, AND releases arena refcount.
    var host: TestHost = .{};
    eng.fail_install = true;
    try expectError(error.OutOfMemory, host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide));
    try t.expect(!host.has_arena);
    try t.expect(host.narrow_arena == null);
    try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
    try t.expectEqual(@as(u64, 0), MockCore.narrow_total_bytes);
    try t.expect(host.alias_engine == null);
    try t.expect(host.keep_g == null);
    try t.expect(!MockCore.tail_bound);
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    try t.expectEqual(@as(u32, 1), eng.release_layers_calls);
    try t.expectEqual(@as(usize, 0), eng.aliased_count);
    eng.fail_install = false;

    // 3. Mount rollback on arenaBindTail refusal: releases narrow arena and wide arena refcount cleanly.
    MockCore.fail_tail_null = true;
    try expectError(error.TensorUnsupported, host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide));
    try t.expect(!host.has_arena);
    try t.expect(host.narrow_arena == null);
    try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
    try t.expect(!MockCore.tail_bound);
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    MockCore.fail_tail_null = false;

    // 4. Mount with installed == 0 unbinds tail and falls back cleanly to unaliased arena (no stranded Layout.keep).
    eng.install_zero = true;
    try host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide);
    try t.expect(host.has_arena);
    try t.expect(host.narrow_arena != null);
    try t.expectEqual(@as(u32, 1), MockCore.narrow_live);
    try t.expect(!host.aliased());
    try t.expect(!MockCore.tail_bound);
    try t.expect(host.keep_g == null);
    try t.expect(MockCore.last_layout.?.keep == null);
    try t.expectEqual(@as(u32, 1), MockCore.holders);
    eng.install_zero = false;

    // 5. Re-mount with aliased layers (deinits prior mount cleanly, holder stays 1, narrow_live stays 1, tail_bound == true).
    try host.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng, .within_wide);
    try t.expect(host.has_arena);
    try t.expect(host.narrow_arena != null);
    try t.expectEqual(@as(u32, 1), MockCore.narrow_live);
    try t.expect(host.aliased());
    try t.expect(MockCore.tail_bound);
    try t.expectEqual(@as(u32, 1), MockCore.holders);

    // 5b. A second streamed host beside a tail-aliased wide arena falls back cleanly to unaliased sharing
    //     without disturbing the first host's bound tail or wide/narrow arenas.
    var eng2: MockEngine = .{ .layer_bytes = page };
    var host2: TestHost = .{};
    try host2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, &eng2, .within_wide);
    try t.expect(host2.has_arena);
    try t.expect(host2.narrow_arena != null);
    try t.expect(!host2.aliased());
    try t.expectEqual(@as(usize, 0), eng2.aliased_count);
    try t.expect(host.aliased());
    try t.expect(MockCore.tail_bound);
    try t.expectEqual(@as(u32, 2), MockCore.holders);
    try t.expectEqual(@as(u32, 2), MockCore.narrow_live);
    host2.deinit();
    try t.expect(host.aliased());
    try t.expect(MockCore.tail_bound);
    try t.expectEqual(@as(u32, 1), MockCore.holders);
    try t.expectEqual(@as(u32, 1), MockCore.narrow_live);

    // 6. beginWide failure in Core unwinds the acquired alias lease.
    MockCore.fail_begin_wide = true;
    try expectError(error.TensorUnsupported, host.beginWide());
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
        try expectError(error.PlanEscape, w.finish());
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
        try expectError(error.TensorUnsupported, host.beginWide());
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
        try expectError(error.PlanEscape, n.finish());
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
    try expectError(error.TensorUnsupported, host.beginNarrow());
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

    // 9e. While suspended, beginWide refuses without touching alias lease and beginNarrow targets narrow_arena without releasing tail lease.
    {
        var w = try host.beginWide();
        defer w.deinit();
        try w.finish();
    }
    try t.expect(MockCore.tail_leased);
    MockCore.suspended = true;
    try expectError(error.TensorUnsupported, host.beginWide());
    {
        var n = try host.beginNarrow();
        defer n.deinit();
        try t.expectEqual(host.narrow_arena, MockCore.last_narrow_target);
        try t.expect(MockCore.tail_leased);
        try n.finish();
    }
    MockCore.suspended = false;
    try host.releaseAliasLease();

    // 9f. beginWideBandWith(..., .unaliased): skips lease acquisition, enforces Layout.keep, and preserves symmetric errdefer.
    {
        const keep = std.mem.alignBackward(u64, MockCore.last_layout.?.keep.?, 256);
        const acq0 = eng.acquire_calls;
        const rel0 = eng.release_calls;

        // Unleased happy path, abort, and begin/end failures never touch the tail lease and fail with PlanNeedsLease past Layout.keep.
        {
            var w = try host.beginWideBandWith(region.wide_band_limit, .unaliased);
            defer w.deinit();
            try MockCore.wideAllocCheck(keep);
            try expectError(error.PlanNeedsLease, MockCore.wideAllocCheck(keep + 256));
            try w.finish();
        }
        {
            var w = try host.beginWideBandWith(region.wide_band_limit, .unaliased);
            defer w.deinit();
        }
        MockCore.fail_end_wide = true;
        {
            var w = try host.beginWideBandWith(region.wide_band_limit, .unaliased);
            defer w.deinit();
            try expectError(error.PlanEscape, w.finish());
        }
        MockCore.fail_end_wide = false;
        MockCore.fail_begin_wide = true;
        try expectError(error.TensorUnsupported, host.beginWideBandWith(region.wide_band_limit, .unaliased));
        MockCore.fail_begin_wide = false;
        try t.expectEqual(acq0, eng.acquire_calls);
        try t.expectEqual(rel0, eng.release_calls);
        try t.expect(!MockCore.tail_leased);

        // With a prior lease held, .unaliased keeps it across finish() and unwinds it on begin failure or abort.
        {
            var w0 = try host.beginWide();
            defer w0.deinit();
            try w0.finish();
        }
        const acq1 = eng.acquire_calls;
        const rel1 = eng.release_calls;
        {
            var w1 = try host.beginWideBandWith(region.wide_band_limit, .unaliased);
            defer w1.deinit();
            try w1.finish();
        }
        try t.expectEqual(acq1, eng.acquire_calls);
        try t.expectEqual(rel1, eng.release_calls);
        try t.expect(MockCore.tail_leased);
        MockCore.fail_begin_wide = true;
        try expectError(error.TensorUnsupported, host.beginWideBandWith(region.wide_band_limit, .unaliased));
        MockCore.fail_begin_wide = false;
        try t.expectEqual(rel1 + 1, eng.release_calls);
        try t.expect(!MockCore.tail_leased);

        {
            var w0 = try host.beginWide();
            defer w0.deinit();
            try w0.finish();
        }
        const rel2 = eng.release_calls;
        {
            var w2 = try host.beginWideBandWith(region.wide_band_limit, .unaliased);
            defer w2.deinit();
        }
        try t.expectEqual(rel2 + 1, eng.release_calls);
        try t.expect(!MockCore.tail_leased);
    }

    // 10. deinit() unaliases, destroys narrow arena, and releases wide arena refcount (and is idempotent).
    host.deinit();
    try t.expect(!host.has_arena);
    try t.expect(host.narrow_arena == null);
    try t.expect(!host.aliased());
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
    try t.expectEqual(@as(u64, 0), MockCore.narrow_total_bytes);
    try t.expectEqual(@as(u64, 0), MockCore.wide_total_bytes);
    host.deinit();
    try t.expectEqual(@as(u32, 0), MockCore.holders);

    // 11. Exact billedArenaBytes parity across solo mount, second mount covered by shared wide, and third mount growing wide.
    var m1: TestHost = .{};
    const m1_n: region.Need = .{ .scratch = 2 * page, .host = page };
    const m1_w: region.Need = .{ .scratch = 8 * page, .host = 2 * page };
    const m1_billed_before = m1.billedArenaBytes(m1_n, m1_w, 256, 0);
    const total0 = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
    try m1.mount(m1_n, m1_w, 256, 0, null, .within_wide);
    const total1 = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
    try t.expectEqual(m1_billed_before, total1 - total0);
    try t.expectEqual(m1_billed_before, m1.billedArenaBytes(m1_n, m1_w, 256, 0));

    var m2: TestHost = .{};
    const m2_n: region.Need = .{ .scratch = page, .host = page };
    const m2_w: region.Need = .{ .scratch = 4 * page, .host = page }; // fits inside m1's shared wide arena -> 0 wide delta!
    const m2_billed_before = m2.billedArenaBytes(m2_n, m2_w, 256, 0);
    try m2.mount(m2_n, m2_w, 256, 0, null, .within_wide);
    const total2 = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
    try t.expectEqual(m2_billed_before, total2 - total1);
    try t.expectEqual(m2.narrowBytes(), m2_billed_before);
    try t.expectEqual(m2_billed_before, m2.billedArenaBytes(m2_n, m2_w, 256, 0));

    var m3: TestHost = .{};
    const m3_n: region.Need = .{ .scratch = 3 * page, .host = page };
    const m3_w: region.Need = .{ .scratch = 16 * page, .host = 2 * page }; // grows shared wide arena!
    const m3_billed_before = m3.billedArenaBytes(m3_n, m3_w, 256, 0);
    try m3.mount(m3_n, m3_w, 256, 0, null, .within_wide);
    const total3 = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
    try t.expectEqual(m3_billed_before, total3 - total2);
    try t.expect(m3_billed_before > m3.narrowBytes());
    try t.expectEqual(m3_billed_before, m3.billedArenaBytes(m3_n, m3_w, 256, 0));

    // Unloading m2 returns ONLY m2's narrow arena bytes while shared wide arena & m1/m3 narrow arenas remain intact.
    const m2_nb = m2.narrowBytes();
    const wide_before_m2_deinit = MockCore.wide_total_bytes;
    m2.deinit();
    try t.expectEqual(wide_before_m2_deinit, MockCore.wide_total_bytes);
    try t.expectEqual(total3 - m2_nb, MockCore.wide_total_bytes + MockCore.narrow_total_bytes);
    try t.expectEqual(@as(u32, 2), MockCore.holders);
    try t.expectEqual(@as(u32, 2), MockCore.narrow_live);

    m3.deinit();
    m1.deinit();
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
    try t.expectEqual(@as(u64, 0), MockCore.wide_total_bytes);
    try t.expectEqual(@as(u64, 0), MockCore.narrow_total_bytes);

    // 12. Co-resident tail-alias sharing:
    //     (a) Unaliased peer mounting beside tail-aliased owner shares its wide arena and guards its tail lease on beginWide.
    //     (b) Tail-alias candidate mounting beside an existing unaliased wide arena skips tail aliasing cleanly.
    var owner: TestHost = .{};
    try owner.mount(.{ .scratch = page, .host = page }, .{ .scratch = 8 * page, .host = 2 * page }, 256, 0, &eng, .within_wide);
    try t.expect(owner.aliased());
    var peer: TestHost = .{};
    try peer.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, null, .within_wide);
    try t.expect(!peer.aliased());
    {
        var w = try peer.beginWide();
        defer w.deinit();
        try t.expect(MockCore.tail_leased);
        try w.finish();
    }
    try t.expect(MockCore.tail_leased);
    {
        var n = try peer.beginNarrow();
        defer n.deinit();
        try t.expect(!MockCore.tail_leased);
        try n.finish();
    }
    peer.deinit();
    owner.deinit();

    var unaliased_first: TestHost = .{};
    try unaliased_first.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, null, .within_wide);
    var streamed_second: TestHost = .{};
    try streamed_second.mount(.{ .scratch = page, .host = page }, .{ .scratch = 8 * page, .host = page }, 256, 0, &eng, .within_wide);
    try t.expect(!streamed_second.aliased());
    streamed_second.deinit();
    unaliased_first.deinit();
    try t.expectEqual(@as(u32, 0), MockCore.holders);

    // 13. Unloading tail-aliased owner BEFORE unaliased peer clears Layout.keep so peer's beginWide() allocates
    //     past old keep without PlanNeedsLease AND a larger m3 resizes cleanly.
    var owner2: TestHost = .{};
    try owner2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 8 * page, .host = 2 * page }, 256, 0, &eng, .within_wide);
    try t.expect(owner2.aliased());
    const old_keep = MockCore.last_layout.?.keep.?;
    try t.expect(old_keep < MockCore.last_layout.?.g);

    var peer2: TestHost = .{};
    try peer2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 4 * page, .host = page }, 256, 0, null, .within_wide);
    try t.expect(!peer2.aliased());

    // Unload owner BEFORE peer.
    owner2.deinit();
    try t.expect(!MockCore.tail_bound);
    try t.expect(!MockCore.tail_leased);
    try t.expect(MockCore.last_layout.?.keep == null);
    try t.expectEqual(@as(u32, 1), MockCore.holders);

    // Peer's wide execution allocates past old_keep without PlanNeedsLease.
    {
        var w = try peer2.beginWide();
        defer w.deinit();
        try MockCore.wideAllocCheck(old_keep + page);
        try w.finish();
    }

    // Larger m3 mounts beside peer2 and resizes the wide arena cleanly with exact billedArenaBytes.
    var m3_after: TestHost = .{};
    const m3a_n: region.Need = .{ .scratch = page, .host = page };
    const m3a_w: region.Need = .{ .scratch = 16 * page, .host = 2 * page };
    const m3a_billed = m3_after.billedArenaBytes(m3a_n, m3a_w, 256, 0);
    const tot_before_m3a = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
    try m3_after.mount(m3a_n, m3a_w, 256, 0, null, .within_wide);
    try t.expectEqual(m3a_billed, (MockCore.wide_total_bytes + MockCore.narrow_total_bytes) - tot_before_m3a);
    try t.expectEqual(m3a_billed, m3_after.billedArenaBytes(m3a_n, m3a_w, 256, 0));
    try t.expect(MockCore.last_layout.?.keep == null);
    m3_after.deinit();
    peer2.deinit();
    try t.expectEqual(@as(u32, 0), MockCore.holders);

    // 14. Co-resident load needing larger `g` OR larger `h` beside an active tail-aliased owner cleanly unaliases
    //     the owner first, resizes the shared wide arena without TensorUnsupported, and preserves exact billing.
    for ([_]region.Need{
        .{ .scratch = 16 * page, .host = page }, // grows `g`
        .{ .scratch = 4 * page, .host = 4 * page }, // grows `h`
    }) |bigger_wide| {
        var tail_owner: TestHost = .{};
        try tail_owner.mount(.{ .scratch = page, .host = page }, .{ .scratch = 8 * page, .host = 2 * page }, 256, 0, &eng, .within_wide);
        try t.expect(tail_owner.aliased());
        try t.expect(MockCore.tail_bound);
        // Even if the owner currently holds the tail lease from a prior wide forward, growing cleanly unwinds it.
        {
            var w = try tail_owner.beginWide();
            defer w.deinit();
            try w.finish();
        }
        try t.expect(MockCore.tail_leased);

        const rel_before = eng.release_layers_calls;
        const unalias_before = eng.unalias_to_owned_calls;
        var grower: TestHost = .{};
        const g_n: region.Need = .{ .scratch = page, .host = page };
        const g_billed_before = grower.billedArenaBytes(g_n, bigger_wide, 256, 0);
        const tot_before = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;
        try grower.mount(g_n, bigger_wide, 256, 0, null, .within_wide);
        const tot_after = MockCore.wide_total_bytes + MockCore.narrow_total_bytes;

        try t.expectEqual(g_billed_before, tot_after - tot_before);
        try t.expectEqual(g_billed_before, grower.billedArenaBytes(g_n, bigger_wide, 256, 0));
        try t.expect(!tail_owner.aliased());
        try t.expect(!grower.aliased());
        try t.expect(!MockCore.tail_bound);
        try t.expect(!MockCore.tail_leased);
        try t.expect(MockCore.last_layout.?.keep == null);
        try t.expectEqual(@as(u32, 2), MockCore.holders);
        // Live co-resident grow MUST migrate via unaliasToOwnedPools (NOT teardown releaseAliasedLayers),
        // keeping Model 1's slabs alive and unborrowed so dry probes and serving continue cleanly.
        try t.expectEqual(unalias_before + 1, eng.unalias_to_owned_calls);
        try t.expectEqual(rel_before, eng.release_layers_calls);
        try t.expect(!eng.borrowed);
        try t.expect(eng.slabs_alive);
        try eng.prepareDry();

        // Both models can now run wide and narrow executions cleanly without touching any tail lease.
        {
            var w1 = try tail_owner.beginWide();
            defer w1.deinit();
            try MockCore.wideAllocCheck(MockCore.last_layout.?.g);
            try w1.finish();
        }
        {
            var w2 = try grower.beginWide();
            defer w2.deinit();
            try MockCore.wideAllocCheck(MockCore.last_layout.?.g);
            try w2.finish();
        }
        tail_owner.deinit();
        grower.deinit();
        try t.expectEqual(@as(u32, 0), MockCore.holders);
        try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
        try t.expectEqual(@as(u64, 0), MockCore.wide_total_bytes);
        try t.expectEqual(@as(u64, 0), MockCore.narrow_total_bytes);
    }

    // 15. N392-02 fault injection on co-resident wide grow:
    //     (a) `unaliasToOwnedPools` OOM leaves Model 1 cleanly aliased with `tail_bound = true` and rolls back Model 2.
    //     (b) `Core.arenaFor` OOM after `unaliasToOwnedPools` leaves Model 1 with healthy owned slabs (`borrowed = false`,
    //         `slabs_alive = true`, `prepareDry()` ok) and its intact unaliased wide arena (`keep == null`).
    {
        var eng1: MockEngine = .{ .layer_bytes = page };
        var model1: TestHost = .{};
        defer model1.deinit();
        try model1.mount(.{ .scratch = page, .host = page }, .{ .scratch = 8 * page, .host = 2 * page }, 256, 0, &eng1, .within_wide);
        try t.expect(model1.aliased());
        try t.expect(MockCore.tail_bound);
        try eng1.prepareDry();

        // (a) OOM in unaliasToOwnedPools: Model 1 stays aliased and bound; Model 2 rolls back narrow arena cleanly.
        eng1.fail_unalias = true;
        var model2: TestHost = .{};
        try expectError(error.OutOfMemory, model2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 16 * page, .host = 2 * page }, 256, 0, null, .within_wide));
        eng1.fail_unalias = false;
        try t.expect(!model2.has_arena);
        try t.expect(model2.narrow_arena == null);
        try t.expectEqual(@as(u32, 1), MockCore.narrow_live);
        try t.expectEqual(@as(u32, 1), MockCore.holders);
        try t.expect(model1.aliased());
        try t.expect(MockCore.tail_bound);
        try t.expect(!eng1.borrowed);
        try t.expect(eng1.slabs_alive);
        try eng1.prepareDry();

        // (b) OOM in Core.arenaFor after unaliasToOwnedPools: Model 1 has migrated to live owned pools (never destroyed!).
        MockCore.fail_arena_for = true;
        try expectError(error.OutOfMemory, model2.mount(.{ .scratch = page, .host = page }, .{ .scratch = 16 * page, .host = 2 * page }, 256, 0, null, .within_wide));
        MockCore.fail_arena_for = false;
        try t.expect(!model2.has_arena);
        try t.expect(model2.narrow_arena == null);
        try t.expectEqual(@as(u32, 1), MockCore.narrow_live);
        try t.expectEqual(@as(u32, 1), MockCore.holders);
        try t.expect(!model1.aliased());
        try t.expect(!MockCore.tail_bound);
        try t.expect(MockCore.last_layout.?.keep == null);
        try t.expect(!eng1.borrowed);
        try t.expect(eng1.slabs_alive);
        try eng1.prepareDry();
        {
            var n = try model1.beginNarrow();
            defer n.deinit();
            try n.finish();
        }
        {
            var w = try model1.beginWide();
            defer w.deinit();
            try MockCore.wideAllocCheck(MockCore.last_layout.?.g);
            try w.finish();
        }
    }
    try t.expectEqual(@as(u32, 0), MockCore.holders);
    try t.expectEqual(@as(u32, 0), MockCore.narrow_live);
    try t.expectEqual(@as(u64, 0), MockCore.wide_total_bytes);
    try t.expectEqual(@as(u64, 0), MockCore.narrow_total_bytes);
}

test "sample_arena.joinedSampleCap clamps to logits_rows, joined, sample_rows_max, max_rows_cap, and token_slots" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(0, 16, 16, 16));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(1, 16, 16, 16));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(16, -4, 16, 16));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(16, 0, 16, 16));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(16, 1, 16, 16));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(16, 16, 16, 0));
    try t.expectEqual(@as(usize, 0), sample_arena.joinedSampleCap(16, 16, 16, 1));

    try t.expectEqual(@as(usize, 8), sample_arena.joinedSampleCap(16, 8, 16, 16));
    try t.expectEqual(@as(usize, 8), sample_arena.joinedSampleCap(64, 8, 64, 16));
    try t.expectEqual(@as(usize, 16), sample_arena.joinedSampleCap(64, 16, 64, 16));

    try t.expectEqual(@as(usize, 4), sample_arena.joinedSampleCap(16, 8, 4, 16));
    try t.expectEqual(@as(usize, 5), sample_arena.joinedSampleCap(5, 8, 8, 16));
    try t.expectEqual(@as(usize, 8), sample_arena.joinedSampleCap(16, 8, 0, 16));
    try t.expectEqual(@as(usize, 8), sample_arena.joinedSampleCap(16, 8, 1, 16));

    try t.expectEqual(sample_arena.token_slots, sample_arena.joinedSampleCap(64, 64, 64, 64));
    try t.expectEqual(sample_arena.token_slots, sample_arena.joinedSampleCap(64, 64, 0, 64));
}

test "fixedWriteAction and fixedRingAllowsNull refuse held or missing fixed slots inside active arenas without blocking pool or MLX paths" {
    const t = std.testing;
    // Active Cooler arena: matching + sole writes in place; held refuses without CoW; missing/mismatched refuses without arena alloc.
    try t.expectEqual(FixedWriteAction.in_place, fixedWriteAction(true, true, true, true));
    try t.expectEqual(FixedWriteAction.refuse_held, fixedWriteAction(true, true, true, false));
    try t.expectEqual(FixedWriteAction.refuse_missing_in_arena, fixedWriteAction(true, true, false, true));
    try t.expectEqual(FixedWriteAction.refuse_missing_in_arena, fixedWriteAction(true, true, false, false));

    // Outside arena on Cooler stream (pool/dry/off) or on MLX stream: missing allocates, matching writes in place (CoW allowed off-arena).
    for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ false, false } }) |env| {
        try t.expectEqual(FixedWriteAction.allocate, fixedWriteAction(env[0], env[1], false, true));
        try t.expectEqual(FixedWriteAction.allocate, fixedWriteAction(env[0], env[1], false, false));
        try t.expectEqual(FixedWriteAction.in_place, fixedWriteAction(env[0], env[1], true, true));
        try t.expectEqual(FixedWriteAction.in_place, fixedWriteAction(env[0], env[1], true, false));
    }

    // Null-slot materialization is unconditionally forbidden under an active arena even when pool gate is open.
    try t.expect(!fixedRingAllowsNull(true, true, false));
    try t.expect(!fixedRingAllowsNull(true, true, true));
    try t.expect(!fixedRingAllowsNull(false, true, false));
    try t.expect(!fixedRingAllowsNull(false, true, true));
    // Off-arena preserves sealed-pool refusal when refuse_when_held=true and allows allocation when pool is open.
    try t.expect(fixedRingAllowsNull(true, false, true));
    try t.expect(fixedRingAllowsNull(true, false, false));
    try t.expect(fixedRingAllowsNull(false, false, false));
    try t.expect(!fixedRingAllowsNull(false, false, true));
}
