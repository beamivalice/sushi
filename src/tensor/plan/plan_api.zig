//! The plan's surface (D97 everywhere): what forward code and engine choke points call.
//! Outside an execution every call here branches on `session.mode` and changes nothing. Pure: host tier.
const std = @import("std");
const trace = @import("plan_trace.zig");
const shared_cell = @import("../../shared_cell.zig");
const split = @import("../../unit_split.zig");
const cooler_call = @import("../../cooler_call.zig");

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

/// The inference thread's session, shared across compile units (`cooler.o` owns storage).
pub const session_cell = shared_cell.SharedOwned(.cooler, Session, "plan_api_session", .{});

/// Process-wide shared wide-arena tail-alias borrower state (owned by `cooler.o` so host and
/// architecture units never pull `arena_host.zig` into `shared_all.zig`).
pub const SharedTailState = struct {
    owner: ?*anyopaque = null,
    host: ?*anyopaque = null,
};
pub const shared_tail_cell = shared_cell.SharedOwned(.cooler, SharedTailState, "arena_shared_tail", .{});

pub inline fn current() *Session {
    return session_cell.get();
}

/// True while recording (dry or real).
pub fn recording() bool {
    const m = session_cell.get().mode;
    return m == .real or m == .dry;
}

/// True under any planned mode (recording or arena region execution).
pub fn planned() bool {
    return session_cell.get().mode != .off;
}

/// True while executing on `core`'s first-fit arena region (`.narrow` or `.wide`).
pub fn arenaActive() bool {
    const m = session_cell.get().mode;
    return m == .narrow or m == .wide;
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
    const sess = session_cell.get();
    if (sess.mode != .dry) return real;
    const site = comptime siteOf(src);
    const driver = sess.driver.?;
    return if (T == bool) driver.pick(site, 2) == 1 else (comptime std.enums.values(T))[driver.pick(site, std.enums.values(T).len)];
}

/// Upper bound hint for dry probes: returns `max` in dry mode and `real` everywhere else.
pub fn bound(real: usize, max: usize) usize {
    return if (session_cell.get().mode == .dry) max else real;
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
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("plan_Driver_deinit", @TypeOf(deinit), .{d});
        for (d.sites.values()) |s| d.gpa.free(s.context);
        d.sites.deinit(d.gpa);
        d.forced.deinit(d.gpa);
        d.trail.deinit(d.gpa);
        d.* = undefined;
    }

    /// Value taken at `site` in this pass, out of `values` (at most 64).
    pub fn pick(d: *Driver, site: Site, values: usize) u32 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("plan_Driver_pick", @TypeOf(pick), .{ d, site, values });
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
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("plan_Driver_next", @TypeOf(next), .{d});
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
    try t.expectEqual(Mode.off, current().mode);
    try t.expect(!arenaActive());
    try t.expectEqual(Route.pool_union, choose(@src(), Route, .pool_union));
    try t.expectEqual(@as(usize, 900), bound(900, 16));
}

test "dry mode returns bound max while real and arena modes return real size" {
    const t = std.testing;
    current().* = .{ .mode = .dry };
    defer current().* = .{};
    try t.expectEqual(@as(usize, 48), bound(3, 48));
    current().* = .{ .mode = .narrow };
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
    current().* = .{ .mode = .dry, .driver = &driver };
    defer current().* = .{};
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
