//! Shared RAII overlapped RDMA collective flights (`AsyncFlight`, `PendingFlight`) and
//! microbatch split helpers (`twoMicrobatchSplit`, `shouldTwoMicrobatch`) for TP dual-microbatch pipelines.
//!
//! Launches a non-blocking `sumBegin` / `allGatherBegin` inside an owned child scope so the
//! GPU can keep encoding the peer microbatch while TB5 RDMA runs on the SPSC worker thread,
//! then transfers the reduced tensor into the destination scope on `land()` and guarantees
//! leak-free teardown on `deinit()`.
const std = @import("std");
const tensor_types = @import("../tensor/types.zig");
const tp_types = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const Array = tensor_types.Array;

/// Default minimum prefill row count for 2-microbatch GPU||RDMA ping-pong (`len_a, len_b >= 128`).
pub const default_two_microbatch_min_rows: usize = 256;

/// Nearest-32 balanced microbatch split for 2-microbatch TP prefill (`total_rows >= 256`).
/// Keeping `|len_a - len_b| <= 32` keeps both halves `>= 128` for `total_rows >= 256`, lands both
/// microbatches in the same 1/16-octave pool size classes, and avoids an extra 128-row `tgnax`
/// pad tile on the tail microbatch (e.g. `4598 -> 2304 + 2294`).
pub fn twoMicrobatchSplit(total_rows: usize) usize {
    return ((total_rows / 2) + 16) & ~@as(usize, 31);
}

/// Returns true when `total_rows` meets `min_rows` (`min_rows == 0` disables) and
/// `twoMicrobatchSplit(total_rows)` produces two non-empty halves.
pub fn shouldTwoMicrobatch(total_rows: usize, min_rows: usize) bool {
    if (min_rows == 0 or total_rows < min_rows) return false;
    const split = twoMicrobatchSplit(total_rows);
    return split > 0 and split < total_rows;
}

/// Overlapped async TP collective flight bound to `tp_types`.
pub fn AsyncFlight(comptime ScopeT: type) type {
    return AsyncFlightWith(ScopeT, tp_types);
}

/// Transport-injectable overlapped async TP collective flight (used by `AsyncFlight` and host tests).
pub fn AsyncFlightWith(comptime ScopeT: type, comptime TpMod: type) type {
    return struct {
        const Self = @This();
        pub const Handle = TpMod.AsyncSum;

        scope: ScopeT,
        handle: Handle = .{},
        live: bool = false,
        open: bool = true,

        fn retainInto(sc: *ScopeT, x: Array) !Array {
            if (comptime @hasDecl(ScopeT, "share")) {
                const share_params = @typeInfo(@TypeOf(ScopeT.share)).@"fn".param_types;
                if (comptime share_params.len == 2) {
                    return try sc.share(x);
                }
                if (comptime share_params.len == 1 and @hasDecl(ScopeT, "own")) {
                    return try sc.own(try ScopeT.share(x));
                }
            }
            @compileError("AsyncFlight(" ++ @typeName(ScopeT) ++ "): ScopeT must define method `share(*ScopeT, Array)` or static `share(Array)` + `own(*ScopeT, Array)`");
        }

        /// Starts an overlapped `allSum` on `x` inside `scope` (taking ownership of `scope`).
        pub fn startSum(scope: ScopeT, x: Array) !Self {
            var f: Self = .{ .scope = scope };
            errdefer f.scope.deinit();
            const kept = try retainInto(&f.scope, x);
            f.handle = try TpMod.sumBegin(&f.scope, kept);
            f.live = true;
            return f;
        }

        /// Starts an overlapped `allGather` on `x` inside `scope` (taking ownership of `scope`).
        pub fn startAllGather(scope: ScopeT, x: Array) !Self {
            var f: Self = .{ .scope = scope };
            errdefer f.scope.deinit();
            const kept = try retainInto(&f.scope, x);
            f.handle = try TpMod.allGatherBegin(&f.scope, kept);
            f.live = true;
            return f;
        }

        /// Awaits completion of the in-flight collective, transfers the result into `dst`,
        /// and releases the flight's owned child scope.
        pub fn land(self: *Self, dst: *ScopeT) !Array {
            const raw = try TpMod.sumAwait(&self.scope, &self.handle);
            self.live = false;
            const kept = try retainInto(dst, raw);
            self.scope.deinit();
            self.open = false;
            return kept;
        }

        /// Idempotent RAII teardown: cancels/releases any un-landed `AsyncSum` handle and child scope.
        pub fn deinit(self: *Self) void {
            if (self.live) self.handle.deinit();
            self.live = false;
            if (self.open) {
                self.scope.deinit();
                self.open = false;
            }
        }
    };
}

fn hasZeroArgDeinit(comptime T: type) bool {
    switch (@typeInfo(T)) {
        .@"struct", .@"union", .@"enum", .@"opaque" => {},
        else => return false,
    }
    if (!@hasDecl(T, "deinit")) return false;
    const fn_info = @typeInfo(@TypeOf(T.deinit));
    return fn_info == .@"fn" and fn_info.@"fn".param_types.len == 1;
}

/// Overlapped async TP collective flight paired with caller-owned `Meta` (bound to `tp_types`).
pub fn PendingFlight(comptime ScopeT: type, comptime Meta: type) type {
    return PendingFlightWith(ScopeT, tp_types, Meta);
}

/// Transport-injectable `PendingFlight` pairing `AsyncFlightWith(ScopeT, TpMod)` with `Meta`.
///
/// If `Meta` declares a single-argument `pub fn deinit(*Meta) void` (or `pub fn deinit(Meta) void`),
/// `PendingFlightWith` automatically releases `meta` on `start` failure and on un-landed `deinit()`.
/// On `land()`, `flight` is cleared before returning `.{ .arr, .meta }` so ownership of `meta`
/// transfers cleanly to the caller and any subsequent `defer p.deinit()` is a safe no-op.
pub fn PendingFlightWith(comptime ScopeT: type, comptime TpMod: type, comptime Meta: type) type {
    const Flight = AsyncFlightWith(ScopeT, TpMod);
    return struct {
        const Self = @This();
        pub const InnerFlight = Flight;
        pub const Landed = struct {
            arr: Array,
            meta: Meta,
        };

        flight: ?Flight = null,
        meta: Meta = undefined,

        fn deinitMeta(m: *Meta) void {
            if (comptime hasZeroArgDeinit(Meta)) {
                m.deinit();
            }
        }

        /// Adopts an already-launched `AsyncFlight` with caller metadata (taking ownership of both).
        pub fn fromFlight(flight: Flight, meta: Meta) Self {
            return .{ .flight = flight, .meta = meta };
        }

        /// Starts an overlapped `allSum` on `arr` inside `scope`, taking ownership of `scope` and `meta`.
        /// On failure, cleans up `scope` and invokes `meta.deinit()` if `Meta` defines one.
        pub fn start(scope: ScopeT, arr: Array, meta: Meta) !Self {
            var owned_meta = meta;
            errdefer deinitMeta(&owned_meta);
            const f = try Flight.startSum(scope, arr);
            return .{ .flight = f, .meta = owned_meta };
        }

        /// Starts an overlapped `allGather` on `arr` inside `scope`, taking ownership of `scope` and `meta`.
        /// On failure, cleans up `scope` and invokes `meta.deinit()` if `Meta` defines one.
        pub fn startAllGather(scope: ScopeT, arr: Array, meta: Meta) !Self {
            var owned_meta = meta;
            errdefer deinitMeta(&owned_meta);
            const f = try Flight.startAllGather(scope, arr);
            return .{ .flight = f, .meta = owned_meta };
        }

        pub fn isActive(self: *const Self) bool {
            return self.flight != null;
        }

        /// Awaits the in-flight collective into `dst`, clears `self.flight`, and returns
        /// `.{ .arr, .meta }` (transferring `meta` ownership to the caller).
        /// On error, `self.flight` remains active so `defer self.deinit()` releases both flight and `meta`.
        pub fn land(self: *Self, dst: *ScopeT) !Landed {
            const f = &(self.flight orelse return error.TpInvalidHandle);
            const arr = try f.land(dst);
            self.flight = null;
            return .{ .arr = arr, .meta = self.meta };
        }

        /// Idempotent RAII teardown: cancels/releases any un-landed flight and cleans up `meta` once.
        pub fn deinit(self: *Self) void {
            if (self.flight) |*f| {
                f.deinit();
                self.flight = null;
                deinitMeta(&self.meta);
            }
        }
    };
}

test "flight: AsyncFlightWith handles startSum, startAllGather, land, error cleanup, and double-deinit" {
    const t = std.testing;

    const MockState = struct {
        var scope_deinits: usize = 0;
        var handle_deinits: usize = 0;
        var sum_begins: usize = 0;
        var gather_begins: usize = 0;
        var awaits: usize = 0;
        var fail_begin: bool = false;
        var fail_await: bool = false;

        fn reset() void {
            scope_deinits = 0;
            handle_deinits = 0;
            sum_begins = 0;
            gather_begins = 0;
            awaits = 0;
            fail_begin = false;
            fail_await = false;
        }
    };

    const MockScope = struct {
        id: usize = 0,
        pub fn share(x: Array) !Array {
            return x;
        }
        pub fn own(_: *@This(), x: Array) !Array {
            return x;
        }
        pub fn deinit(_: *@This()) void {
            MockState.scope_deinits += 1;
        }
    };

    const MockTp = struct {
        pub const AsyncSum = struct {
            active: bool = false,
            pub fn deinit(self: *@This()) void {
                if (!self.active) return;
                self.active = false;
                MockState.handle_deinits += 1;
            }
        };
        pub fn sumBegin(_: *MockScope, _: Array) !AsyncSum {
            if (MockState.fail_begin) return error.TpLost;
            MockState.sum_begins += 1;
            return .{ .active = true };
        }
        pub fn allGatherBegin(_: *MockScope, _: Array) !AsyncSum {
            if (MockState.fail_begin) return error.TpLost;
            MockState.gather_begins += 1;
            return .{ .active = true };
        }
        pub fn sumAwait(_: *MockScope, h: *AsyncSum) !Array {
            if (MockState.fail_await) return error.TpLost;
            h.active = false;
            MockState.awaits += 1;
            return .{};
        }
    };

    const Flight = AsyncFlightWith(MockScope, MockTp);

    // 1. Normal startSum + land + double deinit.
    MockState.reset();
    {
        var f = try Flight.startSum(.{ .id = 1 }, .{});
        defer f.deinit();
        var dst: MockScope = .{ .id = 2 };
        _ = try f.land(&dst);
        f.deinit();
    }
    try t.expectEqual(@as(usize, 1), MockState.sum_begins);
    try t.expectEqual(@as(usize, 1), MockState.awaits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 0), MockState.handle_deinits);

    // 2. Un-landed startAllGather aborts handle + scope on deinit.
    MockState.reset();
    {
        var f = try Flight.startAllGather(.{ .id = 3 }, .{});
        defer f.deinit();
    }
    try t.expectEqual(@as(usize, 1), MockState.gather_begins);
    try t.expectEqual(@as(usize, 1), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);

    // 3. Failed sumBegin cleans up scope immediately.
    MockState.reset();
    MockState.fail_begin = true;
    try expectError(error.TpLost, Flight.startSum(.{ .id = 4 }, .{}));
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);

    // 4. Failed sumAwait cleans up handle + scope on defer deinit.
    MockState.reset();
    MockState.fail_await = true;
    {
        var f = try Flight.startSum(.{ .id = 5 }, .{});
        defer f.deinit();
        var dst: MockScope = .{ .id = 6 };
        try expectError(error.TpLost, f.land(&dst));
    }
    try t.expectEqual(@as(usize, 1), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);

    // 5. Method-style `sc.share(x)` scope (matching `dsv41_scope.Scope`) retains via `share`, never bare `keep`.
    const MethodState = struct {
        var shares: usize = 0;
        var deinits: usize = 0;
    };
    const MethodScope = struct {
        pub fn share(_: *@This(), x: Array) !Array {
            MethodState.shares += 1;
            return x;
        }
        pub fn deinit(_: *@This()) void {
            MethodState.deinits += 1;
        }
    };
    const MethodTp = struct {
        pub const AsyncSum = struct {
            active: bool = false,
            pub fn deinit(self: *@This()) void {
                self.active = false;
            }
        };
        pub fn sumBegin(_: *MethodScope, _: Array) !AsyncSum {
            return .{ .active = true };
        }
        pub fn allGatherBegin(_: *MethodScope, _: Array) !AsyncSum {
            return .{ .active = true };
        }
        pub fn sumAwait(_: *MethodScope, h: *AsyncSum) !Array {
            h.active = false;
            return .{};
        }
    };
    const MethodFlight = AsyncFlightWith(MethodScope, MethodTp);
    {
        var mf = try MethodFlight.startSum(.{}, .{});
        defer mf.deinit();
        var dst: MethodScope = .{};
        _ = try mf.land(&dst);
    }
    try t.expectEqual(@as(usize, 2), MethodState.shares);
    try t.expectEqual(@as(usize, 1), MethodState.deinits);
}

test "flight: twoMicrobatchSplit and shouldTwoMicrobatch balance halves to nearest 32" {
    const t = std.testing;

    try t.expectEqual(@as(usize, 2304), twoMicrobatchSplit(4598));
    try t.expectEqual(@as(usize, 2304), twoMicrobatchSplit(4600));
    try t.expectEqual(@as(usize, 128), twoMicrobatchSplit(256));
    try t.expectEqual(@as(usize, 128), twoMicrobatchSplit(287));
    try t.expectEqual(@as(usize, 160), twoMicrobatchSplit(288));
    try t.expectEqual(@as(usize, 4096), twoMicrobatchSplit(8192));

    var rows: usize = 256;
    while (rows <= 512) : (rows += 1) {
        const a = twoMicrobatchSplit(rows);
        const b = rows - a;
        try t.expectEqual(@as(usize, 0), a % 32);
        try t.expect(a >= 128 and b >= 128);
        try t.expect(@abs(@as(i64, @intCast(a)) - @as(i64, @intCast(b))) <= 32);
    }
    for ([_]usize{ 1000, 2047, 4096, 4598, 4600, 8192, 16385 }) |r| {
        const a = twoMicrobatchSplit(r);
        const b = r - a;
        try t.expectEqual(@as(usize, 0), a % 32);
        try t.expect(a >= 128 and b >= 128);
        try t.expect(@abs(@as(i64, @intCast(a)) - @as(i64, @intCast(b))) <= 32);
    }

    try t.expect(!shouldTwoMicrobatch(0, default_two_microbatch_min_rows));
    try t.expect(!shouldTwoMicrobatch(255, default_two_microbatch_min_rows));
    try t.expect(shouldTwoMicrobatch(256, default_two_microbatch_min_rows));
    try t.expect(shouldTwoMicrobatch(4598, default_two_microbatch_min_rows));
    try t.expect(!shouldTwoMicrobatch(4598, 0));
    try t.expect(!shouldTwoMicrobatch(256, 0));
    try t.expect(shouldTwoMicrobatch(128, 128));
    try t.expect(!shouldTwoMicrobatch(127, 128));
    // Guard against degenerate splits when a caller supplies a tiny threshold.
    try t.expect(!shouldTwoMicrobatch(31, 1));
    try t.expect(!shouldTwoMicrobatch(32, 1));
    try t.expect(shouldTwoMicrobatch(33, 1));
}

test "flight: PendingFlightWith handles start, startAllGather, fromFlight, land, error cleanup, and double-deinit" {
    const t = std.testing;

    const MockState = struct {
        var scope_deinits: usize = 0;
        var handle_deinits: usize = 0;
        var meta_deinits: usize = 0;
        var sum_begins: usize = 0;
        var gather_begins: usize = 0;
        var awaits: usize = 0;
        var fail_begin: bool = false;
        var fail_await: bool = false;

        fn reset() void {
            scope_deinits = 0;
            handle_deinits = 0;
            meta_deinits = 0;
            sum_begins = 0;
            gather_begins = 0;
            awaits = 0;
            fail_begin = false;
            fail_await = false;
        }
    };

    const MockScope = struct {
        id: usize = 0,
        pub fn share(x: Array) !Array {
            return x;
        }
        pub fn own(_: *@This(), x: Array) !Array {
            return x;
        }
        pub fn deinit(_: *@This()) void {
            MockState.scope_deinits += 1;
        }
    };

    const MockTp = struct {
        pub const AsyncSum = struct {
            active: bool = false,
            pub fn deinit(self: *@This()) void {
                if (!self.active) return;
                self.active = false;
                MockState.handle_deinits += 1;
            }
        };
        pub fn sumBegin(_: *MockScope, _: Array) !AsyncSum {
            if (MockState.fail_begin) return error.TpLost;
            MockState.sum_begins += 1;
            return .{ .active = true };
        }
        pub fn allGatherBegin(_: *MockScope, _: Array) !AsyncSum {
            if (MockState.fail_begin) return error.TpLost;
            MockState.gather_begins += 1;
            return .{ .active = true };
        }
        pub fn sumAwait(_: *MockScope, h: *AsyncSum) !Array {
            if (MockState.fail_await) return error.TpLost;
            h.active = false;
            MockState.awaits += 1;
            return .{};
        }
    };

    const OwnedMeta = struct {
        tag: u32,
        live: bool = true,
        pub fn deinit(self: *@This()) void {
            if (!self.live) return;
            self.live = false;
            MockState.meta_deinits += 1;
        }
    };

    const Pending = PendingFlightWith(MockScope, MockTp, OwnedMeta);
    const Flight = AsyncFlightWith(MockScope, MockTp);

    // 1. Default-initialized slot is inactive; deinit is a safe no-op and land returns TpInvalidHandle.
    MockState.reset();
    {
        var p: Pending = .{};
        try t.expect(!p.isActive());
        var dst: MockScope = .{ .id = 0 };
        try expectError(error.TpInvalidHandle, p.land(&dst));
        p.deinit();
    }
    try t.expectEqual(@as(usize, 0), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 0), MockState.meta_deinits);

    // 2. Normal start + land transfers meta ownership and clears flight so defer deinit & double deinit are no-ops.
    MockState.reset();
    {
        var p = try Pending.start(.{ .id = 1 }, .{}, .{ .tag = 42 });
        defer p.deinit();
        try t.expect(p.isActive());
        var dst: MockScope = .{ .id = 2 };
        const landed = try p.land(&dst);
        try t.expect(!p.isActive());
        try t.expectEqual(@as(u32, 42), landed.meta.tag);
        // Second land fails cleanly.
        try expectError(error.TpInvalidHandle, p.land(&dst));
        // PendingFlight deinit must NOT touch landed.meta.
        p.deinit();
        try t.expectEqual(@as(usize, 0), MockState.meta_deinits);
        var meta = landed.meta;
        meta.deinit();
    }
    try t.expectEqual(@as(usize, 1), MockState.sum_begins);
    try t.expectEqual(@as(usize, 1), MockState.awaits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 0), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 3. Un-landed start cleans up flight handle, scope, and owned meta exactly once across repeated deinits.
    MockState.reset();
    {
        var p = try Pending.start(.{ .id = 3 }, .{}, .{ .tag = 7 });
        defer p.deinit();
        p.deinit();
        try t.expect(!p.isActive());
    }
    try t.expectEqual(@as(usize, 1), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 4. startAllGather + land works and preserves metadata.
    MockState.reset();
    {
        var p = try Pending.startAllGather(.{ .id = 4 }, .{}, .{ .tag = 99 });
        defer p.deinit();
        var dst: MockScope = .{ .id = 5 };
        const landed = try p.land(&dst);
        try t.expectEqual(@as(u32, 99), landed.meta.tag);
        var meta = landed.meta;
        meta.deinit();
    }
    try t.expectEqual(@as(usize, 1), MockState.gather_begins);
    try t.expectEqual(@as(usize, 1), MockState.awaits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 5. fromFlight adopts an existing AsyncFlight and cleans up both on un-landed deinit.
    MockState.reset();
    {
        const f = try Flight.startSum(.{ .id = 6 }, .{});
        var p = Pending.fromFlight(f, .{ .tag = 11 });
        defer p.deinit();
        try t.expect(p.isActive());
    }
    try t.expectEqual(@as(usize, 1), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 6. Failed start cleans up both scope and owned meta immediately.
    MockState.reset();
    MockState.fail_begin = true;
    try expectError(error.TpLost, Pending.start(.{ .id = 7 }, .{}, .{ .tag = 13 }));
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 7. Failed land leaves flight active so defer deinit cleans up handle, scope, and owned meta once.
    MockState.reset();
    MockState.fail_await = true;
    {
        var p = try Pending.start(.{ .id = 8 }, .{}, .{ .tag = 17 });
        defer p.deinit();
        var dst: MockScope = .{ .id = 9 };
        try expectError(error.TpLost, p.land(&dst));
        try t.expect(p.isActive());
    }
    try t.expectEqual(@as(usize, 1), MockState.handle_deinits);
    try t.expectEqual(@as(usize, 1), MockState.scope_deinits);
    try t.expectEqual(@as(usize, 1), MockState.meta_deinits);

    // 8. Plain POD and non-container Meta types (struct without deinit, u32, void) compile and work.
    MockState.reset();
    const PodMeta = struct { layer: usize };
    {
        var p_pod = try PendingFlightWith(MockScope, MockTp, PodMeta).start(.{}, .{}, .{ .layer = 5 });
        defer p_pod.deinit();
        var dst: MockScope = .{};
        const landed = try p_pod.land(&dst);
        try t.expectEqual(@as(usize, 5), landed.meta.layer);
    }
    {
        var p_int = try PendingFlightWith(MockScope, MockTp, u32).start(.{}, .{}, 123);
        defer p_int.deinit();
        var dst: MockScope = .{};
        const landed = try p_int.land(&dst);
        try t.expectEqual(@as(u32, 123), landed.meta);
    }
    {
        var p_void = try PendingFlightWith(MockScope, MockTp, void).start(.{}, .{}, {});
        defer p_void.deinit();
        var dst: MockScope = .{};
        _ = try p_void.land(&dst);
    }
    try t.expectEqual(@as(usize, 3), MockState.scope_deinits);
}
