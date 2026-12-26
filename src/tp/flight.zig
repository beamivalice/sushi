//! Shared RAII overlapped RDMA collective flight (`AsyncFlight`) for TP dual-microbatch pipelines.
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
