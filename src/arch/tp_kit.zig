//! Shared cold-path Tensor Parallel lifecycle wrappers (`deinitWithTp`, `resetCacheWithTp`,
//! `warmupWithTp`) for all TP-capable model architectures.
//!
//! Centralizes the `tp.isLost()`, `tp.markShutdown()`, `tp.cancelForShutdown()`, and
//! `tp.setSuppressLead(true)` / restore invariants so every TP architecture follows the exact
//! same fault-safe shutdown, cache-reset, and warmup sequencing.
const std = @import("std");
const tp_types = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

/// Transport-injectable lifecycle wrapper namespace (used by top-level helpers and host unit tests).
pub fn WithTp(comptime TpMod: type) type {
    return struct {
        /// Cold-path model teardown:
        /// 1. When active leader, marks shutdown and broadcasts `.shutdown` (best-effort).
        /// 2. Cancels any in-flight RDMA wait for shutdown.
        /// 3. Runs `local_deinit(ctx)` to release arch + host resources while transport handle is calm.
        /// 4. Tears down the TP transport via `TpMod.deinit()`.
        pub fn deinitWithTp(ctx: anytype, comptime local_deinit: anytype) void {
            if (TpMod.on() and TpMod.isLead()) {
                TpMod.markShutdown();
                TpMod.lead(.shutdown, .{}, &.{}) catch {};
            }
            TpMod.cancelForShutdown();
            local_deinit(ctx);
            TpMod.deinit();
        }

        /// Cold-path cache reset:
        /// 1. Fails fast with `error.TpLost` when the TP link is lost.
        /// 2. When active unsuppressed leader, broadcasts `.reset_cache` and invokes optional `on_lead_reset`.
        /// 3. Runs `local_reset(ctx)`.
        pub fn resetCacheWithTp(ctx: anytype, comptime on_lead_reset: ?*const fn () void, comptime local_reset: anytype) !void {
            if (TpMod.isLost()) return error.TpLost;
            if (TpMod.on() and TpMod.isLead() and !TpMod.leadSuppressed()) {
                try TpMod.lead(.reset_cache, .{}, &.{});
                if (on_lead_reset) |hook| hook();
            }
            return local_reset(ctx);
        }

        /// Cold-path warmup:
        /// 1. Fails fast with `error.TpLost` when the TP link is lost.
        /// 2. Captures `was_suppressed` and `suppressed = TpMod.on()`, sets `setSuppressLead(true)`,
        ///    and unconditionally restores `was_suppressed` via `defer if (suppressed)` even if
        ///    `TpMod.on()` flips false mid-warmup due to a peer fault.
        /// 3. Runs `local_warmup(ctx)`.
        pub fn warmupWithTp(ctx: anytype, comptime local_warmup: anytype) !void {
            if (TpMod.isLost()) return error.TpLost;
            const was_suppressed = TpMod.leadSuppressed();
            const suppressed = TpMod.on();
            if (suppressed) TpMod.setSuppressLead(true);
            defer if (suppressed) TpMod.setSuppressLead(was_suppressed);
            return local_warmup(ctx);
        }
    };
}

const Default = WithTp(tp_types);

pub const deinitWithTp = Default.deinitWithTp;
pub const resetCacheWithTp = Default.resetCacheWithTp;
pub const warmupWithTp = Default.warmupWithTp;

test "tp_kit: deinitWithTp, resetCacheWithTp, and warmupWithTp enforce exact TP lifecycle sequencing" {
    const Event = enum {
        mark_shutdown,
        lead_shutdown,
        lead_reset,
        after_lead_reset,
        cancel_shutdown,
        local_deinit,
        tp_deinit,
        local_reset,
        suppress_on,
        suppress_restore,
        local_warmup,
    };

    const MockState = struct {
        var tp_on: bool = false;
        var tp_lead: bool = false;
        var tp_lost: bool = false;
        var tp_suppressed: bool = false;
        var fail_lead: bool = false;
        var drop_on_in_warmup: bool = false;
        var fail_warmup: bool = false;
        var log_buf: [16]Event = undefined;
        var log_len: usize = 0;

        fn reset() void {
            tp_on = false;
            tp_lead = false;
            tp_lost = false;
            tp_suppressed = false;
            fail_lead = false;
            drop_on_in_warmup = false;
            fail_warmup = false;
            log_len = 0;
        }

        fn push(ev: Event) void {
            log_buf[log_len] = ev;
            log_len += 1;
        }

        fn events() []const Event {
            return log_buf[0..log_len];
        }
    };

    const MockTp = struct {
        pub fn on() bool {
            return MockState.tp_on;
        }
        pub fn isLead() bool {
            return MockState.tp_lead;
        }
        pub fn isLost() bool {
            return MockState.tp_lost;
        }
        pub fn leadSuppressed() bool {
            return MockState.tp_suppressed;
        }
        pub fn setSuppressLead(v: bool) void {
            MockState.tp_suppressed = v;
            MockState.push(if (v) .suppress_on else .suppress_restore);
        }
        pub fn markShutdown() void {
            MockState.push(.mark_shutdown);
        }
        pub fn cancelForShutdown() void {
            MockState.push(.cancel_shutdown);
        }
        pub fn deinit() void {
            MockState.push(.tp_deinit);
        }
        pub fn lead(op: tp_types.Op, _: tp_types.Header, _: []const u32) !void {
            if (MockState.fail_lead) return error.TpLost;
            switch (op) {
                .shutdown => MockState.push(.lead_shutdown),
                .reset_cache => MockState.push(.lead_reset),
                else => return error.Unexpected,
            }
        }
    };

    const Hooks = struct {
        fn localDeinit(_: void) void {
            MockState.push(.local_deinit);
        }
        fn afterLeadReset() void {
            MockState.push(.after_lead_reset);
        }
        fn localReset(_: void) !void {
            MockState.push(.local_reset);
        }
        fn localWarmup(_: void) !void {
            MockState.push(.local_warmup);
            if (MockState.drop_on_in_warmup) MockState.tp_on = false;
            if (MockState.fail_warmup) return error.TpLost;
        }
    };

    const Kit = WithTp(MockTp);

    // 1. Leader deinit broadcasts shutdown, cancels, runs local deinit, then tp.deinit.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    Kit.deinitWithTp({}, Hooks.localDeinit);
    try testing.expectEqualSlices(Event, &.{
        .mark_shutdown,
        .lead_shutdown,
        .cancel_shutdown,
        .local_deinit,
        .tp_deinit,
    }, MockState.events());

    // 2. Follower deinit skips shutdown broadcast but still cancels and tears down cleanly.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = false;
    Kit.deinitWithTp({}, Hooks.localDeinit);
    try testing.expectEqualSlices(Event, &.{
        .cancel_shutdown,
        .local_deinit,
        .tp_deinit,
    }, MockState.events());

    // 3. resetCacheWithTp rejects lost link before touching lead or local state.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    MockState.tp_lost = true;
    try expectError(error.TpLost, Kit.resetCacheWithTp({}, Hooks.afterLeadReset, Hooks.localReset));
    try testing.expectEqual(@as(usize, 0), MockState.events().len);

    // 4. Leader resetCache broadcasts .reset_cache, invokes post-lead hook, then runs local reset.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    try Kit.resetCacheWithTp({}, Hooks.afterLeadReset, Hooks.localReset);
    try testing.expectEqualSlices(Event, &.{
        .lead_reset,
        .after_lead_reset,
        .local_reset,
    }, MockState.events());

    // 5. Suppressed leader resetCache skips broadcast and post-lead hook, runs local reset.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    MockState.tp_suppressed = true;
    try Kit.resetCacheWithTp({}, Hooks.afterLeadReset, Hooks.localReset);
    try testing.expectEqualSlices(Event, &.{.local_reset}, MockState.events());

    // 6. warmupWithTp rejects lost link.
    MockState.reset();
    MockState.tp_lost = true;
    try expectError(error.TpLost, Kit.warmupWithTp({}, Hooks.localWarmup));
    try testing.expectEqual(@as(usize, 0), MockState.events().len);

    // 7. warmupWithTp restores suppress_lead even if tp.on() flips false and localWarmup fails mid-warmup.
    MockState.reset();
    MockState.tp_on = true;
    MockState.drop_on_in_warmup = true;
    MockState.fail_warmup = true;
    try expectError(error.TpLost, Kit.warmupWithTp({}, Hooks.localWarmup));
    try testing.expect(!MockState.tp_suppressed);
    try testing.expectEqualSlices(Event, &.{
        .suppress_on,
        .local_warmup,
        .suppress_restore,
    }, MockState.events());

    // 8. Nested warmupWithTp preserves pre-existing `tp_suppressed = true` on exit.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_suppressed = true;
    try Kit.warmupWithTp({}, Hooks.localWarmup);
    try testing.expect(MockState.tp_suppressed);
    try testing.expectEqualSlices(Event, &.{
        .suppress_on,
        .local_warmup,
        .suppress_on,
    }, MockState.events());

    // 9. Leader deinitWithTp still cancels, tears down locally, and calls tp.deinit when `.shutdown` lead fails.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    MockState.fail_lead = true;
    Kit.deinitWithTp({}, Hooks.localDeinit);
    try testing.expectEqualSlices(Event, &.{
        .mark_shutdown,
        .cancel_shutdown,
        .local_deinit,
        .tp_deinit,
    }, MockState.events());

    // 10. Leader resetCacheWithTp propagates lead failure and skips post-lead hook + local reset.
    MockState.reset();
    MockState.tp_on = true;
    MockState.tp_lead = true;
    MockState.fail_lead = true;
    try expectError(error.TpLost, Kit.resetCacheWithTp({}, Hooks.afterLeadReset, Hooks.localReset));
    try testing.expectEqual(@as(usize, 0), MockState.events().len);
}
