//! Shared Tensor Parallel lifecycle wrappers (`deinitWithTp`, `resetCacheWithTp`, `warmupWithTp`)
//! and prefill free-pool sizing (`poolKeepForPrefill`) for all TP-capable model architectures.
//!
//! Centralizes the `tp.isLost()`, `tp.markShutdown()`, `tp.cancelForShutdown()`, and
//! `tp.setSuppressLead(true)` / restore invariants so every TP architecture follows the exact
//! same fault-safe shutdown, cache-reset, and warmup sequencing, alongside parameterized
//! per-layer prefill free-pool keep-cap math with zero model lock-in.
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
                TpMod.leader.shutdown() catch {};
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
                try TpMod.leader.resetCache();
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

/// Per-architecture working-set inputs for `poolKeepForPrefill`.
/// Models pass only their own `row_bytes`, `extra_bytes`, and `max_keep` while sharing the
/// zero opt-out, 2-microbatch sizing, explicit-override floor, and `pool_limit / 3` clamp.
pub const PrefillPoolKeepParams = struct {
    /// Baseline keep cap (e.g. `api.engine.offledgerPoolKeepBytes()`). `0` explicitly opts out.
    base_keep: u64,
    /// Total rows in the prefill pass.
    total_rows: usize,
    /// Reusable per-row layer scratch bytes for a single microbatch.
    row_bytes: u64,
    /// Additional per-microbatch scratch bytes (e.g. DSA/MLA score buffers).
    extra_bytes: u64 = 0,
    /// Maximum auto-scaled keep cap in bytes (explicit `base_keep > max_keep` is never clamped down).
    max_keep: u64,
    /// True during 2-microbatch GPU||RDMA ping-pong prefill (doubles per-microbatch estimate).
    two_mb: bool = false,
    /// Optional live Metal pool limit (`core.poolLimit()`); clamps auto-scaling to `limit / 3`
    /// while never dropping below `base_keep`.
    pool_limit: ?u64 = null,
};

/// Returns the upper-half microbatch row count used by `poolKeepForPrefill` (`ceil(total_rows / 2)`
/// when `two_mb` is true, else `total_rows`).
pub fn prefillMicrobatchRows(total_rows: usize, two_mb: bool) u64 {
    return @intCast(if (two_mb) (total_rows / 2) + (total_rows & 1) else total_rows);
}

/// Computes the reusable per-layer free-pool cap for wide prefill (`trimFreeAbove`) so dead
/// one-shot size-class sprawl is evicted without thrashing active layer scratch.
///
/// Invariants:
/// - `base_keep == 0` strictly returns `0` (honors explicit `SUSHI_OFFLEDGER_POOL_KEEP_MB=0`).
/// - Scales by `mb_rows * row_bytes + extra_bytes`, doubled for `two_mb`.
/// - Never clamps an explicit `base_keep` down (`@max(base_keep, @min(est, max_keep))`).
/// - When `pool_limit` is set, caps auto-scaling at `@max(base_keep, limit / 3)`.
pub fn poolKeepForPrefill(params: PrefillPoolKeepParams) u64 {
    if (params.base_keep == 0) return 0;
    const mb_rows = prefillMicrobatchRows(params.total_rows, params.two_mb);
    const est_single = mb_rows *| params.row_bytes +| params.extra_bytes;
    const est = if (params.two_mb) est_single *| 2 else est_single;
    var keep = @max(params.base_keep, @min(est, params.max_keep));
    if (params.pool_limit) |limit| {
        keep = @min(keep, @max(params.base_keep, limit / 3));
    }
    return keep;
}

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
        pub const leader = struct {
            pub fn shutdown() !void {
                if (MockState.fail_lead) return error.TpLost;
                MockState.push(.lead_shutdown);
            }
            pub fn resetCache() !void {
                if (MockState.fail_lead) return error.TpLost;
                MockState.push(.lead_reset);
            }
        };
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

test "tp_kit: poolKeepForPrefill honors zero opt-out, two_mb scaling, explicit base_keep floor, and pool_limit / 3 clamp" {
    const base: u64 = 384 << 20;
    const max_single: u64 = 4096 << 20;
    const max_two: u64 = 6144 << 20;

    // 1. base_keep == 0 strictly opts out regardless of rows, extra_bytes, two_mb, or pool_limit.
    try testing.expectEqual(@as(u64, 0), poolKeepForPrefill(.{
        .base_keep = 0,
        .total_rows = 4598,
        .row_bytes = 1 << 20,
        .extra_bytes = 256 << 20,
        .max_keep = max_two,
        .two_mb = true,
        .pool_limit = 180 << 30,
    }));

    // 2. Narrow prefill stays at base_keep floor.
    try testing.expectEqual(base, poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = 64,
        .row_bytes = 512 << 10,
        .max_keep = max_single,
    }));

    // 3. Single-microbatch exact estimate (row_bytes * rows + extra_bytes).
    try testing.expectEqual(@as(u64, (1024 + 128) << 20), poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = 1024,
        .row_bytes = 1 << 20,
        .extra_bytes = 128 << 20,
        .max_keep = max_single,
    }));

    // 4. Two-microbatch uses ceil(total_rows / 2) and doubles (mb_rows * row_bytes + extra_bytes).
    try testing.expectEqual(@as(u64, 2300), prefillMicrobatchRows(4599, true));
    try testing.expectEqual(@as(u64, 2299), prefillMicrobatchRows(4598, true));
    try testing.expectEqual(@as(u64, 4599), prefillMicrobatchRows(4599, false));
    try testing.expectEqual(@as(u64, ((2300 * 1024) + (64 << 20)) * 2), poolKeepForPrefill(.{
        .base_keep = 1,
        .total_rows = 4599,
        .row_bytes = 1024,
        .extra_bytes = 64 << 20,
        .max_keep = max_two,
        .two_mb = true,
    }));

    // 5. Auto-scaling caps at max_keep.
    try testing.expectEqual(max_two, poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = 16384,
        .row_bytes = 1 << 20,
        .max_keep = max_two,
        .two_mb = true,
        .pool_limit = 180 << 30,
    }));

    // 6. Explicit base_keep > max_keep is NEVER clamped down, even with a tight pool_limit.
    const explicit_4g: u64 = 4096 << 20;
    try testing.expectEqual(explicit_4g, poolKeepForPrefill(.{
        .base_keep = explicit_4g,
        .total_rows = 2048,
        .row_bytes = 1 << 20,
        .max_keep = 2048 << 20,
        .pool_limit = 180 << 30,
    }));
    try testing.expectEqual(explicit_4g, poolKeepForPrefill(.{
        .base_keep = explicit_4g,
        .total_rows = 2048,
        .row_bytes = 1 << 20,
        .max_keep = 2048 << 20,
        .pool_limit = 900 << 20,
    }));

    // 7. Tight pool_limit clamps auto-scaling to limit / 3 (with base_keep floor).
    try testing.expectEqual(@as(u64, 512 << 20), poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = 4598,
        .row_bytes = 1 << 20,
        .max_keep = max_two,
        .two_mb = true,
        .pool_limit = 1536 << 20,
    }));
    try testing.expectEqual(base, poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = 4598,
        .row_bytes = 1 << 20,
        .max_keep = max_two,
        .two_mb = true,
        .pool_limit = 900 << 20,
    }));

    // 8. Saturating arithmetic handles extreme inputs without overflow.
    try testing.expectEqual(max_two, poolKeepForPrefill(.{
        .base_keep = base,
        .total_rows = std.math.maxInt(usize),
        .row_bytes = std.math.maxInt(u64),
        .extra_bytes = std.math.maxInt(u64),
        .max_keep = max_two,
        .two_mb = true,
        .pool_limit = null,
    }));
}
