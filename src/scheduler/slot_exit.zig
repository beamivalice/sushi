//! Acyclic leaf owning the explicit 3-stage slot exit pipeline for `Scheduler`:
//!   1. `commitOrSpill`  — close active prefill, idempotently commit prefix/thought-point
//!                         state to the hot/SSD prefix cache, and optionally flush pending
//!                         SSD prefix writes.
//!   2. `recordOutcome`  — settle outcome/spec-stats/arch-meter accounting while slot
//!                         telemetry and generator fields remain live.
//!   3. `recycleSlot`    — idempotently release pending logits, shared KV views,
//!                         prefix-cache checkout, native arch request state, and ledger
//!                         reservation, perform model-level cleanup, and transition
//!                         `exec_phase` to `.terminated`.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../slot_outcome.zig`, or architecture modules.
const std = @import("std");
const arch_handle = @import("../arch/handle.zig");
const mlx = @import("../mlx.zig");
const prefix_ops = @import("prefix_ops.zig");
const sched_policy = @import("../sched_policy.zig");
const slot_mod = @import("slot.zig");

pub const FinalizeMode = slot_mod.FinalizeMode;
pub const CommitHook = prefix_ops.CommitHook;
pub const CullTarget = prefix_ops.CullTarget;
pub const PrefixHooks = prefix_ops.PrefixHooks;
pub const PrefixHost = prefix_ops.PrefixHost;
pub const PrefixSlot = prefix_ops.PrefixSlot;

/// The end of a request's native state, the one sequence of every path that ends one: its prefix-cache checkout is
/// released (so an entry it held counts as parked and evictable), its state is freed or parked on the model, and its
/// reservation gives way to what the model now parks (`requestEnded`, or `syncParked` if a checkout/state moved without
/// a live ledger reservation). The bill reads the parked bytes after the state moved, never before. A no-op second call
/// on an already-ended slot changes no ledger line.
pub fn releaseRequestState(slot: *const PrefixSlot, why: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.legacy_gen.*) |*g| g.dropPending();
    slot.cache.releaseSharedViews();
    const released_checkout = if (slot.model.prefix_cache) |*hc| hc.releaseCheckoutMoved(@intFromPtr(slot.raw), why) else false;
    slot.restored_entry.* = 0;
    slot.restored_whole.* = false;
    const state_before = slot.requestResidentBytes();
    hooks.release_state(slot.raw);
    const state_after = slot.requestResidentBytes();
    const had_ledger = slot.hasLedger();
    hooks.request_ended(slot.raw);
    if (!had_ledger and (released_checkout or state_before != state_after)) hooks.sync_parked(slot.model);
}

/// Idempotently releases request/checkout/ledger state at most once per slot (`slot.state_released`), inside
/// the model's engine turn. Used directly by error/retry paths that do not hold a `Scheduler`.
pub fn releaseStateOnce(slot: *const PrefixSlot, reason: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.state_released.*) return;
    slot.state_released.* = true;
    releaseRequestState(slot, reason, hooks);
}

fn flushCancelledDisk(host_opt: ?PrefixHost, slot: *const PrefixSlot, hooks: *const PrefixHooks) void {
    if (slot.model.prefix_cache) |*hc| {
        if (slot.model.handle) |h| {
            const s = arch_handle.stream(h);
            const flushed = hc.disk_dirty;
            hc.flushPendingDisk(s);
            if (mlx.engine.isStream(s)) mlx.engine.trim();
            if (hc.hasDirtyEntries()) if (host_opt) |host| hooks.mark_live_unflushed(host.raw);
            if (flushed) hooks.sync_parked(slot.model);
        }
    }
    mlx.settleHandled("[disk-cache] a cancelled request's flush");
}

/// Stage 1 of the slot exit pipeline (`commitOrSpill`):
/// Closes any active prefill driver, idempotently commits prefix/thought-point state
/// (`slot.prefix_committed`, strictly before Stage 3 release), and optionally flushes
/// pending SSD prefix writes for cancelled cleanup paths.
pub fn commitOrSpill(
    host_opt: ?PrefixHost,
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    hooks: *const PrefixHooks,
    custom_commit: ?CommitHook,
) void {
    if (mode.close_prefill) {
        if (hooks.close_prefill) |close| close(slot.raw);
    }
    if (mode.commit and !slot.prefix_committed.*) {
        slot.prefix_committed.* = true;
        if (host_opt) |host| {
            if (custom_commit) |cb| {
                cb.invoke(host.raw, slot.raw);
            } else {
                prefix_ops.commitSlotIfApplicable(host, slot);
            }
        }
    }
    if (mode.flush_disk_on_commit) {
        flushCancelledDisk(host_opt, slot, hooks);
    }
}

/// Stage 2 of the slot exit pipeline (`recordOutcome`):
/// Records speculation statistics and arch meters while generator and slot telemetry
/// remain intact, strictly before Stage 3 tears down native request state.
pub fn recordOutcome(
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    hooks: *const PrefixHooks,
) void {
    if (mode.record_cancelled_spec) {
        if (slot.legacy_gen.*) |*g| {
            hooks.finish_spec(slot.raw, g);
            g.logArchMeters();
        }
    }
    if (mode.record_cleanup_spec) {
        hooks.finish_spec_at_cleanup(slot.raw);
    }
}

/// Stage 3 of the slot exit pipeline (`recycleSlot`):
/// Resets model tables (when cleaning up), idempotently releases native KV/SSM/spec/checkout/ledger
/// state (`slot.state_released`), closes model request bookkeeping and publishes reserved bytes,
/// and transitions `slot.exec_phase` to `.terminated`.
pub fn recycleSlot(
    host_opt: ?PrefixHost,
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    hooks: *const PrefixHooks,
) void {
    if (mode.cleanup_model_state) {
        if (slot.model.handle) |h| hooks.reset_tables(arch_handle.trunk(h));
    }
    if (mode.release and !slot.state_released.*) {
        slot.state_released.* = true;
        releaseRequestState(slot, mode.release_reason, hooks);
    }
    if (mode.cleanup_model_state) {
        if (slot.model.config) |c| hooks.close_request(c);
        if (host_opt) |host| hooks.publish_model_reserved(host.raw, slot.model);
    }
    if (mode.terminate_phase) {
        slot.enterTerminated();
    }
}

const ExitBridge = struct {
    host: ?PrefixHost,
    hooks: *const PrefixHooks,
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    custom_commit: ?CommitHook,

    fn closePrefill(raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        if (b.hooks.close_prefill) |f| f(b.slot.raw);
    }
    fn commit(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        const host = b.host orelse return;
        if (b.custom_commit) |cb| {
            cb.invoke(host.raw, b.slot.raw);
        } else {
            prefix_ops.commitSlotIfApplicable(host, b.slot);
        }
    }
    fn flushDisk(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        flushCancelledDisk(b.host, b.slot, b.hooks);
    }
    fn recordOutcomeCb(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        recordOutcome(b.slot, b.mode, b.hooks);
    }
    fn beforeRelease(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        if (b.slot.model.handle) |h| b.hooks.reset_tables(arch_handle.trunk(h));
    }
    fn release(raw: *anyopaque, why: []const u8) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        releaseRequestState(b.slot, why, b.hooks);
    }
    fn afterRelease(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        if (b.slot.model.config) |c| b.hooks.close_request(c);
        if (b.host) |host| b.hooks.publish_model_reserved(host.raw, b.slot.model);
    }
    fn enterTerminated(raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        b.slot.enterTerminated();
    }
};

/// Unified idempotent slot finalizer for paths without a `Scheduler` handle (e.g. `failPrefill`,
/// `releaseNativeState`): runs Stage 1 (`closePrefill`, no commit) and Stage 3 (`recycleSlot`:
/// release request/checkout/ledger state once and transition `exec_phase` to `.terminated`).
pub fn finalizeSlotWithoutCommitOnce(slot: *const PrefixSlot, reason: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    const mode: FinalizeMode = .{
        .close_prefill = true,
        .commit = false,
        .release = true,
        .release_reason = reason,
        .terminate_phase = true,
    };
    var bridge: ExitBridge = .{
        .host = null,
        .hooks = hooks,
        .slot = slot,
        .mode = mode,
        .custom_commit = null,
    };
    slot_mod.runFinalizeOnce(.{
        .slot = &bridge,
        .prefix_committed = slot.prefix_committed,
        .state_released = slot.state_released,
        .close_prefill = ExitBridge.closePrefill,
        .commit = null,
        .release = ExitBridge.release,
        .enter_terminated = ExitBridge.enterTerminated,
    }, mode);
}

/// Unified idempotent 3-stage slot exit pipeline for every termination path (`finishSlot`,
/// `postPrefillTerminalWith`, `cullDecodingWith`, `commitCancelledAtCleanup`, `cleanupSlot`).
/// Delegates to `slot.runFinalizeOnce`, enforcing strict `commitOrSpill -> recordOutcome -> recycleSlot`
/// ordering under the model's engine turn and latching `prefix_committed` and `state_released`
/// independently so each runs at most once.
pub fn finalizeSlotOnce(
    host: PrefixHost,
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    custom_commit: ?CommitHook,
) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var bridge: ExitBridge = .{
        .host = host,
        .hooks = host.hooks,
        .slot = slot,
        .mode = mode,
        .custom_commit = custom_commit,
    };
    slot_mod.runFinalizeOnce(.{
        .slot = &bridge,
        .prefix_committed = slot.prefix_committed,
        .state_released = slot.state_released,
        .close_prefill = ExitBridge.closePrefill,
        .commit = ExitBridge.commit,
        .flush_disk = ExitBridge.flushDisk,
        .record_outcome = ExitBridge.recordOutcomeCb,
        .before_release = ExitBridge.beforeRelease,
        .release = ExitBridge.release,
        .after_release = ExitBridge.afterRelease,
        .enter_terminated = ExitBridge.enterTerminated,
    }, mode);
}

/// A cancelled decode-phase slot commits at the cull when its state is not the slot's own, or is reset right after
/// (`sched.commitsAtCull`), or its model runs on the static ledger (so `static_bill.requestEnded` observes the
/// committed prefix-cache entry before releasing the slot's reservation).
pub fn commitsAtCull(slot: *const PrefixSlot, hooks: *const PrefixHooks) bool {
    if (!sched_policy.cancelOpen(slot.isCancelled(), slot.finished.*, slot.error_code.* != null)) return false;
    if (slot.model.config) |c| if (c.static_ledger != null) return true;
    return hooks.commits_at_cull(slot.raw);
}

/// A slot cancelled as its prefill ends joins neither `decoding` nor the cleanup queue until its connection completes
/// it: commit any open cancellation strictly before Stage 3 (`releaseRequestState`, which drops shared KV views and
/// checkouts) so a deferred `cleanupSlot` can never commit a post-release cache.
pub fn postPrefillTerminalWith(
    host: PrefixHost,
    slot: *const PrefixSlot,
    commit: CommitHook,
) bool {
    if (slot.state.* == .errored) return true;
    if (!slot.isCancelled()) return false;
    finalizeSlotOnce(
        host,
        slot,
        .{
            .commit = sched_policy.cancelOpen(slot.isCancelled(), slot.finished.*, slot.error_code.* != null),
            .release = true,
            .release_reason = "slot release",
        },
        commit,
    );
    return true;
}

fn exitDroppedSlot(host: PrefixHost, s: *const PrefixSlot, commit: CommitHook) void {
    const turn = arch_handle.turnFor(s.model.handle, s.model.config);
    defer turn.end();
    if (s.takeDeferredFinish()) |df| {
        if (df.error_name) |name| {
            s.markError(name);
            finalizeSlotOnce(host, s, .{ .commit = false, .release = true, .release_reason = "slot release" }, null);
            return;
        }
        if (s.error_code.* != null) {
            finalizeSlotOnce(host, s, .{ .commit = false, .release = true, .release_reason = "slot release" }, null);
            return;
        }
        if (!s.isCancelled()) {
            host.hooks.finish_slot(host.raw, s.raw, df.reason);
            return;
        }
    }
    finalizeSlotOnce(
        host,
        s,
        .{
            .commit = sched_policy.cancelOpen(s.isCancelled(), s.finished.*, s.error_code.* != null),
            .release = true,
            .release_reason = "slot release",
        },
        commit,
    );
}

/// Drops finished/errored/detached/cancelled slots from `decoding`, settling any deferred finish and committing
/// cancelled slots whose native state is shared or ledger-billed before releasing their request state.
pub fn cullDecodingWith(
    target: CullTarget,
    commit: CommitHook,
) void {
    const host = target.host;
    var dropped: std.ArrayList(*anyopaque) = .empty;
    defer dropped.deinit(host.allocator);
    target.collect_droppable(host.raw, &dropped, host.allocator);
    defer target.leave_pass_batch(host.raw, dropped.items);

    for (dropped.items) |raw_s| {
        const s = target.view_slot(raw_s);
        exitDroppedSlot(host, &s, commit);
    }
    if (dropped.items.len > 0) {
        host.queue_mu.lockUncancelable(host.io);
        host.hooks.publish_live_kv_residency(host.raw);
        host.queue_mu.unlock(host.io);
        host.hooks.ran_other(host.raw);
    }
}

pub fn commitCancelledAtCleanup(
    host: PrefixHost,
    slot: *const PrefixSlot,
    commit: CommitHook,
) void {
    finalizeSlotOnce(host, slot, .{ .commit = true, .release = false }, commit);
}

/// Inference-thread cleanup step for one completed slot before `deinit`.
/// Applies any deferred hosted error before checking commit eligibility, then runs the unified
/// 3-stage pipeline (`commitOrSpill -> recordOutcome -> recycleSlot`) to commit/flush a genuine
/// unfinished cancellation, emit spec stats, reset arch tables, release request/ledger state,
/// and publish updated model reservation accounting.
pub fn cleanupSlot(host: PrefixHost, s: *const PrefixSlot) void {
    const turn = arch_handle.turnFor(s.model.handle, s.model.config);
    defer turn.end();
    if (s.takeDeferredFinish()) |df| {
        if (df.error_name) |name| s.markError(name);
    }
    const cancelled_unfinished = s.isCancelled() and !s.finished.* and s.error_code.* == null;
    finalizeSlotOnce(host, s, .{
        .commit = cancelled_unfinished,
        .flush_disk_on_commit = cancelled_unfinished,
        .record_cancelled_spec = cancelled_unfinished,
        .record_cleanup_spec = true,
        .release = true,
        .release_reason = "slot cleanup",
        .cleanup_model_state = true,
    }, null);
}
