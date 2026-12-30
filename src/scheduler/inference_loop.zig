//! Acyclic leaf owning the inference-thread main loop, prefill unit scheduling &
//! execution, decode tick cadence/fairness (`LoopState`), and hosted narrow decode
//! ticks during SSD expert-fill waits (`FillWaitCtx`).
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../model_load.zig`, `../slot_outcome.zig`, `../vision_queue.zig`,
//! or architecture modules. Concrete `Scheduler`, `Slot`, and hooks are supplied by
//! `src/scheduler.zig` via `Deps`.
const std = @import("std");
const split = @import("../unit_split.zig");
const mlb_call = @import("../model_load_billing_call.zig");
const sched = @import("../arch/sched.zig");
const scheduler_mod = @import("../scheduler.zig");
const slot_outcome = @import("../slot_outcome.zig");
const vision_queue = @import("../media_types.zig");
const arch_handle = @import("../arch/handle.zig");
const control_plane = @import("control_plane.zig");
const err_name = @import("../err_name.zig");
const expert_stream_mod = @import("../expert_stream_types.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const metrics_mod = @import("../metrics.zig");
const mlx = @import("../tensor.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefill_driver = @import("prefill_driver.zig");
const prefill_job = @import("../prefill_job.zig");
const prefix_cache_admin = @import("../prefix_cache_ops.zig");
const queue_ops = @import("queue_ops.zig");
const sched_policy = @import("../sched_policy.zig");
const admission = @import("../slot_admission.zig");
const runtime_state = @import("../runtime_state.zig");
const sleep_inhibit = @import("../sleep_inhibit.zig");
const prefill_rows = @import("../prefill_rows.zig");
const tp = @import("../tp_types.zig");

const LoadedModel = model_registry_mod.LoadedModel;
const PrefillStep = prefill_driver.PrefillStep;
const UnloadRequest = control_plane.UnloadRequest;

const BUDGET_REVISE_WINDOW_NS: u64 = control_plane.budget_revise_window_ns;
const effectiveGpuWarmParkNs = control_plane.effectiveGpuWarmParkNs;
const gpuWarmTickDue = sched_policy.gpuWarmTickDue;
const gpuWarmBeforePark = sched_policy.gpuWarmBeforePark;
const prefillInterleaveEnabled = prefill_driver.prefillInterleaveEnabled;

/// Seconds of an empty queue after which a DeepSeek record's restore points that are not on SSD are written.
const live_flush_idle_secs: u64 = 300;

pub const PrefillOutcome = enum { more, done, cancelled };

const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const SlotPrefill = scheduler_mod.SlotPrefill;
const LoadRequest = scheduler_mod.LoadRequest;
const AdminQueue = scheduler_mod.AdminQueue;
const AdminCmd = scheduler_mod.AdminCmd;
const LoadParams = @import("state.zig").LoadParams;

pub const ThreadCtx = struct {
    scheduler: *Scheduler,
    params: LoadParams,
};

/// The loop's state across its passes (layout owned by `scheduler/state.zig`).
pub const LoopState = @import("state.zig").LoopState;

inline fn loopPackedGroup(loop: *const LoopState) ?*prefill_job.PackedGroup {
    const raw = loop.packed_group orelse return null;
    return @ptrCast(@alignCast(raw));
}

pub const FillWaitCtx = struct {
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_slots: []const *Slot = &.{},
    hosted_ns: u64 = 0,
    hosted_overshoot_ns: u64 = 0,
    hosted_ticks: u64 = 0,

    fn hasReady(ctx_: *anyopaque, host_model: usize) callconv(.c) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        return hasReadyHostedSlot(self.sch, host_model);
    }

    fn yieldTick(ctx_: *anyopaque, host_model: usize, out_ns: *u64) callconv(.c) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        const ns = runHostedNarrowTick(self.sch, self.model_share, host_model) orelse return false;
        self.hosted_ns +|= ns;
        self.hosted_ticks += 1;
        // Mark suspended decode slots epoch-moved and non-solo so intra-tick speculative round timers
        // (DSpark/MTP) never record a round polluted by hosted ticks into their cost models.
        for (self.host_slots) |hs| hs.markHostedYield();
        out_ns.* = ns;
        return true;
    }

    pub fn noteOvershoot(ctx_: *anyopaque, overshoot_ns: u64) callconv(.c) void {
        const self: *@This() = @ptrCast(@alignCast(ctx_));
        self.hosted_overshoot_ns +|= overshoot_ns;
    }
};

/// Runs a cold-load admin command without dereferencing `req` after `run_load_fn` signals
/// `req.done` (`req` lives on the waiting connection thread's stack and may unwind immediately).
pub fn runLoadCommand(
    s: *Scheduler,
    req: *LoadRequest,
    comptime run_load_fn: fn (*Scheduler, *LoadRequest) bool,
) bool {
    s.beginModelLoad();
    const ok = run_load_fn(s, req);
    s.syncModelRuntime();
    return ok;
}

fn mlbSignalStarted(sch: *Scheduler) void {
    if (comptime split.call_model_load_billing_extern) {
        mlb_call.modelLoadSignalStarted(sch);
    } else {
        @import("module_root").model_load_billing_backend.model_load.signalStarted(sch);
    }
}

fn mlbDoLoadStartup(sch: *Scheduler, params: LoadParams) !void {
    if (comptime split.call_model_load_billing_extern) {
        return mlb_call.modelLoadDoLoadStartup(sch, params);
    } else {
        return @import("module_root").model_load_billing_backend.model_load.doLoadOnInferenceThread(sch, params);
    }
}

fn mlbRecordLoadError(sch: *Scheduler, ename: []const u8) void {
    if (comptime split.call_model_load_billing_extern) {
        mlb_call.modelLoadRecordLoadError(sch, ename);
    } else {
        @import("module_root").model_load_billing_backend.model_load.recordLoadError(sch, ename);
    }
}

fn mlbRunLoadRequest(sch: *Scheduler, req: *LoadRequest) bool {
    if (comptime split.call_model_load_billing_extern) {
        return mlb_call.modelLoadRunLoadRequest(sch, req);
    } else {
        return @import("module_root").model_load_billing_backend.model_load.runLoadRequest(sch, req);
    }
}

fn mlbRunUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
    if (comptime split.call_model_load_billing_extern) {
        mlb_call.modelLoadRunUnloadRequest(sch, req);
    } else {
        @import("module_root").model_load_billing_backend.model_load.runUnloadRequest(sch, req);
    }
}

pub fn inferenceLoop(ctx: ThreadCtx) void {
    const sch = ctx.scheduler;
    const params = ctx.params;
    // Covers shutdown and startup-load failure.
    defer sleep_inhibit.release();
    defer mlx.engine.close();

    // ── Phase A1 → Plan 05: load runs on this thread (mlx GPU stream
    //    binding). On failure, mark the entry `.error_state` in the
    //    registry AND set load_failed so `Scheduler.init` (a refusal) or `awaitStartupLoad` sees
    //    the same shape it always has.
    //
    // Headless boot (`no_initial_load`): start with NO primary model. The
    // server runs idle until a chat or media model is loaded on demand via
    // `/v1/load-model` (or a request targeting a discovered id). Used by the
    // app's "start headless, load gen on demand" flow.
    if (params.no_initial_load) {
        log.info("Headless: no primary model loaded; models load on demand.\n", .{});
        mlbSignalStarted(sch);
    } else {
        // Startup load runs before the wait loop can acquire.
        sleep_inhibit.setActive(true);
        sch.beginModelLoad();
        if (mlbDoLoadStartup(sch, params)) |_| {
            sch.syncModelRuntime();
            log.info("Model ready (loaded on inference thread).\n", .{});
            mlbSignalStarted(sch);
            if (scheduler_mod.runTpFollowerFor(sch.allocator, sch.io, params.entry.handle)) return;
        } else |err| {
            sch.syncModelRuntime();
            const ename = err_name.format(err);
            mlbRecordLoadError(sch, ename);
            sch.registry.mutex.lockUncancelable(sch.io);
            sch.registry.markErrorLocked(params.entry, ename);
            sch.registry.mutex.unlock(sch.io);
            mlbSignalStarted(sch);
            return;
        }
    }

    // The GPU warm window (`--gpu-warm-secs`): open since the last pass that ran a prefill or a
    // decode tick (`worked`).
    var warm_since: ?io_util.Stopwatch = null;
    var warm_ticks: u32 = 0;
    var last_warm_tick_ns: u64 = 0;
    var live_idle_since: ?io_util.Stopwatch = null;
    // A model that just loaded opens the warm window, as a finished request does: idle, the pack's wired pages go.
    var worked = !params.no_initial_load;
    var loop: LoopState = .{};
    defer loop.active.deinit(sch.allocator);
    // Pre-reserve scratch capacity up front so steady-state decode ticks avoid per-tick growth.
    loop.active.ensureTotalCapacity(sch.allocator, sched_policy.MAX_BATCH_GROUP) catch {};
    defer if (loopPackedGroup(&loop)) |g| {
        g.deinit();
        sch.allocator.destroy(g);
    };
    while (!sch.shutdown.load(.acquire)) {
        if (staticTpLossDue()) {
            if (!handleStaticTpLoss(sch, &loop)) break;
            continue;
        }
        // 0a. Drain slots queued for cleanup. Conn threads hand finished
        //     slots here in `complete()` — we own the mlx stream binding,
        //     so freeing per-slot KVCache + vision_embeddings + ssm_entries
        //     is safe here even though those slots' arrays might trigger
        //     real GPU memory release on refcount-zero.
        var cleanup_batch: [16]*Slot = undefined;
        var cleanup_n: usize = 0;
        var abandoned: ?*Slot = null;
        var orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array = undefined;
        var orphan_vision_n: usize = 0;
        // Phase D: admin drain. Process ONE control-plane command per tick — load/unload
        // are heavy (~seconds) and re-check the loop between them.
        var admin_cmd: ?AdminCmd = null;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const teardown = scheduler_mod.takeTeardownLocked(sch, &cleanup_batch);
            cleanup_n = teardown.cleanup_n;
            abandoned = teardown.abandoned;
            orphan_vision_n = scheduler_mod.takeOrphanedVisionLocked(sch, &orphan_vision);
            admin_cmd = teardown.admin;
        }
        scheduler_mod.drainSlots(sch, cleanup_batch[0..cleanup_n]);
        scheduler_mod.destroyAbandoned(abandoned);
        if (abandoned != null) scheduler_mod.flushDeferredPoolReturn(sch);
        if (orphan_vision_n > 0) {
            // An orphaned encode has no model left to turn to: an array of MLX's is freed in a turn of MLX's, and one
            // of the engine's is freed by the engine on either side.
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            for (orphan_vision[0..orphan_vision_n]) |ve| vision_queue.freeVisionArray(ve);
        }
        const AdminHandlers = struct {
            fn runLoad(raw: *anyopaque, req: *LoadRequest) bool {
                return runLoadCommand(@ptrCast(@alignCast(raw)), req, mlbRunLoadRequest);
            }
            fn runUnload(raw: *anyopaque, req: *UnloadRequest) void {
                const s: *Scheduler = @ptrCast(@alignCast(raw));
                // Capture `entry` before `runUnloadRequest` signals `req.done`: `req` lives on the caller's stack.
                const entry = req.entry;
                mlbRunUnloadRequest(s, req);
                s.onModelUnloaded(entry);
            }
            fn runClear(raw: *anyopaque, req: *prefix_cache_admin.ClearRequest) void {
                scheduler_mod.runPrefixClear(@ptrCast(@alignCast(raw)), req);
            }
        };
        const admin_res: control_plane.CommandResult = if (admin_cmd) |cmd| AdminQueue.runCommand(cmd, .{
            .ctx = sch,
            .run_load = AdminHandlers.runLoad,
            .run_unload = AdminHandlers.runUnload,
            .run_clear = AdminHandlers.runClear,
        }) else .{};
        worked = admin_res.worked or worked;
        scheduler_mod.rearmDeclinedTiers(sch);
        if (admin_res.budget_changed) scheduler_mod.reviseHotCacheBudgets(sch);
        if (cleanup_n > 0 or abandoned != null or orphan_vision_n > 0 or admin_cmd != null) scheduler_mod.ranOther(sch);
        switch (gpuWarmBeforePark(worked, admin_res.unloaded)) {
            .keep => {},
            .restart => warm_since = io_util.Stopwatch.init(sch.io),
            .close => warm_since = null,
        }
        if (worked or admin_res.unloaded) {
            warm_ticks = 0;
            last_warm_tick_ns = 0;
            live_idle_since = null;
        }
        worked = false;

        // 1. Wait for work, then admit: the admitted slots join `prefilling`.
        var n_prefill: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const warm_secs = control_plane.gpuWarmSecs();
            const warm_ns: u64 = @as(u64, warm_secs) * std.time.ns_per_s;
            while (!scheduler_mod.hasWorkPendingLocked(sch) and !scheduler_mod.rearmCheckDue(sch) and !sch.shutdown.load(.acquire) and !staticTpLossDue()) {
                // No later tick runs while parked, so release here.
                sleep_inhibit.setActive(false);
                sch.parked = true;
                defer sch.parked = false;
                const poll_tp = shouldPollStaticTpIdle();
                const tp_poll_ns: u64 = if (poll_tp) tp.LEADER_IDLE_HEALTH_POLL_NS else std.math.maxInt(u64);
                const warm_el = if (warm_since) |sw| sw.read() else null;
                if (effectiveGpuWarmParkNs(warm_el, warm_ns)) |park_ns| {
                    const tick_ns = effectiveGpuWarmParkNs(0, warm_ns) orelse park_ns;
                    const wait_ns = if (warm_el) |el|
                        gpuWarmNextWaitNs(el, last_warm_tick_ns, tick_ns, warm_ns, tp_poll_ns)
                    else
                        @min(park_ns, tp_poll_ns);
                    const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                        .raw = .fromNanoseconds(@intCast(wait_ns)),
                        .clock = .awake,
                    } })) |_| false else |err| err == error.Timeout;
                    if (timed_out) {
                        if (poll_tp and !sch.shutdown.load(.acquire)) {
                            sch.parked = false;
                            sch.queue_mu.unlock(sch.io);
                            _ = tp.checkIdleLinkHealth();
                            sch.queue_mu.lockUncancelable(sch.io);
                            if (staticTpLossDue()) break;
                        }
                        if (!scheduler_mod.hasWorkPendingLocked(sch) and !sch.shutdown.load(.acquire)) {
                            const el = if (warm_since) |sw| sw.read() else 0;
                            if (el >= last_warm_tick_ns +| tick_ns and gpuWarmTickDue(false, if (warm_since) |sw| sw.read() else null, warm_ns)) {
                                if (warm_ticks == 0) log.debug("[gpu-warm] keeping the GPU awake for {d} s\n", .{warm_secs});
                                warm_ticks += 1;
                                last_warm_tick_ns = el;
                                sch.parked = false;
                                sch.queue_mu.unlock(sch.io);
                                scheduler_mod.gpuWarmTick(sch);
                                sch.queue_mu.lockUncancelable(sch.io);
                            }
                        }
                    }
                } else {
                    if (warm_ticks > 0) log.debug("[gpu-warm] idle window over after {d} ticks\n", .{warm_ticks});
                    warm_since = null;
                    warm_ticks = 0;
                    last_warm_tick_ns = 0;
                    if (sch.live_unflushed.load(.acquire)) {
                        const flush_ns: u64 = live_flush_idle_secs * std.time.ns_per_s;
                        if (live_idle_since == null) live_idle_since = io_util.Stopwatch.init(sch.io);
                        const elapsed = live_idle_since.?.read();
                        if (elapsed >= flush_ns) {
                            live_idle_since = null;
                            if (!scheduler_mod.hasWorkPendingLocked(sch)) {
                                sch.parked = false;
                                sch.queue_mu.unlock(sch.io);
                                scheduler_mod.flushLiveStates(sch, "idle");
                                sch.queue_mu.lockUncancelable(sch.io);
                            }
                        } else {
                            const flush_left = flush_ns - elapsed;
                            const has_declined = sch.tiers_declined.load(.acquire) > 0;
                            const rearm_wait: u64 = if (has_declined)
                                (sch.rearm.wait_ns -| sch.rearm.sw.read()) + std.time.ns_per_ms
                            else
                                std.math.maxInt(u64);
                            const wait_ns = @min(@min(flush_left, rearm_wait), tp_poll_ns);
                            const waiting_for_flush = flush_left <= rearm_wait and flush_left <= tp_poll_ns;
                            const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(wait_ns)),
                                .clock = .awake,
                            } })) |_| false else |err| err == error.Timeout;
                            if (timed_out) {
                                if (poll_tp and !sch.shutdown.load(.acquire)) {
                                    sch.parked = false;
                                    sch.queue_mu.unlock(sch.io);
                                    _ = tp.checkIdleLinkHealth();
                                    sch.queue_mu.lockUncancelable(sch.io);
                                    if (staticTpLossDue()) break;
                                }
                                if (!scheduler_mod.hasWorkPendingLocked(sch) and !sch.shutdown.load(.acquire) and (waiting_for_flush or live_idle_since.?.read() >= flush_ns)) {
                                    live_idle_since = null;
                                    sch.parked = false;
                                    sch.queue_mu.unlock(sch.io);
                                    scheduler_mod.flushLiveStates(sch, "idle");
                                    sch.queue_mu.lockUncancelable(sch.io);
                                }
                            }
                        }
                    } else {
                        live_idle_since = null;
                        if (sch.tiers_declined.load(.acquire) > 0) {
                            const left = sch.rearm.wait_ns -| sch.rearm.sw.read();
                            const wait_ns = @min(left + std.time.ns_per_ms, tp_poll_ns);
                            const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(wait_ns)),
                                .clock = .awake,
                            } })) |_| false else |err| err == error.Timeout;
                            if (timed_out and poll_tp and !sch.shutdown.load(.acquire)) {
                                sch.parked = false;
                                sch.queue_mu.unlock(sch.io);
                                _ = tp.checkIdleLinkHealth();
                                sch.queue_mu.lockUncancelable(sch.io);
                            }
                        } else if (poll_tp) {
                            const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(tp_poll_ns)),
                                .clock = .awake,
                            } })) |_| false else |err| err == error.Timeout;
                            if (timed_out and !sch.shutdown.load(.acquire)) {
                                sch.parked = false;
                                sch.queue_mu.unlock(sch.io);
                                _ = tp.checkIdleLinkHealth();
                                sch.queue_mu.lockUncancelable(sch.io);
                            }
                        } else {
                            sch.queue_cond.waitUncancelable(sch.io, &sch.queue_mu);
                        }
                    }
                }
            }
            if (sch.shutdown.load(.acquire)) break;
            if (staticTpLossDue()) continue;
            // POST /metrics/enable publishes the sink from another thread; only this thread ever stores `sch.metrics`.
            sch.metrics = metrics_mod.adoptPublished(sch.metrics, metrics_mod.current());
            // Hold until the loop parks again.
            sleep_inhibit.setActive(true);
            sch.services.activity.noteActivity();

            // If only vision/embed/cleanup/load work is pending, loop back to drain it.
            if (sch.pending.items.len == 0 and sch.decoding.items.len == 0 and sch.prefilling.items.len == 0) continue;
        }
        if (sch.deferred_mlx_pool_return or sch.deferred_engine_pool_trim) scheduler_mod.flushDeferredPoolReturn(sch);
        n_prefill = scheduler_mod.admitPending(sch);

        if (sch.model_runtime.budget_revise_sw) |sw| {
            if (sw.read() > BUDGET_REVISE_WINDOW_NS) sch.model_runtime.clearBudgetRevise();
            if (n_prefill > 0) scheduler_mod.reviseHotCacheBudgets(sch);
        }

        // 2. One unit of work, then back to the cleanup and the admission above: a tick of the streams decoding, or
        //    one unit of one request's prefill. The inference thread is the sole mlx caller, and nothing re-enters
        //    this loop.
        worked = loopUnit(sch, &loop);
    }
    endPrefilling(sch);
    if (sch.adaptive_exit) |cb| cb.run(cb.ctx);
    scheduler_mod.flushLiveStates(sch, "shutdown");
    scheduler_mod.flushImatrixCaptures(sch);
}

/// Computes the next park duration inside the GPU warm window using the fixed warm tick stride
/// `tick_ns` (never shrinking near `warm_ns`), preventing Zeno rapid-fire warm ticks in the final 500 ms.
pub fn gpuWarmNextWaitNs(idle_ns: u64, last_tick_ns: u64, tick_ns: u64, warm_ns: u64, tp_poll_ns: u64) u64 {
    const next_due = @min(last_tick_ns +| tick_ns, warm_ns);
    const warm_rem = if (idle_ns >= next_due) 0 else next_due - idle_ns;
    return @min(@max(warm_rem, 1), tp_poll_ns);
}

/// True when an idle static-TP leader should poll RDMA QP and side-channel health while parked.
fn shouldPollStaticTpIdle() bool {
    return !runtime_state.shared().adaptive_tp and tp.shouldPollIdleHealth();
}

/// True when a static-TP leader has observed transport loss and must evict in-flight work and
/// attempt bounded reconnect (or fall through to fail-fast shutdown).
fn staticTpLossDue() bool {
    return tp.isLost() and !tp.leaving() and !tp.isShuttingDown() and !runtime_state.shared().adaptive_tp and !runtime_state.shared().shutdown_requested.load(.acquire);
}

const post_reconnect_reset_timeout_ns: u64 = 5 * std.time.ns_per_s;

const DefaultReconnectResetHooks = struct {
    fn parkedStateBytes(lm: *LoadedModel) u64 {
        return sched.parkedStateBytes(lm);
    }
    fn releaseParked(lm: *LoadedModel, ask: sched.ParkedAsk) void {
        sched.releaseParked(lm, ask);
    }
    fn syncParkedModel(lm: *LoadedModel) void {
        scheduler_mod.syncParkedModel(lm);
    }
    fn publishResidency(sch: *Scheduler) void {
        scheduler_mod.publishHotCacheResidency(sch);
    }
    fn resetCache(h: arch_handle.Handle) !void {
        return arch_handle.resetCache(h);
    }
};

fn resetLeaderModelsAfterTpReconnect(sch: *Scheduler) !void {
    return resetLeaderModelsAfterTpReconnectWith(sch, DefaultReconnectResetHooks);
}

pub fn resetLeaderModelsAfterTpReconnectWith(sch: *Scheduler, comptime Hooks: type) !void {
    var ready_models: [16]*LoadedModel = undefined;
    var n_models: usize = 0;
    sch.registry.mutex.lockUncancelable(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |ep| {
        const lm = ep.*;
        if (lm.state != .ready) continue;
        if (n_models < ready_models.len) {
            ready_models[n_models] = lm;
            n_models += 1;
        }
    }
    sch.registry.mutex.unlock(sch.io);
    const prev_timeout_ns = tp.setCollectiveTimeoutNs(post_reconnect_reset_timeout_ns, true);
    defer _ = tp.setCollectiveTimeoutNs(prev_timeout_ns, false);
    var cleared_ram = false;
    defer if (cleared_ram) Hooks.publishResidency(sch);
    for (ready_models[0..n_models]) |lm| {
        const turn = arch_handle.turnFor(lm.handle, lm.config);
        defer turn.end();
        var released_parked = false;
        if (lm.handle != null) {
            const parked_before = Hooks.parkedStateBytes(lm);
            {
                const prev_sup = tp.leadSuppressed();
                tp.setSuppressLead(true);
                defer tp.setSuppressLead(prev_sup);
                Hooks.releaseParked(lm, .{ .bytes = std.math.maxInt(u64), .flush_to_disk = false });
            }
            released_parked = parked_before > 0 or Hooks.parkedStateBytes(lm) != parked_before;
        }
        var had_ram_entries = false;
        if (lm.prefix_cache) |*hc| {
            if (hc.entries.items.len > 0) {
                hc.clearRamEntries("tp_reconnect");
                had_ram_entries = true;
            }
        }
        if (released_parked or had_ram_entries) {
            Hooks.syncParkedModel(lm);
            cleared_ram = true;
        }
        if (lm.handle) |h| try Hooks.resetCache(h);
    }
}

/// Handles static-TP transport loss on the leader inference thread: fails every in-flight
/// prefilling/decoding slot cleanly with `TpLost`, then tries `tp.reconnectHoldingHealth` for the
/// configured bounded window (`--tp-reconnect-ms` / `SUSHI_TP_RECONNECT_MS`, default 5 s). Keeps
/// `/health` at 503 until post-reconnect `resetCache` succeeds. Returns `true` if the group
/// re-formed and reset cleanly so serving can resume, or `false` to exit the inference loop.
pub fn handleStaticTpLoss(sch: *Scheduler, loop: *LoopState) bool {
    return handleStaticTpLossWith(sch, loop, tp.reconnectHoldingHealth, resetLeaderModelsAfterTpReconnect);
}

pub fn handleStaticTpLossWith(
    sch: *Scheduler,
    loop: *LoopState,
    comptime reconnect_fn: fn (std.mem.Allocator, u64) anyerror!void,
    comptime post_reconnect_fn: fn (*Scheduler) anyerror!void,
) bool {
    if (loopPackedGroup(loop)) |g| {
        g.deinit();
        sch.allocator.destroy(g);
        loop.packed_group = null;
    }
    loop.paid_for = null;
    loop.decode_idle = null;
    while (true) {
        sch.queue_mu.lockUncancelable(sch.io);
        const next: ?*Slot = if (sch.prefilling.items.len > 0) sch.prefilling.items[0] else null;
        sch.queue_mu.unlock(sch.io);
        const slot = next orelse break;
        scheduler_mod.failPrefill(slot, error.TpLost);
        scheduler_mod.endPrefillPass(sch, slot);
    }
    scheduler_mod.evictAllDecodingForTpLoss(sch);
    // Drain any already-queued cleanup/abandoned slots while `tp.isLost()` is still true so no
    // pre-reconnect prefix-cache checkout or `tp_led` request survives into `clearRamEntries` or resume.
    sch.drainCleanupQueue();
    const abandoned_before_reconnect: ?*Slot = blk: {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        const a = sch.abandoned;
        sch.abandoned = null;
        break :blk a;
    };
    scheduler_mod.destroyAbandoned(abandoned_before_reconnect);
    if (abandoned_before_reconnect != null) scheduler_mod.flushDeferredPoolReturn(sch);
    if (mlx.engine.recoverTickState()) |recovered| {
        log.warn("[engine] recovered {s} after TP link loss\n", .{recovered});
    }
    if (tp.leaving() or tp.isShuttingDown() or sch.shutdown.load(.acquire) or runtime_state.shared().shutdown_requested.load(.acquire)) return false;

    const window_ms = runtime_state.resolvedTpReconnectMs();
    if (window_ms == 0) {
        tp.notifyLostFatal();
        return false;
    }
    log.warn("[tp] rank {d}: transport lost ({s}); attempting static TP reconnect for {d} ms...\n", .{
        tp.shared().rank, tp.firstLostErrorName() orelse "TpLost", window_ms,
    });
    const t0_ms = io_util.nowMsMonotonic(sch.io);
    if (reconnect_fn(sch.allocator, window_ms)) |_| {
        post_reconnect_fn(sch) catch |reset_err| {
            const elapsed_ms = @max(@as(i64, 0), io_util.nowMsMonotonic(sch.io) - t0_ms);
            const reset_name = mlx.settledErrorName(reset_err);
            // Re-latch lost BEFORE clearing `reconnecting` so `/health` never flickers 200 OK.
            tp.markLostWith(reset_err, "post_reconnect_reset");
            tp.finishReconnect();
            if (!tp.leaving() and !tp.isShuttingDown() and !sch.shutdown.load(.acquire) and !runtime_state.shared().shutdown_requested.load(.acquire)) {
                log.err("[tp] rank {d}: post-reconnect state reset failed after {d} ms ({s}); shutting down\n", .{
                    tp.shared().rank, elapsed_ms, reset_name,
                });
                tp.notifyLostFatal();
            }
            return false;
        };
        tp.finishReconnect();
        const elapsed_ms = @max(@as(i64, 0), io_util.nowMsMonotonic(sch.io) - t0_ms);
        log.info("[tp] rank {d}: static TP group re-formed in {d} ms; resuming serving\n", .{
            tp.shared().rank, elapsed_ms,
        });
        return true;
    } else |err| {
        const elapsed_ms = @max(@as(i64, 0), io_util.nowMsMonotonic(sch.io) - t0_ms);
        if (!tp.leaving() and !tp.isShuttingDown() and !sch.shutdown.load(.acquire) and !runtime_state.shared().shutdown_requested.load(.acquire)) {
            log.err("[tp] rank {d}: static TP reconnect failed after {d} ms ({s}); shutting down\n", .{
                tp.shared().rank, elapsed_ms, @errorName(err),
            });
            tp.notifyLostFatal();
        }
        return false;
    }
}

/// The loop stops with requests still prefilling (a shutdown cancelled them): each one's pass ends here, so its
/// connection can complete it.
pub fn endPrefilling(sch: *Scheduler) void {
    while (true) {
        sch.queue_mu.lockUncancelable(sch.io);
        const next: ?*Slot = if (sch.prefilling.items.len > 0) sch.prefilling.items[0] else null;
        sch.queue_mu.unlock(sch.io);
        const slot = next orelse return;
        scheduler_mod.closePrefill(slot);
        {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        scheduler_mod.endPrefillPass(sch, slot);
    }
}

/// One unit of work: a tick of the streams decoding, or one unit of one request's prefill. False when there was none.
pub fn loopUnit(sch: *Scheduler, loop: *LoopState) bool {
    const waiting = blk: {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var left = false;
        var n_pref: usize = 0;
        for (sch.prefilling.items) |s| {
            if (s.cancelled.load(.acquire)) {
                left = true;
            } else {
                n_pref += 1;
            }
        }
        var n_dec: usize = 0;
        for (sch.decoding.items) |s| {
            if (!s.cancelled.load(.acquire)) n_dec += 1;
        }
        break :blk .{ .any = sch.prefilling.items.len > 0, .left = left, .n_dec = n_dec, .n_pref = n_pref };
    };
    if (!waiting.any) {
        loop.paid_for = null;
        const ran = decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, null);
        loop.decode_idle = if (ran) io_util.Stopwatch.init(sch.io) else null;
        return ran;
    }
    // A burst of short prompts drains first: eight arriving together then reach decode together instead of each one
    // paying a repayment round before the next starts (the x8 worst-TTFT slope). The streams decoding are served
    // once they waited past `BURST_DECODE_WAIT_NS`, so a steady decode set never starves behind the burst.
    if (waiting.n_dec == 0) {
        loop.decode_idle = null;
    } else if (!waiting.left) {
        if (loop.decode_idle == null) loop.decode_idle = io_util.Stopwatch.init(sch.io);
        if (pickBurstPrefillSlot(sch, loop.decode_idle.?.read())) |burst| {
            notePrefillPicked(sch, burst);
            tryOpenPackedGroup(sch, loop, burst, false);
            var ran = runPrefillSlot(sch, loop, burst);
            // A burst of short prompts is a group: the next unstarted ones of the same model run their first unit
            // in this pass too, so all eight reach decode together instead of one arriving per loop turn
            // (`prefill_rows.burstDrain`). Re-check `decode_idle` before every extra prompt so active decoders
            // never wait past `BURST_DECODE_WAIT_NS` (150 ms).
            const group = burstGroupSize(sch, burst);
            for (0..prefill_rows.burstDrain(group, false)) |_| {
                const wait_ns: ?u64 = if (loop.decode_idle) |sw| sw.read() else null;
                const next = pickBurstPrefillSlot(sch, wait_ns) orelse break;
                if (next.model != burst.model) break;
                notePrefillPicked(sch, next);
                if (runPrefillSlot(sch, loop, next)) ran = true;
            }
            return ran;
        }
    }
    // The streams decoding are paid first, unless a client left its prefill: its connection waits on the next unit.
    if (!waiting.left and loop.share.owed(scheduler_mod.prefillDecodeShareFor(waiting.n_dec, waiting.n_pref)) and decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, loop.paid_for)) {
        loop.decode_idle = io_util.Stopwatch.init(sch.io);
        return true;
    }
    const slot = pickPrefillSlot(sch) orelse {
        loop.paid_for = null;
        return false;
    };
    tryOpenPackedGroup(sch, loop, slot, waiting.left);
    return runPrefillSlot(sch, loop, slot);
}

// Each model has one stepped restore. A recruited slot can claim it and yield.
fn packedRestoreBusy(model: *const LoadedModel) bool {
    return if (model.prefix_cache) |*hc| hc.restorePending() else false;
}

/// Opens a packed multi-prompt prefill group when `lead` is an eligible unstarted short prompt and at least
/// `PACKED_GROUP_MIN_ROWS` eligible prompts of `lead.model` are queued. Called immediately before running `lead`
/// (in both the burst-drain path when `n_dec > 0` and the regular prefill path when `n_dec == 0`) so a group is
/// never stranded across a decode tick or around an ineligible/wrong-model slot.
fn tryOpenPackedGroup(sch: *Scheduler, loop: *LoopState, lead: *Slot, waiting_left: bool) void {
    if (waiting_left or loop.packed_recruit_depth != 0 or sch.packed_group != null) return;
    if (!sched.packedPrefillEligible(lead)) return;
    if (packedRestoreBusy(lead.model)) return;
    sch.queue_mu.lockUncancelable(sch.io);
    const forming = packedGroupWorthFormingFor(sch.prefilling.items, lead.model);
    sch.queue_mu.unlock(sch.io);
    if (!forming) return;
    const max_tok: usize = if (lead.model.handle) |h| sched.packedMaxTokens(arch_handle.trunk(h)) else 0;
    if (openPackedGroup(sch, loop, max_tok) catch null) |_| {
        loop.packed_visited_n = 0;
        loop.packed_recruit_ctx = .{ .sch = sch, .loop = loop, .lead = lead.model };
        sch.packed_recruit_ctx = loop.packed_recruit_ctx;
        log.info("[batched-prefill] group forming (lead model queued, max_tokens={d})\n", .{max_tok});
    }
}

/// Updates `prefillPassed` ages across `sch.prefilling` when a burst slot is chosen outside `pickPrefillSlot`.
fn notePrefillPicked(sch: *Scheduler, chosen: *Slot) void {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.prefilling.items) |slot| slot.setPrefillPassed(if (slot == chosen) 0 else slot.prefillPassed() +| 1);
}

/// The earliest unstarted short prompt of the queued burst, if any (`sched_policy.burstPrefillWins`).
/// Defers to any cancelled prefill, any in-flight SSD restore (`lookup != null`), any started prefill
/// that has already waited `MAX_FRESH_PREFILL_PASSES` units (`SchedProgress.starvation_trace`), or any
/// started prefill when interleave is disabled (`!prefillInterleaveEnabled()`).
pub fn pickBurstPrefillSlot(sch: *Scheduler, decode_wait_ns: ?u64) ?*Slot {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const all = sch.prefilling.items;
    if (all.len == 0) return null;
    const whole = !prefillInterleaveEnabled();
    var best: ?*Slot = null;
    for (all) |slot| {
        if (slot.cancelled.load(.acquire)) return null;
        const sp = slot.prefillDriver();
        if (sp) |d| {
            if (d.isRestoring() or whole or slot.prefillPassed() >= sched_policy.MAX_FRESH_PREFILL_PASSES) return null;
            continue;
        }
        if (!sched_policy.burstPrefillWins(true, slot.full_prompt.len, decode_wait_ns)) continue;
        if (best == null or slot.request_id < best.?.request_id) best = slot;
    }
    return best;
}

/// How many unstarted short prompts of `lead`'s model the queue holds now: the group one burst pass drains.
fn burstGroupSize(sch: *Scheduler, lead: *Slot) usize {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    var n: usize = 1;
    for (sch.prefilling.items) |slot| {
        if (slot == lead or slot.model != lead.model) continue;
        if (slot.prefillDriver() != null or slot.cancelled.load(.acquire)) continue;
        if (!sched_policy.burstPrefillWins(true, slot.full_prompt.len, null)) continue;
        n += 1;
    }
    return @min(n, prefill_rows.GROUP_MAX_ROWS);
}

/// One prefill unit of `slot`, then the loop's bookkeeping for it.
fn runPrefillSlot(sch: *Scheduler, loop: *LoopState, slot: *Slot) bool {
    defer closePackedGroupIfDone(sch, loop);
    // A slot cancelled before its first unit: finishSlot (not raw markFinished) so the metrics sink counts the
    // cancellation; safe pre-prefill, since the commit no-ops with decodeState() == null.
    if (slot.prefillDriver() == null and slot.cancelled.load(.acquire)) {
        if (loop.paid_for == slot) loop.paid_for = null;
        {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        scheduler_mod.endPrefillPass(sch, slot);
        scheduler_mod.ranOther(sch);
        return true;
    }
    var sw = io_util.Stopwatch.init(sch.io);
    var hosted_ns: u64 = 0;
    const outcome = prefillUnitSettledWith(sch, slot, &loop.model_share, &hosted_ns);
    scheduler_mod.ranOther(sch);
    // Preserve remaining owed decode ticks and GPU-tail attribution when a different prefill exited on cancellation.
    if (outcome != .cancelled) {
        // With the interleave off the streams tick once when a prefill has ended, never inside one.
        if (prefillInterleaveEnabled()) loop.share.prefillRan(sw.read() -| hosted_ns) else if (outcome == .done) loop.share.prefillRan(0);
    }
    switch (outcome) {
        .more => loop.paid_for = slot,
        .done => {
            loop.paid_for = null;
            scheduler_mod.endPrefillPass(sch, slot);
        },
        .cancelled => {
            if (loop.paid_for == slot) loop.paid_for = null;
            scheduler_mod.endPrefillPass(sch, slot);
        },
    }
    // A stream that ended outside a tick (cancelled, or finished by its connection) leaves `decoding` now.
    scheduler_mod.cullDecoding(sch);
    return true;
}

/// The request whose prefill runs the next unit. One its client left runs first, so its connection is not kept
/// waiting; then one whose restore from SSD is pending, so no other request's lookup runs inside it; then one
/// already at `.prefix_done` (all prefix chunks complete, waiting only for `finish()` to join decode); then one
/// not started yet, the earliest arrival (admission waits until every admitted request has taken its ledger
/// lines and its rows); then `sched_policy.pickPrefill`, every other one waiting passed over once. With
/// the interleave off a prefill that started runs to its end before another starts.
pub fn pickPrefillSlot(sch: *Scheduler) ?*Slot {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const all = sch.prefilling.items;
    if (all.len == 0) return null;
    var scan: prefill_driver.PrefillPriorityScan = .{};
    for (all, 0..) |slot, i| {
        const sp = slot.prefillDriver();
        const is_restoring = if (sp) |d| d.isRestoring() else false;
        const is_prefix_done = if (sp) |d| d.isPrefixDone() else false;
        scan.observeWithPassed(i, slot.request_id, slot.cancelled.load(.acquire), sp != null, is_restoring, is_prefix_done, slot.prefillPassed());
    }
    const whole = !prefillInterleaveEnabled();
    var at = scan.pick(whole) orelse blk: {
        const waiting = all[0..@min(all.len, sched_policy.MAX_BATCH_GROUP * 2)];
        var cands: [sched_policy.MAX_BATCH_GROUP * 2]sched_policy.PrefillCand = undefined;
        for (waiting, 0..) |slot, i| {
            cands[i] = .{ .remaining = scheduler_mod.prefillUnitsLeft(slot), .passed = slot.prefillPassed(), .arrival = slot.request_id };
        }
        break :blk sched_policy.pickPrefill(cands[0..waiting.len]) orelse return null;
    };
    // A completed prefix can serve all its admitted readers before its last forward changes the state.
    if (scan.cancelled == null and scan.restoring == null and scan.unstarted != null and scan.finishing == at) {
        for (all, 0..) |slot, i| {
            if (slot.prefillDriver() == null and admission.sharedPrefill(all[at], slot) > 0) {
                at = i;
                break;
            }
        }
    }
    for (all, 0..) |slot, i| slot.setPrefillPassed(if (i == at) 0 else slot.prefillPassed() +| 1);
    return all[at];
}

pub fn prefillUnitSettledWith(
    sch: *Scheduler,
    slot: *Slot,
    model_share: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) PrefillOutcome {
    const step = prefillUnitWithHosted(sch, slot, model_share, hosted_ns_out) catch |err| {
        if (err == error.Cancelled) {
            _ = mlx.settledErrorName(err);
            if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after cancelled prefill\n", .{recovered});
            log.info("[scheduler] prefill aborted: client disconnected req={d}\n", .{slot.request_id});
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
            return .cancelled;
        }
        const sp = slot.prefillDriver() orelse {
            scheduler_mod.failPrefill(slot, err);
            return .done;
        };
        if (err == error.QsaHistoryGap and !sp.qsa_gap_retried) {
            _ = mlx.settledErrorName(err);
            if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after QSA history gap\n", .{recovered});
            const sv = scheduler_mod.slotPrefillView(slot);
            sp.retryQsaHistoryGap(&sv, &scheduler_mod.prefill_hooks);
            return .more;
        }
        scheduler_mod.failPrefill(slot, err);
        return .done;
    };
    if (step == .more) return .more;
    if (scheduler_mod.postPrefillTerminal(sch, slot)) return .done;
    // Exact time-to-first-token: elapsed from request arrival
    // (Slot.init, pre-queue-wait) to prefill completion. Captured
    // here rather than derived by subtraction in finishSlot, so a
    // slot that finishes mid-tick can't skew it (metrics TTFT fix).
    slot.first_token_ns = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    sch.queue_mu.lockUncancelable(sch.io);
    sch.decoding.append(sch.allocator, slot) catch |err| {
        sch.queue_mu.unlock(sch.io);
        slot.markError(mlx.settledErrorName(err));
        scheduler_mod.releaseNativeState(slot);
        return .done;
    };
    sch.queue_mu.unlock(sch.io);
    return .done;
}

/// One tick for the streams decoding, each charged its full wall time (a batched tick's too: a stream advances at the
/// tick's cadence whoever shares it), then the cull: a stream that finished frees its slot, its KV and its end point at
/// once, whatever else the loop is in the middle of.
pub fn decodeTick(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
) bool {
    var fill_ctx: FillWaitCtx = .{
        .sch = sch,
        .model_share = model_share,
    };
    return decodeTickWithHosted(sch, active, share, model_share, last_decode_model, paid_for, &fill_ctx, {}, struct {
        fn run(_: void, s: *Scheduler, slots: []*Slot) u64 {
            var decode_sw = io_util.Stopwatch.init(s.io);
            scheduler_mod.runDecodeTick(s, slots) catch |err| scheduler_mod.failTick(slots, err, "[scheduler]");
            return decode_sw.read();
        }
    }.run);
}

pub fn decodeTickWith(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) bool {
    return decodeTickWithHosted(sch, active, share, model_share, last_decode_model, paid_for, null, runner_ctx, run_fn);
}

pub fn decodeTickWithHosted(
    sch: *Scheduler,
    active: *std.ArrayList(*Slot),
    share: *sched_policy.DecodeShare,
    model_share: *sched_policy.ModelDecodeShare,
    last_decode_model: *?usize,
    paid_for: ?*Slot,
    fill_ctx_opt: ?*FillWaitCtx,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) bool {
    active.clearRetainingCapacity();
    var stack_fallback: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var stack_n: usize = 0;
    var used_stack = false;
    var chosen_model: ?usize = null;
    var tick_model: ?usize = null;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var model_ids: [sched_policy.MAX_DECODE_MODELS]usize = undefined;
        var model_count: usize = 0;
        var overflowed_models = false;
        for (sch.decoding.items) |s| {
            if (!s.joinsTick()) continue;
            const id = @intFromPtr(s.model);
            const seen = for (model_ids[0..model_count]) |m| {
                if (m == id) break true;
            } else false;
            if (!seen) {
                if (model_count < model_ids.len) {
                    model_ids[model_count] = id;
                    model_count += 1;
                } else {
                    overflowed_models = true;
                }
            }
        }
        if (overflowed_models) {
            // More than MAX_DECODE_MODELS distinct active models: fall back cleanly to an unpartitioned tick
            // so 17th+ models never starve.
            model_share.reset();
            chosen_model = null;
            tick_model = null;
        } else {
            chosen_model = model_share.pick(model_ids[0..model_count]);
            tick_model = chosen_model orelse if (model_count == 1) model_ids[0] else null;
        }
        for (sch.decoding.items) |s| {
            if (!s.joinsTick()) continue;
            if (chosen_model) |m| if (@intFromPtr(s.model) != m) continue;
            if (!used_stack) {
                active.append(sch.allocator, s) catch {
                    // Heap allocation failed: spill to `stack_fallback` so a joining decoder never
                    // spins idle with `tick_slots.len == 0` (`SchedProgress.allocation_stall`).
                    if (active.items.len < stack_fallback.len) {
                        @memcpy(stack_fallback[0..active.items.len], active.items);
                        stack_n = active.items.len;
                        used_stack = true;
                        stack_fallback[stack_n] = s;
                        stack_n += 1;
                        _ = s.in_pass.fetchAdd(1, .acq_rel);
                        continue;
                    }
                    break;
                };
                _ = s.in_pass.fetchAdd(1, .acq_rel);
            } else {
                if (stack_n >= stack_fallback.len) break;
                stack_fallback[stack_n] = s;
                stack_n += 1;
                _ = s.in_pass.fetchAdd(1, .acq_rel);
            }
        }
    }
    const tick_slots: []*Slot = if (used_stack) stack_fallback[0..stack_n] else active.items;
    defer sch.leavePassBatch(tick_slots);
    if (tick_slots.len > 0) {
        if (tick_model) |tm| {
            if (last_decode_model.* != null and last_decode_model.*.? != tm) scheduler_mod.ranOther(sch);
            last_decode_model.* = tm;
        } else {
            if (last_decode_model.* != null) scheduler_mod.ranOther(sch);
            last_decode_model.* = null;
        }
        const tick_ns = blk: {
            if (fill_ctx_opt) |fc| {
                fc.hosted_ns = 0;
                fc.hosted_overshoot_ns = 0;
                fc.hosted_ticks = 0;
                fc.host_slots = tick_slots;
            }
            defer if (fill_ctx_opt) |fc| {
                fc.host_slots = &.{};
            };
            const fill_guard = if (fill_ctx_opt) |fc|
                if (tick_model != null) armFillWaitFor(fc, tick_slots[0].model) else null
            else
                null;
            defer if (fill_guard) |g| g.end();
            break :blk run_fn(runner_ctx, sch, tick_slots);
        };
        const hosted_ns: u64 = if (fill_ctx_opt) |fc| fc.hosted_ns else 0;
        const hosted_overshoot_ns: u64 = if (fill_ctx_opt) |fc| fc.hosted_overshoot_ns else 0;
        // Only subtract wall-clock overshoot past the SSD fill wait: overlapped hosted work ran concurrently with
        // this model's own SSD read and did not shorten its real wall-clock decode tick.
        const own_tick_ns = tick_ns -| hosted_overshoot_ns;
        // The first tick after a prefill unit may have waited out GPU work the unit left: that part is the unit's,
        // while its prefill still runs to take it. Keyed by `tick_model` so fast/slow models keep independent baselines,
        // and excluding only any `hosted_overshoot_ns` that extended this tick past its SSD fill waits.
        const share_key: usize = tick_model orelse 0;
        const paying: ?*SlotPrefill = if (paid_for) |p| p.prefillDriver() else null;
        const unit_ns = if (paying != null) share.decodeRanFor(share_key, own_tick_ns) else blk: {
            _ = share.decodeRanFor(share_key, own_tick_ns);
            break :blk 0;
        };
        const own_ns = own_tick_ns - unit_ns;
        if (chosen_model) |m| model_share.record(m, own_ns);
        for (tick_slots) |s| s.addDecodeNs(own_ns);
        if (paying) |sp| {
            sp.ns +|= unit_ns;
            sp.hosted_ns +|= own_ns +| hosted_ns;
            if (!sp.interleaved) log.debug("[interleave] engaged: decode ticks between prefill chunks\n", .{});
            sp.interleaved = true;
        }
    } else sch.resetJoinedGauge();
    scheduler_mod.cullDecoding(sch);
    // A request that ended outside the tick (during prefill, or cancelled) moved the total too.
    scheduler_mod.publishLiveTokens(sch.metrics, tick_slots);
    return tick_slots.len > 0;
}

/// Whether `model` uses non-resident expert streaming and can wait on SSD expert fills.
fn isStreamedModel(model: *const LoadedModel) bool {
    const h = model.handle orelse return false;
    const eng = arch_handle.trunk(h).expert_stream orelse return false;
    return !eng.allResident();
}

/// Whether `s` can safely run inside a hosted narrow decode tick while `host_model` is suspended in a fill wait:
/// strictly another model, resident (never blocking on SSD), no vision splice, no deferred top-level forced-token
/// transition pending, and strictly narrow.
pub fn isHostedSlotEligible(s: *const Slot, host_model: usize) bool {
    if (!s.joinsTick()) return false;
    if (s.hostedNeedsToplevel()) return false;
    if (@intFromPtr(s.model) == host_model) return false;
    const h = s.model.handle orelse return false;
    if (s.ctx.vision_embeddings != null) return false;
    if (s.decodeStateConst()) |g| {
        if (g.sampling.think_bound) |tb| if (tb.wouldBeDue(g.generated_ids.items)) return false;
    }
    if (arch_handle.trunk(h).expert_stream) |eng| {
        if (!eng.allResident()) return false;
    }
    return sched.allowsHostedNarrow(s);
}

/// Fast check under `queue_mu`: whether any other resident model has an eligible narrow decoding slot.
pub fn hasReadyHostedSlot(sch: *Scheduler, host_model: usize) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.decoding.items) |s| {
        if (isHostedSlotEligible(s, host_model)) return true;
    }
    return false;
}

fn armFillWaitFor(ctx: *FillWaitCtx, model: *const LoadedModel) ?expert_stream_mod.FillWaitGuard {
    if (!isStreamedModel(model)) return null;
    return expert_stream_mod.armFillWaitHook(.{
        .ctx = ctx,
        .host_model = @intFromPtr(model),
        .has_ready = FillWaitCtx.hasReady,
        .yield_tick = FillWaitCtx.yieldTick,
        .note_overshoot = FillWaitCtx.noteOvershoot,
    });
}

/// Executes ONE strictly narrow decode tick of another resident model while `host_model` is suspended waiting on
/// an SSD expert fill. Switches and restores the engine turn, bumps `work_epoch`, credits `h_ns` to the hosted
/// slots and `model_share`, and NEVER runs prefill, wide forwards, load/unload/evict, or cull/commit/releaseParked.
pub fn runHostedNarrowTick(
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_model: usize,
) ?u64 {
    return runHostedNarrowTickWith(sch, model_share, host_model, {}, struct {
        fn run(_: void, s: *Scheduler, slots: []*Slot) u64 {
            var decode_sw = io_util.Stopwatch.init(s.io);
            const target = slots[0].model;
            const turn = arch_handle.turnFor(target.handle, target.config);
            defer turn.end();
            const was_hosted = s.in_hosted_tick;
            s.in_hosted_tick = true;
            defer s.in_hosted_tick = was_hosted;
            const had_err = mlx.errorPending();
            s.beginTickJoined();
            defer s.publishTickJoined();
            defer for (slots) |slot| slot.clearEpochMoved();
            runHostedSideTick(s, slots) catch |err| scheduler_mod.failTick(slots, err, "[hosted]");
            // Flush any open Cooler pass before `turn.end()` leaves the hosted model's turn.
            if (mlx.engine.hasOpenPass()) mlx.engine.submit() catch |err| {
                mlx.engine.close();
                scheduler_mod.failTick(slots, err, "[hosted]");
            };
            mlx.checkLatch() catch |err| scheduler_mod.failTick(slots, err, "[hosted]");
            mlx.dropLatchedErrorUnless(had_err);
            return decode_sw.read();
        }
    }.run);
}

pub fn runHostedSideTick(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;
    defer scheduler_mod.publishLiveTokens(sch.metrics, active);
    for (active) |s| {
        s.enterEpoch(sch.work_epoch);
        s.setSpecCostSolo(false);
    }
    try scheduler_mod.runSideTick(sch, active);
}

pub fn runHostedNarrowTickWith(
    sch: *Scheduler,
    model_share: *sched_policy.ModelDecodeShare,
    host_model: usize,
    runner_ctx: anytype,
    comptime run_fn: fn (@TypeOf(runner_ctx), *Scheduler, []*Slot) u64,
) ?u64 {
    var picked_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var picked_n: usize = 0;
    var chosen_model: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var model_ids: [sched_policy.MAX_DECODE_MODELS]usize = undefined;
        var model_count: usize = 0;
        for (sch.decoding.items) |s| {
            if (!isHostedSlotEligible(s, host_model)) continue;
            const id = @intFromPtr(s.model);
            const seen = for (model_ids[0..model_count]) |m| {
                if (m == id) break true;
            } else false;
            if (!seen and model_count < model_ids.len) {
                model_ids[model_count] = id;
                model_count += 1;
            }
        }
        if (model_count == 0) return null;
        chosen_model = model_share.pickHosted(model_ids[0..model_count]) orelse return null;
        for (sch.decoding.items) |s| {
            if (!isHostedSlotEligible(s, host_model)) continue;
            if (@intFromPtr(s.model) != chosen_model) continue;
            if (picked_n == picked_buf.len) break;
            picked_buf[picked_n] = s;
            picked_n += 1;
            _ = s.in_pass.fetchAdd(1, .acq_rel);
        }
    }
    const picked = picked_buf[0..picked_n];
    if (picked.len == 0) return null;
    defer sch.leavePassBatch(picked);
    scheduler_mod.ranOther(sch);
    const h_ns = run_fn(runner_ctx, sch, picked);
    scheduler_mod.ranOther(sch);
    model_share.record(chosen_model, h_ns);
    for (picked) |s| s.addDecodeNs(h_ns);
    sch.hosted_ticks_total += 1;
    sch.hosted_ns_total +|= h_ns;
    return h_ns;
}

/// One unit of a request's prefill (`SlotPrefill`). No latch outlives it, whatever its exit: a failure is its settled
/// error, and a latch a step it handled left fails the prefill here, not another request's tick. A unit that fails
/// leaves the prefill as it was before its first unit.
pub fn prefillUnit(sch: *Scheduler, slot: *Slot) !PrefillStep {
    return prefillUnitWithHosted(sch, slot, null, null) catch |e| return mlx.settledError(e);
}

/// Whether a packed prefill group should form for `lead`'s queued burst now: at least `PACKED_GROUP_MIN_ROWS`
/// eligible unstarted prompts of `lead` are admitted. The group's joint forward then replaces
/// `PACKED_GROUP_MIN_ROWS` serial short prefills — the x8 worst-TTFT slope.
fn packedGroupWorthFormingFor(slots: []const *Slot, lead: *const LoadedModel) bool {
    var n: usize = 0;
    for (slots) |slot| {
        if (slot.model != lead) continue;
        if (!sched.packedPrefillEligible(slot)) continue;
        n += 1;
        if (prefill_job.canPackRows(n)) return true;
    }
    return false;
}

/// The recruit chain's context: the scheduler, the loop state, and the lead model whose members may still join.
/// Stored on `Scheduler.packed_recruit_ctx` (set at formation) so `prefillUnitWithHosted` can hand its address
/// to every member job without threading `LoopState` through the settled-unit path.
pub const PackedRecruitCtx = @import("state.zig").PackedRecruitCtx;

fn slotInPackedGroup(slot: *const Slot, group_raw: *const anyopaque) bool {
    const group: *const prefill_job.PackedGroup = @ptrCast(@alignCast(group_raw));
    if (slot.prefillDriver()) |sp| {
        if (sp.activeJob()) |job| return group.member(job);
    }
    return false;
}

/// Runs the next queued member's prefill unit so its `PrefillJob.step` arrives at the group (which then holds its
/// spans) before the joint forwards run. One unit exactly — the member's own chunk step arrives and reads its span.
fn packedRecruit(ctx_raw: *anyopaque) void {
    const ctx: *PackedRecruitCtx = @ptrCast(@alignCast(ctx_raw));
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.sch));
    const loop: *LoopState = @ptrCast(@alignCast(ctx.loop));
    const group = loopPackedGroup(loop) orelse return;
    while (!group.done and group.n < prefill_job.PACKED_GROUP_MAX_ROWS and loop.packed_visited_n < trunk_max_batch_rows) {
        if (packedRestoreBusy(ctx.lead)) break;
        const next: ?*Slot = blk: {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            break :blk queue_ops.pickPackedRecruitSlot(
                sch.prefilling.items,
                ctx.lead,
                loop.packed_visited[0..loop.packed_visited_n],
                group.n,
                group.chunk_tokens,
                group.max_tokens,
                sched.packedPrefillTokens,
                slotInPackedGroup,
                group,
            );
        };
        const slot = next orelse return;
        loop.packed_visited[loop.packed_visited_n] = slot;
        loop.packed_visited_n += 1;
        loop.packed_recruit_depth += 1;
        defer loop.packed_recruit_depth -= 1;
        _ = runPrefillSlot(sch, loop, slot);
        if (packedRestoreBusy(ctx.lead)) break;
    }
}

const trunk_max_batch_rows: usize = @import("../trunk.zig").MAX_BATCH_ROWS;

/// Opens a fresh packed group in `loop` (reusing its storage) and wires it into `sch` so the jobs about to be
/// planned carry it. The group stays open across members' yield-before-finish until every span is read; the
/// caller clears `sch.packed_group` when the last member's prefill ends (`closePackedGroupIfDone`).
fn openPackedGroup(sch: *Scheduler, loop: *LoopState, max_tokens: usize) !*prefill_job.PackedGroup {
    const group = loopPackedGroup(loop) orelse blk: {
        const g = try sch.allocator.create(prefill_job.PackedGroup);
        g.* = .{};
        break :blk g;
    };
    group.resetForOpen(max_tokens);
    loop.packed_group = group;
    sch.packed_group = group;
    return group;
}

/// Clears the scheduler's packed-group pointer once the group is done and every member's spans were taken
/// (checked inline on `row.prefilled`, never dereferencing `row.job` which dies when a member enters decode),
/// or when an opened group never recruited any member (e.g. lead cancelled or 1-token prompt).
pub fn closePackedGroupIfDone(sch: *Scheduler, loop: *LoopState) void {
    const group = loopPackedGroup(loop) orelse return;
    // A failed flush releases every span. Outer arrivals still need to read group.failed.
    if (loop.packed_recruit_depth != 0 or sch.packed_group != @as(?*anyopaque, group)) return;
    if (!group.done and group.n != 0) return;
    for (group.rows[0..group.n]) |*row| {
        if (row.prefilled.next < row.prefilled.n_spans) return;
    }
    group.deinit();
    sch.packed_group = null;
}

fn waitingForPrefix(raw: *anyopaque, slot_raw: *anyopaque, pos: usize) bool {
    const sch: *Scheduler = @ptrCast(@alignCast(raw));
    const lead: *Slot = @ptrCast(@alignCast(slot_raw));
    if (pos < sched_policy.BURST_PREFILL_TOKENS) return false;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const hc = if (lead.model.prefix_cache) |*h| h else return false;
    const job = lead.prefillDriver().?.activeJobConst().?;
    for (sch.pending.items[0..@min(sch.pending.items.len, admission.CAND_MAX)]) |s| {
        const shared = admission.sharedPrefill(lead, s);
        if (shared == 0) continue;
        if (job.shareTarget(shared) == pos) return true;
        // Interior RAM points leave with the job, while the SSD grid outlives it.
        if (canLendPrefix(hc, false) and job.pos == job.loop_end) return true;
    }
    return false;
}

fn canLendPrefix(hc: *const @import("../prefix_cache_client.zig").HotPrefixCache, retry: bool) bool {
    if (!hc.ram_enabled and !hc.seats_ram_enabled) return false;
    if (hc.disk) |*d| return !d.kvp_required and (retry or !hc.ssd_first or d.writer == null);
    return true;
}

pub fn prefillSource(sch: *Scheduler, slot: *Slot) ?prefill_driver.PrefillSource {
    const hc = if (slot.model.prefix_cache) |*h| h else return null;
    const driver = slot.prefillDriver();
    if (driver) |sp| if (!sp.isRestoring()) return null;
    if (!canLendPrefix(hc, driver != null)) return null;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    var best: ?prefill_driver.PrefillSource = null;
    for (sch.prefilling.items) |lead| {
        if (lead == slot) continue;
        // Deferred media yields between lookup and `growToReservation`; never leave a KVCache
        // `shared_view` pinning a live producer's buffers across that yield.
        if (slot.deferred_media != null and lead.cache.step > 0) continue;
        const sp = lead.prefillDriver() orelse continue;
        const job = sp.activeJobConst() orelse continue;
        const limit = admission.sharedPrefill(lead, slot);
        if (limit == 0) continue;
        for (job.ssm_checkpoints.items) |*point| {
            if (point.pos > limit or (best != null and point.pos <= best.?.point.pos)) continue;
            if (!job.canBorrowCheckpoint(point)) continue;
            best = .{
                .job = job,
                .tokens = lead.full_prompt,
                .point = point,
                .limit = limit,
                .has_tools = lead.has_tools,
                .vision_key = lead.vision_key,
                .media_start = lead.media_start,
                .media_chain = lead.media_chain,
            };
        }
    }
    return best;
}

pub fn prefillUnitWithHosted(
    sch: *Scheduler,
    slot: *Slot,
    model_share_opt: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) !PrefillStep {
    var host = sch.prefillHost();
    host.readers = .{ .scheduler = sch, .slot = slot, .waiting = waitingForPrefix };
    // A failed stepped read retries with SSD off. Reacquire the source, never keep a loan between ticks.
    host.source = prefillSource(sch, slot);
    if (host.packed_group) |group| {
        // Only hand the open packed group to an eligible unstarted slot of the lead model; ineligible
        // (vision/M-RoPE/logprobs/long) or other-model slots must never contaminate the group.
        if (!group.done and slot.model == sch.packed_recruit_ctx.lead and sched.packedPrefillEligible(slot)) {
            host.packed_recruit = packedRecruit;
            host.packed_recruit_ctx = &sch.packed_recruit_ctx;
        } else {
            host.packed_group = null;
        }
    }
    const sv = scheduler_mod.slotPrefillView(slot);
    const sp = try SlotPrefill.of(&host, &sv);
    var local_share: sched_policy.ModelDecodeShare = .{};
    var fill_ctx: FillWaitCtx = .{
        .sch = sch,
        .model_share = model_share_opt orelse &local_share,
    };
    var sw = io_util.Stopwatch.init(sch.io);
    var timing_recorded = false;
    const recordTiming = struct {
        fn run(s_p: *SlotPrefill, watch: *const io_util.Stopwatch, fc: *const FillWaitCtx, out: ?*u64) void {
            const wall_ns = watch.read();
            const h_ns = fc.hosted_ns;
            const overshoot_ns = fc.hosted_overshoot_ns;
            // Only subtract wall-clock overshoot past the SSD fill wait from `sp.ns`; keep full `h_ns` for
            // `sp.hosted_ns` and `DecodeShare.prefillRan` interleave accounting.
            s_p.ns +|= wall_ns -| overshoot_ns;
            s_p.hosted_ns +|= h_ns;
            if (fc.hosted_ticks > 0) s_p.interleaved = true;
            if (out) |p| p.* = h_ns;
        }
    }.run;
    defer if (!timing_recorded) recordTiming(sp, &sw, &fill_ctx, hosted_ns_out);
    const step = blk: {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        const fill_guard = armFillWaitFor(&fill_ctx, slot.model);
        defer if (fill_guard) |g| g.end();
        const result = sp.phases(&host, &sv);
        // No `errdefer`: the error leaves this block as a value, which runs none.
        if (result) |_| {} else |_| sp.reset(&sv, &scheduler_mod.prefill_hooks);
        break :blk result;
    } catch |e| return e;
    mlx.checkLatch() catch |e| {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        sp.reset(&sv, &scheduler_mod.prefill_hooks);
        return e;
    };
    sp.publish(&sv);
    if (step == .done) {
        recordTiming(sp, &sw, &fill_ctx, hosted_ns_out);
        timing_recorded = true;
        // The units' own time: what ran between them is billed to the streams it ran for.
        slot.prefill_ns = prefill_driver.prefillComputeNs(sp.ns, slot.restore_ns);
        if (sp.hosted_ns > 0) log.debug("[interleave] prefill {d} ms, hosted decode {d} ms\n", .{
            slot.prefill_ns / std.time.ns_per_ms, sp.hosted_ns / std.time.ns_per_ms,
        });
        scheduler_mod.closePrefill(slot);
        _ = slot.enterDecoding();
    }
    return step;
}

/// A request's prefill run whole: its units in turn, and after an encode step or a chunk that is not its last the
/// ticks the loop owes the streams decoding. For a harness that holds the slot itself and counts those ticks; the loop
/// picks among several prefills and pays after every unit, the lookup too (`loopUnit`).
pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {
    defer scheduler_mod.closePrefill(slot);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;
    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(sch.allocator);
    while (true) {
        var sw = io_util.Stopwatch.init(sch.io);
        var hosted_ns: u64 = 0;
        const step = blk: {
            defer {
                scheduler_mod.ranOther(sch);
                scheduler_mod.cullDecoding(sch);
            }
            break :blk prefillUnitWithHosted(sch, slot, &model_share, &hosted_ns) catch |e| return mlx.settledError(e);
        };
        if (step == .done) return;
        share.prefillRan(sw.read() -| hosted_ns);
        // `runPrefill` honors its harness contract: interleave decode ticks only after an encode step or a non-last
        // chunk, not after lookup or the pre-`finish()` yield on `.prefix_done` (which `loopUnit` pays for).
        const sp = slot.prefillDriver().?;
        const at_last_chunk = sp.isPrefixDone();
        if (sp.looked_up or at_last_chunk) continue;
        while (prefillInterleaveEnabled() and !slot.cancelled.load(.acquire)) {
            const counts = blk: {
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                var n_dec: usize = 0;
                for (sch.decoding.items) |s| {
                    if (!s.cancelled.load(.acquire)) n_dec += 1;
                }
                var n_pref: usize = 0;
                for (sch.prefilling.items) |s| {
                    if (!s.cancelled.load(.acquire)) n_pref += 1;
                }
                break :blk .{ .n_dec = n_dec, .n_pref = @max(n_pref, 1) };
            };
            if (!share.owed(scheduler_mod.prefillDecodeShareFor(counts.n_dec, counts.n_pref))) break;
            if (!decodeTick(sch, &active, &share, &model_share, &last_decode_model, slot)) break;
        }
    }
}
