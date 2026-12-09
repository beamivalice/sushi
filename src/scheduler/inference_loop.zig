//! Acyclic leaf owning the inference-thread main loop, prefill unit scheduling &
//! execution, decode tick cadence/fairness (`LoopState`), and hosted narrow decode
//! ticks during SSD expert-fill waits (`FillWaitCtx`).
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../model_load.zig`, `../slot_outcome.zig`, `../vision_queue.zig`,
//! or architecture modules. Concrete `Scheduler`, `Slot`, and hooks are supplied by
//! `src/scheduler.zig` via `Deps`.
const std = @import("std");
const arch_handle = @import("../arch/handle.zig");
const control_plane = @import("control_plane.zig");
const expert_stream_mod = @import("../expert_stream.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const metrics_mod = @import("../metrics.zig");
const mlx = @import("../mlx.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefill_driver = @import("prefill_driver.zig");
const prefix_cache_admin = @import("../prefix_cache_admin.zig");
const sched_policy = @import("../sched_policy.zig");
const sleep_inhibit = @import("../sleep_inhibit.zig");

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

pub fn InferenceLoopFor(comptime Deps: type) type {
    const Scheduler = Deps.Scheduler;
    const Slot = Deps.Slot;
    const SlotPrefill = Deps.SlotPrefill;
    const LoadRequest = Deps.LoadRequest;
    const AdminQueue = Deps.AdminQueue;
    const AdminCmd = Deps.AdminCmd;
    const LoadParams = Deps.LoadParams;

    return struct {
        pub const ThreadCtx = struct {
            scheduler: *Scheduler,
            params: LoadParams,
        };

        /// The loop's state across its passes.
        pub const LoopState = struct {
            active: std.ArrayList(*Slot) = .empty,
            /// What the streams decoding are owed since the last prefill unit.
            share: sched_policy.DecodeShare = .{},
            /// Wall-time deficit tracker across active decoding models (single-model bypasses).
            model_share: sched_policy.ModelDecodeShare = .{},
            /// Last model identity ticked by `decodeTick`; switching models advances `work_epoch` so cross-model
            /// ticks never pollute `EpochClock` / MTP timing samples.
            last_decode_model: ?usize = null,
            /// The slot that unit was, while its prefill still runs.
            paid_for: ?*Slot = null,
        };

        pub const FillWaitCtx = struct {
            sch: *Scheduler,
            model_share: *sched_policy.ModelDecodeShare,
            host_slots: []const *Slot = &.{},
            hosted_ns: u64 = 0,
            hosted_overshoot_ns: u64 = 0,
            hosted_ticks: u64 = 0,

            fn hasReady(ctx_: *anyopaque, host_model: usize) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_));
                return hasReadyHostedSlot(self.sch, host_model);
            }

            fn yieldTick(ctx_: *anyopaque, host_model: usize) ?u64 {
                const self: *@This() = @ptrCast(@alignCast(ctx_));
                const ns = runHostedNarrowTick(self.sch, self.model_share, host_model) orelse return null;
                self.hosted_ns +|= ns;
                self.hosted_ticks += 1;
                // Mark suspended decode slots epoch-moved and non-solo so intra-tick speculative round timers
                // (DFly2/DSpark/DFlash/MTP) never record a round polluted by hosted ticks into their cost models.
                for (self.host_slots) |hs| if (hs.legacy_gen) |*g| {
                    g.epoch_moved = true;
                    g.spec_cost_solo = false;
                };
                return ns;
            }

            pub fn noteOvershoot(ctx_: *anyopaque, overshoot_ns: u64) void {
                const self: *@This() = @ptrCast(@alignCast(ctx_));
                self.hosted_overshoot_ns +|= overshoot_ns;
            }
        };

        fn attachLoadedProfiles(handle: ?arch_handle.Handle, verify_tp: bool) !void {
            const h = handle orelse return;
            const profiles = @import("../adaptive_config.zig").active_profiles.load(.acquire);
            @import("../arch/adaptive.zig").attachProfiles(arch_handle.trunk(h), profiles);
            if (!verify_tp) return;
            const tp = @import("../tp.zig");
            if (!tp.configured() or tp.isLost()) return;
            const fp: [32]u8 = if (profiles) |reg| reg.fingerprint() else @splat(0);
            var leader_fp = fp;
            try tp.bcastBytes(&leader_fp);
            if (try tp.minU32(@intFromBool(std.mem.eql(u8, &leader_fp, &fp))) == 0) {
                return error.SushiTpConfigMismatch;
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
                Deps.signalStarted(sch);
            } else {
                // Startup load runs before the wait loop can acquire.
                sleep_inhibit.setActive(true);
                sch.beginModelLoad();
                if (Deps.doLoadOnInferenceThread(sch, params)) |_| {
                    if (attachLoadedProfiles(params.entry.handle, true)) |_| {
                        sch.syncModelRuntime();
                        log.info("Model ready (loaded on inference thread).\n", .{});
                        Deps.signalStarted(sch);
                        if (Deps.runTpFollowerIfNeeded(params.entry.handle)) return;
                    } else |err| {
                        sch.syncModelRuntime();
                        Deps.recordLoadError(sch, @errorName(err));
                        sch.registry.mutex.lockUncancelable(sch.io);
                        sch.registry.markErrorLocked(params.entry, @errorName(err));
                        sch.registry.mutex.unlock(sch.io);
                        Deps.signalStarted(sch);
                        return;
                    }
                } else |err| {
                    sch.syncModelRuntime();
                    Deps.recordLoadError(sch, @errorName(err));
                    sch.registry.mutex.lockUncancelable(sch.io);
                    sch.registry.markErrorLocked(params.entry, @errorName(err));
                    sch.registry.mutex.unlock(sch.io);
                    Deps.signalStarted(sch);
                    return;
                }
            }

            // The GPU warm window (`--gpu-warm-secs`): open since the last pass that ran a prefill or a
            // decode tick (`worked`).
            var warm_since: ?io_util.Stopwatch = null;
            var warm_ticks: u32 = 0;
            var live_idle_since: ?io_util.Stopwatch = null;
            // A model that just loaded opens the warm window, as a finished request does: idle, the pack's wired pages go.
            var worked = !params.no_initial_load;
            var loop: LoopState = .{};
            defer loop.active.deinit(sch.allocator);
            while (!sch.shutdown.load(.acquire)) {
                // 0a. Drain slots queued for cleanup. Conn threads hand finished
                //     slots here in `complete()` — we own the mlx stream binding,
                //     so freeing per-slot KVCache + vision_embeddings + ssm_entries
                //     is safe here even though those slots' arrays might trigger
                //     real GPU memory release on refcount-zero.
                var cleanup_batch: [16]*Slot = undefined;
                var cleanup_n: usize = 0;
                var abandoned: ?*Slot = null;
                var orphan_vision: [Deps.orphan_vision_cap]mlx.mlx_array = undefined;
                var orphan_vision_n: usize = 0;
                // Phase D: admin drain. Process ONE control-plane command per tick — load/unload
                // are heavy (~seconds) and re-check the loop between them.
                var admin_cmd: ?AdminCmd = null;
                {
                    sch.queue_mu.lockUncancelable(sch.io);
                    defer sch.queue_mu.unlock(sch.io);
                    const teardown = Deps.takeTeardownLocked(sch, &cleanup_batch);
                    cleanup_n = teardown.cleanup_n;
                    abandoned = teardown.abandoned;
                    orphan_vision_n = Deps.takeOrphanedVisionLocked(sch, &orphan_vision);
                    admin_cmd = teardown.admin;
                }
                Deps.drainSlots(sch, cleanup_batch[0..cleanup_n]);
                Deps.destroyAbandoned(abandoned);
                if (orphan_vision_n > 0) {
                    // An orphaned encode has no model left to turn to: an array of MLX's is freed in a turn of MLX's, and one
                    // of the engine's is freed by the engine on either side.
                    const turn = mlx.engine.turnTo(false);
                    defer turn.end();
                    for (orphan_vision[0..orphan_vision_n]) |ve| Deps.freeVisionArray(ve);
                }
                const AdminHandlers = struct {
                    fn runLoad(raw: *anyopaque, req: *LoadRequest) bool {
                        const s: *Scheduler = @ptrCast(@alignCast(raw));
                        s.beginModelLoad();
                        const ok = Deps.runLoadRequest(s, req);
                        if (ok) attachLoadedProfiles(req.entry.handle, false) catch {};
                        s.syncModelRuntime();
                        return ok;
                    }
                    fn runUnload(raw: *anyopaque, req: *UnloadRequest) void {
                        const s: *Scheduler = @ptrCast(@alignCast(raw));
                        // Capture `entry` before `runUnloadRequest` signals `req.done`: `req` lives on the caller's stack.
                        const entry = req.entry;
                        Deps.runUnloadRequest(s, req);
                        s.onModelUnloaded(entry);
                    }
                    fn runClear(raw: *anyopaque, req: *prefix_cache_admin.ClearRequest) void {
                        Deps.runPrefixClear(@ptrCast(@alignCast(raw)), req);
                    }
                };
                const admin_res: control_plane.CommandResult = if (admin_cmd) |cmd| AdminQueue.runCommand(cmd, .{
                    .ctx = sch,
                    .run_load = AdminHandlers.runLoad,
                    .run_unload = AdminHandlers.runUnload,
                    .run_clear = AdminHandlers.runClear,
                }) else .{};
                worked = admin_res.worked or worked;
                Deps.rearmDeclinedTiers(sch);
                if (admin_res.budget_changed) Deps.reviseHotCacheBudgets(sch);
                if (cleanup_n > 0 or abandoned != null or orphan_vision_n > 0 or admin_cmd != null) Deps.ranOther(sch);
                switch (gpuWarmBeforePark(worked, admin_res.unloaded)) {
                    .keep => {},
                    .restart => warm_since = io_util.Stopwatch.init(sch.io),
                    .close => warm_since = null,
                }
                if (worked or admin_res.unloaded) {
                    warm_ticks = 0;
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
                    while (!Deps.hasWorkPendingLocked(sch) and !Deps.rearmCheckDue(sch) and !sch.shutdown.load(.acquire)) {
                        // No later tick runs while parked, so release here.
                        sleep_inhibit.setActive(false);
                        sch.parked = true;
                        defer sch.parked = false;
                        if (effectiveGpuWarmParkNs(if (warm_since) |sw| sw.read() else null, warm_ns)) |park_ns| {
                            const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(park_ns)),
                                .clock = .awake,
                            } })) |_| false else |err| err == error.Timeout;
                            if (timed_out and gpuWarmTickDue(Deps.hasWorkPendingLocked(sch), if (warm_since) |sw| sw.read() else null, warm_ns)) {
                                if (warm_ticks == 0) log.debug("[gpu-warm] keeping the GPU awake for {d} s\n", .{warm_secs});
                                warm_ticks += 1;
                                sch.parked = false;
                                sch.queue_mu.unlock(sch.io);
                                Deps.gpuWarmTick(sch);
                                sch.queue_mu.lockUncancelable(sch.io);
                            }
                        } else {
                            if (warm_ticks > 0) log.debug("[gpu-warm] idle window over after {d} ticks\n", .{warm_ticks});
                            warm_since = null;
                            warm_ticks = 0;
                            if (sch.live_unflushed.load(.acquire)) {
                                const flush_ns: u64 = live_flush_idle_secs * std.time.ns_per_s;
                                if (live_idle_since == null) live_idle_since = io_util.Stopwatch.init(sch.io);
                                const elapsed = live_idle_since.?.read();
                                if (elapsed >= flush_ns) {
                                    live_idle_since = null;
                                    if (!Deps.hasWorkPendingLocked(sch)) {
                                        sch.parked = false;
                                        sch.queue_mu.unlock(sch.io);
                                        Deps.flushLiveStates(sch, "idle");
                                        sch.queue_mu.lockUncancelable(sch.io);
                                    }
                                } else {
                                    const flush_left = flush_ns - elapsed;
                                    const has_declined = sch.tiers_declined.load(.acquire) > 0;
                                    const rearm_wait: u64 = if (has_declined)
                                        (sch.rearm.wait_ns -| sch.rearm.sw.read()) + std.time.ns_per_ms
                                    else
                                        std.math.maxInt(u64);
                                    const wait_ns = @min(flush_left, rearm_wait);
                                    const waiting_for_flush = flush_left <= rearm_wait;
                                    const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                        .raw = .fromNanoseconds(@intCast(wait_ns)),
                                        .clock = .awake,
                                    } })) |_| false else |err| err == error.Timeout;
                                    if (timed_out and !Deps.hasWorkPendingLocked(sch) and (waiting_for_flush or live_idle_since.?.read() >= flush_ns)) {
                                        live_idle_since = null;
                                        sch.parked = false;
                                        sch.queue_mu.unlock(sch.io);
                                        Deps.flushLiveStates(sch, "idle");
                                        sch.queue_mu.lockUncancelable(sch.io);
                                    }
                                }
                            } else {
                                live_idle_since = null;
                                if (sch.tiers_declined.load(.acquire) > 0) {
                                    const left = sch.rearm.wait_ns -| sch.rearm.sw.read();
                                    _ = sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                                        .raw = .fromNanoseconds(@intCast(left + std.time.ns_per_ms)),
                                        .clock = .awake,
                                    } }) catch {};
                                } else {
                                    sch.queue_cond.waitUncancelable(sch.io, &sch.queue_mu);
                                }
                            }
                        }
                    }
                    if (sch.shutdown.load(.acquire)) break;
                    // POST /metrics/enable publishes the sink from another thread; only this thread ever stores `sch.metrics`.
                    sch.metrics = metrics_mod.adoptPublished(sch.metrics, metrics_mod.current());
                    // Hold until the loop parks again.
                    sleep_inhibit.setActive(true);
                    sch.services.activity.noteActivity();

                    // If only vision/embed/cleanup/load work is pending, loop back to drain it.
                    if (sch.pending.items.len == 0 and sch.decoding.items.len == 0 and sch.prefilling.items.len == 0) continue;
                }
                n_prefill = Deps.admitPending(sch);

                if (sch.model_runtime.budget_revise_sw) |sw| {
                    if (sw.read() > BUDGET_REVISE_WINDOW_NS) sch.model_runtime.clearBudgetRevise();
                    if (n_prefill > 0) Deps.reviseHotCacheBudgets(sch);
                }

                // 2. One unit of work, then back to the cleanup and the admission above: a tick of the streams decoding, or
                //    one unit of one request's prefill. The inference thread is the sole mlx caller, and nothing re-enters
                //    this loop.
                worked = loopUnit(sch, &loop);
            }
            endPrefilling(sch);
            if (sch.adaptive_exit) |cb| cb.run(cb.ctx);
            Deps.flushLiveStates(sch, "shutdown");
            Deps.flushImatrixCaptures(sch);
        }

        /// The loop stops with requests still prefilling (a shutdown cancelled them): each one's pass ends here, so its
        /// connection can complete it.
        pub fn endPrefilling(sch: *Scheduler) void {
            while (true) {
                sch.queue_mu.lockUncancelable(sch.io);
                const next: ?*Slot = if (sch.prefilling.items.len > 0) sch.prefilling.items[0] else null;
                sch.queue_mu.unlock(sch.io);
                const slot = next orelse return;
                Deps.closePrefill(slot);
                {
                    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
                    defer turn.end();
                    Deps.finishSlot(sch, slot, "cancelled");
                }
                Deps.endPrefillPass(sch, slot);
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
                return decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, null);
            }
            // The streams decoding are paid first, unless a client left its prefill: its connection waits on the next unit.
            if (!waiting.left and loop.share.owed(Deps.prefillDecodeShareFor(waiting.n_dec, waiting.n_pref)) and decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, loop.paid_for)) return true;
            const slot = pickPrefillSlot(sch) orelse {
                loop.paid_for = null;
                return false;
            };
            // A slot cancelled before its first unit: finishSlot (not raw markFinished) so the metrics sink counts the
            // cancellation; safe pre-prefill, since the commit no-ops with legacy_gen == null.
            if (slot.prefillDriver() == null and slot.cancelled.load(.acquire)) {
                if (loop.paid_for == slot) loop.paid_for = null;
                {
                    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
                    defer turn.end();
                    Deps.finishSlot(sch, slot, "cancelled");
                }
                Deps.endPrefillPass(sch, slot);
                Deps.ranOther(sch);
                return true;
            }
            var sw = io_util.Stopwatch.init(sch.io);
            var hosted_ns: u64 = 0;
            const outcome = prefillUnitSettledWith(sch, slot, &loop.model_share, &hosted_ns);
            Deps.ranOther(sch);
            // Preserve remaining owed decode ticks and GPU-tail attribution when a different prefill exited on cancellation.
            if (outcome != .cancelled) {
                // With the interleave off the streams tick once when a prefill has ended, never inside one.
                if (prefillInterleaveEnabled()) loop.share.prefillRan(sw.read() -| hosted_ns) else if (outcome == .done) loop.share.prefillRan(0);
            }
            switch (outcome) {
                .more => loop.paid_for = slot,
                .done => {
                    loop.paid_for = null;
                    Deps.endPrefillPass(sch, slot);
                },
                .cancelled => {
                    if (loop.paid_for == slot) loop.paid_for = null;
                    Deps.endPrefillPass(sch, slot);
                },
            }
            // A stream that ended outside a tick (cancelled, or finished by its connection) leaves `decoding` now.
            Deps.cullDecoding(sch);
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
                const is_restoring = if (sp) |d| d.lookup != null else false;
                const is_prefix_done = if (sp) |d| (if (d.job) |*j| j.phase == .prefix_done else false) else false;
                scan.observe(i, slot.request_id, slot.cancelled.load(.acquire), sp != null, is_restoring, is_prefix_done);
            }
            const whole = !prefillInterleaveEnabled();
            const at = scan.pick(whole) orelse blk: {
                const waiting = all[0..@min(all.len, sched_policy.MAX_BATCH_GROUP * 2)];
                var cands: [sched_policy.MAX_BATCH_GROUP * 2]sched_policy.PrefillCand = undefined;
                for (waiting, 0..) |slot, i| {
                    cands[i] = .{ .remaining = Deps.prefillUnitsLeft(slot), .passed = slot.prefillPassed(), .arrival = slot.request_id };
                }
                break :blk sched_policy.pickPrefill(cands[0..waiting.len]) orelse return null;
            };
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
                    Deps.finishSlot(sch, slot, "cancelled");
                    return .cancelled;
                }
                const sp = slot.prefillDriver() orelse {
                    Deps.failPrefill(slot, err);
                    return .done;
                };
                if (err == error.QsaHistoryGap and !sp.qsa_gap_retried) {
                    _ = mlx.settledErrorName(err);
                    if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after QSA history gap\n", .{recovered});
                    const sv = Deps.slotPrefillView(slot);
                    sp.retryQsaHistoryGap(&sv, Deps.prefill_hooks);
                    return .more;
                }
                Deps.failPrefill(slot, err);
                return .done;
            };
            if (step == .more) return .more;
            if (Deps.postPrefillTerminal(sch, slot)) return .done;
            // Exact time-to-first-token: elapsed from request arrival
            // (Slot.init, pre-queue-wait) to prefill completion. Captured
            // here rather than derived by subtraction in finishSlot, so a
            // slot that finishes mid-tick can't skew it (metrics TTFT fix).
            slot.first_token_ns = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
            sch.queue_mu.lockUncancelable(sch.io);
            sch.decoding.append(sch.allocator, slot) catch |err| {
                sch.queue_mu.unlock(sch.io);
                slot.markError(mlx.settledErrorName(err));
                Deps.releaseNativeState(slot);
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
                    Deps.runDecodeTick(s, slots) catch |err| Deps.failTick(slots, err, "[scheduler]");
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
                    active.append(sch.allocator, s) catch break;
                    _ = s.in_pass.fetchAdd(1, .acq_rel);
                }
            }
            defer sch.leavePassBatch(active.items);
            if (active.items.len > 0) {
                if (tick_model) |tm| {
                    if (last_decode_model.* != null and last_decode_model.*.? != tm) Deps.ranOther(sch);
                    last_decode_model.* = tm;
                } else {
                    if (last_decode_model.* != null) Deps.ranOther(sch);
                    last_decode_model.* = null;
                }
                const tick_ns = blk: {
                    if (fill_ctx_opt) |fc| {
                        fc.hosted_ns = 0;
                        fc.hosted_overshoot_ns = 0;
                        fc.hosted_ticks = 0;
                        fc.host_slots = active.items;
                    }
                    defer if (fill_ctx_opt) |fc| {
                        fc.host_slots = &.{};
                    };
                    const fill_guard = if (fill_ctx_opt) |fc|
                        if (tick_model != null) armFillWaitFor(fc, active.items[0].model) else null
                    else
                        null;
                    defer if (fill_guard) |g| g.end();
                    break :blk run_fn(runner_ctx, sch, active.items);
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
                for (active.items) |s| s.addDecodeNs(own_ns);
                if (paying) |sp| {
                    sp.ns +|= unit_ns;
                    sp.hosted_ns +|= own_ns +| hosted_ns;
                    if (!sp.interleaved) log.debug("[interleave] engaged: decode ticks between prefill chunks\n", .{});
                    sp.interleaved = true;
                }
            } else sch.resetJoinedGauge();
            Deps.cullDecoding(sch);
            // A request that ended outside the tick (during prefill, or cancelled) moved the total too.
            Deps.publishLiveTokens(sch.metrics, active.items);
            return active.items.len > 0;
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
            if (s.legacy_gen) |*g| {
                if (g.sampling.think_bound) |tb| if (tb.wouldBeDue(g.generated_ids.items)) return false;
            }
            if (arch_handle.trunk(h).expert_stream) |eng| {
                if (!eng.allResident()) return false;
            }
            return Deps.allowsHostedNarrow(s);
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
                    defer for (slots) |slot| if (slot.legacy_gen) |*g| {
                        g.epoch_moved = false;
                    };
                    runHostedSideTick(s, slots, Deps.slotOnEngine(slots[0])) catch |err| Deps.failTick(slots, err, "[hosted]");
                    // Flush any open Cooler pass before `turn.end()` leaves the hosted model's turn.
                    if (mlx.engine.hasOpenPass()) mlx.engine.submit() catch |err| {
                        mlx.engine.close();
                        Deps.failTick(slots, err, "[hosted]");
                    };
                    mlx.checkLatch() catch |err| Deps.failTick(slots, err, "[hosted]");
                    mlx.dropLatchedErrorUnless(had_err);
                    return decode_sw.read();
                }
            }.run);
        }

        pub fn runHostedSideTick(sch: *Scheduler, active: []*Slot, own: bool) !void {
            if (active.len == 0) return;
            defer Deps.publishLiveTokens(sch.metrics, active);
            for (active) |s| {
                if (s.legacy_gen) |*g| g.enterEpoch(sch.work_epoch);
                if (s.legacy_gen) |*g| g.spec_cost_solo = false;
            }
            try Deps.runSideTick(sch, active, own);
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
            Deps.ranOther(sch);
            const h_ns = run_fn(runner_ctx, sch, picked);
            Deps.ranOther(sch);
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

        pub fn prefillUnitWithHosted(
            sch: *Scheduler,
            slot: *Slot,
            model_share_opt: ?*sched_policy.ModelDecodeShare,
            hosted_ns_out: ?*u64,
        ) !PrefillStep {
            const host = Deps.prefillHost(sch);
            const sv = Deps.slotPrefillView(slot);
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
                if (result) |_| {} else |_| sp.reset(&sv, Deps.prefill_hooks);
                break :blk result;
            } catch |e| return e;
            mlx.checkLatch() catch |e| {
                const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
                defer turn.end();
                sp.reset(&sv, Deps.prefill_hooks);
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
                Deps.closePrefill(slot);
                _ = slot.enterDecoding();
            }
            return step;
        }

        /// A request's prefill run whole: its units in turn, and after an encode step or a chunk that is not its last the
        /// ticks the loop owes the streams decoding. For a harness that holds the slot itself and counts those ticks; the loop
        /// picks among several prefills and pays after every unit, the lookup too (`loopUnit`).
        pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {
            defer Deps.closePrefill(slot);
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
                        Deps.ranOther(sch);
                        Deps.cullDecoding(sch);
                    }
                    break :blk prefillUnitWithHosted(sch, slot, &model_share, &hosted_ns) catch |e| return mlx.settledError(e);
                };
                if (step == .done) return;
                share.prefillRan(sw.read() -| hosted_ns);
                // `runPrefill` honors its harness contract: interleave decode ticks only after an encode step or a non-last
                // chunk, not after lookup or the pre-`finish()` yield on `.prefix_done` (which `loopUnit` pays for).
                const sp = slot.prefillDriver().?;
                const at_last_chunk = if (sp.job) |*j| j.phase == .prefix_done else false;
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
                    if (!share.owed(Deps.prefillDecodeShareFor(counts.n_dec, counts.n_pref))) break;
                    if (!decodeTick(sch, &active, &share, &model_share, &last_decode_model, slot)) break;
                }
            }
        }
    };
}
