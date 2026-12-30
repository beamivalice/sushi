//! Plan 01 Phase 2 — continuous-batching scheduler.
//!
//! Owns the single inference thread (the only thread that calls into mlx
//! ops; mlx 0.31.2 made GPU streams thread-local so the model weights are
//! bound to the thread that builds them in `Trunk.init`). Connection
//! threads parse HTTP, build prompt token ids, call
//! `submit()` and then loop on `Slot.waitNext()` to read generated tokens
//! one at a time. The state machines for tool-call detection, thinking
//! blocks, SSE streaming, etc. live on the connection thread, unchanged.
//!
//! Per-slot state (KVCache, moe_seq_offset, ssm_entries, vision_embeddings)
//! lives on `Slot` itself; each slot's `ForwardCtx` points at those fields,
//! and the `Generator` constructed for the slot stores the ctx so
//! `xfm.forwardWith(&self.ctx, ...)` routes through slot-local state. The
//! shared Trunk holds the weights only — single-writer-per-tick on
//! the inference thread guards correctness while many slots can be in
//! flight at once.
//!
//! Decode tick logic (the Phase 3 gate):
//!   * `active.len == 1` (the common single-stream case) → legacy path:
//!     `Generator.next` / `nextPld` / `nextDrafter` with the same lazy
//!     pipeline that today's serial path uses. Bit-identical to pre-Phase-2.
//!   * `active.len >= 2` → batched: `forwardBatchedDecode` produces N logits
//!     in one kernel pass, sampled per-slot. PLD / drafter are forced off in
//!     this path (the speculative paths assume a single in-flight slot's
//!     KV cache; expensive to interleave).
//!   * `cancelled` slots are skipped and culled from `decoding`.
//!
//! Output channel: each slot owns a dynamic token buffer (`out_buf: std.ArrayList(u32)`
//! + read cursor `out_idx`, guarded by `out_mu` with `out_cond`/`out_event`) the
//! inference thread appends into and the connection thread drains sequentially.
//! Generation end is signaled by `finished` / `error_code` / `cancelled` plus wakeup.

const std = @import("std");
const build_options = @import("build_options");
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("tensor.zig");
const arch_media = @import("arch/media.zig");
const arch_state = @import("arch/handle.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const model_mod = @import("model.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const metrics_mod = @import("metrics.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const io_util = @import("io_util.zig");

const Trunk = trunk.Trunk;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;
const slot_outcome = @import("slot_outcome.zig");
const prefix_cache_admin = @import("prefix_cache_ops.zig");
const slot_admission = @import("slot_admission.zig");
pub const state_mod = @import("scheduler/state.zig");
pub const control_plane = state_mod.control_plane;
pub const decode_tick_mod = @import("scheduler/decode_tick.zig");
pub const inference_loop_mod = @import("scheduler/inference_loop.zig");
pub const prefill_driver = state_mod.prefill_driver;
pub const prefix_ops = state_mod.prefix_ops;
pub const queue_ops_mod = @import("scheduler/queue_ops.zig");
const services_mod = state_mod.services_mod;
pub const slot_exit = @import("scheduler/slot_exit.zig");
pub const slot_mod = state_mod.slot_mod;
pub const test_harness_mod = if (build_options.test_seams) @import("scheduler/test_harness.zig") else @compileError("test_harness_mod is test-only");
pub const token_sink = state_mod.token_sink;
const vision_queue = @import("media_types.zig");
const split = @import("unit_split.zig");
const scheduler_call = @import("scheduler_call.zig");
const mlb_call = @import("model_load_billing_call.zig");
const billing_ledger = @import("billing/ledger.zig");
const sched = @import("arch/sched.zig");
const arch_prefix = @import("arch/prefix.zig");

pub const FinalizeMode = slot_mod.FinalizeMode;
pub const PrefillStep = prefill_driver.PrefillStep;
pub const SlotPrefill = prefill_driver.SlotPrefillFor(vision_queue.MediaEncode);
pub const DeferredFinish = slot_mod.DeferredFinish;
pub const EndTurnForTest = slot_mod.EndTurnForTest;
pub const NextResult = slot_mod.NextResult;
pub const PrefillProgress = slot_mod.PrefillProgress;
pub const CancelReason = slot_mod.CancelReason;
pub const CheckpointPlan = services_mod.CheckpointPlan;
pub const Services = services_mod.Services;
pub const ModelRuntime = state_mod.ModelRuntime;

pub const default_spec_hooks: services_mod.SpecHooks = .{
    .resume_after_forced = services_mod.SpecHooks.wrapResumeAfterForced(spec_dispatch.resumeAfterForced),
    .observe_plain_tick = services_mod.SpecHooks.wrapObservePlainTick(spec_dispatch.observePlainTick),
};

pub const SubmitParams = slot_mod.SubmitParams;
pub const Slot = slot_mod.Slot;
pub const ExecPhase = slot_mod.ExecPhase;
pub const freeVisionArray = vision_queue.freeVisionArray;

const SlotOpaque = prefix_ops.SlotOpaque;
const SchedOpaque = prefix_ops.SchedOpaque;

fn slotPrefixView(slot: *Slot) prefix_ops.PrefixSlot {
    const Callbacks = struct {
        fn setRestoreTier(raw: *SlotOpaque, tier: ?@import("cache_stats.zig").Source) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setRestoreTier(tier);
        }
        fn takeRestoreTier(raw: *SlotOpaque) ?@import("cache_stats.zig").Source {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.takeRestoreTier();
        }
        fn markError(raw: *SlotOpaque, name: []const u8) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.markError(name);
        }
        fn takeDeferredFinish(raw: *SlotOpaque) ?DeferredFinish {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.takeDeferredFinish();
        }
        fn enterTerminated(raw: *SlotOpaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            _ = s.enterTerminated();
        }
        fn clearCancelledPrefill(raw: *SlotOpaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.clearCancelledPrefill();
        }
        fn requestResidentBytes(raw: *SlotOpaque) u64 {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return if (s.request) |*r| r.residentBytes() else 0;
        }
        fn hasLedger(raw: *SlotOpaque) bool {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.ledger != null;
        }
    };
    return .{
        .raw = @ptrCast(slot),
        .allocator = slot.allocator,
        .model = slot.model,
        .cache = &slot.cache,
        .decode_state = slot.decodeStateSlot(),
        .ssm_entries = slot.ssm_entries,
        .full_prompt = slot.full_prompt,
        .eos_token_ids = slot.eos_token_ids,
        .media_chain = slot.media_chain,
        .ring_cps = &slot.ring_cps,
        .prefill_progress = &slot.prefill_progress,
        .facts = slot.facts,
        .share_prefill = if (slot.prefillDriver()) |sp| sp.sharedPrefix() else false,
        .vision_key = slot.vision_key,
        .cache_key = slot.cache_key,
        .no_store_prefix_cache = slot.no_store_prefix_cache,
        .media_start = slot.media_start,
        .has_tools = slot.has_tools,
        .restored_disk = &slot.restored_disk,
        .restored_entry = &slot.restored_entry,
        .restored_whole = &slot.restored_whole,
        .cached_tokens = &slot.cached_tokens,
        .finished = &slot.finished,
        .error_code = &slot.error_code,
        .cancelled = &slot.cancelled,
        .detached = &slot.detached,
        .state = &slot.state,
        .prefix_committed = &slot.prefix_committed,
        .state_released = &slot.state_released,
        .was_pad_only = slot.wasPadOnly(),
        .cancelled_salvage = slot.cancelledPrefillSalvage(),
        .set_restore_tier = Callbacks.setRestoreTier,
        .take_restore_tier = Callbacks.takeRestoreTier,
        .mark_error = Callbacks.markError,
        .take_deferred_finish = Callbacks.takeDeferredFinish,
        .enter_terminated = Callbacks.enterTerminated,
        .clear_cancelled_prefill = Callbacks.clearCancelledPrefill,
        .request_resident_bytes = Callbacks.requestResidentBytes,
        .has_ledger = Callbacks.hasLedger,
    };
}

fn slotPrefixViewOpaque(raw: *SlotOpaque) prefix_ops.PrefixSlot {
    const slot: *Slot = @ptrCast(@alignCast(raw));
    return slotPrefixView(slot);
}

fn slotPrefixViewAnyopaque(raw: *anyopaque) prefix_ops.PrefixSlot {
    const slot: *Slot = @ptrCast(@alignCast(raw));
    return slotPrefixView(slot);
}

pub fn slotPrefillView(slot: *Slot) prefill_driver.PrefillSlot {
    const Callbacks = struct {
        fn getDriver(raw: *SlotOpaque) ?*anyopaque {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.prefillDriver();
        }
        fn setDriver(raw: *SlotOpaque, drv: ?*anyopaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setPrefillDriver(if (drv) |p| @ptrCast(@alignCast(p)) else null);
        }
        fn skipPrefixCache(raw: *SlotOpaque) bool {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.skipPrefixCache();
        }
        fn setSkipPrefixCache(raw: *SlotOpaque, skip: bool) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setSkipPrefixCache(skip);
        }
        fn cancelledPrefillSink(raw: *SlotOpaque) ?*Generator.CancelledCheckpointSink {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.cancelledPrefillSink();
        }
        fn notePrefillProgress(raw: *SlotOpaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.notePrefillProgress();
        }
        fn releaseVisionAttach(raw: *SlotOpaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            const r = &(s.ledger orelse return);
            if (r.vision_attach == 0) return;
            r.vision_attach = 0;
            const cfg = s.model.config orelse return;
            const l = cfg.static_ledger orelse return;
            l.releaseVisionAttach();
            l.publish();
        }
        fn pushToken(raw: *SlotOpaque, tok: u32) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.pushToken(tok);
        }
        fn markError(raw: *SlotOpaque, name: []const u8) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.markError(name);
        }
    };
    return .{
        .raw = @ptrCast(slot),
        .allocator = slot.allocator,
        .request_id = slot.request_id,
        .model = slot.model,
        .cache = &slot.cache,
        .moe_seq_offset = &slot.moe_seq_offset,
        .ssm_entries = slot.ssm_entries,
        .ctx = &slot.ctx,
        .decode_state = slot.decodeStateSlot(),
        .facts = slot.facts,
        .full_prompt = slot.full_prompt,
        .prediction_ids = slot.prediction_ids,
        .sampling = slot.sampling,
        .eos_token_ids = slot.eos_token_ids,
        .max_tokens = slot.max_tokens,
        .has_tools = slot.has_tools,
        .enable_thinking = slot.enable_thinking,
        .enable_drafter = slot.enable_drafter,
        .ablated = @import("arch/handle.zig").requestAblated(&slot.request),
        .enable_mtp = slot.enable_mtp,
        .return_progress = slot.return_progress,
        .mtp = slot.mtp,
        .spec_cfg = slot.spec_cfg,
        .mrope = &slot.mrope,
        .admission = &slot.admission,
        .vision_embeddings = &slot.vision_embeddings,
        .deferred_media = slot.deferred_media,
        .vision_key = slot.vision_key,
        .no_store_prefix_cache = slot.no_store_prefix_cache,
        .media_start = slot.media_start,
        .media_chain = slot.media_chain,
        .ring_cps = &slot.ring_cps,
        .restored_entry = &slot.restored_entry,
        .restored_whole = &slot.restored_whole,
        .restored_disk = &slot.restored_disk,
        .prefill_computed = &slot.prefill_computed,
        .cached_tokens = &slot.cached_tokens,
        .prompt_tokens = &slot.prompt_tokens,
        .restore_ns = &slot.restore_ns,
        .prefill_progress = &slot.prefill_progress,
        .cancelled = &slot.cancelled,
        .state = &slot.state,
        .handover_token = &slot.handover_token,
        .top_logprobs = slot.top_logprobs,
        .media_refusal = &slot.media_refusal,
        .memory_context_refusal = &slot.memory_context_refusal,
        .get_driver = Callbacks.getDriver,
        .set_driver = Callbacks.setDriver,
        .skip_prefix_cache = Callbacks.skipPrefixCache,
        .set_skip_prefix_cache = Callbacks.setSkipPrefixCache,
        .cancelled_prefill_sink = Callbacks.cancelledPrefillSink,
        .note_prefill_progress = Callbacks.notePrefillProgress,
        .release_vision_attach = Callbacks.releaseVisionAttach,
        .push_token = Callbacks.pushToken,
        .mark_error = Callbacks.markError,
        .prefix_view = slotPrefixViewOpaque,
    };
}

const PrefixBridge = struct {
    fn closePrefill(raw: *SlotOpaque) void {
        self_mod.closePrefill(@ptrCast(@alignCast(raw)));
    }
    fn prepareCommit(raw: *SlotOpaque) anyerror!void {
        return sched.prepareCommit(@ptrCast(@alignCast(raw)));
    }
    fn prepareCommitLabel(raw: *SlotOpaque) []const u8 {
        return sched.prepareCommitLabel(@ptrCast(@alignCast(raw)));
    }
    fn publishLive(sch_raw: *SchedOpaque, slot_raw: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, total_tokens: []const u32) void {
        sched.publishLive(@ptrCast(@alignCast(sch_raw)), @ptrCast(@alignCast(slot_raw)), hc, total_tokens);
    }
    fn takeDecodeEndPoint(slot_raw: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, gen: *Generator) ?@import("mtp_plan.zig").EndPoint {
        return sched.takeDecodeEndPoint(@ptrCast(@alignCast(slot_raw)), hc, gen);
    }
    fn commitOwn(
        hc: *prefix_cache_mod.HotPrefixCache,
        slot_raw: *SlotOpaque,
        gen_opt: ?*Generator,
        total_tokens: []const u32,
        ssm_cps: ?[]trunk.SSMCheckpoint,
        prompt_len: usize,
    ) bool {
        return sched.commitOwn(hc, @ptrCast(@alignCast(slot_raw)), gen_opt, total_tokens, ssm_cps, prompt_len);
    }
    fn mtpHeadCommit(slot_raw: *SlotOpaque, t: *trunk.Trunk, own_rows: bool) ?sched.HeadParts {
        return sched.mtpHeadCommit(@ptrCast(@alignCast(slot_raw)), t, own_rows);
    }
    fn handoffHistory(slot_raw: *SlotOpaque, cps: []trunk.SSMCheckpoint) void {
        sched.handoffHistory(@ptrCast(@alignCast(slot_raw)), cps);
    }
    fn cancelledNeedsCheckpoints(slot_raw: *SlotOpaque) bool {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.cancelledNeedsCheckpoints(s);
    }
    fn cancelledEntryLabel(slot_raw: *SlotOpaque) []const u8 {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.cancelledEntryLabel(s);
    }
    fn writeThrough(
        hc: *prefix_cache_mod.HotPrefixCache,
        slot_raw: *SlotOpaque,
        entry_id: *?u64,
        tokens: []const u32,
        media: prefix_cache_mod.MediaStamp,
        cps: []trunk.SSMCheckpoint,
        prompt_end: bool,
        s: mlx.mlx_stream,
    ) bool {
        return sched.writeThrough(hc, @ptrCast(@alignCast(slot_raw)), entry_id, tokens, media, cps, prompt_end, s);
    }
    fn commitsAtCull(slot_raw: *SlotOpaque) bool {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.commitsAtCull(s);
    }
    fn releaseState(slot_raw: *SlotOpaque) void {
        sched.releaseState(@ptrCast(@alignCast(slot_raw)));
    }
    fn requestEnded(slot_raw: *SlotOpaque) void {
        const s: *Slot = @ptrCast(@alignCast(slot_raw));
        if (comptime split.call_model_load_billing_extern) {
            mlb_call.staticBillRequestEnded(s);
        } else {
            @import("module_root").model_load_billing_backend.static_bill.requestEnded(s);
        }
    }
    fn syncParked(model: *LoadedModel) void {
        if (comptime split.call_model_load_billing_extern) {
            mlb_call.staticBillSyncParked(model);
        } else {
            @import("module_root").model_load_billing_backend.static_bill.syncParked(model);
        }
    }
    fn syncParkedC(model: *LoadedModel) callconv(.c) void {
        syncParked(model);
    }
    fn publishHotCacheResidency(sch_raw: *SchedOpaque) void {
        Scheduler_publishHotCacheResidency(@ptrCast(@alignCast(sch_raw)));
    }
    fn publishLiveKvResidency(sch_raw: *SchedOpaque) void {
        Scheduler_publishLiveKvResidency(@ptrCast(@alignCast(sch_raw)));
    }
    fn ranOther(sch_raw: *SchedOpaque) void {
        Scheduler_ranOther(@ptrCast(@alignCast(sch_raw)));
    }
    fn finishSlot(sch_raw: *SchedOpaque, slot_raw: *SlotOpaque, reason: []const u8) void {
        slot_outcome.finishSlot(@ptrCast(@alignCast(sch_raw)), @ptrCast(@alignCast(slot_raw)), reason);
    }
    fn finishSpec(slot_raw: *SlotOpaque, g: *Generator) void {
        slot_outcome.finishSpec(@as(*Slot, @ptrCast(@alignCast(slot_raw))), g);
    }
    fn finishSpecAtCleanup(slot_raw: *SlotOpaque) void {
        slot_outcome.finishSpecAtCleanup(@as(*Slot, @ptrCast(@alignCast(slot_raw))));
    }
    fn resetTables(xfm: *Trunk) void {
        arch_state.resetTables(xfm);
    }
    fn closeRequest(cfg: *const ModelConfig) void {
        sched.closeRequest(cfg);
    }
    fn publishModelReserved(sch_raw: *SchedOpaque, model: *LoadedModel) void {
        slot_admission.publishModelReserved(@ptrCast(@alignCast(sch_raw)), model);
    }
    fn markLiveUnflushed(sch_raw: *SchedOpaque) void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        sch.live_unflushed.store(true, .release);
    }
};

const prefix_hooks: prefix_ops.PrefixHooks = .{
    .close_prefill = PrefixBridge.closePrefill,
    .prepare_commit = PrefixBridge.prepareCommit,
    .prepare_commit_label = PrefixBridge.prepareCommitLabel,
    .publish_live = PrefixBridge.publishLive,
    .take_decode_end_point = PrefixBridge.takeDecodeEndPoint,
    .commit_own = PrefixBridge.commitOwn,
    .mtp_head_commit = PrefixBridge.mtpHeadCommit,
    .handoff_history = PrefixBridge.handoffHistory,
    .cancelled_needs_checkpoints = PrefixBridge.cancelledNeedsCheckpoints,
    .cancelled_entry_label = PrefixBridge.cancelledEntryLabel,
    .write_through = PrefixBridge.writeThrough,
    .commits_at_cull = PrefixBridge.commitsAtCull,
    .release_state = PrefixBridge.releaseState,
    .request_ended = PrefixBridge.requestEnded,
    .sync_parked = PrefixBridge.syncParked,
    .publish_hot_cache_residency = PrefixBridge.publishHotCacheResidency,
    .publish_live_kv_residency = PrefixBridge.publishLiveKvResidency,
    .ran_other = PrefixBridge.ranOther,
    .finish_slot = PrefixBridge.finishSlot,
    .finish_spec = PrefixBridge.finishSpec,
    .finish_spec_at_cleanup = PrefixBridge.finishSpecAtCleanup,
    .reset_tables = PrefixBridge.resetTables,
    .close_request = PrefixBridge.closeRequest,
    .publish_model_reserved = PrefixBridge.publishModelReserved,
    .mark_live_unflushed = PrefixBridge.markLiveUnflushed,
    .commit_kv_offload_sidecar = arch_prefix.commitKvOffloadSidecar,
    .restore_kv_offload_sidecar = arch_prefix.restoreKvOffloadSidecar,
};

const PrefillBridge = struct {
    fn resetForRetry(slot_raw: *SlotOpaque, xfm: *Trunk) void {
        sched.resetForRetry(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreTarget(slot_raw: *SlotOpaque, xfm: *Trunk) ?sched.RestoreTarget {
        return sched.restoreTarget(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restorePause(slot_raw: *SlotOpaque, xfm: *Trunk) void {
        sched.restorePause(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreResume(slot_raw: *SlotOpaque, xfm: *Trunk) void {
        sched.restoreResume(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreEnd(slot_raw: *SlotOpaque, xfm: *Trunk) void {
        sched.restoreEnd(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn publishDiskStats(sch_raw: *SchedOpaque) void {
        Scheduler_publishDiskStats(@ptrCast(@alignCast(sch_raw)));
    }
    fn skippedMediaAll(deferred_raw: *anyopaque, consumed: usize) ?usize {
        const d: *vision_queue.DeferredMedia = @ptrCast(@alignCast(deferred_raw));
        const skip = vision_queue.skippedMedia(d.blocks, consumed);
        if (skip.blocks >= d.blocks.len) {
            d.releaseDecoded();
            return skip.rows;
        }
        return null;
    }
    fn freeVisionArray(ve: mlx.mlx_array) void {
        vision_queue.freeVisionArray(ve);
    }
    fn beginMediaEncode(
        media: *anyopaque,
        sch_raw: *SchedOpaque,
        model: *LoadedModel,
        deferred_raw: *anyopaque,
        consumed: usize,
        cancel: *const std.atomic.Value(bool),
    ) anyerror!void {
        const m: *vision_queue.MediaEncode = @ptrCast(@alignCast(media));
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const d: *vision_queue.DeferredMedia = @ptrCast(@alignCast(deferred_raw));
        m.* = try vision_queue.MediaEncode.begin(sch, model, d, consumed, .{ .cancel = cancel });
    }
    fn admitStaticLedger(sch_raw: *SchedOpaque, slot_raw: *SlotOpaque) anyerror!void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const slot: *Slot = @ptrCast(@alignCast(slot_raw));
        var protect: slot_admission.EntryIdSet = .{};
        defer protect.deinit(sch.allocator);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            try protect.addLiveExcluding(sch.allocator, sch, @intFromPtr(slot.model), slot);
        }
        if (comptime split.call_model_load_billing_extern) {
            try mlb_call.staticBillAdmitProtecting(slot, protect.items());
        } else {
            try @import("module_root").model_load_billing_backend.static_bill.admitProtecting(slot, protect.items());
        }
    }
    fn bindMrope(slot_raw: *SlotOpaque) anyerror!void {
        const slot: *Slot = @ptrCast(@alignCast(slot_raw));
        if (slot.mrope.pos == null) {
            if (slot.deferred_media) |d| if (slot.model.config) |cfg| {
                if (arch_media.mropePositions(slot.allocator, slot.full_prompt, d.images, d.videos, cfg)) |m| {
                    slot.mrope = .{ .pos = m.pos, .total = m.total, .delta = m.delta };
                } else |err| if (@as(anyerror, err) == error.OutOfMemory) {
                    return error.OutOfMemory;
                }
            };
        }
        if (slot.model.config) |cfg| {
            arch_state.setMrope(cfg, &slot.ctx.arch_ctx, slot.mrope.pos, slot.mrope.total, slot.mrope.delta);
        }
    }
    fn releaseGroup(xfm: *Trunk, ctx: *ForwardCtx) anyerror!void {
        return arch_state.releaseGroup(xfm, ctx);
    }
    fn addLiveShared(allocator: std.mem.Allocator, sch_raw: *SchedOpaque, model: usize, exclude_raw: *SlotOpaque, out: *std.ArrayList(u64)) anyerror!void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const exclude: *const Slot = @ptrCast(@alignCast(exclude_raw));
        var set: slot_admission.EntryIdSet = .{};
        defer set.deinit(allocator);
        try set.addLiveShared(allocator, sch, model, exclude);
        for (set.items()) |id| {
            if (std.mem.indexOfScalar(u64, out.items, id) == null) try out.append(allocator, id);
        }
    }
    fn addLive(allocator: std.mem.Allocator, sch_raw: *SchedOpaque, model: usize, out: *std.ArrayList(u64)) anyerror!void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        var set: slot_admission.EntryIdSet = .{};
        defer set.deinit(allocator);
        try set.addLive(allocator, sch, model);
        for (set.items()) |id| {
            if (std.mem.indexOfScalar(u64, out.items, id) == null) try out.append(allocator, id);
        }
    }
    fn admissionPassArmed(cfg: ?*const ModelConfig) bool {
        return slot_admission.admissionPassArmed(cfg);
    }
    fn fewerCheckpointsToAdmit(cap: u32, ctx: ?*anyopaque, fits: *const fn (?*anyopaque, u32) bool) ?u32 {
        return slot_admission.fewerCheckpointsToAdmit(cap, ctx, fits);
    }
    fn logCheckpointsKept(slot_raw: *SlotOpaque, kept: u32, cp_max: u32) void {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        sched.logCheckpointsKept(s, kept, cp_max);
    }
    fn postEvictionPrefillChunk(admitted: u32, reasked: u32) services_mod.PostEvictionWidth {
        return slot_admission.postEvictionPrefillChunk(admitted, reasked);
    }
    fn growthCommitAt(
        cfg: *const ModelConfig,
        prompt_len: usize,
        max_tokens: u32,
        kv_bits: u64,
        admitted_commit: u64,
        decision: services_mod.PostEvictionWidth,
        hot_matched: u32,
        capacity_tokens: u64,
        hot_checked_out: bool,
        enable_mtp: bool,
    ) u64 {
        const warm: billing_ledger.WarmPrefix = .{
            .matched_tokens = hot_matched,
            .capacity_tokens = capacity_tokens,
            .will_donate = hot_checked_out,
            .mtp_on = enable_mtp,
        };
        return slot_admission.growthCommitAt(cfg, prompt_len, max_tokens, kv_bits, admitted_commit, decision, warm);
    }
    fn adaptiveChunkWidthFor(admission: services_mod.AdmissionHooks, cfg: ?*const ModelConfig) bool {
        return slot_admission.adaptiveChunkWidthFor(admission, cfg);
    }
    fn hasActiveDecoders(sch_raw: *SchedOpaque) bool {
        return Scheduler_hasActiveDecoders(@ptrCast(@alignCast(sch_raw)));
    }
    fn activeDecoderCount(sch_raw: *SchedOpaque) u32 {
        return Scheduler_activeDecoderCount(@ptrCast(@alignCast(sch_raw)));
    }
    fn thoughtGrid(slot_raw: *SlotOpaque, gen: *const Generator) ?u32 {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.thoughtGrid(s, gen);
    }
    fn armArchThoughtPoint(slot_raw: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void {
        sched.armThoughtPoint(@ptrCast(@alignCast(slot_raw)), gen, checkpoints_on);
    }
    fn armArchDecodeEndPoint(slot_raw: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void {
        sched.armDecodeEndPoint(@ptrCast(@alignCast(slot_raw)), gen, checkpoints_on);
    }
};

pub const prefill_hooks: prefill_driver.PrefillHooks = .{
    .prefix = &prefix_hooks,
    .reset_for_retry = PrefillBridge.resetForRetry,
    .restore_target = PrefillBridge.restoreTarget,
    .restore_pause = PrefillBridge.restorePause,
    .restore_resume = PrefillBridge.restoreResume,
    .restore_end = PrefillBridge.restoreEnd,
    .publish_disk_stats = PrefillBridge.publishDiskStats,
    .publish_live_kv_residency = PrefixBridge.publishLiveKvResidency,
    .publish_hot_cache_residency = PrefixBridge.publishHotCacheResidency,
    .publish_model_reserved = PrefixBridge.publishModelReserved,
    .skipped_media_all = PrefillBridge.skippedMediaAll,
    .free_vision_array = PrefillBridge.freeVisionArray,
    .begin_media_encode = PrefillBridge.beginMediaEncode,
    .admit_static_ledger = PrefillBridge.admitStaticLedger,
    .bind_mrope = PrefillBridge.bindMrope,
    .release_group = PrefillBridge.releaseGroup,
    .add_live_shared = PrefillBridge.addLiveShared,
    .add_live = PrefillBridge.addLive,
    .admission_pass_armed = PrefillBridge.admissionPassArmed,
    .fewer_checkpoints_to_admit = PrefillBridge.fewerCheckpointsToAdmit,
    .log_checkpoints_kept = PrefillBridge.logCheckpointsKept,
    .post_eviction_prefill_chunk = PrefillBridge.postEvictionPrefillChunk,
    .growth_commit_at = PrefillBridge.growthCommitAt,
    .adaptive_chunk_width_for = PrefillBridge.adaptiveChunkWidthFor,
    .has_active_decoders = PrefillBridge.hasActiveDecoders,
    .active_decoders = PrefillBridge.activeDecoderCount,
    .thought_grid = PrefillBridge.thoughtGrid,
    .arm_arch_thought_point = PrefillBridge.armArchThoughtPoint,
    .arm_arch_decode_end_point = PrefillBridge.armArchDecodeEndPoint,
};

fn wrapCommitHook(commit: *const fn (*Scheduler, *Slot) void) prefix_ops.CommitHook {
    const Invoke = struct {
        fn call(ctx: ?*const anyopaque, sch_raw: *SchedOpaque, slot_raw: *SlotOpaque) void {
            const cb: *const fn (*Scheduler, *Slot) void = @ptrCast(@alignCast(ctx.?));
            cb(@ptrCast(@alignCast(sch_raw)), @ptrCast(@alignCast(slot_raw)));
        }
    };
    return .{ .ctx = @ptrCast(commit), .call = Invoke.call };
}

fn Scheduler_publishHotCacheResidency(sch: *Scheduler) void {
    publishHotCacheResidency(sch);
}
fn Scheduler_publishLiveKvResidency(sch: *Scheduler) void {
    publishLiveKvResidency(sch);
}
fn Scheduler_publishDiskStats(sch: *Scheduler) void {
    publishDiskStats(sch);
}
fn Scheduler_ranOther(sch: *Scheduler) void {
    ranOther(sch);
}
fn Scheduler_hasActiveDecoders(sch: *Scheduler) bool {
    return hasActiveDecoders(sch);
}
fn Scheduler_activeDecoderCount(sch: *Scheduler) u32 {
    return queue_ops_mod.activeDecoderCount(sch);
}

pub fn finalizeSlotOnce(sch: *Scheduler, slot: *Slot, mode: FinalizeMode) void {
    const sv = slotPrefixView(slot);
    slot_exit.finalizeSlotOnce(sch.prefixHost(), &sv, mode, null);
}

pub const first_request_id = state_mod.first_request_id;
pub const load_refusal_cap = state_mod.load_refusal_cap;
pub const BudgetRevise = state_mod.BudgetRevise;
pub const LoadRequest = state_mod.LoadRequest;
pub const UnloadRequest = state_mod.UnloadRequest;
pub const LoadReport = state_mod.LoadReport;
pub const AdminQueue = state_mod.AdminQueue;
pub const AdminCmd = state_mod.AdminCmd;
const coldLoadDisk = control_plane.coldLoadDisk;

const queue_ops = queue_ops_mod;
const inference_loop_ops = inference_loop_mod;
const decode_tick_ops = decode_tick_mod;
const test_harness_ops = if (build_options.test_seams) test_harness_mod else struct {};

pub fn finishTpFollower(follow_res: anyerror!void) void {
    const tp = @import("tp_types.zig");
    follow_res catch |err| {
        log.err("[tp] follower loop exited with error: {s}\n", .{mlx.settledErrorName(err)});
        // Unconditionally invoke `markLostWith` when not leaving (even if `workerLoop` already
        // set `isLost()`) so `on_lost_hook` runs BEFORE `requestShutdown()` and attributes the exit.
        if (!tp.leaving()) {
            tp.markLostWith(err, "follower_loop");
            tp.notifyLostFatal();
        }
    };
    @import("runtime_state.zig").requestShutdown();
}

pub fn runTpFollowerWith(
    allocator: std.mem.Allocator,
    io: std.Io,
    ctx: anytype,
    comptime follow_fn: fn (@TypeOf(ctx)) anyerror!void,
    comptime reconnect_fn: fn (std.mem.Allocator, u64) anyerror!void,
) void {
    const tp = @import("tp_types.zig");
    const runtime_state = @import("runtime_state.zig");
    while (true) {
        const follow_res = follow_fn(ctx);
        if (follow_res) |_| {
            runtime_state.requestShutdown();
            return;
        } else |err| {
            log.err("[tp] follower loop exited with error: {s}\n", .{mlx.settledErrorName(err)});
            if (mlx.engine.recoverTickState()) |recovered| {
                log.warn("[engine] recovered {s} after follower TP error\n", .{recovered});
            }
            if (tp.leaving() or tp.isShuttingDown() or runtime_state.shared().shutdown_requested.load(.acquire)) {
                runtime_state.requestShutdown();
                return;
            }
            tp.markLostWith(err, "follower_loop");
            const window_ms = runtime_state.resolvedTpReconnectMs();
            if (window_ms > 0 and !runtime_state.shared().adaptive_tp and (err == error.TpLost or tp.isLost())) {
                log.warn("[tp] rank {d}: transport lost ({s}); attempting static TP reconnect for {d} ms...\n", .{
                    tp.shared().rank, tp.firstLostErrorName() orelse @errorName(err), window_ms,
                });
                const t0_ms = io_util.nowMsMonotonic(io);
                if (reconnect_fn(allocator, window_ms)) |_| {
                    const elapsed_ms = @max(@as(i64, 0), io_util.nowMsMonotonic(io) - t0_ms);
                    log.info("[tp] rank {d}: static TP group re-formed in {d} ms; resuming follower loop\n", .{
                        tp.shared().rank, elapsed_ms,
                    });
                    continue;
                } else |re_err| {
                    const elapsed_ms = @max(@as(i64, 0), io_util.nowMsMonotonic(io) - t0_ms);
                    if (!tp.leaving() and !tp.isShuttingDown() and !runtime_state.shared().shutdown_requested.load(.acquire)) {
                        log.err("[tp] rank {d}: static TP reconnect failed after {d} ms ({s}); shutting down\n", .{
                            tp.shared().rank, elapsed_ms, @errorName(re_err),
                        });
                        tp.notifyLostFatal();
                    }
                    runtime_state.requestShutdown();
                    return;
                }
            }
            tp.notifyLostFatal();
            runtime_state.requestShutdown();
            return;
        }
    }
}

pub fn runTpFollowerFor(allocator: std.mem.Allocator, io: std.Io, handle: ?arch_handle.Handle) bool {
    const tp = @import("tp_types.zig");
    if (!tp.isFollower()) return false;
    runTpFollowerWith(allocator, io, handle, @import("arch/handle.zig").followLoop, tp.reconnect);
    return true;
}

pub fn runTpFollowerIfNeeded(handle: ?arch_handle.Handle) bool {
    return runTpFollowerFor(std.heap.c_allocator, std.Io.Threaded.global_single_threaded.io(), handle);
}

pub const StartupState = state_mod.StartupState;
pub const SlotReqBytesCache = state_mod.SlotReqBytesCache;
pub const Scheduler = state_mod.Scheduler;

pub fn initImpl(
    allocator: std.mem.Allocator,
    io: std.Io,
    params_in: state_mod.LoadParams,
    max_concurrent: u32,
) anyerror!*Scheduler {
    const params = if (params_in.use_server_defaults)
        (if (comptime split.call_model_load_billing_extern)
            mlb_call.applyServerDefaults(params_in)
        else
            @import("module_root").model_load_billing_backend.applyServerDefaults(params_in))
    else
        params_in;

    const self = try allocator.create(Scheduler);
    errdefer allocator.destroy(self);

    const cap = if (max_concurrent == 0) 1 else max_concurrent;
    const force_batched = blk: {
        const raw = std.c.getenv("SUSHI_FORCE_BATCHED");
        if (raw == null) break :blk false;
        const slice = std.mem.sliceTo(raw.?, 0);
        break :blk std.mem.eql(u8, slice, "1");
    };
    if (force_batched) {
        log.info("[scheduler] force_batched=on (SUSHI_FORCE_BATCHED=1) — single-slot ticks will route through batched kernel\n", .{});
    }
    self.* = .{
        .allocator = allocator,
        .io = io,
        .registry = params.registry,
        .current_model = null,
        .model_runtime = .{},
        .drafter_block_size = 0,
        .kv_quant = params.kv_quant,
        .ctx_size_flag = params.ctx_size,
        .prefix_cache_mem_resolver = params.prefix_cache_mem_resolver,
        .prefix_cache_disk_resolver = params.prefix_cache_disk_resolver,
        .memory_budget_tenths = params.memory_budget_tenths,
        .weight_budget_tenths = params.weight_budget_tenths,
        .ssd_budget_bytes = params.ssd_budget_bytes,
        .expert_cache_fit_resolver = params.expert_cache_fit_resolver,
        .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
        .ssm_checkpoint_max = params.ssm_checkpoint_max,
        .mtp = params.mtp,
        .mtp_head_kv_quant = params.mtp_head_kv_quant,
        .mtp_depth = params.mtp_depth,
        .primary_model_dir = params.model_dir,
        .max_concurrent = cap,
        .force_batched = force_batched,
        .queue_mu = .init,
        .queue_cond = .init,
        .pending = std.ArrayList(*Slot).empty,
        .decoding = std.ArrayList(*Slot).empty,
        .admin = .{},
        .tiers_declined = std.atomic.Value(u32).init(0),
        .rearm = .{
            .forced = std.atomic.Value(bool).init(false),
            .sw = io_util.Stopwatch.init(io),
            .wait_ns = sched_policy.REARM_PROBE_NS,
        },
        .cleanup_head = null,
        .cleanup_tail = null,
        .pass_cond = .init,
        .pass_waiters = std.atomic.Value(u32).init(0),
        .abandoned = null,
        .orphan_vision = undefined,
        .orphan_vision_n = 0,
        .prefilling = std.ArrayList(*Slot).empty,
        .metrics = params.metrics,
        .inflight_prefill_tokens = std.atomic.Value(u64).init(0),
        .inflight_prefill_expected = std.atomic.Value(u64).init(0),
        .in_flight = 0,
        .queue_cap = cap + 32,
        .submit_cond = .init,
        .inference_thread = null,
        .shutdown = std.atomic.Value(bool).init(false),
        .draining = false,
        .startup = .{},
        .services = params.services.withDefaults(.{ .spec = default_spec_hooks }),
        .end_turn_for_test = null,
        .cancel_after_chunks_for_test = null,
    };
    errdefer if (self.startup.load_error_name) |n| allocator.free(n);

    const gate_est = if (comptime split.call_model_load_billing_extern)
        mlb_call.billingGateEstimateBytes(params.entry.bytes_on_disk, params.config.num_hidden_layers, params.config.hidden_size)
    else
        @import("module_root").model_load_billing_backend.billing_policy.gateEstimateBytes(params.entry.bytes_on_disk, params.config.num_hidden_layers, params.config.hidden_size);
    if (!params.no_initial_load and try params.registry.claimStartupLoad(
        params.entry,
        gate_est,
    )) self.startup.pin = params.entry;
    errdefer self.releaseStartupPin();

    const ctx = ThreadCtx{ .scheduler = self, .params = params };
    self.inference_thread = try std.Thread.spawn(.{ .stack_size = 32 * 1024 * 1024 }, inferenceLoop, .{ctx});

    self.startup.mu.lockUncancelable(io);
    while (!self.startup.started.load(.acquire) and !self.startup.prechecked) {
        self.startup.cond.waitUncancelable(io, &self.startup.mu);
    }
    self.startup.mu.unlock(io);
    if (self.startup.started.load(.acquire)) try startupLoadOutcome(self);
    return self;
}

pub fn awaitStartupLoadImpl(self: *Scheduler) anyerror!void {
    self.startup.mu.lockUncancelable(self.io);
    while (!self.startup.started.load(.acquire)) {
        self.startup.cond.waitUncancelable(self.io, &self.startup.mu);
    }
    self.startup.mu.unlock(self.io);
    try startupLoadOutcome(self);
}

fn startupLoadOutcome(self: *Scheduler) !void {
    if (!self.startup.load_failed.load(.acquire)) return;
    if (self.inference_thread) |t| t.join();
    self.inference_thread = null;
    const name = self.startup.load_error_name orelse "unknown";
    log.err("[scheduler] model load failed: {s}\n", .{name});
    return error.LoadFailed;
}

pub fn deinitImpl(self: *Scheduler) void {
    self.shutdown.store(true, .release);
    self.queue_mu.lockUncancelable(self.io);
    self.queue_cond.broadcast(self.io);
    self.submit_cond.broadcast(self.io);
    self.queue_mu.unlock(self.io);

    if (self.inference_thread) |t| t.join();
    self.releaseStartupPin();

    for (self.pending.items) |slot| slot.deinit();
    self.pending.deinit(self.allocator);
    for (self.decoding.items) |slot| slot.deinit();
    self.decoding.deinit(self.allocator);
    while (self.popCleanupLocked()) |slot| slot.deinit();
    destroyAbandoned(self.abandoned);
    for (self.orphan_vision[0..self.orphan_vision_n]) |ve| vision_queue.freeVisionArray(ve);
    self.prefilling.deinit(self.allocator);
    self.failQueuedWaiters();
    self.admin.deinit(self.allocator);

    self.deinitLoadedModels();
    if (self.startup.load_error_name) |n| self.allocator.free(n);

    self.allocator.destroy(self);
}

pub fn prefixHostImpl(self: *Scheduler) prefix_ops.PrefixHost {
    return .{
        .raw = @ptrCast(self),
        .allocator = self.allocator,
        .io = self.io,
        .queue_mu = &self.queue_mu,
        .hooks = &prefix_hooks,
    };
}

pub fn cullTargetImpl(self: *Scheduler) prefix_ops.CullTarget {
    const CullBridge = struct {
        fn collectDroppable(sch_raw: *SchedOpaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void {
            const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            var i: usize = 0;
            while (i < sch.decoding.items.len) {
                const s = sch.decoding.items[i];
                const drop = !s.joinsTick();
                if (drop and if (out.append(allocator, s)) true else |_| false) {
                    _ = sch.decoding.orderedRemove(i);
                    const s_key = @intFromPtr(s);
                    for (&sch.slot_req_bytes_cache) |*ce| if (ce.slot == s_key) {
                        ce.* = .{};
                        break;
                    };
                    _ = s.in_pass.fetchAdd(1, .seq_cst);
                } else i += 1;
            }
            if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
            publishLiveKvResidency(sch);
        }
        fn leavePassBatch(sch_raw: *SchedOpaque, slots: []const *anyopaque) void {
            const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
            for (slots) |rs| sch.leavePass(@ptrCast(@alignCast(rs)));
        }
    };
    return .{
        .host = self.prefixHost(),
        .collect_droppable = CullBridge.collectDroppable,
        .leave_pass_batch = CullBridge.leavePassBatch,
        .view_slot = slotPrefixViewAnyopaque,
    };
}

pub fn prefillHostImpl(self: *Scheduler) prefill_driver.PrefillHost {
    return .{
        .raw = @ptrCast(self),
        .allocator = self.allocator,
        .io = self.io,
        .queue_mu = &self.queue_mu,
        .metrics_enabled = self.metrics != null,
        .admission = self.services.admission,
        .inflight_tokens = &self.inflight_prefill_tokens,
        .inflight_expected = &self.inflight_prefill_expected,
        .restore_unit_bytes = self.restore_unit_bytes,
        .work_epoch = self.work_epoch,
        .cancel_after_chunks_for_test = self.cancel_after_chunks_for_test,
        .hooks = &prefill_hooks,
        .packed_group = if (self.packed_group) |p| @ptrCast(@alignCast(p)) else null,
    };
}

fn parkedBesideLiveC(entry: *LoadedModel) callconv(.c) u64 {
    return sched.parkedBesideLive(entry);
}

fn appendSeatedCachedSessions(entry: *LoadedModel, out_ptr: [*]metrics_mod.Session, out_cap: usize, n: *usize) callconv(.c) void {
    const out = out_ptr[0..out_cap];
    const hc = if (entry.prefix_cache) |*h| h else return;
    const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    var i: usize = 0;
    while (arch_prefix.liveRecord(&hc.arch, i)) |rec| : (i += 1) {
        if (n.* >= out.len) return;
        if (!rec.ready or rec.tokens.len == 0) continue;
        const bytes: u64 = if (xfm) |x| (arch_prefix.parkedSeatBytes(x, i) orelse continue) else 0;
        const len: u32 = @intCast(@min(rec.tokens.len, std.math.maxInt(u32)));
        out[n.*] = .init(entry.id, .cached, len, len, 0, bytes);
        n.* += 1;
    }
}

pub fn residencyTargetImpl(self: *Scheduler) control_plane.ResidencyTarget {
    return .{
        .io = self.io,
        .registry = self.registry,
        .storage = self.services.storage,
        .tiers_declined = &self.tiers_declined,
        .metrics = self.metrics,
        .digest_mu = &self.digest_mu,
        .cached_sessions = &self.cached_sessions,
        .cached_session_count = &self.cached_session_count,
        .parked_beside_live = parkedBesideLiveC,
        .append_seated_sessions = appendSeatedCachedSessions,
    };
}

pub fn budgetReviseTargetImpl(self: *Scheduler) control_plane.BudgetReviseTarget {
    return .{
        .residency = self.residencyTarget(),
        .current_model = self.current_model,
        .prefix_cache_mem_resolver = self.prefix_cache_mem_resolver,
        .budget_revise_gen = &self.budget_revise_gen,
        .sync_parked = PrefixBridge.syncParkedC,
    };
}

pub fn submitImpl(self: *Scheduler, params: SubmitParams) anyerror!*Slot {
    return queue_ops.submit(self, params);
}
pub fn replaceForContinuationImpl(self: *Scheduler, old_slot: *Slot, params: SubmitParams) anyerror!*Slot {
    return queue_ops.replaceForContinuation(self, old_slot, params);
}
fn initSlot(self: *Scheduler, params: SubmitParams) !*Slot {
    return queue_ops.initSlot(self, params);
}
pub fn orphanVisionImpl(self: *Scheduler, ve: mlx.mlx_array) void {
    queue_ops.orphanVision(self, ve);
}
pub fn completeImpl(self: *Scheduler, slot: *Slot) void {
    queue_ops.complete(self, slot);
}
pub fn pushCleanupLockedImpl(self: *Scheduler, slot: *Slot) void {
    queue_ops.pushCleanupLocked(self, slot);
}
pub fn popCleanupLockedImpl(self: *Scheduler) ?*Slot {
    return queue_ops.popCleanupLocked(self);
}
pub fn cleanupSettledLockedImpl(self: *const Scheduler) bool {
    return queue_ops.cleanupSettledLocked(self);
}
pub fn drainCleanupQueueImpl(self: *Scheduler) void {
    queue_ops.drainCleanupQueue(self);
}
pub fn deinitCleanupQueueForTestImpl(self: *Scheduler) void {
    queue_ops.deinitCleanupQueueForTest(self);
}
pub fn leavePassImpl(self: *Scheduler, slot: *Slot) void {
    queue_ops.leavePass(self, slot);
}
pub fn leavePassBatchImpl(self: *Scheduler, slots: []const *Slot) void {
    queue_ops.leavePassBatch(self, slots);
}
pub fn quiesceImpl(self: *Scheduler, slot: *Slot) void {
    queue_ops.quiesce(self, slot);
}
pub fn beginShutdownImpl(self: *Scheduler) void {
    queue_ops.beginShutdown(self);
}
pub fn stillHeldImpl(self: *Scheduler, buf: []u8) []const u8 {
    return queue_ops.stillHeld(self, buf);
}
pub fn gaugeStateImpl(self: *Scheduler) state_mod.GaugeState {
    return queue_ops.gaugeState(self);
}
pub fn phaseCountsImpl(self: *Scheduler) metrics_mod.Phases {
    return queue_ops.phaseCounts(self);
}
pub fn cancelSlotByIdImpl(self: *Scheduler, request_id: u64) bool {
    return queue_ops.cancelSlotById(self, request_id);
}
pub fn batchVerdictImpl(self: *const Scheduler, slot: *const Slot) sched_policy.BatchVerdict {
    _ = self;
    return decode_tick_ops.batchVerdict(slot);
}
pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
    if (comptime !build_options.test_seams) @compileError("Scheduler.initForTest is test-only");
    if (comptime split.call_scheduler_extern) return scheduler_call.testInitForTest(io, allocator);
    return test_harness_ops.initForTest(io, allocator);
}

pub const testSlotModel = if (build_options.test_seams) slot_mod.testSlotModel else @compileError("testSlotModel is test-only");

const ThreadCtx = inference_loop_ops.ThreadCtx;

pub const setSkipMemPreflight = state_mod.setSkipMemPreflight;
pub const skipMemPreflight = state_mod.skipMemPreflight;

pub const hotCacheMemForLoad = control_plane.hotCacheMemForLoad;

pub fn reviseHotCacheBudgets(sch: *Scheduler) void {
    control_plane.reviseHotCacheBudgets(sch.budgetReviseTarget());
}

pub fn publishHotCacheResidency(sch: *Scheduler) void {
    if (comptime split.call_scheduler_extern) return scheduler_call.schedulerPublishHotCacheResidency(sch);
    control_plane.publishHotCacheResidency(sch.residencyTarget());
}

pub fn takeTeardownLocked(sch: *Scheduler, batch: []*Slot) state_mod.TeardownTake {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testTakeTeardownLocked(sch, batch);
    return queue_ops.takeTeardownLocked(sch, batch);
}
pub fn destroyAbandoned(head: ?*Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testDestroyAbandoned(head);
    return queue_ops.destroyAbandoned(head);
}
pub fn takeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testTakeOrphanedVisionLocked(sch, out);
    return queue_ops.takeOrphanedVisionLocked(sch, out);
}
pub const hasWorkPendingLocked = queue_ops.hasWorkPendingLocked;

pub fn rearmCheckDue(sch: *const Scheduler) bool {
    return control_plane.rearmCheckDue(&sch.rearm, &sch.tiers_declined);
}

pub fn rearmDeclinedTiers(sch: *Scheduler) void {
    if (comptime split.call_model_load_billing_extern) {
        mlb_call.modelLoadRearmDeclinedTiers(sch, sch.budgetReviseTarget());
    } else {
        const pa = @import("module_root").model_load_billing_backend.prefix_attach;
        const attach = control_plane.cacheAttach(
            pa.CacheAttach,
            sch.prefix_cache_mem_resolver,
            sch.prefix_cache_disk_resolver,
            sch.ssm_checkpoint_stride,
            sch.ssm_checkpoint_max,
        );
        control_plane.rearmDeclinedTiers(
            pa.CacheAttach,
            sch.allocator,
            &sch.rearm,
            &sch.tiers_declined,
            attach,
            sch.budgetReviseTarget(),
            pa.rearmDiskTier,
        );
    }
}

pub const effectiveGpuWarmParkNs = control_plane.effectiveGpuWarmParkNs;

pub fn gpuWarmTick(sch: *Scheduler) void {
    control_plane.gpuWarmTick(sch.io, sch.registry);
}

const TO_PREFILL_MAX = queue_ops_mod.TO_PREFILL_MAX;
pub fn respellPrompt(slot: *Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testRespellPrompt(slot);
    return queue_ops.respellPrompt(slot);
}
const admitPendingLocked = queue_ops.admitPendingLocked;
pub fn admitPending(sch: *Scheduler) usize {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testAdmitPending(sch);
    return queue_ops.admitPending(sch);
}

const inferenceLoop = inference_loop_ops.inferenceLoop;
pub fn endPrefilling(sch: *Scheduler) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testEndPrefilling(sch);
    return inference_loop_ops.endPrefilling(sch);
}
pub const LoopState = state_mod.LoopState;
pub fn loopUnit(sch: *Scheduler, loop: *LoopState) bool {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testLoopUnit(sch, loop);
    return inference_loop_ops.loopUnit(sch, loop);
}
const pickPrefillSlot = inference_loop_ops.pickPrefillSlot;
const decodeTick = inference_loop_ops.decodeTick;
const decodeTickWith = inference_loop_ops.decodeTickWith;
const decodeTickWithHosted = inference_loop_ops.decodeTickWithHosted;

pub fn failPrefill(slot: *Slot, err: anyerror) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testFailPrefill(slot, err);
    const sv = slotPrefillView(slot);
    prefill_driver.failPrefill(&sv, err, &prefix_hooks);
}

pub const tickUnit = decode_tick_ops.tickUnit;
pub fn failTick(active: []const *Slot, err: anyerror, tag: []const u8) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testFailTick(active, err, tag);
    return decode_tick_ops.failTick(active, err, tag);
}

pub fn postPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testPostPrefillTerminal(sch, slot);
    return postPrefillTerminalWith(sch, slot, commitSlotIfApplicable);
}

pub fn postPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: *const fn (*Scheduler, *Slot) void) bool {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testPostPrefillTerminalWith(sch, slot, commit);
    const sv = slotPrefixView(slot);
    return slot_exit.postPrefillTerminalWith(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

pub fn cullDecoding(sch: *Scheduler) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testCullDecoding(sch);
    cullDecodingWith(sch, commitSlotIfApplicable);
}

pub fn cullDecodingWith(sch: *Scheduler, commit: *const fn (*Scheduler, *Slot) void) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testCullDecodingWith(sch, commit);
    slot_exit.cullDecodingWith(sch.cullTarget(), wrapCommitHook(commit));
}

pub fn drainSlots(sch: *Scheduler, slots: []const *Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testDrainSlots(sch, slots);
    return queue_ops.drainSlots(sch, slots);
}
pub const flushDeferredPoolReturn = queue_ops.flushDeferredPoolReturn;
pub const evictAllDecodingForTpLoss = queue_ops.evictAllDecodingForTpLoss;
pub const handleStaticTpLossWith = inference_loop_ops.handleStaticTpLossWith;
pub fn syncParkedModel(model: *LoadedModel) void {
    PrefixBridge.syncParked(model);
}
const evictFailedSsmGroupSlots = queue_ops.evictFailedSsmGroupSlots;
const evictFailedSsmGroupSlotsWith = queue_ops.evictFailedSsmGroupSlotsWith;

pub fn cleanupSlot(sch: *Scheduler, s: *Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testCleanupSlot(sch, s);
    const sv = slotPrefixView(s);
    slot_exit.cleanupSlot(sch.prefixHost(), &sv);
}

pub fn commitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: *const fn (*Scheduler, *Slot) void) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testCommitCancelledAtCleanup(sch, s, commit);
    const sv = slotPrefixView(s);
    slot_exit.commitCancelledAtCleanup(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

pub fn releaseRequestState(slot: *Slot, why: []const u8) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testReleaseRequestState(slot, why);
    const sv = slotPrefixView(slot);
    slot_exit.releaseRequestState(&sv, why, &prefix_hooks);
}

pub fn releaseNativeStateWith(slot: *Slot, reason: []const u8) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testReleaseNativeStateWith(slot, reason);
    const sv = slotPrefixView(slot);
    slot_exit.finalizeSlotWithoutCommitOnce(&sv, reason, &prefix_hooks);
}

pub fn releaseNativeState(slot: *Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testReleaseNativeState(slot);
    releaseNativeStateWith(slot, "slot release");
}

const publishLiveKvResidency = queue_ops.publishLiveKvResidency;
pub fn slotStateBytes(s: *const Slot) u64 {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testSlotStateBytes(s);
    return queue_ops.slotStateBytes(s);
}

pub fn flushLiveState(entry: *model_registry_mod.LoadedModel, why: []const u8) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testFlushLiveState(entry, why);
    control_plane.flushLiveState(entry, why, sched.flushResident, PrefixBridge.syncParked);
}

pub fn flushLiveStates(sch: *Scheduler, why: []const u8) void {
    control_plane.flushLiveStates(sch.io, sch.registry, &sch.live_unflushed, why, sched.flushResident, PrefixBridge.syncParked);
}

pub fn flushImatrixCaptures(sch: *Scheduler) void {
    control_plane.flushImatrixCaptures(sch.io, sch.registry);
}

pub fn runPrefixClear(sch: *Scheduler, req: *prefix_cache_admin.ClearRequest) void {
    prefix_cache_admin.runClear(sch.io, req);
    publishHotCacheResidency(sch);
}

pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testCommitSlotIfApplicable(sch, slot);
    const sv = slotPrefixView(slot);
    prefix_ops.commitSlotIfApplicable(sch.prefixHost(), &sv);
}

pub fn publishDiskStats(sch: *Scheduler) void {
    control_plane.publishDiskStats(sch.io, sch.registry, sch.services.storage, &sch.tiers_declined);
}

const deinitSlotsReturningPool = queue_ops.deinitSlotsReturningPool;

pub const prefillInterleaveEnabled = state_mod.prefillInterleaveEnabled;
const swapPrefillInterleaveForTest = prefill_driver.swapPrefillInterleaveForTest;

pub const prefillDecodeShare = state_mod.prefillDecodeShare;
pub const prefillDecodeShareFor = state_mod.prefillDecodeShareFor;

pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = prefix_ops.WRITE_THROUGH_FLUSH_BOUND_BYTES;
pub const walkCheckpointStride = prefill_driver.walkCheckpointStride;

const waitPassesOut = queue_ops.waitPassesOut;
const hasActiveDecoders = queue_ops.hasActiveDecoders;
const admitForPrefillLocked = queue_ops.admitForPrefillLocked;
pub const endPrefillPass = queue_ops.endPrefillPass;

const handoverToken = token_sink.handoverToken;

pub fn closePrefill(slot: *Slot) void {
    const sv = slotPrefillView(slot);
    SlotPrefill.close(&sv, &prefill_hooks);
}

pub fn prefillUnitsLeft(slot: *const Slot) u32 {
    return SlotPrefill.unitsLeftParts(
        slot.prefillDriver(),
        slot.model.config,
        slot.full_prompt.len,
        slot.deferred_media != null,
    );
}

pub const isHostedSlotEligible = inference_loop_ops.isHostedSlotEligible;
pub const hasReadyHostedSlot = inference_loop_ops.hasReadyHostedSlot;
const FillWaitCtx = inference_loop_ops.FillWaitCtx;
pub const runHostedNarrowTick = inference_loop_ops.runHostedNarrowTick;
pub const runHostedSideTick = inference_loop_ops.runHostedSideTick;
const runHostedNarrowTickWith = inference_loop_ops.runHostedNarrowTickWith;
pub fn prefillUnit(sch: *Scheduler, slot: *Slot) anyerror!PrefillStep {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testPrefillUnit(sch, slot);
    return inference_loop_ops.prefillUnit(sch, slot);
}
pub fn runPrefill(sch: *Scheduler, slot: *Slot) anyerror!void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testRunPrefill(sch, slot);
    return inference_loop_ops.runPrefill(sch, slot);
}

pub fn ranOther(sch: *Scheduler) void {
    sch.work_epoch +%= 1;
}

pub const publishLiveTokens = queue_ops.publishLiveTokens;
const recordDrained = queue_ops.recordDrained;

pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) anyerror!void {
    if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testRunDecodeTick(sch, active);
    return decode_tick_ops.runDecodeTick(sch, active);
}
pub const decodeTickRows = decode_tick_ops.decodeTickRows;
pub const runSideTick = decode_tick_ops.runSideTick;

pub const finishWithDecision = decode_tick_ops.finishWithDecision;
pub const applyEmitOutcome = decode_tick_ops.applyEmitOutcome;
pub const publishSpeculativeBlock = decode_tick_ops.publishSpeculativeBlock;
pub const publishSpeculativeResult = decode_tick_ops.publishSpeculativeResult;
pub const checkDispatchStop = decode_tick_ops.checkDispatchStop;

pub const LoopAction = token_sink.LoopAction;
pub const loopRecoveryAction = token_sink.loopRecoveryAction;
pub const loopGuardTick = decode_tick_ops.loopGuardTick;

pub const thinkBoundForcesPlain = spec_dispatch.thinkBoundForcesPlain;
pub const thinkBoundDraftLimit = spec_dispatch.thinkBoundDraftLimit;
pub const capMtpRoundToThinkBound = spec_dispatch.capMtpRoundToThinkBound;

pub const runSingleDecodeTick = decode_tick_ops.runSingleDecodeTick;
pub const runBatchedDecodeTick = decode_tick_ops.runBatchedDecodeTick;
pub const batchedTickRows = decode_tick_ops.batchedTickRows;
pub const noteForwardWeightBytes = decode_tick_ops.noteForwardWeightBytes;
pub const estimateFallbackTickWeightBytes = decode_tick_ops.estimateFallbackTickWeightBytes;
const batchedTickAction = decode_tick_mod.batchedTickAction;
const batchEntryStops = decode_tick_mod.batchEntryStops;
const serialFallback = decode_tick_ops.serialFallback;
const runBatchedDecodeTickInner = decode_tick_ops.runBatchedDecodeTickInner;

pub const queue_test_prompt = if (build_options.test_seams) &test_harness_mod.queue_test_prompt else @compileError("queue_test_prompt is test-only");
pub const expectError = if (build_options.test_seams) test_harness_mod.expectError else @compileError("expectError is test-only");
pub const expectOutcomes = if (build_options.test_seams) test_harness_mod.expectOutcomes else @compileError("expectOutcomes is test-only");
pub fn submitTestScheduler(allocator: std.mem.Allocator, queue_cap: u32) Scheduler {
    if (comptime !build_options.test_seams) @compileError("submitTestScheduler is test-only");
    var sch = initForTest(std.testing.io, allocator);
    sch.kv_quant = .dense;
    sch.queue_cap = queue_cap;
    return sch;
}

const self_mod = @This();

pub const test_hooks = if (build_options.test_seams) struct {
    pub const TO_PREFILL_MAX = self_mod.TO_PREFILL_MAX;
    pub const FillWaitCtx = self_mod.FillWaitCtx;
    pub const admitForPrefillLocked = self_mod.admitForPrefillLocked;
    pub const admitPendingLocked = self_mod.admitPendingLocked;
    pub const coldLoadDisk = self_mod.coldLoadDisk;
    pub const decodeTick = self_mod.decodeTick;
    pub const decodeTickWith = self_mod.decodeTickWith;
    pub const decodeTickWithHosted = self_mod.decodeTickWithHosted;
    pub const deinitSlotsReturningPool = self_mod.deinitSlotsReturningPool;
    pub const deinitSlotsReturningPoolDeferred = queue_ops.deinitSlotsReturningPoolDeferred;
    pub const liveWorkCount = queue_ops.liveWorkCount;
    pub const endPrefillPass = self_mod.endPrefillPass;
    pub const evictFailedSsmGroupSlots = self_mod.evictFailedSsmGroupSlots;
    pub const evictFailedSsmGroupSlotsWith = self_mod.evictFailedSsmGroupSlotsWith;
    pub const handoverToken = self_mod.handoverToken;
    pub const hasWorkPendingLocked = self_mod.hasWorkPendingLocked;
    pub const pickBurstPrefillSlot = inference_loop_ops.pickBurstPrefillSlot;
    pub const pickPrefillSlot = self_mod.pickPrefillSlot;
    pub const prefillUnitWithHosted = inference_loop_ops.prefillUnitWithHosted;
    pub const prefillUnitSettledWith = inference_loop_ops.prefillUnitSettledWith;
    pub const prefillUnitsLeft = self_mod.prefillUnitsLeft;
    pub const publishLiveKvResidency = self_mod.publishLiveKvResidency;
    pub const rearmCheckDue = self_mod.rearmCheckDue;
    pub const recordDrained = self_mod.recordDrained;
    pub const runBatchedDecodeTickInner = self_mod.runBatchedDecodeTickInner;
    pub const runHostedNarrowTickWith = self_mod.runHostedNarrowTickWith;
    pub const batchedTickAction = self_mod.batchedTickAction;
    pub const batchEntryStops = self_mod.batchEntryStops;
    pub const serialFallback = self_mod.serialFallback;
    pub const swapPrefillInterleaveForTest = self_mod.swapPrefillInterleaveForTest;
    pub const prefix_hooks = self_mod.prefix_hooks;
    pub const prefill_hooks = self_mod.prefill_hooks;
    pub const slotPrefixView = self_mod.slotPrefixView;
    pub const slotPrefillView = self_mod.slotPrefillView;
    pub fn prefillHost(sch: *Scheduler) prefill_driver.PrefillHost {
        return sch.prefillHost();
    }
    pub fn cullTarget(sch: *Scheduler) prefix_ops.CullTarget {
        return sch.cullTarget();
    }
    pub fn initSlot(sch: *Scheduler, params: SubmitParams) !*Slot {
        return self_mod.initSlot(sch, params);
    }
    pub const waitPassesOut = self_mod.waitPassesOut;
} else struct {};
