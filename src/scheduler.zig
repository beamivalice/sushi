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
const builtin = @import("builtin");
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("mlx.zig");
const arch_media = @import("arch/media.zig");
const arch_state = @import("arch/arch_state.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const model_mod = @import("model.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const metrics_mod = @import("metrics.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const io_util = @import("io_util.zig");

const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const dflash_mod = @import("dflash.zig");
const DflashModel = dflash_mod.DflashModel;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const slot_outcome = @import("slot_outcome.zig");
const mtp_tick = @import("mtp_tick.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const slot_admission = @import("slot_admission.zig");
pub const control_plane = @import("scheduler/control_plane.zig");
pub const decode_tick_mod = @import("scheduler/decode_tick.zig");
pub const inference_loop_mod = @import("scheduler/inference_loop.zig");
pub const model_lifecycle_mod = @import("scheduler/model_lifecycle.zig");
pub const prefill_driver = @import("scheduler/prefill_driver.zig");
pub const prefix_ops = @import("scheduler/prefix_ops.zig");
pub const queue_ops_mod = @import("scheduler/queue_ops.zig");
const services_mod = @import("scheduler/services.zig");
pub const slot_exit = @import("scheduler/slot_exit.zig");
pub const slot_mod = @import("scheduler/slot.zig");
pub const test_harness_mod = if (builtin.is_test) @import("scheduler/test_harness.zig") else @compileError("test_harness_mod is test-only");
pub const token_sink = @import("scheduler/token_sink.zig");
const vision_queue = @import("vision_queue.zig");
const model_load = @import("model_load.zig");
const load_settings = @import("model_load/settings.zig");
const load_streaming = @import("model_load/streaming.zig");
const prefix_attach = @import("model_load/prefix_attach.zig");
const bills_policy = @import("bills_policy.zig");
const streaming_budget = @import("streaming_budget.zig");
const sched = @import("arch/sched.zig");
const arch_prefix = @import("arch/prefix.zig");
const sampler = @import("sampler.zig");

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
pub const ModelRuntime = model_lifecycle_mod.ModelRuntime;

const default_spec_hooks: services_mod.SpecHooks = .{
    .resume_after_forced = spec_dispatch.resumeAfterForced,
    .observe_plain_tick = spec_dispatch.observePlainTick,
};

const SlotDeps = struct {
    pub const LoadedModel = model_registry_mod.LoadedModel;
    pub const ModelConfig = model_mod.ModelConfig;
    pub const KVCache = trunk.KVCache;
    pub const KVQuantConfig = trunk.KVQuantConfig;
    pub const SSMCacheEntry = trunk.SSMCacheEntry;
    pub const ForwardCtx = model_handle.ForwardCtx;
    pub const Generator = generate_mod.Generator;
    pub const TokenLogprob = generate_mod.TokenLogprob;
    pub const LogprobEntry = generate_mod.LogprobEntry;
    pub const CancelledCheckpointSink = generate_mod.Generator.CancelledCheckpointSink;
    pub const SpecMode = generate_mod.Generator.SpecMode;
    pub const SamplingParams = sampler.SamplingParams;
    pub const Drafter = @import("arch/drafter.zig").Drafter;
    pub const DflashModel = dflash_mod.DflashModel;
    pub const MlxArray = mlx.mlx_array;
    pub const NativeRequest = sched.NativeRequest;
    pub const DeferredMedia = vision_queue.DeferredMedia;
    pub const LedgerReservation = @import("static_bill.zig").Reservation;
    pub const Head = slot_outcome.Head;
    pub const PrefillDriver = SlotPrefill;
    pub const RingCps = prefix_cache_mod.SlotRingCps;
    pub const RestoredRows = kv_disk_cache.RestoredRows;
    pub const MemoryContextRefusal = model_registry_mod.MemoryContextRefusal;

    pub fn initCache(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig, kv_quant_config: trunk.KVQuantConfig) !trunk.KVCache {
        var cache = try trunk.KVCache.initWithConfig(allocator, config.num_hidden_layers, kv_quant_config);
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);
        return cache;
    }

    pub fn initSsmEntries(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) !?[]trunk.SSMCacheEntry {
        if (!config.needsSsmEntries()) return null;
        const entries = try allocator.alloc(trunk.SSMCacheEntry, config.num_hidden_layers);
        for (entries) |*e| {
            e.* = .{
                .conv_state = mlx.mlx_array_new(),
                .ssm_state = mlx.mlx_array_new(),
                .initialized = false,
            };
        }
        return entries;
    }

    pub fn freeSsmEntries(allocator: std.mem.Allocator, model: *model_registry_mod.LoadedModel, entries: []trunk.SSMCacheEntry, on_deinit: bool) void {
        if (on_deinit) {
            if (model.handle) |h| arch_state.dropGroup(arch_handle.trunk(h), entries) catch |err| {
                log.err("[scheduler] ssm group drop failed during deinit ({s}) model={s}\n", .{ mlx.settledErrorName(err), model.id });
            };
        }
        for (entries) |*e| {
            if (on_deinit) trunk.ssmFreeSpecCapture(e);
            trunk.ssm_cache.ssmFreeFixed(e);
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            arch_prefix.aux.ssmFreeQsaState(e);
        }
        allocator.free(entries);
    }

    pub fn initRequest(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) !?sched.NativeRequest {
        return sched.initRequest(allocator, config);
    }

    pub fn facts(config: *const model_mod.ModelConfig) sched.Facts {
        return sched.facts(config);
    }

    pub fn buildForwardCtx(
        cache: *trunk.KVCache,
        moe_seq_offset: *usize,
        ssm_entries: ?[]trunk.SSMCacheEntry,
        req: ?*sched.NativeRequest,
        vision_embeddings: ?mlx.mlx_array,
        mrope: slot_mod.MropeSpec,
    ) model_handle.ForwardCtx {
        var ctx = model_handle.ForwardCtx{
            .cache = cache,
            .moe_seq_offset = moe_seq_offset,
            .ssm_entries = ssm_entries,
            .ssm_member_gen = trunk.nextSsmMemberGen(),
            .arch_ctx = arch_state.ctxForSlot(req),
            .vision_embeddings = vision_embeddings,
            .capture_hidden = null,
        };
        arch_state.setMrope(&ctx.arch_ctx, mrope.pos, mrope.total, mrope.delta);
        return ctx;
    }

    pub fn bindForwardCtx(
        ctx: *model_handle.ForwardCtx,
        cache: *trunk.KVCache,
        moe_seq_offset: *usize,
        ssm_entries: ?[]trunk.SSMCacheEntry,
        vision_embeddings: ?mlx.mlx_array,
        mrope: slot_mod.MropeSpec,
    ) void {
        ctx.cache = cache;
        ctx.moe_seq_offset = moe_seq_offset;
        ctx.ssm_entries = ssm_entries;
        ctx.vision_embeddings = vision_embeddings;
        ctx.capture_hidden = null;
        arch_state.setMrope(&ctx.arch_ctx, mrope.pos, mrope.total, mrope.delta);
    }

    pub fn closePrefill(raw: *anyopaque) void {
        const slot: *Slot = @ptrCast(@alignCast(raw));
        Scheduler_closePrefill(slot);
    }

    pub fn markTablesStale(model: *model_registry_mod.LoadedModel) void {
        if (model.handle) |h| arch_state.markTablesStale(arch_handle.trunk(h));
    }

    pub fn freeVisionArray(ve: mlx.mlx_array) void {
        vision_queue.freeVisionArray(ve);
    }

    pub const testEmptyCache = if (builtin.is_test) test_harness_mod.testEmptyCache else @compileError("SlotDeps.testEmptyCache is test-only");
    pub const testDefaultForwardCtx = if (builtin.is_test) test_harness_mod.testDefaultForwardCtx else @compileError("SlotDeps.testDefaultForwardCtx is test-only");
};

pub const SubmitParams = slot_mod.SubmitParamsFor(SlotDeps);
pub const Slot = slot_mod.SlotFor(SlotDeps);
pub const ExecPhase = Slot.ExecPhase;
pub const freeVisionArray = vision_queue.freeVisionArray;

fn slotPrefixView(slot: *Slot) prefix_ops.PrefixSlot {
    const Callbacks = struct {
        fn setRestoreTier(raw: *anyopaque, tier: ?@import("cache_stats.zig").Source) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setRestoreTier(tier);
        }
        fn takeRestoreTier(raw: *anyopaque) ?@import("cache_stats.zig").Source {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.takeRestoreTier();
        }
        fn markError(raw: *anyopaque, name: []const u8) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.markError(name);
        }
        fn takeDeferredFinish(raw: *anyopaque) ?DeferredFinish {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.takeDeferredFinish();
        }
        fn enterTerminated(raw: *anyopaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            _ = s.enterTerminated();
        }
        fn clearCancelledPrefill(raw: *anyopaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.clearCancelledPrefill();
        }
        fn requestResidentBytes(raw: *anyopaque) u64 {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return if (s.request) |*r| r.residentBytes() else 0;
        }
        fn hasLedger(raw: *anyopaque) bool {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.ledger != null;
        }
    };
    return .{
        .raw = slot,
        .allocator = slot.allocator,
        .model = slot.model,
        .cache = &slot.cache,
        .legacy_gen = &slot.legacy_gen,
        .ssm_entries = slot.ssm_entries,
        .full_prompt = slot.full_prompt,
        .eos_token_ids = slot.eos_token_ids,
        .media_chain = slot.media_chain,
        .ring_cps = &slot.ring_cps,
        .prefill_progress = &slot.prefill_progress,
        .facts = slot.facts,
        .vision_key = slot.vision_key,
        .cache_key = slot.cache_key,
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

fn slotPrefixViewOpaque(raw: *anyopaque) prefix_ops.PrefixSlot {
    const slot: *Slot = @ptrCast(@alignCast(raw));
    return slotPrefixView(slot);
}

fn slotPrefillView(slot: *Slot) prefill_driver.PrefillSlot {
    const Callbacks = struct {
        fn getDriver(raw: *anyopaque) ?*anyopaque {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.prefillDriver();
        }
        fn setDriver(raw: *anyopaque, drv: ?*anyopaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setPrefillDriver(if (drv) |p| @ptrCast(@alignCast(p)) else null);
        }
        fn skipPrefixCache(raw: *anyopaque) bool {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.skipPrefixCache();
        }
        fn setSkipPrefixCache(raw: *anyopaque, skip: bool) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.setSkipPrefixCache(skip);
        }
        fn cancelledPrefillSink(raw: *anyopaque) ?*Generator.CancelledCheckpointSink {
            const s: *Slot = @ptrCast(@alignCast(raw));
            return s.cancelledPrefillSink();
        }
        fn notePrefillProgress(raw: *anyopaque) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.notePrefillProgress();
        }
        fn pushToken(raw: *anyopaque, tok: u32) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.pushToken(tok);
        }
        fn markError(raw: *anyopaque, name: []const u8) void {
            const s: *Slot = @ptrCast(@alignCast(raw));
            s.markError(name);
        }
    };
    return .{
        .raw = slot,
        .allocator = slot.allocator,
        .request_id = slot.request_id,
        .model = slot.model,
        .cache = &slot.cache,
        .moe_seq_offset = &slot.moe_seq_offset,
        .ssm_entries = slot.ssm_entries,
        .ctx = &slot.ctx,
        .legacy_gen = &slot.legacy_gen,
        .facts = slot.facts,
        .full_prompt = slot.full_prompt,
        .sampling = slot.sampling,
        .eos_token_ids = slot.eos_token_ids,
        .max_tokens = slot.max_tokens,
        .has_tools = slot.has_tools,
        .enable_thinking = slot.enable_thinking,
        .enable_drafter = slot.enable_drafter,
        .dflash = slot.dflash,
        .ablated = @import("arch/adaptive.zig").requestAblated(&slot.request),
        .enable_mtp = slot.enable_mtp,
        .return_progress = slot.return_progress,
        .mtp = slot.mtp,
        .spec_cfg = slot.spec_cfg,
        .mrope = &slot.mrope,
        .admission = &slot.admission,
        .vision_embeddings = &slot.vision_embeddings,
        .deferred_media = slot.deferred_media,
        .vision_key = slot.vision_key,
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
        .push_token = Callbacks.pushToken,
        .mark_error = Callbacks.markError,
        .prefix_view = slotPrefixViewOpaque,
    };
}

const PrefixBridge = struct {
    fn closePrefill(raw: *anyopaque) void {
        Scheduler_closePrefill(@ptrCast(@alignCast(raw)));
    }
    fn prepareCommit(raw: *anyopaque) anyerror!void {
        return sched.prepareCommit(@ptrCast(@alignCast(raw)));
    }
    fn prepareCommitLabel(raw: *anyopaque) []const u8 {
        return sched.prepareCommitLabel(@ptrCast(@alignCast(raw)));
    }
    fn publishLive(sch_raw: *anyopaque, slot_raw: *anyopaque, hc: *prefix_cache_mod.HotPrefixCache, total_tokens: []const u32) void {
        sched.publishLive(@ptrCast(@alignCast(sch_raw)), @ptrCast(@alignCast(slot_raw)), hc, total_tokens);
    }
    fn commitOwn(
        hc: *prefix_cache_mod.HotPrefixCache,
        slot_raw: *anyopaque,
        gen_opt: ?*Generator,
        total_tokens: []const u32,
        ssm_cps: ?[]trunk.SSMCheckpoint,
        prompt_len: usize,
    ) bool {
        return sched.commitOwn(hc, @ptrCast(@alignCast(slot_raw)), gen_opt, total_tokens, ssm_cps, prompt_len);
    }
    fn mtpHeadCommit(slot_raw: *anyopaque, t: *trunk.Trunk, own_rows: bool) ?sched.HeadParts {
        return sched.mtpHeadCommit(@ptrCast(@alignCast(slot_raw)), t, own_rows);
    }
    fn handoffHistory(slot_raw: *anyopaque, cps: []trunk.SSMCheckpoint) void {
        sched.handoffHistory(@ptrCast(@alignCast(slot_raw)), cps);
    }
    fn cancelledNeedsCheckpoints(slot_raw: *anyopaque) bool {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.cancelledNeedsCheckpoints(s);
    }
    fn cancelledEntryLabel(slot_raw: *anyopaque) []const u8 {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.cancelledEntryLabel(s);
    }
    fn writeThrough(
        hc: *prefix_cache_mod.HotPrefixCache,
        slot_raw: *anyopaque,
        entry_id: *?u64,
        tokens: []const u32,
        media: prefix_cache_mod.MediaStamp,
        cps: []trunk.SSMCheckpoint,
        prompt_end: bool,
        s: mlx.mlx_stream,
    ) bool {
        return sched.writeThrough(hc, @ptrCast(@alignCast(slot_raw)), entry_id, tokens, media, cps, prompt_end, s);
    }
    fn commitsAtCull(slot_raw: *anyopaque) bool {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.commitsAtCull(s);
    }
    fn releaseState(slot_raw: *anyopaque) void {
        sched.releaseState(@ptrCast(@alignCast(slot_raw)));
    }
    fn requestEnded(slot_raw: *anyopaque) void {
        @import("static_bill.zig").requestEnded(@ptrCast(@alignCast(slot_raw)));
    }
    fn syncParked(model: *LoadedModel) void {
        @import("static_bill.zig").syncParked(model);
    }
    fn publishHotCacheResidency(sch_raw: *anyopaque) void {
        Scheduler_publishHotCacheResidency(@ptrCast(@alignCast(sch_raw)));
    }
    fn publishLiveKvResidency(sch_raw: *anyopaque) void {
        Scheduler_publishLiveKvResidency(@ptrCast(@alignCast(sch_raw)));
    }
    fn ranOther(sch_raw: *anyopaque) void {
        Scheduler_ranOther(@ptrCast(@alignCast(sch_raw)));
    }
    fn finishSlot(sch_raw: *anyopaque, slot_raw: *anyopaque, reason: []const u8) void {
        slot_outcome.finishSlot(@ptrCast(@alignCast(sch_raw)), @ptrCast(@alignCast(slot_raw)), reason);
    }
    fn finishSpec(slot_raw: *anyopaque, g: *Generator) void {
        slot_outcome.finishSpec(@as(*Slot, @ptrCast(@alignCast(slot_raw))), g);
    }
    fn finishSpecAtCleanup(slot_raw: *anyopaque) void {
        slot_outcome.finishSpecAtCleanup(@as(*Slot, @ptrCast(@alignCast(slot_raw))));
    }
    fn resetTables(xfm: *Trunk) void {
        arch_state.resetTables(xfm);
    }
    fn closeRequest(cfg: *const ModelConfig) void {
        sched.closeRequest(cfg);
    }
    fn publishModelReserved(sch_raw: *anyopaque, model: *LoadedModel) void {
        slot_admission.publishModelReserved(@ptrCast(@alignCast(sch_raw)), model);
    }
    fn markLiveUnflushed(sch_raw: *anyopaque) void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        sch.live_unflushed.store(true, .release);
    }
};

const prefix_hooks: prefix_ops.PrefixHooks = .{
    .close_prefill = PrefixBridge.closePrefill,
    .prepare_commit = PrefixBridge.prepareCommit,
    .prepare_commit_label = PrefixBridge.prepareCommitLabel,
    .publish_live = PrefixBridge.publishLive,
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
};

const PrefillBridge = struct {
    fn resetForRetry(slot_raw: *anyopaque, xfm: *Trunk) void {
        sched.resetForRetry(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreTarget(slot_raw: *anyopaque, xfm: *Trunk) ?sched.RestoreTarget {
        return sched.restoreTarget(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restorePause(slot_raw: *anyopaque, xfm: *Trunk) void {
        sched.restorePause(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreResume(slot_raw: *anyopaque, xfm: *Trunk) void {
        sched.restoreResume(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn restoreEnd(slot_raw: *anyopaque, xfm: *Trunk) void {
        sched.restoreEnd(@ptrCast(@alignCast(slot_raw)), xfm);
    }
    fn publishDiskStats(sch_raw: *anyopaque) void {
        Scheduler_publishDiskStats(@ptrCast(@alignCast(sch_raw)));
    }
    fn skippedMediaAll(deferred_raw: *anyopaque, consumed: usize) ?usize {
        const d: *const vision_queue.DeferredMedia = @ptrCast(@alignCast(deferred_raw));
        const skip = vision_queue.skippedMedia(d.blocks, consumed);
        return if (skip.blocks >= d.blocks.len) skip.rows else null;
    }
    fn freeVisionArray(ve: mlx.mlx_array) void {
        vision_queue.freeVisionArray(ve);
    }
    fn beginMediaEncode(
        media_out: *anyopaque,
        sch_raw: *anyopaque,
        model: *LoadedModel,
        deferred_raw: *anyopaque,
        consumed: usize,
        cancel: *const std.atomic.Value(bool),
    ) anyerror!void {
        const m: *vision_queue.MediaEncode = @ptrCast(@alignCast(media_out));
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const d: *const vision_queue.DeferredMedia = @ptrCast(@alignCast(deferred_raw));
        try m.begin(sch, model, d, consumed, .{ .cancel = cancel });
    }
    fn admitStaticLedger(sch_raw: *anyopaque, slot_raw: *anyopaque) anyerror!void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const slot: *Slot = @ptrCast(@alignCast(slot_raw));
        var protect: slot_admission.EntryIdSet = .{};
        defer protect.deinit(sch.allocator);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            try protect.addLiveExcluding(sch.allocator, sch, @intFromPtr(slot.model), slot);
        }
        try @import("static_bill.zig").admitProtecting(slot, protect.items());
    }
    fn bindMrope(slot_raw: *anyopaque) anyerror!void {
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
        arch_state.setMrope(&slot.ctx.arch_ctx, slot.mrope.pos, slot.mrope.total, slot.mrope.delta);
    }
    fn releaseGroup(xfm: *Trunk, ctx: *ForwardCtx) anyerror!void {
        return arch_state.releaseGroup(xfm, ctx);
    }
    fn nativeDflashArmed(slot_raw: *anyopaque) bool {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.nativeDflashArmed(s);
    }
    fn addLiveShared(allocator: std.mem.Allocator, sch_raw: *anyopaque, model: usize, exclude_raw: *anyopaque, out: *std.ArrayList(u64)) anyerror!void {
        const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
        const exclude: *const Slot = @ptrCast(@alignCast(exclude_raw));
        var set: slot_admission.EntryIdSet = .{};
        defer set.deinit(allocator);
        try set.addLiveShared(allocator, sch, model, exclude);
        for (set.items()) |id| {
            if (std.mem.indexOfScalar(u64, out.items, id) == null) try out.append(allocator, id);
        }
    }
    fn addLive(allocator: std.mem.Allocator, sch_raw: *anyopaque, model: usize, out: *std.ArrayList(u64)) anyerror!void {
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
    fn logCheckpointsKept(slot_raw: *anyopaque, kept: u32, cp_max: u32) void {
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
        const warm: bills_policy.WarmPrefix = .{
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
    fn hasActiveDecoders(sch_raw: *anyopaque) bool {
        return Scheduler_hasActiveDecoders(@ptrCast(@alignCast(sch_raw)));
    }
    fn thoughtGrid(slot_raw: *anyopaque, gen: *const Generator) ?u32 {
        const s: *const Slot = @ptrCast(@alignCast(slot_raw));
        return sched.thoughtGrid(s, gen);
    }
    fn armArchThoughtPoint(slot_raw: *anyopaque, gen: *Generator, checkpoints_on: bool) void {
        sched.armThoughtPoint(@ptrCast(@alignCast(slot_raw)), gen, checkpoints_on);
    }
};

const prefill_hooks: prefill_driver.PrefillHooks = .{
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
    .native_dflash_armed = PrefillBridge.nativeDflashArmed,
    .add_live_shared = PrefillBridge.addLiveShared,
    .add_live = PrefillBridge.addLive,
    .admission_pass_armed = PrefillBridge.admissionPassArmed,
    .fewer_checkpoints_to_admit = PrefillBridge.fewerCheckpointsToAdmit,
    .log_checkpoints_kept = PrefillBridge.logCheckpointsKept,
    .post_eviction_prefill_chunk = PrefillBridge.postEvictionPrefillChunk,
    .growth_commit_at = PrefillBridge.growthCommitAt,
    .adaptive_chunk_width_for = PrefillBridge.adaptiveChunkWidthFor,
    .has_active_decoders = PrefillBridge.hasActiveDecoders,
    .thought_grid = PrefillBridge.thoughtGrid,
    .arm_arch_thought_point = PrefillBridge.armArchThoughtPoint,
};

fn wrapCommitHook(commit: *const fn (*Scheduler, *Slot) void) prefix_ops.CommitHook {
    const Invoke = struct {
        fn call(ctx: ?*const anyopaque, sch_raw: *anyopaque, slot_raw: *anyopaque) void {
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
fn Scheduler_closePrefill(slot: *Slot) void {
    closePrefill(slot);
}
fn Scheduler_hasActiveDecoders(sch: *Scheduler) bool {
    return hasActiveDecoders(sch);
}

pub fn finalizeSlotOnce(sch: *Scheduler, slot: *Slot, mode: FinalizeMode) void {
    const sv = slotPrefixView(slot);
    slot_exit.finalizeSlotOnce(sch.prefixHost(), &sv, mode, null);
}

/// A session row with `request_id` 0 is a cached entry, not a request, so live ids start at 1.
pub const first_request_id: u64 = 1;

/// Plan 05 Phase D: cold-load work item. Re-exported from `control_plane`.
pub const load_refusal_cap = control_plane.load_refusal_cap;
pub const BudgetRevise = control_plane.BudgetRevise;
pub const LoadRequest = control_plane.LoadRequestFor(streaming_budget.FitResolver);
pub const UnloadRequest = control_plane.UnloadRequest;
pub const LoadReport = control_plane.LoadReport;
pub const AdminQueue = control_plane.AdminQueueFor(LoadRequest, prefix_cache_admin.ClearRequest);
pub const AdminCmd = AdminQueue.Command;
const coldLoadDisk = control_plane.coldLoadDisk;

const ModelLifecycleDeps = struct {
    pub const Scheduler = self_mod.Scheduler;
    pub const LoadRequest = self_mod.LoadRequest;

    pub const preloadCpuState = model_load.preloadCpuState;
    pub const freeCpuState = model_load.freeCpuState;
    pub const applyModelSettings = load_settings.applyModelSettings;
    pub const stampLoopAvailability = load_settings.stampLoopAvailability;
    pub const launchRefusal = load_settings.launchRefusal;
    pub const openLoadCatalog = load_settings.openLoadCatalog;
    pub const mtpChoiceFor = load_settings.mtpChoiceFor;
    pub const mtpStreamingVerdict = load_settings.mtpStreamingVerdict;
    pub const coldLoadDrafterDir = load_settings.coldLoadDrafterDir;
    pub const coldLoadVision = load_settings.coldLoadVision;
    pub const logConcurrency = load_settings.logConcurrency;

    pub const streamedHeadSupportedFromCatalog = load_streaming.streamedHeadSupportedFromCatalog;
    pub const streamedHeadSupportedAt = load_streaming.streamedHeadSupportedAt;
    pub const streamedAssistantBytes = load_streaming.streamedAssistantBytes;
    pub const computeStreamingGeometry = load_streaming.computeStreamingGeometry;
    pub const computeStreamingGeometryForDir = load_streaming.computeStreamingGeometryForDir;
    pub const ramDefaultFromGeometry = load_streaming.ramDefaultFromGeometry;
    pub const ssdBudgetBelowRefusalFromGeometry = load_streaming.ssdBudgetBelowRefusalFromGeometry;
    pub const residentColdLoadBillBytes = load_streaming.residentColdLoadBillBytes;

    pub const coldLoadBill = sched.coldLoadBill;
    pub fn onLedger(cfg: *const ModelConfig, on_engine: bool) bool {
        return @import("static_bill.zig").onLedger(cfg, on_engine);
    }
    pub fn postAdmin(self: *self_mod.Scheduler, cmd: AdminCmd) (error{Shutdown} || std.mem.Allocator.Error)!void {
        return self.postAdmin(cmd);
    }
};
const model_lifecycle_ops = model_lifecycle_mod.ModelLifecycleFor(ModelLifecycleDeps);

const QueueDeps = struct {
    pub const Scheduler = self_mod.Scheduler;
    pub const Slot = self_mod.Slot;
    pub const SubmitParams = self_mod.SubmitParams;
    pub const AdminCmd = self_mod.AdminCmd;
    pub const orphan_vision_cap = vision_queue.orphan_vision_cap;
    pub const cand_max = slot_admission.CAND_MAX;

    pub fn refusingLocked(self: *const self_mod.Scheduler) bool {
        return self.refusingLocked();
    }
    pub fn failQueuedWaiters(self: *self_mod.Scheduler) void {
        self.failQueuedWaiters();
    }
    pub const handOver = slot_outcome.handOver;
    pub const recordSlotCleanup = slot_outcome.recordSlotCleanup;
    pub const checkKvQuant = sched.checkKvQuant;
    pub const parkedBesideLive = sched.parkedBesideLive;
    pub const parkedStateBytes = sched.parkedStateBytes;
    pub const requestBytes = sched.requestBytes;
    pub const modelStateBytes = sched.modelStateBytes;
    pub const admitWithinCaps = slot_admission.admitWithinCaps;
    pub const queueLogLine = slot_admission.queueLogLine;
    pub const queueStartLine = slot_admission.queueStartLine;
    pub const countHoldLocked = slot_admission.countHoldLocked;
    pub const heldBy = slot_admission.heldBy;
    pub const releaseHoldLocked = slot_admission.releaseHoldLocked;
    pub const dropGroup = arch_state.dropGroup;
    pub const closePrefill = self_mod.closePrefill;
    pub const cleanupSlot = self_mod.cleanupSlot;
    pub const releaseNativeStateWith = self_mod.releaseNativeStateWith;
    pub fn coolerRest(c: *const ModelConfig) void {
        @import("arch/cooler.zig").rest(c);
    }
};
const queue_ops = queue_ops_mod.QueueOpsFor(QueueDeps);

const InferenceLoopDeps = struct {
    pub const Scheduler = self_mod.Scheduler;
    pub const Slot = self_mod.Slot;
    pub const SlotPrefill = self_mod.SlotPrefill;
    pub const LoadRequest = self_mod.LoadRequest;
    pub const AdminQueue = self_mod.AdminQueue;
    pub const AdminCmd = self_mod.AdminCmd;
    pub const LoadParams = model_load.LoadParams;
    pub const orphan_vision_cap = vision_queue.orphan_vision_cap;
    pub const prefill_hooks = &self_mod.prefill_hooks;

    pub const signalStarted = model_load.signalStarted;
    pub const doLoadOnInferenceThread = model_load.doLoadOnInferenceThread;
    pub const recordLoadError = model_load.recordLoadError;
    pub const runLoadRequest = model_load.runLoadRequest;
    pub const runUnloadRequest = model_load.runUnloadRequest;

    pub fn runTpFollowerIfNeeded(handle: ?arch_handle.Handle) bool {
        const tp = @import("tp.zig");
        if (!tp.isFollower()) return false;
        @import("arch/serve.zig").followLoop(handle) catch |err| {
            log.err("[tp] follower loop exited with error: {s}\n", .{mlx.settledErrorName(err)});
        };
        @import("server_state.zig").wakeShutdown();
        return true;
    }

    pub const freeVisionArray = vision_queue.freeVisionArray;
    pub const finishSlot = slot_outcome.finishSlot;
    pub const allowsHostedNarrow = sched.allowsHostedNarrow;

    pub const takeTeardownLocked = self_mod.takeTeardownLocked;
    pub const takeOrphanedVisionLocked = self_mod.takeOrphanedVisionLocked;
    pub const drainSlots = self_mod.drainSlots;
    pub const destroyAbandoned = self_mod.destroyAbandoned;
    pub const runPrefixClear = self_mod.runPrefixClear;
    pub const rearmDeclinedTiers = self_mod.rearmDeclinedTiers;
    pub const reviseHotCacheBudgets = self_mod.reviseHotCacheBudgets;
    pub const ranOther = self_mod.ranOther;
    pub const hasWorkPendingLocked = self_mod.hasWorkPendingLocked;
    pub const rearmCheckDue = self_mod.rearmCheckDue;
    pub const gpuWarmTick = self_mod.gpuWarmTick;
    pub const flushLiveStates = self_mod.flushLiveStates;
    pub const flushImatrixCaptures = self_mod.flushImatrixCaptures;
    pub const admitPending = self_mod.admitPending;
    pub const closePrefill = self_mod.closePrefill;
    pub const endPrefillPass = self_mod.endPrefillPass;
    pub const prefillDecodeShare = self_mod.prefillDecodeShare;
    pub const prefillDecodeShareFor = self_mod.prefillDecodeShareFor;
    pub const cullDecoding = self_mod.cullDecoding;
    pub const prefillUnitsLeft = self_mod.prefillUnitsLeft;
    pub const failPrefill = self_mod.failPrefill;
    pub const slotPrefillView = self_mod.slotPrefillView;
    pub const postPrefillTerminal = self_mod.postPrefillTerminal;
    pub const releaseNativeState = self_mod.releaseNativeState;
    pub const runDecodeTick = self_mod.runDecodeTick;
    pub const failTick = self_mod.failTick;
    pub const publishLiveTokens = self_mod.publishLiveTokens;
    pub const slotOnEngine = self_mod.slotOnEngine;
    pub const runSideTick = self_mod.runSideTick;
    pub fn prefillHost(sch: *self_mod.Scheduler) prefill_driver.PrefillHost {
        return sch.prefillHost();
    }
};
const inference_loop_ops = inference_loop_mod.InferenceLoopFor(InferenceLoopDeps);

const DecodeTickDeps = struct {
    pub const Scheduler = self_mod.Scheduler;
    pub const Slot = self_mod.Slot;

    pub const releasePending = spec_dispatch.releasePending;
    pub const detachForPlainBatch = spec_dispatch.detachForPlainBatch;
    pub const tickParadigm = spec_dispatch.tickParadigm;
    pub const soloStep = spec_dispatch.soloStep;

    pub const modelBatches = sched.modelBatches;
    pub const tickClass = sched.tickClass;
    pub const rowsInCompany = sched.rowsInCompany;
    pub const afterSpecBlock = sched.afterSpecBlock;
    pub const readyToBatch = sched.readyToBatch;
    pub const plannerObservesPlainRows = sched.plannerObservesPlainRows;
    pub const joinedRowsMin = sched.joinedRowsMin;
    pub const batchArm = sched.batchArm;
    pub const batchedForward = sched.batchedForward;
    pub const sampleJoinedRows = sched.sampleJoinedRows;
    pub const observeBatchedTick = sched.observeBatchedTick;

    pub const runPlannerTicks = mtp_tick.runPlannerTicks;
    pub const mtpCrowdThresholdFor = mtp_tick.mtpCrowdThresholdFor;
    pub const anyPenalised = mtp_tick.anyPenalised;
    pub const runMtpGroups = mtp_tick.runMtpGroups;
    pub const plannerShape = mtp_tick.plannerShape;

    pub const noteSerial = slot_admission.noteSerial;
    pub const padWasteKeepCount = slot_admission.padWasteKeepCount;
    pub const finishSlot = slot_outcome.finishSlot;
    pub const releaseGroup = arch_state.releaseGroup;
    pub const publishLiveTokens = self_mod.publishLiveTokens;
};
const decode_tick_ops = decode_tick_mod.DecodeTickFor(DecodeTickDeps);

const TestHarnessDeps = struct {
    pub const Scheduler = self_mod.Scheduler;
    pub const first_request_id = self_mod.first_request_id;
    pub const default_spec_hooks = self_mod.default_spec_hooks;
};
const test_harness_ops = if (builtin.is_test) test_harness_mod.TestHarnessFor(TestHarnessDeps) else struct {};

/// Cohesive startup-load synchronization and error-reporting state embedded on `Scheduler`.
pub const StartupState = struct {
    started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    /// Set true by the inference thread if model load fails. Read by `init` / `awaitStartupLoad`.
    load_failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Owned, dupe'd error name (e.g. "MissingVisionWeights"). null on success. Freed in `deinit`.
    load_error_name: ?[]const u8 = null,
    /// Set (under `mu`) once the startup load has passed every refusal that runs before its weights load.
    prechecked: bool = false,
    /// The launch model's claim reference (`ModelRegistry.claimStartupLoad`), held until `releaseStartupPin`.
    pin: ?*LoadedModel = null,
};

/// Continuous-batching scheduler. One per server. Owns the inference
/// thread, the queue of in-flight slots, AND (post-A1) the loaded model
/// state — Trunk + weights + vision encoder + drafter all live here,
/// allocated on the inference thread so mlx's thread-local GPU stream is
/// bound on the right thread from the start.
pub const Scheduler = struct {
    // ── Hot cross-thread locks & per-tick/per-submit atomics (each on its own cache line) ──
    // Declared ahead of the aligned `allocator` sentinel so Zig's descending-alignment layout
    // keeps read-mostly launch config and lock-guarded lists strictly off these lines.
    queue_mu: std.Io.Mutex align(std.atomic.cache_line),
    /// Guards `cached_sessions`.
    digest_mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    /// Monotonic request-id sequence stamped on log lines and session rows: taken atomically via
    /// `takeRequestId` outside `queue_mu` (immutable on the slot; a thought continuation inherits its head's id).
    req_seq: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(first_request_id),
    /// KV + recurrent state the live slots own beyond what the hot caches bill, and the state the current model keeps
    /// between requests, once per tick (`/props`).
    resident_live_kv_bytes: std.atomic.Value(u64) align(std.atomic.cache_line) = std.atomic.Value(u64).init(0),
    /// Tokens forwarded so far by the prefill currently running on the inference thread; 0 when no prefill is in flight.
    inflight_prefill_tokens: std.atomic.Value(u64) align(std.atomic.cache_line),
    /// Post-cache tail the in-flight prefill will forward, same scale as `inflight_prefill_tokens`; 0 when none is running.
    inflight_prefill_expected: std.atomic.Value(u64) align(std.atomic.cache_line),

    // Trailing aligned sentinel: remaining config and lock-guarded scheduler fields pack after this.
    allocator: std.mem.Allocator align(std.atomic.cache_line),
    io: std.Io,

    // ── Plan 05 — multi-model state. Source of truth for model fields is
    //    `current_model` (a borrowed *LoadedModel owned by the registry), with
    //    `model_runtime` owning the atomic load/unload/reload lifecycle reset.
    registry: *ModelRegistry,
    /// The model loaded last, the only per-model state the scheduler keeps: every view of a model derives from it
    /// (`hotPrefixCache`, `currentDflash`), so none outlives the model.
    current_model: ?*LoadedModel,
    /// Active loaded-model runtime mount (drafter state, load generation, post-unload budget-revise window).
    model_runtime: model_lifecycle_mod.ModelRuntime = .{},

    drafter_block_size: u32,
    kv_quant: ?trunk.KVQuantConfig,
    /// `LoadParams.ctx_size`, retained so every load resolves its context
    /// against the launch flag (`model_settings.contextPick`).
    ctx_size_flag: u32,
    /// Prefix-cache budget resolvers retained for cold loads and re-clamping; each model's own
    /// disk and RAM asks live on `ModelConfig.prefix_cache.plan`.
    prefix_cache_mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64,
    prefix_cache_disk_resolver: ?prefix_attach.DiskResolver,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64,
    expert_cache_fit_resolver: ?streaming_budget.FitResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// Launch-flag MTP settings, retained so cold-loaded models honor `--no-mtp` / `--mtp-max-depth`.
    mtp: ?bool,
    mtp_head_kv_quant: bool,
    mtp_depth: u32,
    /// Launch-flag drafter settings, retained for cold loads.
    no_drafter: bool,
    drafter_dir: []const u8,
    primary_model_dir: []const u8,

    /// Per-slot context snapshot for `/metrics.json`, published by the inference
    /// thread inside the `queue_mu` holds that already bracket the cull, the
    /// prefill entry, and the interleave chunk boundaries; readers copy under the
    /// same lock (the `cached_sessions` discipline, on the queue instead).
    live_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    live_session_count: usize = 0,
    /// A DeepSeek live record holds restore points not yet on SSD: the idle park flushes them (`flushLiveStates`).
    live_unflushed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Requests that reached the queue (queue_mu): a test tells one still on its way there from one queued.
    submitted_for_test: u64 = 0,
    /// Server-side service callbacks and flags injected at `init` (defaults to null no-ops in tests; isolated per-instance overrides allowed in tests).
    services: Services = .{},
    /// Test seam: one-shot end-of-turn override consumed under `queue_mu` in `submit`.
    end_turn_for_test: ?EndTurnForTest = null,
    /// Test seam: cancels a prefill after this many chunks, read under `queue_mu` in `prefillChunk`.
    cancel_after_chunks_for_test: ?u32 = null,
    /// Every ready model's hot-cache entries for `/metrics.json`, under `digest_mu`.
    cached_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    cached_session_count: usize = 0,

    /// Moves whenever the loop ran something that is no request's own decode (`ranOther`): a decode clock that spans
    /// a move has no sample (`sched_policy.EpochClock`). Inference thread only.
    work_epoch: u64 = 0,
    /// True while running a hosted narrow decode tick inside another model's fill wait. Suppresses top-level
    /// finalization side effects (`finishSlot` defers commit/release/flush/cache-clear to `cullDecodingWith`).
    in_hosted_tick: bool = false,
    /// Lifetime counters for hosted narrow decode ticks executed during fill waits (inference thread).
    hosted_ticks_total: u64 = 0,
    hosted_ns_total: u64 = 0,

    max_concurrent: u32,
    /// Phase A7 test hook: when true, `runDecodeTick` forces the batched
    /// kernel even at `active.len == 1`. Set via the `SUSHI_FORCE_BATCHED`
    /// environment variable (`=1` to enable).
    force_batched: bool,

    adaptive_exit: ?struct { ctx: *anyopaque, run: *const fn (*anyopaque) void } = null,
    queue_cond: std.Io.Condition,
    pending: std.ArrayList(*Slot),
    decoding: std.ArrayList(*Slot),
    /// Unified inference-thread admin command queue (`load_model`, `unload_model`, `prefix_admin`),
    /// popped only once `cleanupSettledLocked()` holds (`docs/server-lifecycle.md#threads`).
    admin: AdminQueue,
    /// Ready models whose SSD tier the load declined while an SSD size is asked (`publishDiskStats`).
    tiers_declined: std.atomic.Value(u32),
    /// Declined-SSD-tier re-arm probe state (`forced`, stopwatch, backoff wait).
    rearm: control_plane.RearmState,
    /// Slots awaiting cleanup, linked FIFO through `Slot.cleanup_next` (queue_mu).
    cleanup_head: ?*Slot,
    cleanup_tail: ?*Slot,
    /// Condvar + waiter counter waking `waitPassesOut` when `Slot.in_pass` reaches 0.
    pass_cond: std.Io.Condition,
    pass_waiters: std.atomic.Value(u32),
    /// Slots whose `submit` failed after they were built, linked through `Slot.abandoned_next`
    /// (queue_mu). An intrusive list, so handing one over cannot fail for want of memory.
    abandoned: ?*Slot,
    /// Vision arrays of requests whose `submit` failed before a slot took them (queue_mu).
    /// Fixed-size, so handing one over never allocates; the inference thread frees them.
    orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array,
    orphan_vision_n: usize,
    /// Slots out of `pending` whose prefill pass is running: neither pending nor decoding, so
    /// a shutdown reaches them only here (queue_mu).
    prefilling: std.ArrayList(*Slot),
    /// Every admitted slot until its memory is freed, whichever list it is in or between (queue_mu).
    live_hold: slot_admission.LiveHold = .{},
    /// The rows of the widest joined forward this decode tick has dispatched (inference thread).
    tick_joined_rows: u32 = 0,
    /// Metrics sink. Null while metrics are off. Populated from LoadParams, and adopted by the inference thread
    /// (its only writer) once `POST /metrics/enable` publishes one. Read once per REQUEST in `finishSlot`.
    metrics: ?*metrics_mod.Metrics,
    /// Counts `pending.len + decoding.len` for back-pressure.
    in_flight: u32,
    /// Capacity for back-pressure. `submit` waits when in_flight >= cap (`max_concurrent + 32`).
    queue_cap: u32,
    /// What one unit of a request's restore from SSD reads before the loop has the thread back.
    restore_unit_bytes: u64 = sched_policy.RESTORE_UNIT_BYTES,
    submit_cond: std.Io.Condition,

    inference_thread: ?std.Thread,
    /// `ServerConfig.test_on_cooler`, for the cold loads (read in test builds only).
    test_on_cooler: ?bool = null,
    /// `ServerConfig.test_skip_warm`, for the cold loads (read in test builds only).
    test_skip_warm: bool = false,
    budget_revise_gen: std.atomic.Value(u64) = .init(0),
    shutdown: std.atomic.Value(bool),
    /// Set by `beginShutdown`, the first step of a shutdown (queue_mu): from here no new request, load, image encode,
    /// unload or cache job is taken, while the inference thread still settles what was already in flight.
    draining: bool,
    /// Inference loop is parked on `queue_cond` under `queue_mu` (all idle cleanup/turn teardown for prior work is done).
    parked: bool = false,
    /// Startup-load synchronization, failure latch, and launch claim pin.
    startup: StartupState,

    pub const GaugeState = queue_ops_mod.GaugeState;
    pub const ModelRuntime = model_lifecycle_mod.ModelRuntime;
    pub const UnloadedIdle = model_lifecycle_mod.UnloadedIdle;

    /// `UNLOAD_DRAIN_MS`, which a test shortens.
    pub var unload_drain_ms: i64 = model_lifecycle_mod.UNLOAD_DRAIN_MS;

    /// Construct a Scheduler whose inference thread loads the model. Returns once that load has passed every refusal
    /// that runs before its weights load (`model_load.signalPrechecked`); the load runs on, and `awaitStartupLoad`
    /// waits for it. A refusal returns `error.LoadFailed` here, before anything listens; the inference thread has
    /// already cleaned up any partially-allocated mlx state by then.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        params: model_load.LoadParams,
        max_concurrent: u32,
    ) !*Scheduler {
        const self = try allocator.create(Scheduler);
        errdefer allocator.destroy(self);

        const cap = if (max_concurrent == 0) 1 else max_concurrent;
        // Phase A7: force-batched test hook (`SUSHI_FORCE_BATCHED=1`).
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
            .ssd_budget_bytes = params.ssd_budget_bytes,
            .expert_cache_fit_resolver = params.expert_cache_fit_resolver,
            .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
            .ssm_checkpoint_max = params.ssm_checkpoint_max,
            .mtp = params.mtp,
            .mtp_head_kv_quant = params.mtp_head_kv_quant,
            .mtp_depth = params.mtp_depth,
            .no_drafter = params.no_drafter,
            .drafter_dir = params.drafter_dir,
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

        if (!params.no_initial_load and try params.registry.claimStartupLoad(
            params.entry,
            bills_policy.gateEstimateBytes(params.entry.bytes_on_disk, params.config.num_hidden_layers, params.config.hidden_size),
        )) self.startup.pin = params.entry;
        errdefer self.releaseStartupPin();

        const ctx = ThreadCtx{ .scheduler = self, .params = params };
        self.inference_thread = try std.Thread.spawn(.{}, inferenceLoop, .{ctx});

        self.startup.mu.lockUncancelable(io);
        while (!self.startup.started.load(.acquire) and !self.startup.prechecked) {
            self.startup.cond.waitUncancelable(io, &self.startup.mu);
        }
        self.startup.mu.unlock(io);
        if (self.startup.started.load(.acquire)) try self.startupLoadOutcome();
        return self;
    }

    /// Blocks until the startup load is done. submit() relies on xfm/weights being live.
    pub fn awaitStartupLoad(self: *Scheduler) !void {
        self.startup.mu.lockUncancelable(self.io);
        while (!self.startup.started.load(.acquire)) {
            self.startup.cond.waitUncancelable(self.io, &self.startup.mu);
        }
        self.startup.mu.unlock(self.io);
        try self.startupLoadOutcome();
    }

    fn startupLoadOutcome(self: *Scheduler) !void {
        if (!self.startup.load_failed.load(.acquire)) return;
        // Inference thread already exited cleanly. Join + bubble up.
        if (self.inference_thread) |t| t.join();
        self.inference_thread = null;
        const name = self.startup.load_error_name orelse "unknown";
        log.err("[scheduler] model load failed: {s}\n", .{name});
        return error.LoadFailed;
    }

    /// The current model's hot prefix cache: a view derived from `current_model` each time, never stored.
    pub fn hotPrefixCache(self: *const Scheduler) ?*prefix_cache_mod.HotPrefixCache {
        const model = self.current_model orelse return null;
        return if (model.prefix_cache) |*hc| hc else null;
    }

    /// The current model's DFlash drafter, derived as `hotPrefixCache` is.
    pub fn currentDflash(self: *const Scheduler) ?*DflashModel {
        const model = self.current_model orelse return null;
        return model.dflash;
    }

    /// Clears transient per-load staging fields before a startup or cold load so a model
    /// without a drafter never inherits a prior load's stale `drafter_block_size`.
    pub fn beginModelLoad(self: *Scheduler) void {
        self.drafter_block_size = 0;
    }

    /// Synchronizes `model_runtime` and top-level mirrors (`current_model`, `drafter_block_size`)
    /// after a startup or cold load finishes (whether it succeeded or rolled back).
    pub fn syncModelRuntime(self: *Scheduler) void {
        if (self.current_model) |entry| {
            self.model_runtime.mount(entry);
            self.drafter_block_size = entry.drafter_block_size;
            return;
        }
        self.resetActiveModelFields();
    }

    /// Reconciles per-model runtime state after `entry` has been unloaded on the inference thread.
    pub fn onModelUnloaded(self: *Scheduler, entry: *LoadedModel) void {
        if (self.current_model == null or self.current_model == entry or self.model_runtime.entry == entry) {
            self.model_runtime.reset();
            self.current_model = null;
            self.drafter_block_size = 0;
        }
        self.model_runtime.armBudgetRevise(self.io);
        self.clearResidentCountersIfEmpty();
    }

    /// Atomically resets every per-loaded-model field on `Scheduler` back to its unloaded baseline.
    pub fn resetModelRuntime(self: *Scheduler) void {
        self.model_runtime.reset();
        self.current_model = null;
        self.drafter_block_size = 0;
        self.live_unflushed.store(false, .release);
        self.resident_live_kv_bytes.store(0, .monotonic);
    }

    /// Unloads every `.ready`/`.evicting` entry in the registry and resets all per-model runtime state.
    pub fn deinitLoadedModels(self: *Scheduler) void {
        self.model_runtime.deinit(self.registry, self.io);
        self.current_model = null;
        self.drafter_block_size = 0;
        self.live_unflushed.store(false, .release);
        self.resident_live_kv_bytes.store(0, .monotonic);
    }

    fn resetActiveModelFields(self: *Scheduler) void {
        const sw = self.model_runtime.budget_revise_sw;
        self.model_runtime.reset();
        self.model_runtime.budget_revise_sw = sw;
        self.current_model = null;
        self.drafter_block_size = 0;
        self.clearResidentCountersIfEmpty();
    }

    fn clearResidentCountersIfEmpty(self: *Scheduler) void {
        self.registry.mutex.lockUncancelable(self.io);
        const remaining = self.registry.countLoadedLocked();
        self.registry.mutex.unlock(self.io);
        if (remaining == 0) {
            self.live_unflushed.store(false, .release);
            self.resident_live_kv_bytes.store(0, .monotonic);
        }
    }

    pub fn releaseStartupPin(self: *Scheduler) void {
        const entry = self.startup.pin orelse return;
        self.startup.pin = null;
        self.registry.releaseStatus(entry);
    }

    pub fn deinit(self: *Scheduler) void {
        self.shutdown.store(true, .release);
        // Wake inference thread if it's waiting on queue_cond.
        self.queue_mu.lockUncancelable(self.io);
        self.queue_cond.broadcast(self.io);
        self.submit_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);

        if (self.inference_thread) |t| t.join();
        self.releaseStartupPin();

        // Drain any leftover slots — should be empty if all conn threads
        // called `complete` properly, but defensive. Inference thread has
        // already exited by now (joined above), so freeing here is safe.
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

        // Plan 05: release mlx pieces for every .ready/.evicting entry in the registry and reset runtime state.
        self.deinitLoadedModels();
        if (self.startup.load_error_name) |n| self.allocator.free(n);

        self.allocator.destroy(self);
    }

    fn shutdownGate(self: *const Scheduler) control_plane.ShutdownGate {
        return .{
            .draining = &self.draining,
            .shutdown = &self.shutdown,
            .external_shutdown = self.services.shutdown_flag,
        };
    }

    fn prefixHost(self: *Scheduler) prefix_ops.PrefixHost {
        return .{
            .raw = self,
            .allocator = self.allocator,
            .io = self.io,
            .queue_mu = &self.queue_mu,
            .hooks = &prefix_hooks,
        };
    }

    fn cullTarget(self: *Scheduler) prefix_ops.CullTarget {
        const CullBridge = struct {
            fn collectDroppable(sch_raw: *anyopaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void {
                const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                var i: usize = 0;
                while (i < sch.decoding.items.len) {
                    const s = sch.decoding.items[i];
                    const drop = !s.joinsTick();
                    if (drop and if (out.append(allocator, s)) true else |_| false) {
                        _ = sch.decoding.orderedRemove(i);
                        // Hold a pass reference across post-unlock finalization so a concurrent
                        // `Scheduler.complete` blocks in `waitPassesOut` until finish/commit/release ends.
                        _ = s.in_pass.fetchAdd(1, .seq_cst);
                    } else i += 1;
                }
                if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
                publishLiveKvResidency(sch);
            }
            fn leavePassBatch(sch_raw: *anyopaque, slots: []const *anyopaque) void {
                const sch: *Scheduler = @ptrCast(@alignCast(sch_raw));
                for (slots) |rs| sch.leavePass(@ptrCast(@alignCast(rs)));
            }
        };
        return .{
            .host = self.prefixHost(),
            .collect_droppable = CullBridge.collectDroppable,
            .leave_pass_batch = CullBridge.leavePassBatch,
            .view_slot = slotPrefixViewOpaque,
        };
    }

    fn prefillHost(self: *Scheduler) prefill_driver.PrefillHost {
        return .{
            .raw = self,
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
        };
    }

    /// Whether new work is refused: a shutdown was asked (queue_mu).
    fn refusingLocked(self: *const Scheduler) bool {
        return self.shutdownGate().isRefusing();
    }

    fn appendSeatedCachedSessions(entry: *LoadedModel, out: []metrics_mod.Session, n: *usize) void {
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

    fn residencyTarget(self: *Scheduler) control_plane.ResidencyTarget {
        return .{
            .io = self.io,
            .registry = self.registry,
            .storage = self.services.storage,
            .tiers_declined = &self.tiers_declined,
            .metrics = self.metrics,
            .digest_mu = &self.digest_mu,
            .cached_sessions = &self.cached_sessions,
            .cached_session_count = &self.cached_session_count,
            .parked_beside_live = sched.parkedBesideLive,
            .append_seated_sessions = appendSeatedCachedSessions,
        };
    }

    fn budgetReviseTarget(self: *Scheduler) control_plane.BudgetReviseTarget {
        return .{
            .residency = self.residencyTarget(),
            .current_model = self.current_model,
            .prefix_cache_mem_resolver = self.prefix_cache_mem_resolver,
            .budget_revise_gen = &self.budget_revise_gen,
            .sync_parked = @import("static_bill.zig").syncParked,
        };
    }

    /// Ends every queued admin waiter the inference thread has not taken with the shutdown error.
    fn failQueuedWaiters(self: *Scheduler) void {
        self.admin.failQueuedWaiters(self.io);
    }

    /// Hands `cmd` to the inference thread through `admin`, refused once a shutdown was asked.
    pub fn postAdmin(self: *Scheduler, cmd: AdminCmd) (error{Shutdown} || std.mem.Allocator.Error)!void {
        return self.admin.post(self.allocator, self.io, &self.queue_mu, &self.queue_cond, cmd, self.shutdownGate());
    }

    pub fn setEndTurnForTest(self: *Scheduler, v: ?EndTurnForTest) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.end_turn_for_test = v;
    }

    pub fn setCancelAfterChunksForTest(self: *Scheduler, n: ?u32) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.cancel_after_chunks_for_test = n;
    }

    pub fn submit(self: *Scheduler, params: SubmitParams) !*Slot {
        return queue_ops.submit(self, params);
    }

    pub fn replaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) !*Slot {
        return queue_ops.replaceForContinuation(self, old_slot, params);
    }

    fn initSlot(self: *Scheduler, params: SubmitParams) !*Slot {
        return queue_ops.initSlot(self, params);
    }

    pub fn orphanVision(self: *Scheduler, ve: mlx.mlx_array) void {
        queue_ops.orphanVision(self, ve);
    }

    pub fn complete(self: *Scheduler, slot: *Slot) void {
        queue_ops.complete(self, slot);
    }

    pub fn pushCleanupLocked(self: *Scheduler, slot: *Slot) void {
        queue_ops.pushCleanupLocked(self, slot);
    }

    pub fn popCleanupLocked(self: *Scheduler) ?*Slot {
        return queue_ops.popCleanupLocked(self);
    }

    pub fn cleanupSettledLocked(self: *const Scheduler) bool {
        return queue_ops.cleanupSettledLocked(self);
    }

    pub fn drainCleanupQueue(self: *Scheduler) void {
        queue_ops.drainCleanupQueue(self);
    }

    pub fn deinitCleanupQueueForTest(self: *Scheduler) void {
        queue_ops.deinitCleanupQueueForTest(self);
    }

    pub fn leavePass(self: *Scheduler, slot: *Slot) void {
        queue_ops.leavePass(self, slot);
    }

    pub fn leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
        queue_ops.leavePassBatch(self, slots);
    }

    pub fn quiesce(self: *Scheduler, slot: *Slot) void {
        queue_ops.quiesce(self, slot);
    }

    pub fn beginShutdown(self: *Scheduler) void {
        queue_ops.beginShutdown(self);
    }

    pub fn stillHeld(self: *Scheduler, buf: []u8) []const u8 {
        return queue_ops.stillHeld(self, buf);
    }

    /// The next request's id: taken on the connection thread as a request is read, so every line about it, the
    /// first included, names it.
    pub fn takeRequestId(self: *Scheduler) u64 {
        return self.req_seq.fetchAdd(1, .monotonic);
    }

    pub fn beginTickJoined(self: *Scheduler) void {
        self.tick_joined_rows = 0;
    }

    /// A joined forward of `rows` is about to run: called where one is dispatched, so no caller can leave it out.
    /// Single-row dispatches are not joined (`batched_group_size == 0` means none shared a pass).
    pub fn noteJoinedForward(self: *Scheduler, rows: usize) void {
        if (rows < 2) return;
        self.tick_joined_rows = @max(self.tick_joined_rows, @as(u32, @intCast(rows)));
    }

    /// `batched_group_size`: the rows of the tick's widest joined forward, 0 when it joined none.
    pub fn publishTickJoined(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(self.tick_joined_rows);
    }

    /// Clear `batched_group_size` when no slots are decoding (idle or prefill-only).
    pub fn resetJoinedGauge(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(0);
    }

    pub fn gaugeState(self: *Scheduler) GaugeState {
        return queue_ops.gaugeState(self);
    }

    pub fn phaseCounts(self: *Scheduler) metrics_mod.Phases {
        return queue_ops.phaseCounts(self);
    }

    pub fn cancelSlotById(self: *Scheduler, request_id: u64) bool {
        return queue_ops.cancelSlotById(self, request_id);
    }

    pub fn ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        return model_lifecycle_ops.ensureLoaded(self, id_or_empty, report);
    }

    pub fn ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        return model_lifecycle_ops.ensureLoadedFresh(self, id_or_empty, report);
    }

    pub fn release(self: *Scheduler, lm: *LoadedModel) void {
        model_lifecycle_ops.release(self, lm);
    }

    pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        model_lifecycle_ops.releaseStatus(self, lm);
    }

    pub fn unloadModel(self: *Scheduler, id_or_empty: []const u8) !void {
        return model_lifecycle_ops.unloadModel(self, id_or_empty);
    }

    pub fn unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) !void {
        return model_lifecycle_ops.unloadModelIfIdle(self, id_or_empty, idle_window_ms);
    }

    pub fn requestDiskRearm(self: *Scheduler) void {
        model_lifecycle_ops.requestDiskRearm(self);
    }

    pub fn prefixAdmin(self: *Scheduler, req_in: prefix_cache_admin.ClearRequest) !prefix_cache_admin.ClearRequest {
        return model_lifecycle_ops.prefixAdmin(self, req_in);
    }

    pub fn unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
        return model_lifecycle_ops.unloadLruIdleModel(self, keep);
    }

    pub fn batchVerdict(self: *const Scheduler, slot: *const Slot) sched_policy.BatchVerdict {
        _ = self;
        return decode_tick_ops.batchVerdict(slot);
    }

    pub const initForTest = if (builtin.is_test) test_harness_ops.initForTest else @compileError("Scheduler.initForTest is test-only");
};

pub const testSlotModel = if (builtin.is_test) test_harness_mod.testSlotModel else @compileError("testSlotModel is test-only");

const ThreadCtx = inference_loop_ops.ThreadCtx;

/// Bypasses the model-load memory pre-flight. A module global, not a `LoadParams` field, so it applies uniformly to
/// startup loads and later hot-loads; atomic because the settings page flips it from an HTTP thread.
var skip_mem_preflight = std.atomic.Value(bool).init(false);

pub fn setSkipMemPreflight(on: bool) void {
    skip_mem_preflight.store(on, .release);
}

pub fn skipMemPreflight() bool {
    return skip_mem_preflight.load(.acquire);
}

pub const hotCacheMemForLoad = control_plane.hotCacheMemForLoad;

fn reviseHotCacheBudgets(sch: *Scheduler) void {
    control_plane.reviseHotCacheBudgets(sch.budgetReviseTarget());
}

pub fn publishHotCacheResidency(sch: *Scheduler) void {
    control_plane.publishHotCacheResidency(sch.residencyTarget());
}

pub const takeTeardownLocked = queue_ops.takeTeardownLocked;
pub const destroyAbandoned = queue_ops.destroyAbandoned;
pub const takeOrphanedVisionLocked = queue_ops.takeOrphanedVisionLocked;
const hasWorkPendingLocked = queue_ops.hasWorkPendingLocked;

fn rearmCheckDue(sch: *const Scheduler) bool {
    return control_plane.rearmCheckDue(&sch.rearm, &sch.tiers_declined);
}

fn cacheAttach(sch: *const Scheduler) prefix_attach.CacheAttach {
    return control_plane.cacheAttach(
        prefix_attach.CacheAttach,
        sch.prefix_cache_mem_resolver,
        sch.prefix_cache_disk_resolver,
        sch.ssm_checkpoint_stride,
        sch.ssm_checkpoint_max,
    );
}

fn rearmDeclinedTiers(sch: *Scheduler) void {
    control_plane.rearmDeclinedTiers(
        prefix_attach.CacheAttach,
        sch.allocator,
        &sch.rearm,
        &sch.tiers_declined,
        cacheAttach(sch),
        sch.budgetReviseTarget(),
        prefix_attach.rearmDiskTier,
    );
}

pub const effectiveGpuWarmParkNs = control_plane.effectiveGpuWarmParkNs;

fn gpuWarmTick(sch: *Scheduler) void {
    control_plane.gpuWarmTick(sch.io, sch.registry);
}

const TO_PREFILL_MAX = queue_ops_mod.TO_PREFILL_MAX;
pub const respellPrompt = queue_ops.respellPrompt;
const admitPendingLocked = queue_ops.admitPendingLocked;
pub const admitPending = queue_ops.admitPending;

const inferenceLoop = inference_loop_ops.inferenceLoop;
pub const endPrefilling = inference_loop_ops.endPrefilling;
pub const LoopState = inference_loop_ops.LoopState;
pub const loopUnit = inference_loop_ops.loopUnit;
const pickPrefillSlot = inference_loop_ops.pickPrefillSlot;
const decodeTick = inference_loop_ops.decodeTick;
const decodeTickWith = inference_loop_ops.decodeTickWith;
const decodeTickWithHosted = inference_loop_ops.decodeTickWithHosted;

pub fn failPrefill(slot: *Slot, err: anyerror) void {
    const sv = slotPrefillView(slot);
    prefill_driver.failPrefill(&sv, err, &prefix_hooks);
}

pub const tickUnit = decode_tick_ops.tickUnit;
pub const failTick = decode_tick_ops.failTick;

pub fn postPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
    return postPrefillTerminalWith(sch, slot, commitSlotIfApplicable);
}

pub fn postPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: *const fn (*Scheduler, *Slot) void) bool {
    const sv = slotPrefixView(slot);
    return slot_exit.postPrefillTerminalWith(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

pub fn cullDecoding(sch: *Scheduler) void {
    cullDecodingWith(sch, commitSlotIfApplicable);
}

pub fn cullDecodingWith(sch: *Scheduler, commit: *const fn (*Scheduler, *Slot) void) void {
    slot_exit.cullDecodingWith(sch.cullTarget(), wrapCommitHook(commit));
}

pub const drainSlots = queue_ops.drainSlots;
const evictFailedSsmGroupSlots = queue_ops.evictFailedSsmGroupSlots;
const evictFailedSsmGroupSlotsWith = queue_ops.evictFailedSsmGroupSlotsWith;

pub fn cleanupSlot(sch: *Scheduler, s: *Slot) void {
    const sv = slotPrefixView(s);
    slot_exit.cleanupSlot(sch.prefixHost(), &sv);
}

pub fn commitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: *const fn (*Scheduler, *Slot) void) void {
    const sv = slotPrefixView(s);
    slot_exit.commitCancelledAtCleanup(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

pub fn releaseRequestState(slot: *Slot, why: []const u8) void {
    const sv = slotPrefixView(slot);
    slot_exit.releaseRequestState(&sv, why, &prefix_hooks);
}

pub fn releaseNativeStateWith(slot: *Slot, reason: []const u8) void {
    const sv = slotPrefixView(slot);
    slot_exit.finalizeSlotWithoutCommitOnce(&sv, reason, &prefix_hooks);
}

pub fn releaseNativeState(slot: *Slot) void {
    releaseNativeStateWith(slot, "slot release");
}

const publishLiveKvResidency = queue_ops.publishLiveKvResidency;
pub const slotStateBytes = queue_ops.slotStateBytes;

pub fn flushLiveState(entry: *model_registry_mod.LoadedModel, why: []const u8) void {
    control_plane.flushLiveState(entry, why, sched.flushResident, @import("static_bill.zig").syncParked);
}

fn flushLiveStates(sch: *Scheduler, why: []const u8) void {
    control_plane.flushLiveStates(sch.io, sch.registry, &sch.live_unflushed, why, sched.flushResident, @import("static_bill.zig").syncParked);
}

fn flushImatrixCaptures(sch: *Scheduler) void {
    control_plane.flushImatrixCaptures(sch.io, sch.registry);
}

fn runPrefixClear(sch: *Scheduler, req: *prefix_cache_admin.ClearRequest) void {
    prefix_cache_admin.runClear(sch.io, req);
    publishDiskStats(sch);
}

pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    const sv = slotPrefixView(slot);
    prefix_ops.commitSlotIfApplicable(sch.prefixHost(), &sv);
}

pub fn publishDiskStats(sch: *Scheduler) void {
    control_plane.publishDiskStats(sch.io, sch.registry, sch.services.storage, &sch.tiers_declined);
}

const deinitSlotsReturningPool = queue_ops.deinitSlotsReturningPool;

pub const prefillInterleaveEnabled = prefill_driver.prefillInterleaveEnabled;
const swapPrefillInterleaveForTest = prefill_driver.swapPrefillInterleaveForTest;

pub var prefill_decode_share: f32 = sched_policy.PREFILL_DECODE_SHARE_DEFAULT;
pub var prefill_decode_share_explicit: bool = false;

pub fn prefillDecodeShare() f32 {
    return if (prefillInterleaveEnabled()) prefill_decode_share else 0;
}

pub fn prefillDecodeShareFor(n_dec: usize, n_pref: usize) f32 {
    if (!prefillInterleaveEnabled()) return 0;
    return sched_policy.effectiveDecodeShare(prefill_decode_share, prefill_decode_share_explicit, n_dec, n_pref);
}

pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = prefix_ops.WRITE_THROUGH_FLUSH_BOUND_BYTES;
pub const walkCheckpointStride = prefill_driver.walkCheckpointStride;

const waitPassesOut = queue_ops.waitPassesOut;
const hasActiveDecoders = queue_ops.hasActiveDecoders;
const admitForPrefillLocked = queue_ops.admitForPrefillLocked;
const endPrefillPass = queue_ops.endPrefillPass;

const handoverToken = token_sink.handoverToken;

pub fn closePrefill(slot: *Slot) void {
    const sv = slotPrefillView(slot);
    SlotPrefill.close(&sv, &prefill_hooks);
}

fn prefillUnitsLeft(slot: *const Slot) u32 {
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
pub const prefillUnit = inference_loop_ops.prefillUnit;
pub const runPrefill = inference_loop_ops.runPrefill;

fn ranOther(sch: *Scheduler) void {
    sch.work_epoch +%= 1;
}

pub const publishLiveTokens = queue_ops.publishLiveTokens;
const recordDrained = queue_ops.recordDrained;

pub const slotOnEngine = decode_tick_ops.slotOnEngine;
pub const runDecodeTick = decode_tick_ops.runDecodeTick;
pub const decodeTickRows = decode_tick_ops.decodeTickRows;
const runSideTick = decode_tick_ops.runSideTick;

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
const batchedTickAction = decode_tick_mod.batchedTickAction;
const batchEntryStops = decode_tick_mod.batchEntryStops;
const serialFallback = decode_tick_ops.serialFallback;
const runBatchedDecodeTickInner = decode_tick_ops.runBatchedDecodeTickInner;

pub const queue_test_prompt = if (builtin.is_test) &test_harness_mod.queue_test_prompt else @compileError("queue_test_prompt is test-only");
pub const expectError = if (builtin.is_test) test_harness_mod.expectError else @compileError("expectError is test-only");
pub const expectOutcomes = if (builtin.is_test) test_harness_mod.expectOutcomes else @compileError("expectOutcomes is test-only");
pub const submitTestScheduler = if (builtin.is_test) test_harness_ops.submitTestScheduler else @compileError("submitTestScheduler is test-only");

const self_mod = @This();

pub const test_hooks = if (builtin.is_test) struct {
    pub const TO_PREFILL_MAX = self_mod.TO_PREFILL_MAX;
    pub const FillWaitCtx = self_mod.FillWaitCtx;
    pub const admitForPrefillLocked = self_mod.admitForPrefillLocked;
    pub const admitPendingLocked = self_mod.admitPendingLocked;
    pub const coldLoadDisk = self_mod.coldLoadDisk;
    pub const decodeTick = self_mod.decodeTick;
    pub const decodeTickWith = self_mod.decodeTickWith;
    pub const decodeTickWithHosted = self_mod.decodeTickWithHosted;
    pub const deinitSlotsReturningPool = self_mod.deinitSlotsReturningPool;
    pub const endPrefillPass = self_mod.endPrefillPass;
    pub const evictFailedSsmGroupSlots = self_mod.evictFailedSsmGroupSlots;
    pub const evictFailedSsmGroupSlotsWith = self_mod.evictFailedSsmGroupSlotsWith;
    pub const handoverToken = self_mod.handoverToken;
    pub const hasWorkPendingLocked = self_mod.hasWorkPendingLocked;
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
        return sch.initSlot(params);
    }
    pub const waitPassesOut = self_mod.waitPassesOut;
} else struct {};
