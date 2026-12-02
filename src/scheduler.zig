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
const arch_state = @import("arch/arch_state.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const metrics_mod = @import("metrics.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const sleep_inhibit = @import("sleep_inhibit.zig");

const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const Drafter = @import("arch/drafter.zig").Drafter;
const SamplingParams = sampler.SamplingParams;
const dflash_mod = @import("dflash.zig");
const group_cost_mod = @import("mtp_group_cost.zig");
const expert_plan = @import("expert_plan.zig");
const expert_stream_mod = @import("expert_stream.zig");
const DflashModel = dflash_mod.DflashModel;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const slot_outcome = @import("slot_outcome.zig");
const mtp_tick = @import("mtp_tick.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const slot_admission = @import("slot_admission.zig");
pub const control_plane = @import("scheduler/control_plane.zig");
pub const prefill_driver = @import("scheduler/prefill_driver.zig");
pub const prefix_ops = @import("scheduler/prefix_ops.zig");
const services_mod = @import("scheduler/services.zig");
pub const slot_mod = @import("scheduler/slot.zig");
pub const token_sink = @import("scheduler/token_sink.zig");
const vision_queue = @import("vision_queue.zig");
const model_load = @import("model_load.zig");
const load_settings = @import("model_load/settings.zig");
const load_streaming = @import("model_load/streaming.zig");
const prefix_attach = @import("model_load/prefix_attach.zig");
const bills_policy = @import("bills_policy.zig");
const bills_mlx = @import("bills_mlx.zig");
const bills_refusal = @import("bills_refusal.zig");
const streaming_budget = @import("streaming_budget.zig");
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

const default_spec_hooks: services_mod.SpecHooks = .{
    .resume_after_forced = spec_dispatch.resumeAfterForced,
    .observe_plain_tick = spec_dispatch.observePlainTick,
};

const SlotTestCtx = struct {
    var cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.heap.page_allocator, .config = .dense };
    var offset: usize = 0;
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
        var cache = try trunk.KVCache.initWithConfig(allocator, config.num_hidden_layers + config.loop_extra_layers, kv_quant_config);
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);
        return cache;
    }

    pub fn initSsmEntries(allocator: std.mem.Allocator, config: *const model_mod.ModelConfig) !?[]trunk.SSMCacheEntry {
        if (!config.needsSsmEntries()) return null;
        const entries = try allocator.alloc(trunk.SSMCacheEntry, config.num_hidden_layers + config.loop_extra_layers);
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

    pub fn testEmptyCache(allocator: std.mem.Allocator) trunk.KVCache {
        return .{ .entries = &.{}, .step = 0, .allocator = allocator, .config = .dense };
    }

    pub fn testDefaultForwardCtx() model_handle.ForwardCtx {
        return .{
            .cache = &SlotTestCtx.cache,
            .moe_seq_offset = &SlotTestCtx.offset,
            .ssm_entries = null,
            .vision_embeddings = null,
            .capture_hidden = null,
        };
    }
};

pub const SubmitParams = slot_mod.SubmitParamsFor(SlotDeps);
pub const Slot = slot_mod.SlotFor(SlotDeps);
pub const ExecPhase = Slot.ExecPhase;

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
        .enable_mtp = slot.enable_mtp,
        .return_progress = slot.return_progress,
        .mtp = slot.mtp,
        .spec_cfg = slot.spec_cfg,
        .mrope = slot.mrope,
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
    fn setMrope(ctx: *ForwardCtx, pos: ?[]const i32, total: usize, delta: i32) void {
        arch_state.setMrope(&ctx.arch_ctx, pos, total, delta);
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
    .set_mrope = PrefillBridge.setMrope,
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
    prefix_ops.finalizeSlotOnce(sch.prefixHost(), &sv, mode, null);
}

/// A session row with `request_id` 0 is a cached entry, not a request, so live ids start at 1.
pub const first_request_id: u64 = 1;

/// Plan 05 Phase D: cold-load work item. Posted by `Scheduler.ensureLoaded`
/// when a request targets an `.unloaded` (or freshly-evicted) entry; the
/// inference thread drains the queue between ticks. The conn thread parses
/// `config.json` / tokenizer / chat_config on its own thread (CPU only,
/// no mlx ops) and hands the pre-parsed CPU state to the inference thread,
/// inference thread, which does the mlx-allocating work (weights + Trunk + vision +
/// drafter). Re-exported from `control_plane`.
pub const load_refusal_cap = control_plane.load_refusal_cap;
pub const BudgetRevise = control_plane.BudgetRevise;
pub const LoadRequest = control_plane.LoadRequestFor(streaming_budget.FitResolver);
pub const UnloadRequest = control_plane.UnloadRequest;
pub const LoadReport = control_plane.LoadReport;
pub const AdminQueue = control_plane.AdminQueueFor(LoadRequest, prefix_cache_admin.ClearRequest);
pub const AdminCmd = AdminQueue.Command;
const coldLoadDisk = control_plane.coldLoadDisk;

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
    allocator: std.mem.Allocator,
    io: std.Io,

    // ── Plan 05 — multi-model state. Source of truth for model fields is
    //    `current_model` (a borrowed *LoadedModel owned by the registry).
    registry: *ModelRegistry,
    /// The model loaded last, the only per-model state the scheduler keeps: every view of a model derives from it
    /// (`hotPrefixCache`, `currentDflash`), so none outlives the model.
    current_model: ?*LoadedModel,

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
    /// Launch-flag MTP settings, retained (same rationale as the prefix-cache
    /// fields above) so COLD-LOADED models — on-demand `/v1/load-model`, model
    /// switches — honor `--no-mtp` / `--mtp-max-depth` like the `--model` primary.
    /// Pre-plumbing, the cold-load `LoadRequest` used its struct defaults
    /// (mtp on, default depth), silently ignoring these flags on every
    /// on-demand load and model switch.
    mtp: ?bool,
    mtp_head_kv_quant: bool,
    mtp_depth: u32,
    /// Launch-flag drafter settings, retained for cold loads. `--no-drafter`
    /// became load-bearing on this path the moment `dflash.resolveInDirDrafter`
    /// started probing `<model_dir>/drafter` at load: without it here, a server
    /// launched with speculation off re-enabled it on every model switched to.
    /// `drafter_dir` is the launch `--drafter` path and `primary_model_dir` the
    /// `--model` it belongs to — see `coldLoadDrafterDir` for why it is not
    /// simply copied across.
    no_drafter: bool,
    drafter_dir: []const u8,
    primary_model_dir: []const u8,

    // ── Borrowed refs (CPU-only state owned by the LoadedModel). ──
    drafter_path: []const u8,

    /// KV + recurrent state the live slots own beyond what the hot caches bill, and the state the current model keeps
    /// between requests, once per tick (`/props`).
    resident_live_kv_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// Per-slot context snapshot for `/metrics.json`, published by the inference
    /// thread inside the `queue_mu` holds that already bracket the cull, the
    /// prefill entry, and the interleave chunk boundaries; readers copy under the
    /// same lock (the `cached_sessions` discipline, on the queue instead).
    live_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    live_session_count: usize = 0,
    /// A DeepSeek live record holds restore points not yet on SSD: the idle park flushes them (`flushLiveStates`).
    live_unflushed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Monotonic request-id sequence stamped on log lines and session rows: taken atomically via
    /// `takeRequestId` outside `queue_mu` (immutable on the slot; a thought continuation inherits its head's id).
    req_seq: std.atomic.Value(u64) = .init(first_request_id),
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

    /// Set on unload: the OS hands freed pages back lazily, so the budget revise repeats
    /// before each prefill batch while this is armed and settles as the ceiling recovers.
    budget_revise_sw: ?io_util.Stopwatch = null,
    /// Moves whenever the loop ran something that is no request's own decode (`ranOther`): a decode clock that spans
    /// a move has no sample (`sched_policy.EpochClock`). Inference thread only.
    work_epoch: u64 = 0,
    /// True while running a hosted narrow decode tick inside another model's fill wait. Suppresses top-level
    /// finalization side effects (`finishSlot` defers commit/release/flush/cache-clear to `cullDecodingWith`).
    in_hosted_tick: bool = false,
    /// Lifetime counters for hosted narrow decode ticks executed during fill waits (inference thread).
    hosted_ticks_total: u64 = 0,
    hosted_ns_total: u64 = 0,

    /// Guards `cached_sessions`.
    digest_mu: std.Io.Mutex = .init,

    max_concurrent: u32,
    /// Phase A7 test hook: when true, `runDecodeTick` forces the batched
    /// kernel even at `active.len == 1`. Set via the `SUSHI_FORCE_BATCHED`
    /// environment variable (`=1` to enable). Test-only — production uses
    /// the auto-gate that drops to `runSingleDecodeTick` for single-slot
    /// requests because that path is bit-identical to legacy and supports
    /// speculative decoding (which the batched kernel doesn't).
    force_batched: bool,

    queue_mu: std.Io.Mutex,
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
    /// The conn thread queues a slot here in `complete()` instead of calling
    /// `slot.deinit()` directly — `deinit` frees mlx_arrays via refcount-decrement,
    /// and the underlying GPU memory release races against the inference thread's
    /// stream. Intrusive so `complete()` never allocates and never runs off-thread.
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
    /// Tokens forwarded so far by the prefill currently running on the
    /// inference thread; 0 when no prefill is in flight. The counterpart of the
    /// live-token gauge for the OTHER phase — without it the metrics
    /// panel shows nothing while a multi-minute prefill pins the GPU, because
    /// prompt-token counters and prefill-time histograms only advance when the
    /// request finishes. Written per prefill CHUNK, read by the gauge sampler.
    inflight_prefill_tokens: std.atomic.Value(u64),
    /// Post-cache tail the in-flight prefill will forward, same scale as
    /// `inflight_prefill_tokens`; 0 when none is running.
    inflight_prefill_expected: std.atomic.Value(u64),
    /// Counts `pending.len + decoding.len` for back-pressure.
    in_flight: u32,
    /// Capacity for back-pressure. `submit` waits when in_flight >= cap.
    /// `cap = max_concurrent + queue_depth`. queue_depth = 32 hardcoded
    /// (matches the legacy `max_queue_size`).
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
        // Phase A7: force-batched test hook. The byte-equivalence test sets
        // `SUSHI_FORCE_BATCHED=1` to verify that the batched-kernel
        // output matches the single-slot path token-for-token at temp=0,
        // single client. Uses libc getenv to stay allocator-free.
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
            .drafter_path = params.drafter_dir,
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

        // Plan 05: mlx-allocating state lives on the `LoadedModel` owned by
        // the registry. We can't free the entries here (registry teardown
        // happens later, after serve() returns), but we DO need to release
        // their mlx pieces while we still have a thread bound to the mlx
        // GPU stream — that's actually the calling thread, since the
        // existing pattern frees mlx_array refcount-zeros from
        // `Scheduler.deinit` directly. Walk EVERY .ready entry in the
        // registry (multi-model: more than just `current_model`).
        {
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            var it = self.registry.entries.valueIterator();
            while (it.next()) |entry_ptr| {
                const entry = entry_ptr.*;
                if (entry.state == .ready or entry.state == .evicting) {
                    entry.unloadResident();
                    self.registry.finalizeEvictionLocked(entry);
                }
            }
        }
        self.current_model = null;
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

    /// Whether new work is refused: a shutdown was asked (queue_mu). The flag counts before `beginShutdown`, which
    /// runs when the accept loop next sees it, up to a second later: no waiting request is admitted in that gap.
    fn refusingLocked(self: *const Scheduler) bool {
        return self.shutdownGate().isRefusing();
    }

    fn appendSeatedCachedSessions(entry: *LoadedModel, out: []metrics_mod.Session, n: *usize) void {
        const hc = if (entry.prefix_cache) |*h| h else return;
        const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
        var i: usize = 0;
        while (@import("arch/prefix.zig").liveRecord(&hc.arch, i)) |rec| : (i += 1) {
            if (n.* >= out.len) return;
            if (!rec.ready or rec.tokens.len == 0) continue;
            const bytes: u64 = if (xfm) |x| (@import("arch/prefix.zig").parkedSeatBytes(x, i) orelse continue) else 0;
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

    /// Ends every queued admin waiter the inference thread has not taken with the shutdown error: their requesters
    /// roll back their entry and free what they hold.
    fn failQueuedWaiters(self: *Scheduler) void {
        self.admin.failQueuedWaiters(self.io);
    }

    /// Hands `cmd` to the inference thread through `admin`, refused once a shutdown was asked.
    fn postAdmin(self: *Scheduler, cmd: AdminCmd) (error{Shutdown} || std.mem.Allocator.Error)!void {
        return self.admin.post(self.allocator, self.io, &self.queue_mu, &self.queue_cond, cmd, self.shutdownGate());
    }

    /// Submit a new request. Builds a Slot, queues it, returns the handle.
    /// Blocks if the queue is full (i.e. `in_flight >= queue_cap`). When
    /// the scheduler is shutting down this returns `error.Shutdown`.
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
        // Construct the slot up front so we don't hold the queue mutex
        // through any allocation. Per-request `kv_quant_config` override (Wave
        // 1.A) wins over the process-level default carried on the scheduler.
        // Phase D fix: use the slot's target-model config (not the
        // scheduler's startup-model config) so per-slot state allocation
        // (KVCache shape, SSM entries) matches the model that will
        // actually run the request. Critical when two models with
        // different architectures (e.g. pure-attention + hybrid SSM)
        // share one scheduler.
        const slot = self.initSlot(params) catch |err| {
            if (params.vision_embeddings) |ve| self.orphanVision(ve);
            if (params.deferred_media) |d| d.deinit();
            return err;
        };
        // The slot may own GPU arrays that only the inference thread frees.
        errdefer self.abandon(slot);

        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);

        while (self.in_flight >= self.queue_cap and !self.refusingLocked()) {
            self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
        }
        if (self.refusingLocked()) return error.Shutdown;

        try self.prefilling.ensureUnusedCapacity(self.allocator, self.in_flight + 1);
        // The stable id the log lines and the `/metrics.json` session rows carry, stamped before the slot becomes
        // visible to the inference thread; immutable from here.
        slot.request_id = params.request_id orelse self.takeRequestId();
        if (comptime @import("builtin").is_test) self.submitted_for_test += 1;

        try self.pending.append(self.allocator, slot);
        if (comptime @import("builtin").is_test) if (self.end_turn_for_test) |e| if (e.cache_key == params.cache_key) {
            self.end_turn_for_test = null;
            slot.max_tokens = @min(slot.max_tokens, e.after);
            slot.end_turn_at_cap_for_test = true;
        };
        self.in_flight += 1;
        self.queue_cond.broadcast(self.io);
        return slot;
    }

    /// Atomically hands `old_slot` (a completed thought-head slot) off to the cleanup queue and
    /// enqueues its once-only continuation `params` without waiting on `in_flight >= queue_cap`.
    /// Net change to `in_flight` is zero, preventing queue deadlocks when `queue_cap` requests are
    /// all in flight while immediately releasing `old_slot`'s GPU state and `live_hold` reservation.
    pub fn replaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) !*Slot {
        const cont = self.initSlot(params) catch |err| {
            if (params.vision_embeddings) |ve| self.orphanVision(ve);
            if (params.deferred_media) |d| d.deinit();
            return err;
        };
        // The slot may own GPU arrays that only the inference thread frees.
        errdefer self.abandon(cont);

        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);

        if (self.refusingLocked()) return error.Shutdown;
        waitPassesOut(self, &old_slot.in_pass);
        if (self.refusingLocked()) return error.Shutdown;

        try self.prefilling.ensureUnusedCapacity(self.allocator, self.in_flight + 1);
        cont.request_id = params.request_id orelse self.takeRequestId();
        try self.pending.append(self.allocator, cont);
        if (comptime @import("builtin").is_test) {
            self.submitted_for_test += 1;
            if (self.end_turn_for_test) |e| if (e.cache_key == params.cache_key) {
                self.end_turn_for_test = null;
                cont.max_tokens = @min(cont.max_tokens, e.after);
                cont.end_turn_at_cap_for_test = true;
            };
        }

        // Infallible handoff: detach `old_slot`, remove it from active lists, hand over metrics,
        // and queue it for cleanup on the inference thread while keeping `in_flight` unchanged.
        old_slot.detached.store(true, .release);
        var i: usize = 0;
        while (i < self.pending.items.len) : (i += 1) {
            if (self.pending.items[i] == old_slot) {
                _ = self.pending.orderedRemove(i);
                break;
            }
        }
        i = 0;
        while (i < self.decoding.items.len) : (i += 1) {
            if (self.decoding.items[i] == old_slot) {
                _ = self.decoding.orderedRemove(i);
                break;
            }
        }
        slot_outcome.handOver(old_slot);
        self.pushCleanupLocked(old_slot);
        self.queue_cond.broadcast(self.io);
        return cont;
    }

    fn abandon(self: *Scheduler, slot: *Slot) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        slot.abandoned_next = self.abandoned;
        self.abandoned = slot;
        self.queue_cond.broadcast(self.io);
    }

    fn initSlot(self: *Scheduler, params: SubmitParams) !*Slot {
        // The table became the slot's with the call (`SubmitParams.mrope_pos`): with no slot made, it is freed here.
        errdefer if (params.mrope_pos) |table| self.allocator.free(table);
        if ((params.full_prompt orelse params.prompt_ids).len == 0) return error.EmptyPrompt;
        const slot_config: *const ModelConfig = params.model.config orelse return error.ModelNotReady;
        const eff_kv_quant = params.kv_quant_config orelse
            trunk.KvCacheChoice.resolve(self.kv_quant, slot_config.overrides.kv_quant).config;
        try sched.checkKvQuant(slot_config, eff_kv_quant);
        return Slot.init(self.allocator, self.io, slot_config, params, eff_kv_quant);
    }

    /// `submit` failed before any slot owned `ve`; only the inference thread may free it. Waits
    /// for room rather than allocating; a shutting-down scheduler drops it with the process.
    pub fn orphanVision(self: *Scheduler, ve: mlx.mlx_array) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        while (self.orphan_vision_n == vision_queue.orphan_vision_cap and !self.refusingLocked()) {
            self.submit_cond.waitUncancelable(self.io, &self.queue_mu);
        }
        if (self.orphan_vision_n == vision_queue.orphan_vision_cap) return;
        self.orphan_vision[self.orphan_vision_n] = ve;
        self.orphan_vision_n += 1;
        self.queue_cond.broadcast(self.io);
    }

    /// Hand the slot off to the inference thread for cleanup, and notify any
    /// submitter waiting for queue space. Must be called once per slot
    /// returned by `submit`. Safe whether or not the slot finished normally.
    ///
    /// Why not free here: `slot.deinit()` walks the per-slot KVCache and
    /// calls `mlx_array_free` on each entry. Refcount-shared GPU memory
    /// release queues work against the array's owning stream, which is the
    /// inference thread's. Freeing from a conn thread without that stream
    /// binding crashes mlx 0.31.2 ("no Stream(gpu, N) in current thread").
    /// So we remove the slot from any active list (so the inference thread
    /// stops touching it) and queue it for cleanup on the inference thread.
    pub fn complete(self: *Scheduler, slot: *Slot) void {
        // Distinguish a normal or errored client detach from cancellation: finished or
        // errored slots set `detached` without touching `cancelled` or `cancelReason()`,
        // whereas unfinished detaches assign a cancel reason and mark `cancelled` so any
        // in-flight prefill or decode pass aborts before `waitPassesOut`. Idempotent.
        slot.out_mu.lockUncancelable(self.io);
        const ended_cleanly = slot.finished or slot.error_code != null;
        slot.out_mu.unlock(self.io);
        slot.detached.store(true, .release);
        if (!ended_cleanly) {
            slot.recordCancelReason(if (slot.stop_hit.load(.acquire)) .stop_sequence else .client_cancel);
            slot.cancelled.store(true, .release);
        }

        self.queue_mu.lockUncancelable(self.io);

        // Remove from pending (rare — only if conn thread cancels before
        // prefill) and from decoding (the common case). After this, only the
        // cleanup queue references the slot, so the next inference-thread
        // cleanup drain can safely deinit it.
        var i: usize = 0;
        while (i < self.pending.items.len) : (i += 1) {
            if (self.pending.items[i] == slot) {
                _ = self.pending.orderedRemove(i);
                break;
            }
        }
        // No new pass can take it (cancelled, detached, finished, or errored); wait out
        // the one that has it. It stays in `decoding` meanwhile, so exclusive admission sees
        // it until it reaches the cleanup queue, unless a cull already dropped it (`commitsAtCull`).
        waitPassesOut(self, &slot.in_pass);
        i = 0;
        while (i < self.decoding.items.len) : (i += 1) {
            if (self.decoding.items[i] == slot) {
                _ = self.decoding.orderedRemove(i);
                break;
            }
        }

        self.pushCleanupLocked(slot);
        if (self.in_flight > 0) self.in_flight -= 1;
        self.queue_cond.broadcast(self.io); // wake inference thread to drain
        self.submit_cond.broadcast(self.io); // wake any blocked submitter
        self.queue_mu.unlock(self.io);
    }

    /// Appends `slot` to the FIFO cleanup list (queue_mu held).
    pub fn pushCleanupLocked(self: *Scheduler, slot: *Slot) void {
        std.debug.assert(slot.cleanup_next == null and self.cleanup_tail != slot);
        slot.cleanup_next = null;
        if (self.cleanup_tail) |tail| {
            tail.cleanup_next = slot;
        } else {
            self.cleanup_head = slot;
        }
        self.cleanup_tail = slot;
    }

    /// Pops the oldest slot from the FIFO cleanup list (queue_mu held, or single-threaded teardown).
    pub fn popCleanupLocked(self: *Scheduler) ?*Slot {
        const head = self.cleanup_head orelse return null;
        self.cleanup_head = head.cleanup_next;
        if (self.cleanup_head == null) self.cleanup_tail = null;
        head.cleanup_next = null;
        return head;
    }

    /// True once both the cleanup list and the abandoned list are empty (queue_mu held).
    pub fn cleanupSettledLocked(self: *const Scheduler) bool {
        return self.cleanup_head == null and self.abandoned == null;
    }

    /// Drains all queued cleanup slots through `drainSlots` in batches of 16 (inference thread / tests).
    pub fn drainCleanupQueue(self: *Scheduler) void {
        while (true) {
            var batch: [16]*Slot = undefined;
            var n: usize = 0;
            {
                self.queue_mu.lockUncancelable(self.io);
                defer self.queue_mu.unlock(self.io);
                while (n < batch.len) {
                    batch[n] = self.popCleanupLocked() orelse break;
                    n += 1;
                }
            }
            if (n == 0) return;
            drainSlots(self, batch[0..n]);
        }
    }

    /// Frees every queued cleanup slot directly without running `drainSlots` (test cleanup helper).
    pub fn deinitCleanupQueueForTest(self: *Scheduler) void {
        while (self.popCleanupLocked()) |slot| slot.deinit();
    }

    /// Releases one pass reference on `slot` and wakes any waiter when `in_pass` hits 0.
    /// Caller must NOT hold `self.queue_mu`.
    pub fn leavePass(self: *Scheduler, slot: *Slot) void {
        self.leavePassBatch(&.{slot});
    }

    /// Releases one pass reference on each slot in `slots` and wakes any waiter when an `in_pass` hits 0.
    /// Caller must NOT hold `self.queue_mu`.
    pub fn leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
        var wake = false;
        for (slots) |s| {
            if (s.in_pass.fetchSub(1, .seq_cst) == 1 and self.pass_waiters.load(.seq_cst) > 0) {
                wake = true;
            }
        }
        if (wake) {
            self.queue_mu.lockUncancelable(self.io);
            self.pass_cond.broadcast(self.io);
            self.queue_mu.unlock(self.io);
        }
    }

    /// Wait out the inference pass that holds a cancelled slot, so its statistics stop changing.
    /// The tick filters cancelled slots under `queue_mu`, so no new pass can take it afterwards.
    pub fn quiesce(self: *Scheduler, slot: *Slot) void {
        std.debug.assert(slot.cancelled.load(.acquire));
        self.queue_mu.lockUncancelable(self.io);
        waitPassesOut(self, &slot.in_pass);
        self.queue_mu.unlock(self.io);
    }

    /// The first step of a shutdown, one sweep under one lock: from here every new request, load, image encode, unload
    /// and cache job is refused with `error.Shutdown` (a submitter waiting for room included), every in-flight slot is
    /// cancelled so its connection thread unblocks and runs its `complete`, and every queued load and encode fails.
    /// `server.serve` then waits for the connection threads before `deinit`. Frees nothing: the threads own their slots.
    pub fn beginShutdown(self: *Scheduler) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.draining = true;
        for (self.pending.items) |slot| slot.cancelForShutdown();
        for (self.prefilling.items) |slot| slot.cancelForShutdown();
        for (self.decoding.items) |slot| slot.cancelForShutdown();
        self.failQueuedWaiters();
        self.submit_cond.broadcast(self.io);
        self.queue_cond.broadcast(self.io);
    }

    /// What a shutdown still waits on, for its log line: the requests not yet completed, by id, and the models still
    /// held, with their holds.
    pub fn stillHeld(self: *Scheduler, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        w.writeAll("requests") catch {};
        {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            for ([_][]const *Slot{ self.pending.items, self.prefilling.items, self.decoding.items }) |list| for (list) |slot| {
                w.print(" {d}", .{slot.request_id}) catch {};
            };
        }
        w.writeAll(", models") catch {};
        self.registry.mutex.lockUncancelable(self.io);
        defer self.registry.mutex.unlock(self.io);
        var it = self.registry.entries.valueIterator();
        while (it.next()) |e| {
            const n = e.*.refcount.load(.acquire);
            if (n > 0) w.print(" {s} ({d} holds)", .{ e.*.id, n }) catch {};
        }
        return w.buffered();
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

    pub const GaugeState = struct {
        phases: metrics_mod.Phases,
        busy: bool,
    };

    /// Queue counts plus whether the inference loop is actively servicing work (requests, loads, unloads, media),
    /// read in one hold of `queue_mu` for the adaptive gauge sampler.
    pub fn gaugeState(self: *Scheduler) GaugeState {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        var prefilling: u64 = 0;
        // A slot is appended to `decoding` before its prefill pass lets go of it.
        for (self.prefilling.items) |slot| {
            if (std.mem.indexOfScalar(*Slot, self.decoding.items, slot) == null) prefilling += 1;
        }
        return .{
            .phases = .{ .pending = self.pending.items.len, .prefilling = prefilling, .decoding = self.decoding.items.len },
            .busy = !self.parked or self.in_flight > 0 or hasWorkPendingLocked(self),
        };
    }

    /// The requests it holds, by where each one is: what the queue gauges publish (`Metrics.setPhases`).
    pub fn phaseCounts(self: *Scheduler) metrics_mod.Phases {
        return self.gaugeState().phases;
    }

    /// Cancel a single in-flight slot by its request_id (user/dashboard cancellation).
    /// Returns true if a matching slot was found and cancelled, false otherwise.
    pub fn cancelSlotById(self: *Scheduler, request_id: u64) bool {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        for (self.pending.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        for (self.prefilling.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        for (self.decoding.items) |slot| {
            if (slot.request_id == request_id) {
                slot.cancel();
                return true;
            }
        }
        return false;
    }

    /// Plan 05 Phase D: resolve `id_or_empty` ("" / "sushi" → default)
    /// to a refcounted, ready `*LoadedModel`. Cold-loads on demand: if the
    /// entry is `.unloaded`, parses CPU state, picks an LRU victim if
    /// over caps, and posts a `LoadRequest` to the inference thread,
    /// blocking until the load completes.
    ///
    /// Caller MUST call `release(lm)` once done.
    ///
    /// Errors:
    ///   error.UnknownModelId    — id isn't in the registry.
    ///   error.NoDefaultModel    — id empty AND no default set.
    ///   error.NotEnoughMemory   — would exceed --max-resident-mem and no LRU victim.
    ///   error.ResidentModelsCapReached — --max-resident-models models are resident and none is evictable.
    ///   error.InsufficientMemory — memory preflight refused the load (free
    ///                             RAM can't hold weights + headroom).
    ///   error.LoadFailed        — inference thread reported a load failure.
    ///   error.Shutdown          — scheduler is shutting down.
    /// `report` (null: nobody answers from it) receives what this call's own load reports beside its error.
    pub fn ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        if (self.shutdownAsked()) return error.Shutdown;
        return self.refuseAfterShutdown(try self.ensureLoadedWith(id_or_empty, false, report));
    }

    /// `ensureLoaded` for an explicit load request: a model whose last load failed is tried again with the
    /// current settings and memory instead of answering from the stored failure.
    pub fn ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) !*LoadedModel {
        if (self.shutdownAsked()) return error.Shutdown;
        return self.refuseAfterShutdown(try self.ensureLoadedWith(id_or_empty, true, report));
    }

    /// Every route asked after a shutdown answers it, whatever the model's state: checked at the entry of every model
    /// call, and again on a model held or loaded as the shutdown came.
    fn shutdownAsked(self: *const Scheduler) bool {
        return self.registry.shutting_down.load(.acquire) or self.services.shutdownRequested();
    }

    fn refuseAfterShutdown(self: *Scheduler, lm: *LoadedModel) error{Shutdown}!*LoadedModel {
        if (!self.shutdownAsked()) return lm;
        self.registry.releaseStatus(lm);
        return error.Shutdown;
    }

    fn ensureLoadedWith(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
        // A rescan can retire the entry this load resolved before it claims it: resolve again, and find the entry the
        // registry lists under that id now (a folder moved back) or none.
        var tries: u8 = 0;
        while (true) : (tries += 1) {
            return self.ensureLoadedOnce(id_or_empty, retry_failed, report) catch |err| switch (err) {
                error.EntryRetired => if (tries < 3) continue else error.UnknownModelId,
                else => err,
            };
        }
    }

    fn ensureLoadedOnce(self: *Scheduler, id_or_empty: []const u8, retry_failed: bool, report: ?*LoadReport) !*LoadedModel {
        var unread: LoadReport = .{};
        const rep = report orelse &unread;
        rep.* = .{};
        // Fast path: ready entries. registry.ensureLoaded handles waiting
        // out .loading / .evicting transitions by other callers.
        const fast_result = self.registry.ensureLoadedNaming(id_or_empty, retry_failed, &rep.stored);
        if (fast_result) |lm| return lm else |err| switch (err) {
            error.NotLoaded => {}, // fall through to slow path
            else => return err,
        }

        // Slow path: cold load. Resolve the entry. Re-acquire mutex and
        // re-check state — between the fast-path call and now another
        // caller could have completed the load.
        const entry = try self.registry.resolveEntry(id_or_empty);
        var gate_buf: [512]u8 = undefined;
        if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

        // CPU-only pre-load: parse config / load tokenizer / load chat
        // config. Cheap (~tens of ms); kept outside the mutex so other
        // requests on other models stay unblocked. On failure, the attempt
        // stores it so /v1/models surfaces the failure (and future
        // ensureLoaded calls fail fast instead of re-tripping the same parse
        // error). FileNotFound / parse errors land here.
        var attempt = self.registry.beginAttempt(entry);
        defer attempt.end();
        const settings = model_settings.overrideFor(self.allocator, self.io, entry.path);
        const cpu_state = model_load.preloadCpuState(self.allocator, self.io, entry.path) catch |err| {
            attempt.outcome = .{ .failed = err };
            rep.failed = err;
            return ModelRegistry.loadErrorFromName(@errorName(err));
        };
        // Ownership: on success transfers to the entry inside the
        // inference thread's `doLoadOnInferenceThread`; on any error from
        // here on, free them ourselves before returning.
        var owned = cpu_state;
        var owned_active: bool = true;
        defer if (owned_active) model_load.freeCpuState(self.allocator, &owned);
        load_settings.applyModelSettings(owned.config, settings);
        load_settings.stampLoopAvailability(self.allocator, self.io, owned.config, entry.path);
        if (comptime @import("builtin").is_test) if (self.test_on_cooler) |on| @import("cooler_side.zig").forTest(owned.config, on);
        var launch_buf: [384]u8 = undefined;
        if (load_settings.launchRefusal(&launch_buf, owned.config, self.kv_quant, self.ctx_size_flag, trunk.Trunk.mtp_head_kv_quant_flag)) |r| {
            log.err("{s}\n", .{r.line});
            rep.record(r.line);
            return r.err;
        }

        // Victims selected by the eviction planner (multi-victim: one load may
        // need to free several models to fit). Lives on this stack frame; the
        // slice handed to the LoadRequest stays valid while we block on `done`.
        var victims_buf: [16]*LoadedModel = undefined;
        var n_victims: usize = 0;

        if (self.memory_budget_tenths == 0 and self.ssd_budget_bytes == 0 and owned.config.overrides.budget_settings_conflict) {
            log.err("{s}\n", .{streaming_budget.budget_settings_conflict_msg});
            rep.record(streaming_budget.budget_settings_conflict_msg);
            return error.ConflictingBudgetSettings;
        }
        // Single-pass CheckpointCatalog opened ONCE across both the cold-load gate and the
        // inference-thread load (`req.catalog` borrows `&gate_catalog` until `req.done`).
        var gate_catalog = load_settings.openLoadCatalog(self.io, self.allocator, entry.path, owned.config);
        defer if (gate_catalog) |*c| c.deinit();

        const settings_choice = streaming_budget.resolveBudget(
            self.memory_budget_tenths,
            self.ssd_budget_bytes,
            owned.config.overrides.memory_budget_tenths,
            owned.config.overrides.ssd_budget_gb,
            owned.config.supportsExpertStreaming(),
        );
        const settings_budget = settings_choice.bytes;
        const streaming_gate_bytes: ?u64 = blk_gate: {
            const gate_scope = if (gate_catalog) |*c| c.enter() else null;
            defer if (gate_scope) |s| s.end();
            break :blk_gate if (expert_plan.expertStreamingEngaged(
                owned.config.supportsExpertStreaming(),
                owned.config.expertStreamingRequired(),
                settings_budget,
            )) blk: {
                if (settings_budget == 0 and streaming_budget.ramDefaultTierFor(owned.config) == null) return error.ExpertStreamingRequired;
                const mtp = load_settings.mtpChoiceFor(self.mtp, owned.config);
                const head_supported = if (gate_catalog) |*c|
                    load_streaming.streamedHeadSupportedFromCatalog(self.io, self.allocator, c, owned.config)
                else
                    load_streaming.streamedHeadSupportedAt(self.io, self.allocator, owned.config, entry.path);
                const verdict = load_settings.mtpStreamingVerdict(mtp, head_supported);
                switch (verdict) {
                    .keep => owned.config.stream_mtp_head = true,
                    .refuse => return error.ExpertStreamingMtpUnsupported,
                    .drop_settings => owned.config.overrides.mtp = false,
                    .drop_default, .off => {},
                }
                const assistant_bytes = try load_streaming.streamedAssistantBytes(self.io, self.allocator, owned.config, self.no_drafter, load_settings.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path), entry.path);
                const geom = if (gate_catalog) |*c|
                    try load_streaming.computeStreamingGeometry(self.io, self.allocator, c, owned.config)
                else
                    try load_streaming.computeStreamingGeometryForDir(self.io, self.allocator, entry.path, owned.config);
                const load_vision = load_settings.coldLoadVision(owned.config, true);
                const pack = streaming_budget.packFromGeometry(&geom, owned.config, assistant_bytes);
                const gate_budget: streaming_budget.SsdBudgetChoice = if (settings_choice.mode == .total_memory or settings_budget > 0)
                    settings_choice
                else
                    .{ .bytes = load_streaming.ramDefaultFromGeometry(self.io, owned.config, &geom, streaming_budget.ramDefaultTierFor(owned.config).?, load_vision, assistant_bytes, null).bytes, .origin = .ram_default, .setting_ignored = false };
                const gate_solved = streaming_budget.resolveStreamedColdLoadGate(&pack, gate_budget.mode, gate_budget.bytes, load_vision, mtp.on, true) catch |e| {
                    if (e == error.SsdBudgetBelowResident) {
                        var text_buf: [512]u8 = undefined;
                        const text = load_streaming.ssdBudgetBelowRefusalFromGeometry(&text_buf, owned.config, &geom, entry.path, gate_budget, load_vision, assistant_bytes);
                        log.err("{s}\n", .{text});
                        rep.record(text);
                    }
                    return e;
                };
                switch (gate_solved) {
                    .too_small => |ts| {
                        const src: bills_refusal.BudgetSource = if (settings_choice.origin == .flag) .flag else .setting;
                        var text_buf: [640]u8 = undefined;
                        if (ts.below_vision) {
                            const text = streaming_budget.memoryBudgetVisionRefusal(&text_buf, settings_choice.tenths, pack.split.vision, ts.min_tenths, src);
                            log.err("{s}\n", .{text});
                            rep.record(text);
                            return error.SsdBudgetBelowVision;
                        }
                        const text = bills_refusal.memoryBudgetBelowText(&text_buf, settings_choice.tenths, .{
                            .min_tenths = ts.min_tenths,
                            .total_need_bytes = ts.floor.total_need_bytes,
                            .weights_and_scratch_bytes = ts.floor.weights_budget_bytes -| ts.floor.cache_bytes,
                            .cache_floor_bytes = ts.floor.cache_bytes,
                            .serving_bytes = ts.floor.serving_bytes,
                        }, src, false);
                        log.err("{s}\n", .{text});
                        rep.record(text);
                        return error.SsdBudgetBelowResident;
                    },
                    .gate_bytes => |bytes| break :blk bytes,
                }
            } else if (try sched.coldLoadBill(.{
                .io = self.io,
                .allocator = self.allocator,
                .config = owned.config,
                .path = entry.path,
                .load_vision = load_settings.coldLoadVision(owned.config, false),
                .mtp_on = load_settings.mtpChoiceFor(self.mtp, owned.config).on,
                .no_drafter = self.no_drafter,
                .drafter_dir = load_settings.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                .load_serving_bill = self.services.storage.load_serving_bill,
            })) |bill|
                bill
            else if (model_weights.usesSushiQuantMemoryBill(owned.config))
                try load_streaming.residentColdLoadBillBytes(
                    self.io,
                    self.allocator,
                    owned.config,
                    entry.path,
                    load_settings.coldLoadVision(owned.config, false),
                    load_settings.mtpChoiceFor(self.mtp, owned.config).on,
                    self.no_drafter,
                    load_settings.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
                    self.services.storage.load_serving_bill,
                )
            else
                null;
        };

        // ── Stage 1 (registry mutex): claim .loading, plan eviction.
        {
            self.registry.mutex.lockUncancelable(self.io);
            errdefer self.registry.mutex.unlock(self.io); // the one unlock of every error return

            // Wait out any concurrent .loading / .evicting state.
            wait_loop: while (true) {
                switch (entry.state) {
                    .ready => {
                        _ = entry.refcount.fetchAdd(1, .acq_rel);
                        self.registry.mutex.unlock(self.io);
                        return entry;
                    },
                    .loading, .evicting => {
                        try self.registry.waitStateChangeLocked();
                        continue :wait_loop;
                    },
                    .unloaded, .error_state => {
                        if (entry.state == .error_state and !retry_failed) {
                            rep.stored.set(entry.error_name);
                            return ModelRegistry.loadErrorFromName(entry.error_name);
                        }
                        // Another model's load turns resident when it ends: plan after it, so a model switch queues
                        // behind it instead of loading past the count cap. A stored failure stays until the claim.
                        if (self.registry.otherLoadInFlightLocked(entry)) {
                            try self.registry.waitStateChangeLocked();
                            continue :wait_loop;
                        }
                        break :wait_loop;
                    },
                }
            }
            // Checked again under the mutex a download start holds while it enqueues, so the two never overlap.
            if (self.registry.loadBlocked(&gate_buf, entry) != null) return error.PackDownloading;

            try attempt.claimLocked();

            // Estimate post-load bytes (`gateEstimateBytes`).
            const estimated: u64 = streaming_gate_bytes orelse bills_policy.gateEstimateBytes(entry.bytes_on_disk, owned.config.num_hidden_layers, owned.config.hidden_size);

            // Reserve this load's estimate BEFORE planning eviction, so a
            // concurrent loader sees the pending allocation in its own gate.
            // Without this, two loads can both read a stale resident total
            // (one's bytes not yet committed at markReady), both skip eviction,
            // and oversubscribe GPU memory → Metal OOM → process crash.
            self.registry.reserveLoadWithLedgerLocked(entry, estimated, @import("static_bill.zig").onLedger(owned.config, true));

            // Evict LRU victims until both caps hold for this reservation
            // (multi-victim). On failure — every other resident model is pinned
            // by an in-flight request — roll back and surface a 503 instead of
            // loading anyway and crashing.
            switch (self.registry.planEvictionsDetailedLocked(entry.id, &victims_buf)) {
                .admit => |ad| {
                    n_victims = ad.victims_len;
                },
                .refuse => |r| {
                    // Name the numbers. A refusal that logs NOTHING sends the user
                    // hunting for a concurrent request that does not exist: on an
                    // idle server the cause is always the static cap (#126), and
                    // the flag that moves it is not otherwise discoverable.
                    if (r.reason == .count_cap) {
                        log.err("Refusing to load {s}: --max-resident-models is {d} and {d} model(s) are resident, none evictable (each is serving a request). Retry when one ends, or raise the cap.\n", .{
                            entry.id, self.registry.max_resident_models, self.registry.countLoadedLocked(),
                        });
                        return error.ResidentModelsCapReached;
                    }
                    var text_buf: [768]u8 = undefined;
                    const text = bills_refusal.residentBudgetRefusalText(&text_buf, estimated, r.bounds.cap, r.bounds.held, self.registry.countLoadedLocked());
                    log.err("Refusing to load {s}: {s}\n", .{ entry.id, text });
                    rep.record(text);
                    return error.NotEnoughMemory;
                },
            }
            attempt.victims = victims_buf[0..n_victims];
            // Drain readers on each victim before the inference thread frees it.
            for (victims_buf[0..n_victims]) |v| try self.registry.waitForRefcountZeroLocked(v);
            self.registry.mutex.unlock(self.io);
        }

        // ── Stage 2: build + post LoadRequest, wait for completion.
        const cold_disk = coldLoadDisk(self.services.storage, owned.config, self.ssm_checkpoint_stride);
        if (comptime @import("builtin").is_test) owned.config.test_skip_warm = self.test_skip_warm;
        var req = LoadRequest{
            .entry = entry,
            .config = owned.config,
            .tok = owned.tok,
            .chat_config = owned.chat_config,
            .model_dir = entry.path,
            .catalog = if (gate_catalog) |*c| c else null,
            // Every retained launch setting is re-applied from self.
            // `--no-drafter` / `--drafter` reach cold loads too; the path
            // itself is scoped by `coldLoadDrafterDir`.
            .drafter_dir = load_settings.coldLoadDrafterDir(self.no_drafter, self.primary_model_dir, self.drafter_dir, entry.path),
            .no_drafter = self.no_drafter,
            .load_vision = load_settings.coldLoadVision(owned.config, false),
            .warmup_eager = true,
            .kv_quant = self.kv_quant,
            .prefix_cache_mem_resolver = self.prefix_cache_mem_resolver,
            .prefix_cache_disk_resolver = self.prefix_cache_disk_resolver,
            .memory_budget_tenths = self.memory_budget_tenths,
            .ssd_budget_bytes = self.ssd_budget_bytes,
            .expert_cache_fit_resolver = self.expert_cache_fit_resolver,
            .ssm_checkpoint_stride = cold_disk.stride,
            .ssm_checkpoint_max = self.ssm_checkpoint_max,
            // Cold loads honor the launch-flag MTP settings too (same reason
            // as prefix-cache above) — pre-plumbing these were LoadRequest
            // defaults, so --no-mtp / --mtp-max-depth were silently dropped on
            // every on-demand load and model switch.
            .mtp = self.mtp,
            .mtp_head_kv_quant = self.mtp_head_kv_quant,
            .mtp_depth = self.mtp_depth,
            .evict_entries = victims_buf[0..n_victims],
        };

        try self.postAdmin(.{ .load_model = &req });
        attempt.posted();

        // Block until the inference thread signals done.
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        req.done_mu.unlock(self.io);

        // On success the inference thread took ownership of cpu_state; otherwise we still hold it.
        attempt.outcome = req.outcome;
        switch (req.outcome) {
            .pending => unreachable, // `done` comes with an outcome
            .ok => {},
            .shutdown => return error.Shutdown,
            .failed => |err| {
                rep.failed = err;
                rep.context = req.memory_context_refusal;
                if (req.refusal_text_len > 0) rep.record(req.refusal_text[0..req.refusal_text_len]);
                // Mapped to a typed error so a memory-preflight refusal surfaces as a
                // named 503, not the generic "Model load failed" 500 (#144).
                return ModelRegistry.loadErrorFromName(@errorName(err));
            },
        }

        // Success — inference thread installed cpu_state onto the entry.
        owned_active = false;
        load_settings.logConcurrency(owned.config);

        // Already referenced since the claim, so no other load evicted it; only an explicit
        // unload can have claimed it since `markReady`, and that is a 503, not a failed load.
        self.registry.mutex.lockUncancelable(self.io);
        const ready = entry.state == .ready;
        self.registry.mutex.unlock(self.io);
        if (!ready) return error.NotLoaded;
        attempt.kept = true;
        return entry;
    }

    /// Release a borrowed pointer obtained from `ensureLoaded`. Forwards
    /// to the registry so the refcount decrement + LRU clock bump happen
    /// under registry.mutex.
    pub fn release(self: *Scheduler, lm: *LoadedModel) void {
        self.registry.release(lm);
    }

    /// `release` for a status read — same refcount protocol, no recency
    /// stamp. See `ModelRegistry.releaseStatus`.
    pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        self.registry.releaseStatus(lm);
    }

    /// Free a model's resident GPU state, returning its registry stub to
    /// `.unloaded` so it can reload later. Idempotent — a non-resident model
    /// returns immediately. Marks the entry `.evicting`, drains in-flight
    /// requests (refcount → 0), then hands the mlx free to the inference
    /// thread (stream-bound). Blocks until the free completes.
    /// How long an unload waits for the requests that hold its model, new requests to it waiting behind it meanwhile,
    /// before it refuses with `error.ModelBusy` and the model serves on.
    const UNLOAD_DRAIN_MS: i64 = 30_000;
    /// `UNLOAD_DRAIN_MS`, which a test shortens.
    pub var unload_drain_ms: i64 = UNLOAD_DRAIN_MS;

    pub fn unloadModel(self: *Scheduler, id_or_empty: []const u8) !void {
        return self.unloadModelIfIdle(id_or_empty, null);
    }

    /// `unloadModel` with an optional idle precondition, re-checked under the
    /// registry mutex at the moment we commit.
    ///
    /// The sweep picks a victim, drops the mutex, then calls in, so a request
    /// can arrive in that gap: refcount and age are re-checked under the mutex
    /// before committing. (`planEvictionsLocked` picks and marks under one
    /// hold instead; the sweep cannot, because the unload itself is slow.)
    pub fn unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) !void {
        if (self.shutdownAsked()) return error.Shutdown;
        const entry = try self.registry.resolveEntry(id_or_empty);
        {
            self.registry.mutex.lockUncancelable(self.io);
            wait: while (true) {
                switch (entry.state) {
                    // Already free (or failed-load stub) → nothing to do.
                    .unloaded, .error_state => {
                        self.registry.mutex.unlock(self.io);
                        return;
                    },
                    // Another caller is mid load/evict — wait it out, then
                    // re-check (it may end up resident or unloaded).
                    .loading, .evicting => {
                        self.registry.waitStateChangeLocked() catch |err| {
                            self.registry.mutex.unlock(self.io);
                            return err;
                        };
                        continue :wait;
                    },
                    .ready => break :wait,
                }
            }
            if (idle_window_ms) |window_ms| {
                const now_ms = io_util.nowMsMonotonic(self.io);
                if (!model_registry_mod.ModelRegistry.idleEvictable(entry, now_ms, window_ms)) {
                    self.registry.mutex.unlock(self.io);
                    return;
                }
            }
            self.registry.markEvictingLocked(entry);
            const drained = self.registry.waitForRefcountZeroWithinLocked(entry, unload_drain_ms) catch |err| {
                self.registry.unmarkEvictingLocked(entry);
                self.registry.mutex.unlock(self.io);
                return err;
            };
            if (!drained) {
                const held = entry.refcount.load(.acquire);
                self.registry.unmarkEvictingLocked(entry);
                self.registry.mutex.unlock(self.io);
                log.warn("[registry] unload of {s} refused: {d} request(s) still hold it after {d} ms\n", .{ entry.id, held, unload_drain_ms });
                return error.ModelBusy;
            }
            self.registry.mutex.unlock(self.io);
        }

        var req = UnloadRequest{ .entry = entry };
        self.postAdmin(.{ .unload_model = &req }) catch |err| {
            // Refused at the queue: the model serves on, so a request waiting on it does not wait on a job that never runs.
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
            return err;
        };
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        const shut = req.shutdown;
        req.done_mu.unlock(self.io);
        if (shut) {
            self.registry.mutex.lockUncancelable(self.io);
            defer self.registry.mutex.unlock(self.io);
            if (entry.state == .evicting) self.registry.unmarkEvictingLocked(entry);
            return error.Shutdown;
        }
    }

    /// A saved SSD-cache setting: the loop tries the declined tiers again at its next turn.
    pub fn requestDiskRearm(self: *Scheduler) void {
        self.rearm.forced.store(true, .release);
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.queue_cond.broadcast(self.io);
    }

    /// Runs an SSD prefix-tier job (a clear, or a new byte ceiling) on the inference thread and waits for the answer.
    pub fn prefixAdmin(self: *Scheduler, req_in: prefix_cache_admin.ClearRequest) !prefix_cache_admin.ClearRequest {
        var req = req_in;
        try self.postAdmin(.{ .prefix_admin = &req });
        req.done_mu.lockUncancelable(self.io);
        while (!req.done) req.done_cond.waitUncancelable(self.io, &req.done_mu);
        const shut = req.shutdown;
        req.done_mu.unlock(self.io);
        if (shut) return error.Shutdown;
        return req;
    }

    pub const UnloadedIdle = struct { id: []const u8, bytes: u64 };

    /// Unloads the least recently used resident model nobody holds, other than `keep`, on the
    /// inference thread. Null when none was idle or a request took it before the commit.
    pub fn unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
        self.registry.mutex.lockUncancelable(self.io);
        const entry = self.registry.pickLruEvictable(keep) orelse {
            self.registry.mutex.unlock(self.io);
            return null;
        };
        const bytes = entry.bytes_resident;
        self.registry.mutex.unlock(self.io);

        self.unloadModelIfIdle(entry.id, 0) catch return null;

        self.registry.mutex.lockUncancelable(self.io);
        defer self.registry.mutex.unlock(self.io);
        if (entry.state == .ready) return null;
        return .{ .id = entry.id, .bytes = bytes };
    }

    /// Does this slot's next decode tick actually run the regular (non-speculative)
    /// path? The slot's `enable_*` flags carry the REQUEST's wish; `specParadigm` is
    /// the authoritative dispatch answer, and a generator can also have turned spec
    /// off at runtime. Same class as "a guard that shapes INIT options does not bind DISPATCH".
    fn slotTicksRegular(slot: *const Slot) bool {
        if (Planner.enabled() and slot.plannerForcePlain()) return true;
        const gen = if (slot.legacy_gen) |*g| g else return !(slot.enable_drafter or slot.enable_mtp);
        // A runtime-disabled generator is already ticking regular, so batching it
        // dispatches what it was going to dispatch anyway.
        return gen.spec_disabled_runtime or sched_policy.specParadigm(
            slot.enable_mtp,
            gen.mtp != null,
            gen.drafter_on,
            slot.enable_drafter,
            gen.dflash != null,
        ) == .none;
    }

    /// Does this slot owe a module-head release? One single-slot tick lands it.
    fn slotReleasePending(slot: *const Slot) bool {
        const gen = if (slot.legacy_gen) |*g| g else return false;
        return spec_dispatch.releasePending(gen);
    }

    /// Active-tick gate. Decides whether a slot is eligible for the batched
    /// decode kernel. Hybrid SSM / MoE / encoder models can't ride
    /// the batched kernel (it doesn't model their state), so any slot
    /// targeting such a model falls through to the single-slot path. Phase
    /// D: the gate reads off the slot's own model config — multi-model
    /// means the scheduler's startup config is no longer authoritative.
    fn batchable(self: *const Scheduler, slot: *const Slot) bool {
        return self.batchVerdict(slot) == .ok;
    }

    /// Why a slot does or does not ride the batched kernel. `.ok` batches; every
    /// other arm decodes serial this tick and is what the `[batched] serial` line
    /// and `decode_serial_total{reason}` name.
    pub fn batchVerdict(self: *const Scheduler, slot: *const Slot) sched_policy.BatchVerdict {
        _ = self;
        return sched_policy.batchVerdictOf(.{
            .ticks_regular = slotTicksRegular(slot),
            .release_pending = slotReleasePending(slot),
            .grammar = slot.sampling.constraint != null,
            .forced_call_pending = if (slot.sampling.call_force) |cf| cf.pending() else false,
            .penalty = sampler.penaltyActive(slot.sampling) or slot.top_logprobs != null,
            .model_batches = if (slot.model.handle) |h| sched.modelBatches(arch_handle.trunk(h)) else null,
        });
    }

    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
        return .{
            .allocator = allocator,
            .io = io,
            .registry = testSchedulerRegistry(io),
            .current_model = null,
            .drafter_block_size = 0,
            .kv_quant = null,
            .ctx_size_flag = 0,
            .prefix_cache_mem_resolver = null,
            .prefix_cache_disk_resolver = null,
            .memory_budget_tenths = 0,
            .ssd_budget_bytes = 0,
            .expert_cache_fit_resolver = null,
            .ssm_checkpoint_stride = 0,
            .ssm_checkpoint_max = 0,
            .mtp = null,
            .mtp_head_kv_quant = false,
            .mtp_depth = 0,
            .no_drafter = false,
            .drafter_dir = "",
            .primary_model_dir = "",
            .drafter_path = "",
            .resident_live_kv_bytes = std.atomic.Value(u64).init(0),
            .live_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
            .live_session_count = 0,
            .live_unflushed = std.atomic.Value(bool).init(false),
            .req_seq = .init(first_request_id),
            .cached_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
            .cached_session_count = 0,
            .budget_revise_sw = null,
            .digest_mu = .init,
            .max_concurrent = 1,
            .force_batched = false,
            .queue_mu = .init,
            .queue_cond = .init,
            .pending = .empty,
            .decoding = .empty,
            .admin = .{},
            .tiers_declined = std.atomic.Value(u32).init(0),
            .rearm = .{
                .forced = std.atomic.Value(bool).init(false),
                .sw = io_util.Stopwatch.init(io),
                .wait_ns = 0,
            },
            .cleanup_head = null,
            .cleanup_tail = null,
            .pass_cond = .init,
            .pass_waiters = std.atomic.Value(u32).init(0),
            .abandoned = null,
            .orphan_vision = @splat(.{}),
            .orphan_vision_n = 0,
            .prefilling = .empty,
            .live_hold = .{},
            .metrics = null,
            .inflight_prefill_tokens = std.atomic.Value(u64).init(0),
            .inflight_prefill_expected = std.atomic.Value(u64).init(0),
            .in_flight = 0,
            .queue_cap = 1,
            .submit_cond = .init,
            .inference_thread = null,
            .test_on_cooler = null,
            .test_skip_warm = false,
            .budget_revise_gen = std.atomic.Value(u64).init(0),
            .shutdown = std.atomic.Value(bool).init(false),
            .draining = false,
            .startup = .{},
            .services = .{ .spec = default_spec_hooks },
            .end_turn_for_test = null,
            .cancel_after_chunks_for_test = null,
        };
    }
};

fn testSchedulerRegistry(io: std.Io) *ModelRegistry {
    const One = struct {
        var registry: ?*ModelRegistry = null;
    };
    if (One.registry == null) One.registry = ModelRegistry.init(std.heap.page_allocator, io, null, 1, 0, null) catch unreachable;
    return One.registry.?;
}

pub fn testSlotModel() *LoadedModel {
    const One = struct {
        var model: LoadedModel = undefined;
        var ready: bool = false;
    };
    if (!One.ready) {
        One.model.id = "";
        One.model.path = "";
        One.model.config = null;
        One.model.handle = null;
        One.model.prefix_cache = null;
        One.ready = true;
    }
    return &One.model;
}

var kv_skew_split_logged: bool = false; // one-shot log guard

const ThreadCtx = struct {
    scheduler: *Scheduler,
    params: model_load.LoadParams,
};

/// Bypasses the model-load memory pre-flight. A module global, not a `LoadParams` field, so it applies uniformly to
/// startup loads and later hot-loads; atomic because the settings page flips it from an HTTP thread.
var skip_mem_preflight = std.atomic.Value(bool).init(false);

pub fn setSkipMemPreflight(on: bool) void {
    skip_mem_preflight.store(on, .release);
}

pub fn skipMemPreflight() bool {
    return skip_mem_preflight.load(.acquire);
}

/// Republish the hot cache's residency for the connection thread's admission guard.
/// Called from the inference thread after a commit, eviction, invalidation or model switch.
const BUDGET_REVISE_WINDOW_NS: u64 = control_plane.budget_revise_window_ns;

pub const hotCacheMemForLoad = control_plane.hotCacheMemForLoad;

/// Re-clamp every resident model's hot-cache budget after residency changed (#364): the
/// load-time clamp read the machine with the other models on it and was never revisited, so
/// a model loaded beside a large one kept a ~0 budget for life. Each cache's own resident
/// entries are excluded from the read so a full cache cannot ratchet itself down.
fn reviseHotCacheBudgets(sch: *Scheduler) void {
    control_plane.reviseHotCacheBudgets(sch.budgetReviseTarget());
}

pub fn publishHotCacheResidency(sch: *Scheduler) void {
    control_plane.publishHotCacheResidency(sch.residencyTarget());
}

/// What one inference pass takes under `queue_mu` for teardown and admin commands.
const TeardownTake = struct {
    cleanup_n: usize,
    abandoned: ?*Slot,
    admin: ?AdminCmd,
};

/// Caller holds `queue_mu`.
pub fn takeTeardownLocked(sch: *Scheduler, batch: []*Slot) TeardownTake {
    var n: usize = 0;
    while (n < batch.len) {
        batch[n] = sch.popCleanupLocked() orelse break;
        n += 1;
    }
    const abandoned = sch.abandoned;
    sch.abandoned = null;
    // A queued slot's generator points into its model's transformer, and its connection released
    // the model before the job was queued: the job waits until the whole queue is destroyed.
    const settled = sch.cleanupSettledLocked();
    return .{
        .cleanup_n = n,
        .abandoned = abandoned,
        .admin = sch.admin.popSettledLocked(settled),
    };
}

pub fn destroyAbandoned(head: ?*Slot) void {
    var next = head;
    while (next) |slot| {
        next = slot.abandoned_next;
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        slot.deinit();
    }
}

/// Caller holds `queue_mu`; wakes a submit waiting for room in `orphan_vision`.
pub fn takeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
    const n = sch.orphan_vision_n;
    if (n == 0) return 0;
    @memcpy(out[0..n], sch.orphan_vision[0..n]);
    sch.orphan_vision_n = 0;
    sch.submit_cond.broadcast(sch.io);
    return n;
}

/// Caller holds `queue_mu`. Shared with the wait condition below.
fn hasWorkPendingLocked(sch: *const Scheduler) bool {
    // A refused pending slot waits for its connection to complete it, which wakes the loop.
    return (sch.pending.items.len > 0 and !sch.refusingLocked()) or
        sch.decoding.items.len > 0 or
        sch.prefilling.items.len > 0 or
        sch.cleanup_head != null or
        sch.abandoned != null or
        sch.orphan_vision_n > 0 or
        sch.admin.len() > 0 or
        sch.rearm.forced.load(.acquire);
}

fn rearmCheckDue(sch: *const Scheduler) bool {
    return control_plane.rearmCheckDue(&sch.rearm, &sch.tiers_declined);
}

/// The settings a cold load runs on, for a tier the load declined to attach later.
fn cacheAttach(sch: *const Scheduler) prefix_attach.CacheAttach {
    return control_plane.cacheAttach(
        prefix_attach.CacheAttach,
        sch.prefix_cache_mem_resolver,
        sch.prefix_cache_disk_resolver,
        sch.ssm_checkpoint_stride,
        sch.ssm_checkpoint_max,
    );
}

/// Between requests: re-arms the SSD tiers loads declined, once the volume has room again or an SSD-cache setting
/// was saved. A model a request holds waits for the next look. The check never blocks a request: the loop is its
/// only caller, and it runs when no tick is pending.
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
const gpuWarmTickDue = sched_policy.gpuWarmTickDue;
const gpuWarmBeforePark = sched_policy.gpuWarmBeforePark;

/// Inference thread only. Beside a load that holds the engine's scope, a model on MLX has its queue touched in a turn
/// of MLX's; with none loaded MLX is asked nothing.
fn gpuWarmTick(sch: *Scheduler) void {
    control_plane.gpuWarmTick(sch.io, sch.registry);
}

const TO_PREFILL_MAX = 16;

/// A waiting request's prompt as the conversation it continues spelled it (`HotPrefixCache.respelledPrompt`): a
/// model writes tokens its tokenizer would merge, and the template renders its reply back as text. Run before
/// admission reads the prompt, so the caps, the lookup, the live states and the commit read one token vector.
/// Left as sent: a prompt the client sent as token ids, one with media (its rows are named by position), and one
/// that bypasses the cache. Read again only when the cache's records moved (`stamp`): the one it needs may be a
/// commit that had not landed.
pub fn respellPrompt(slot: *Slot) void {
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    respellAgainst(slot, hc, hc.recordsStamp());
}

fn respellAgainst(slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, stamp: u64) void {
    if (slot.respellStamp() == stamp | 1) return;
    slot.setRespellStamp(stamp | 1);
    if (slot.keepIds() or slot.skipPrefixCache()) return;
    if (slot.media_start != null or slot.vision_key != 0 or slot.media_chain.len > 0 or slot.vision_embeddings != null or slot.deferred_media != null or slot.mrope.pos != null) return;
    const tok = slot.model.tokenizer orelse return;
    const next = (hc.respelledPrompt(slot.allocator, slot.full_prompt, slot.has_tools, slot.cache.config, tok.speller()) catch return) orelse return;
    // A longer spelling takes its tokens from `max_tokens` where the request already filled the context, so the
    // request never asks for more than it was admitted with.
    if (next.len > slot.full_prompt.len) {
        const cfg = slot.model.config;
        var limit: u64 = if (cfg) |c| bills_mlx.getEffectiveContextLength(c) else std.math.maxInt(u64);
        if (cfg) |c| if (c.max_kv_tokens > 0) {
            limit = @min(limit, c.max_kv_tokens);
        };
        const over = (@as(u64, next.len) +| slot.max_tokens) -| @max(limit, @as(u64, slot.full_prompt.len) +| slot.max_tokens);
        if (over >= slot.max_tokens) {
            slot.allocator.free(next);
            return;
        }
        slot.max_tokens -= @intCast(over);
    }
    log.debug("[prefix] prompt respelled as its conversation's record: {d} -> {d} tokens req={d}\n", .{ slot.full_prompt.len, next.len, slot.request_id });
    slot.allocator.free(slot.full_prompt);
    slot.full_prompt = next;
    slot.prefill_progress.total.store(next.len, .release);
}

/// `respellPrompt` for the requests admission reads this pass, the records' stamp read once a cache.
fn respellPending(sch: *Scheduler) void {
    var cache: ?*prefix_cache_mod.HotPrefixCache = null;
    var stamp: u64 = 0;
    for (sch.pending.items[0..@min(sch.pending.items.len, slot_admission.CAND_MAX)]) |slot| {
        const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else continue;
        if (cache != hc) {
            cache = hc;
            stamp = hc.recordsStamp();
        }
        respellAgainst(slot, hc, stamp);
    }
}

/// Takes this pass's admits out of `pending` into `prefilling` and returns how many (queue_mu held).
fn admitPendingLocked(sch: *Scheduler) usize {
    // Nothing waits: no candidate list to build and no decoding slot to scan.
    if (sch.pending.items.len == 0 or sch.refusingLocked()) return 0;
    // An admitted request takes its ledger lines and reserves its rows in its first unit, which the loop runs next:
    // until then the caps and the memory below would not see it.
    for (sch.prefilling.items) |s| if (s.prefillDriver() == null) return 0;
    respellPending(sch);
    var planned: [TO_PREFILL_MAX]*Slot = undefined;
    var refused: [64]*Slot = undefined;
    const tick = slot_admission.admitWithinCaps(sch, &planned, &refused);
    var n_prefill: usize = 0;
    for (refused[0..tick.refused]) |s| removePendingLocked(sch, s);
    for (planned[0..tick.admits]) |slot| {
        removePendingLocked(sch, slot);
        _ = admitForPrefillLocked(sch, slot);
        n_prefill += 1;
    }
    var queue_line: [192]u8 = undefined;
    for (sch.pending.items) |held| {
        if (slot_admission.queueLogLine(sch, &queue_line, held)) |line| log.info("{s} req={d}\n", .{ line, held.request_id });
    }
    return n_prefill;
}

/// The loop's admission step: how many requests left `pending` for `prefilling`.
pub fn admitPending(sch: *Scheduler) usize {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return admitPendingLocked(sch);
}

/// Removes `slot` from `pending` if it is there (queue_mu held).
fn removePendingLocked(sch: *Scheduler, slot: *Slot) void {
    for (sch.pending.items, 0..) |p, i| if (p == slot) {
        _ = sch.pending.orderedRemove(i);
        return;
    };
}

fn inferenceLoop(ctx: ThreadCtx) void {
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
        model_load.signalStarted(sch);
    } else {
        // Startup load runs before the wait loop can acquire.
        sleep_inhibit.setActive(true);
        if (model_load.doLoadOnInferenceThread(sch, params)) |_| {
            log.info("Model ready (loaded on inference thread).\n", .{});
            model_load.signalStarted(sch);
            const tp = @import("tp.zig");
            if (tp.isFollower()) {
                @import("arch/serve.zig").followLoop(params.entry.handle) catch |err| {
                    log.err("[tp] follower loop exited with error: {s}\n", .{mlx.settledErrorName(err)});
                };
                @import("server_state.zig").wakeShutdown();
                return;
            }
        } else |err| {
            model_load.recordLoadError(sch, @errorName(err));
            sch.registry.mutex.lockUncancelable(sch.io);
            sch.registry.markErrorLocked(params.entry, @errorName(err));
            sch.registry.mutex.unlock(sch.io);
            model_load.signalStarted(sch);
            return;
        }
    }

    // The GPU warm window (`--gpu-warm-secs`): open since the last pass that ran a prefill or a
    // decode tick (`worked`).
    var warm_since: ?io_util.Stopwatch = null;
    var warm_ticks: u32 = 0;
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
        var orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array = undefined;
        var orphan_vision_n: usize = 0;
        // Phase D: admin drain. Process ONE control-plane command per tick — load/unload
        // are heavy (~seconds) and re-check the loop between them.
        var admin_cmd: ?AdminCmd = null;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const teardown = takeTeardownLocked(sch, &cleanup_batch);
            cleanup_n = teardown.cleanup_n;
            abandoned = teardown.abandoned;
            orphan_vision_n = takeOrphanedVisionLocked(sch, &orphan_vision);
            admin_cmd = teardown.admin;
        }
        drainSlots(sch, cleanup_batch[0..cleanup_n]);
        destroyAbandoned(abandoned);
        if (orphan_vision_n > 0) {
            // An orphaned encode has no model left to turn to: an array of MLX's is freed in a turn of MLX's, and one
            // of the engine's is freed by the engine on either side.
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            for (orphan_vision[0..orphan_vision_n]) |ve| vision_queue.freeVisionArray(ve);
        }
        const AdminHandlers = struct {
            fn runLoad(raw: *anyopaque, req: *LoadRequest) bool {
                return model_load.runLoadRequest(@ptrCast(@alignCast(raw)), req);
            }
            fn runUnload(raw: *anyopaque, req: *UnloadRequest) void {
                model_load.runUnloadRequest(@ptrCast(@alignCast(raw)), req);
            }
            fn runClear(raw: *anyopaque, req: *prefix_cache_admin.ClearRequest) void {
                runPrefixClear(@ptrCast(@alignCast(raw)), req);
            }
        };
        const admin_res: control_plane.CommandResult = if (admin_cmd) |cmd| AdminQueue.runCommand(cmd, .{
            .ctx = sch,
            .run_load = AdminHandlers.runLoad,
            .run_unload = AdminHandlers.runUnload,
            .run_clear = AdminHandlers.runClear,
        }) else .{};
        worked = admin_res.worked or worked;
        rearmDeclinedTiers(sch);
        if (admin_res.budget_changed) reviseHotCacheBudgets(sch);
        if (cleanup_n > 0 or abandoned != null or orphan_vision_n > 0 or admin_cmd != null) ranOther(sch);
        switch (gpuWarmBeforePark(worked, admin_res.unloaded)) {
            .keep => {},
            .restart => warm_since = io_util.Stopwatch.init(sch.io),
            .close => warm_since = null,
        }
        if (worked or admin_res.unloaded) warm_ticks = 0;
        worked = false;
        if (admin_res.unloaded) sch.budget_revise_sw = io_util.Stopwatch.init(sch.io);

        // 1. Wait for work, then admit: the admitted slots join `prefilling`.
        var n_prefill: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const warm_secs = control_plane.gpuWarmSecs();
            const warm_ns: u64 = @as(u64, warm_secs) * std.time.ns_per_s;
            while (!hasWorkPendingLocked(sch) and !rearmCheckDue(sch) and !sch.shutdown.load(.acquire)) {
                // No later tick runs while parked, so release here.
                sleep_inhibit.setActive(false);
                sch.parked = true;
                defer sch.parked = false;
                if (effectiveGpuWarmParkNs(if (warm_since) |sw| sw.read() else null, warm_ns)) |park_ns| {
                    const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                        .raw = .fromNanoseconds(@intCast(park_ns)),
                        .clock = .awake,
                    } })) |_| false else |err| err == error.Timeout;
                    if (timed_out and gpuWarmTickDue(hasWorkPendingLocked(sch), if (warm_since) |sw| sw.read() else null, warm_ns)) {
                        if (warm_ticks == 0) log.debug("[gpu-warm] keeping the GPU awake for {d} s\n", .{warm_secs});
                        warm_ticks += 1;
                        sch.parked = false;
                        sch.queue_mu.unlock(sch.io);
                        gpuWarmTick(sch);
                        sch.queue_mu.lockUncancelable(sch.io);
                    }
                } else {
                    if (warm_ticks > 0) log.debug("[gpu-warm] idle window over after {d} ticks\n", .{warm_ticks});
                    warm_since = null;
                    warm_ticks = 0;
                    if (sch.live_unflushed.load(.acquire)) {
                        const timed_out = if (sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{
                            .raw = .fromNanoseconds(live_flush_idle_secs * std.time.ns_per_s),
                            .clock = .awake,
                        } })) |_| false else |err| err == error.Timeout;
                        if (timed_out and !hasWorkPendingLocked(sch)) {
                            sch.parked = false;
                            sch.queue_mu.unlock(sch.io);
                            flushLiveStates(sch, "idle");
                            sch.queue_mu.lockUncancelable(sch.io);
                        }
                    } else if (sch.tiers_declined.load(.acquire) > 0) {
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
            if (sch.shutdown.load(.acquire)) break;
            // POST /metrics/enable publishes the sink from another thread; only this thread ever stores `sch.metrics`.
            sch.metrics = metrics_mod.adoptPublished(sch.metrics, metrics_mod.current());
            // Hold until the loop parks again.
            sleep_inhibit.setActive(true);
            sch.services.activity.noteActivity();

            // If only vision/embed/cleanup/load work is pending, loop back to drain it.
            if (sch.pending.items.len == 0 and sch.decoding.items.len == 0 and sch.prefilling.items.len == 0) continue;
        }
        n_prefill = admitPending(sch);

        if (sch.budget_revise_sw) |sw| {
            if (sw.read() > BUDGET_REVISE_WINDOW_NS) sch.budget_revise_sw = null;
            if (n_prefill > 0) reviseHotCacheBudgets(sch);
        }

        // 2. One unit of work, then back to the cleanup and the admission above: a tick of the streams decoding, or
        //    one unit of one request's prefill. The inference thread is the sole mlx caller, and nothing re-enters
        //    this loop.
        worked = loopUnit(sch, &loop);
    }
    endPrefilling(sch);
    flushLiveStates(sch, "shutdown");
    flushImatrixCaptures(sch);
}

/// The loop stops with requests still prefilling (a shutdown cancelled them): each one's pass ends here, so its
/// connection can complete it.
pub fn endPrefilling(sch: *Scheduler) void {
    while (true) {
        sch.queue_mu.lockUncancelable(sch.io);
        const next: ?*Slot = if (sch.prefilling.items.len > 0) sch.prefilling.items[0] else null;
        sch.queue_mu.unlock(sch.io);
        const slot = next orelse return;
        closePrefill(slot);
        {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        endPrefillPass(sch, slot);
    }
}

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

/// One unit of work: a tick of the streams decoding, or one unit of one request's prefill. False when there was none.
pub fn loopUnit(sch: *Scheduler, loop: *LoopState) bool {
    const waiting = blk: {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var left = false;
        for (sch.prefilling.items) |s| left = left or s.cancelled.load(.acquire);
        break :blk .{ .any = sch.prefilling.items.len > 0, .left = left };
    };
    if (!waiting.any) {
        loop.paid_for = null;
        return decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, null);
    }
    // The streams decoding are paid first, unless a client left its prefill: its connection waits on the next unit.
    if (!waiting.left and loop.share.owed(prefillDecodeShare()) and decodeTick(sch, &loop.active, &loop.share, &loop.model_share, &loop.last_decode_model, loop.paid_for)) return true;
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
            slot_outcome.finishSlot(sch, slot, "cancelled");
        }
        endPrefillPass(sch, slot);
        ranOther(sch);
        return true;
    }
    var sw = io_util.Stopwatch.init(sch.io);
    var hosted_ns: u64 = 0;
    const outcome = prefillUnitSettledWith(sch, slot, &loop.model_share, &hosted_ns);
    ranOther(sch);
    // Preserve remaining owed decode ticks and GPU-tail attribution when a different prefill exited on cancellation.
    if (outcome != .cancelled) {
        // With the interleave off the streams tick once when a prefill has ended, never inside one.
        if (prefillInterleaveEnabled()) loop.share.prefillRan(sw.read() -| hosted_ns) else if (outcome == .done) loop.share.prefillRan(0);
    }
    switch (outcome) {
        .more => loop.paid_for = slot,
        .done => {
            loop.paid_for = null;
            endPrefillPass(sch, slot);
        },
        .cancelled => {
            if (loop.paid_for == slot) loop.paid_for = null;
            endPrefillPass(sch, slot);
        },
    }
    // A stream that ended outside a tick (cancelled, or finished by its connection) leaves `decoding` now.
    cullDecoding(sch);
    return true;
}

/// The request whose prefill runs the next unit. One its client left runs first, so its connection is not kept
/// waiting; then one whose restore from SSD is pending, so no other request's lookup runs inside it; then one not
/// started yet, the earliest arrival (admission waits until every admitted request has taken
/// its ledger lines and its rows); then `sched_policy.pickPrefill`, every other one waiting passed over once. With
/// the interleave off a prefill that started runs to its end before another starts.
fn pickPrefillSlot(sch: *Scheduler) ?*Slot {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const all = sch.prefilling.items;
    if (all.len == 0) return null;
    var cancelled: ?usize = null;
    var restoring: ?usize = null;
    var unstarted: ?usize = null;
    var started: ?usize = null;
    for (all, 0..) |slot, i| {
        if (cancelled == null and slot.cancelled.load(.acquire)) cancelled = i;
        if (slot.prefillDriver()) |sp| if (sp.lookup != null) {
            restoring = i;
        };
        if (slot.prefillDriver() == null) {
            if (unstarted == null or slot.request_id < all[unstarted.?].request_id) unstarted = i;
        } else if (started == null) started = i;
    }
    const whole = !prefillInterleaveEnabled();
    const at = cancelled orelse restoring orelse (if (whole) started else null) orelse unstarted orelse blk: {
        const waiting = all[0..@min(all.len, sched_policy.MAX_BATCH_GROUP * 2)];
        var cands: [sched_policy.MAX_BATCH_GROUP * 2]sched_policy.PrefillCand = undefined;
        for (waiting, 0..) |slot, i| {
            cands[i] = .{ .remaining = prefillUnitsLeft(slot), .passed = slot.prefillPassed(), .arrival = slot.request_id };
        }
        break :blk sched_policy.pickPrefill(cands[0..waiting.len]) orelse return null;
    };
    for (all, 0..) |slot, i| slot.setPrefillPassed(if (i == at) 0 else slot.prefillPassed() +| 1);
    return all[at];
}

const PrefillOutcome = enum { more, done, cancelled };

/// One unit of `slot`'s prefill and what its end means for the slot.
fn prefillUnitSettled(sch: *Scheduler, slot: *Slot) PrefillOutcome {
    return prefillUnitSettledWith(sch, slot, null, null);
}

fn prefillUnitSettledWith(
    sch: *Scheduler,
    slot: *Slot,
    model_share: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) PrefillOutcome {
    const step = prefillUnitWithHosted(sch, slot, model_share, hosted_ns_out) catch |err| {
        if (err == error.Cancelled) {
            log.info("[scheduler] prefill aborted: client disconnected req={d}\n", .{slot.request_id});
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            slot_outcome.finishSlot(sch, slot, "cancelled");
            return .cancelled;
        }
        const sp = slot.prefillDriver() orelse {
            failPrefill(slot, err);
            return .done;
        };
        if (err == error.QsaHistoryGap and !sp.qsa_gap_retried) {
            const sv = slotPrefillView(slot);
            sp.retryQsaHistoryGap(&sv, &prefill_hooks);
            return .more;
        }
        failPrefill(slot, err);
        return .done;
    };
    if (step == .more) return .more;
    if (postPrefillTerminal(sch, slot)) return .done;
    // Exact time-to-first-token: elapsed from request arrival
    // (Slot.init, pre-queue-wait) to prefill completion. Captured
    // here rather than derived by subtraction in finishSlot, so a
    // slot that finishes mid-tick can't skew it (metrics TTFT fix).
    slot.first_token_ns = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    sch.queue_mu.lockUncancelable(sch.io);
    sch.decoding.append(sch.allocator, slot) catch |err| {
        sch.queue_mu.unlock(sch.io);
        slot.markError(mlx.settledErrorName(err));
        releaseNativeState(slot);
        return .done;
    };
    sch.queue_mu.unlock(sch.io);
    return .done;
}

/// One tick for the streams decoding, each charged its full wall time (a batched tick's too: a stream advances at the
/// tick's cadence whoever shares it), then the cull: a stream that finished frees its slot, its KV and its end point at
/// once, whatever else the loop is in the middle of. When two or more models have active decoding slots, `model_share`
/// selects one model per tick so every model gets equal wall-time share and per-slot decode timings are never polluted
/// across models. `paid_for` is the prefill whose unit ran last. False when no stream is active.
fn decodeTick(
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
            runDecodeTick(s, slots) catch |err| failTick(slots, err, "[scheduler]");
            return decode_sw.read();
        }
    }.run);
}

fn decodeTickWith(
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

fn decodeTickWithHosted(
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
            if (last_decode_model.* != null and last_decode_model.*.? != tm) ranOther(sch);
            last_decode_model.* = tm;
        } else {
            if (last_decode_model.* != null) ranOther(sch);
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
    cullDecoding(sch);
    // A request that ended outside the tick (during prefill, or cancelled) moved the total too.
    publishLiveTokens(sch.metrics, active.items);
    return active.items.len > 0;
}

/// A request whose prefill failed fails alone, by its settled error's name.
pub fn failPrefill(slot: *Slot, err: anyerror) void {
    const sv = slotPrefillView(slot);
    prefill_driver.failPrefill(&sv, err, &prefix_hooks);
}

/// A decode tick that failed fails the slots it ran, by its settled error's name.
/// One unit of a tick (a row, a joined group, a planner's round): its requests fail by its error, settled, and the
/// tick goes on to the next unit. A unit is the work one error can reach.
pub fn tickUnit(slots: []const *Slot, result: anyerror!void, tag: []const u8) void {
    result catch |e| failTick(slots, e, tag);
}

pub fn failTick(active: []const *Slot, err: anyerror, tag: []const u8) void {
    const name = mlx.settledErrorName(err);
    log.err("{s} decode tick failed: {s}\n", .{ tag, name });
    for (active) |s| s.markError(name);
}

pub fn postPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
    return postPrefillTerminalWith(sch, slot, commitSlotIfApplicable);
}

/// A slot cancelled as its prefill ends joins neither `decoding` nor the cleanup queue until its connection completes
/// it, so the next exclusive request may take the state first: it commits here, before the release, as a cull does.
pub fn postPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: *const fn (*Scheduler, *Slot) void) bool {
    const sv = slotPrefixView(slot);
    return prefix_ops.postPrefillTerminalWith(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

/// The slot still belongs to its connection thread until that thread calls `complete`; the
/// inference thread just stops touching it.
pub fn cullDecoding(sch: *Scheduler) void {
    cullDecodingWith(sch, commitSlotIfApplicable);
}

pub fn cullDecodingWith(sch: *Scheduler, commit: *const fn (*Scheduler, *Slot) void) void {
    prefix_ops.cullDecodingWith(sch.cullTarget(), wrapCommitHook(commit));
}

fn commitsAtCull(s: *Slot) bool {
    const sv = slotPrefixView(s);
    return prefix_ops.commitsAtCull(&sv, &prefix_hooks);
}

/// The cleanup drain's step for one slot the connection thread completed, before its deinit (inference thread).
/// Ends drained slots, the inference loop's and every harness's one path: each request's end, its metrics, the slots
/// freed, each model's pool brought to rest only then (a slot's deinit returns buffers to it), and the hold released.
pub fn drainSlots(sch: *Scheduler, slots: []const *Slot) void {
    if (slots.len == 0) return;
    for (slots) |s| cleanupSlot(sch, s);
    recordDrained(sch.metrics, slots);
    const freed = slot_admission.heldBy(slots);
    // A slot's config outlives the slot; the drain's models, each once.
    var models: [16]*const ModelConfig = undefined;
    var n: usize = 0;
    var extra: std.ArrayList(*const ModelConfig) = .empty;
    defer extra.deinit(sch.allocator);
    var overflow_rest_cfg: ?*const ModelConfig = null;
    for (slots) |s| if (s.model.config) |c| {
        const seen = std.mem.indexOfScalar(*const ModelConfig, models[0..n], c) != null or
            std.mem.indexOfScalar(*const ModelConfig, extra.items, c) != null;
        if (!seen) {
            if (n < models.len) {
                models[n] = c;
                n += 1;
            } else {
                extra.append(sch.allocator, c) catch {
                    if (overflow_rest_cfg == null and @import("cooler_side.zig").onEngine(c)) {
                        overflow_rest_cfg = c;
                    }
                };
            }
        }
    };
    dropSsmGroupsBeforeDeinit(sch, slots);
    deinitSlotsReturningPool(slots);
    const cooler = @import("arch/cooler.zig");
    for (models[0..n]) |c| cooler.rest(c);
    for (extra.items) |c| cooler.rest(c);
    if (overflow_rest_cfg) |c| cooler.rest(c);
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    slot_admission.releaseHoldLocked(sch, freed);
}

/// Fails and evicts any live decoding slots on `model` whose SSM state was part of a batched
/// group whose teardown drop/repack failed, so no request can continue with desynchronized state.
fn evictFailedSsmGroupSlots(sch: *Scheduler, model: *model_registry_mod.LoadedModel, err: anyerror) void {
    evictFailedSsmGroupSlotsWith(sch, model, err, releaseNativeStateWith);
}

fn evictFailedSsmGroupSlotsWith(
    sch: *Scheduler,
    model: *model_registry_mod.LoadedModel,
    err: anyerror,
    comptime release_fn: fn (*Slot, []const u8) void,
) void {
    const err_name = mlx.settledErrorName(err);
    var evicted: [32]*Slot = undefined;
    while (true) {
        var n_evicted: usize = 0;
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            var i: usize = 0;
            while (i < sch.decoding.items.len and n_evicted < evicted.len) {
                const live = sch.decoding.items[i];
                if (live.model == model and live.ssm_entries != null) {
                    _ = sch.decoding.orderedRemove(i);
                    // Hold a pass reference across post-unlock finalization so concurrent
                    // `Scheduler.complete`/`quiesce` waits in `waitPassesOut` until `markError` lands.
                    _ = live.in_pass.fetchAdd(1, .seq_cst);
                    evicted[n_evicted] = live;
                    n_evicted += 1;
                } else {
                    i += 1;
                }
            }
            if (n_evicted > 0) {
                if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
                publishLiveKvResidency(sch);
            }
        }
        if (n_evicted == 0) break;
        {
            defer sch.leavePassBatch(evicted[0..n_evicted]);
            for (evicted[0..n_evicted]) |live| {
                log.err("[scheduler] evicting decoding slot after ssm group drop failure ({s}) model={s} req={d}\n", .{ err_name, model.id, live.request_id });
                release_fn(live, "ssm group drop failed");
                live.markError(err_name);
            }
            sch.queue_mu.lockUncancelable(sch.io);
            publishLiveKvResidency(sch);
            sch.queue_mu.unlock(sch.io);
        }
    }
}

fn dropSsmGroupsBeforeDeinit(sch: *Scheduler, slots: []const *Slot) void {
    for (slots) |s| {
        const entries = s.ssm_entries orelse continue;
        const h = s.model.handle orelse continue;
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        arch_state.dropGroup(arch_handle.trunk(h), entries) catch |err| {
            log.err("[scheduler] ssm group drop failed on slot teardown ({s}) model={s} req={d}\n", .{ mlx.settledErrorName(err), s.model.id, s.request_id });
            evictFailedSsmGroupSlots(sch, s.model, err);
        };
    }
}

pub fn cleanupSlot(sch: *Scheduler, s: *Slot) void {
    const sv = slotPrefixView(s);
    prefix_ops.cleanupSlot(sch.prefixHost(), &sv);
}

pub fn commitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: *const fn (*Scheduler, *Slot) void) void {
    const sv = slotPrefixView(s);
    prefix_ops.commitCancelledAtCleanup(sch.prefixHost(), &sv, wrapCommitHook(commit));
}

pub fn releaseRequestState(slot: *Slot, why: []const u8) void {
    const sv = slotPrefixView(slot);
    prefix_ops.releaseRequestState(&sv, why, &prefix_hooks);
}

/// Native GLM has no reusable prefix snapshot: a slot the inference thread stops touching
/// (finished, errored or cancelled) releases its reserved target state before the next
/// admission read, not when its connection thread completes it. A request on a load's ledger parks what its state
/// holds here too: its connection thread completes it after the next request may run.
pub fn releaseNativeStateWith(slot: *Slot, reason: []const u8) void {
    const sv = slotPrefixView(slot);
    prefix_ops.finalizeSlotWithoutCommitOnce(&sv, reason, &prefix_hooks);
}

pub fn releaseNativeState(slot: *Slot) void {
    releaseNativeStateWith(slot, "slot release");
}

/// Caller holds `queue_mu`; inference thread only (it owns the slots' arrays).
/// `prefilling` is the slot mid-prefill, which is not in `decoding` yet.
/// The byte total feeds `/props` and is always published; the rows only with a `--metrics` sink.
fn publishLiveKvResidency(sch: *Scheduler) void {
    const observe = sch.metrics != null;
    sch.live_session_count = 0;
    var bytes: u64 = 0;
    var current_billed = false;
    for (sch.prefilling.items) |p| {
        const b = slotStateBytes(p);
        bytes += b -| slotDonatedBytes(p);
        current_billed = current_billed or p.model == sch.current_model;
        if (observe) recordLiveSession(sch, p, .prefill, b);
    }
    for (sch.decoding.items) |s| {
        const b = slotStateBytes(s);
        bytes += b -| slotDonatedBytes(s);
        current_billed = current_billed or s.model == sch.current_model;
        if (observe) recordLiveSession(sch, s, .decode, b);
    }
    // What the current model keeps between requests: a live slot of it bills that (`modelStateBytes`), else it is
    // here; the conversations it parks beside its running requests are here either way.
    // Models whose parked seats are accounted in the RAM prefix cache (`seats_ram_enabled`) publish them through
    // `hot_bytes` instead so `/props` `processKvCacheBytes` (`hot_bytes + resident_live_kv_bytes`) never double-counts.
    if (sch.current_model) |m| {
        const seats_in_hot = if (m.prefix_cache) |*hc| hc.seats_ram_enabled else false;
        if (!seats_in_hot) bytes += if (current_billed) sched.parkedBesideLive(m) else sched.parkedStateBytes(m);
    }
    sch.resident_live_kv_bytes.store(bytes, .monotonic);
}

fn recordLiveSession(sch: *Scheduler, s: *const Slot, phase: metrics_mod.Session.Phase, state_bytes: u64) void {
    if (sch.live_session_count == sch.live_sessions.len) return;
    const prompt: u32 = if (phase == .prefill) @intCast(s.full_prompt.len) else s.prompt_tokens;
    // A continuation shows as the reply it carries on: its id, tokens, cap and age.
    const head = s.continuation_of;
    const generated = s.completion_tokens + if (head) |h| h.completion_tokens else 0;
    var session = metrics_mod.Session.init(s.model.id, phase, prompt + s.completion_tokens, s.cached_tokens, generated, state_bytes);
    // sushi extensions over the upstream row: the stable submit sequence, the
    // request's own output cap, and its age — measured from the immutable
    // arrival anchor `Slot.init` stamped, re-derived at every publish so a
    // long tick never leaves a stale age behind.
    session.request_id = if (head) |h| h.request_id else s.request_id;
    session.max_tokens = s.max_tokens + if (head) |h| h.completion_tokens else 0;
    const own_ns: u64 = @intCast(s.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    const age_ns = own_ns + if (head) |h| h.age_ns else 0;
    session.elapsed_seconds = @as(f64, @floatFromInt(age_ns)) / @as(f64, @floatFromInt(std.time.ns_per_s));
    session.entry_id = s.restored_entry;
    if (phase == .prefill) session.prefill = .{
        .total = @intCast(@min(s.full_prompt.len, std.math.maxInt(u32))),
        .cache = s.prefill_progress.cache.load(.monotonic),
        .processed = s.prefill_progress.processed.load(.monotonic),
        .time_ms = s.prefill_progress.elapsed_ms.load(.monotonic),
    };
    sch.live_sessions[sch.live_session_count] = session;
    sch.live_session_count += 1;
}

/// GPU bytes the slot's own state holds: its KV layers, the hybrid's recurrent entries and the
/// ring restore points it holds. A restored share whose buffer the hot cache still owns is billed
/// to that entry (`shared_view`), not here.
pub fn slotStateBytes(s: *const Slot) u64 {
    var bytes = s.cache.residentBytes();
    bytes += sched.requestBytes(s);
    if (s.legacy_gen) |*gen| {
        if (gen.dflash_ctx) |*ctx| bytes += ctx.cache.residentBytes();
    }
    if (s.ssm_entries) |ents| for (ents) |*e| {
        bytes += trunk.ssmEntryBytes(e);
    };
    return bytes + s.ring_cps.bytes() + sched.modelStateBytes(s);
}

/// The part of `slotStateBytes` that the hot-cache bytes already bill: a donated checkout's buffers, which its
/// model's cache counts.
fn slotDonatedBytes(s: *const Slot) u64 {
    const hc = if (s.model.prefix_cache) |*h| h else return 0;
    return hc.donatedBytes(@intFromPtr(s));
}

/// Seconds of an empty queue after which a DeepSeek record's restore points that are not on SSD are written.
const live_flush_idle_secs: u64 = 300;

/// Writes the live restore points of one resident model that keeps any (DeepSeek). Inference thread.
pub fn flushLiveState(entry: *model_registry_mod.LoadedModel, why: []const u8) void {
    control_plane.flushLiveState(entry, why, sched.flushResident, @import("static_bill.zig").syncParked);
}

/// `flushLiveState` for every resident model, the registry lock held only to list them.
fn flushLiveStates(sch: *Scheduler, why: []const u8) void {
    control_plane.flushLiveStates(sch.io, sch.registry, &sch.live_unflushed, why, sched.flushResident, @import("static_bill.zig").syncParked);
}

/// Shutdown exit: an armed activation capture is written HERE, the last point
/// this thread is alive. `Scheduler.deinit` unloads on the caller's thread,
/// where the capture's mlx stream does not exist.
fn flushImatrixCaptures(sch: *Scheduler) void {
    control_plane.flushImatrixCaptures(sch.io, sch.registry);
}

fn runPrefixClear(sch: *Scheduler, req: *prefix_cache_admin.ClearRequest) void {
    prefix_cache_admin.runClear(sch.io, req);
    publishDiskStats(sch);
}

/// Phase A6: commit a slot's KV cache to the hot prefix cache.
/// Delegated to `prefix_ops.commitSlotIfApplicable`.
pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    const sv = slotPrefixView(slot);
    prefix_ops.commitSlotIfApplicable(sch.prefixHost(), &sv);
}

/// Publish every resident model's SSD tier (budget, bytes in use, entries, bytes written) onto its own `LoadedModel`.
/// Inference thread.
pub fn publishDiskStats(sch: *Scheduler) void {
    control_plane.publishDiskStats(sch.io, sch.registry, sch.services.storage, &sch.tiers_declined);
}

/// Free finished slots on the inference thread. The request-end clear ran before this, so a
/// slot that reserved its whole KV up front parked it in MLX's pool, sized to its own prompt
/// (reused by no later request, and the admission bill never counts it back): return it.
fn deinitSlotsReturningPool(slots: []const *Slot) void {
    var returns_pool = false;
    for (slots) |s| {
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        // A model on the engine's stream returns nothing to MLX's pool.
        if (s.model.config) |c| returns_pool = returns_pool or (c.reservesKvCapacity() and !mlx.engine.active);
        s.deinit();
    }
    if (!returns_pool) return;
    const turn = mlx.engine.turnTo(false);
    defer turn.end();
    _ = mlx.mlx_clear_cache();
}

pub const prefillInterleaveEnabled = prefill_driver.prefillInterleaveEnabled;
const swapPrefillInterleaveForTest = prefill_driver.swapPrefillInterleaveForTest;

pub var prefill_decode_share: f32 = 0.25;

pub fn prefillDecodeShare() f32 {
    return if (prefillInterleaveEnabled()) prefill_decode_share else 0;
}

pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = prefix_ops.WRITE_THROUGH_FLUSH_BOUND_BYTES;
pub const walkCheckpointStride = prefill_driver.walkCheckpointStride;

/// Called with `sch.queue_mu` held; returns with it held. Registers in `pass_waiters`
/// before checking `in_pass` with `.seq_cst` so a concurrent `leavePass` cannot miss waking us.
fn waitPassesOut(sch: *Scheduler, in_pass: *std.atomic.Value(u32)) void {
    if (in_pass.load(.acquire) == 0) return;
    _ = sch.pass_waiters.fetchAdd(1, .seq_cst);
    defer _ = sch.pass_waiters.fetchSub(1, .seq_cst);
    while (in_pass.load(.seq_cst) != 0) {
        sch.pass_cond.waitUncancelable(sch.io, &sch.queue_mu);
    }
}

fn hasActiveDecoders(sch: *Scheduler) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.decoding.items) |s| if (s.joinsTick()) return true;
    return false;
}

/// Take `pending[idx]` into this tick's prefill pass (queue_mu held; the caller removes it
/// from `pending`).
fn admitForPrefillLocked(sch: *Scheduler, slot: *Slot) *Slot {
    var start_line: [64]u8 = undefined;
    const waited_ns: u64 = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    if (slot_admission.queueStartLine(&start_line, slot, waited_ns)) |line| log.info("{s} req={d}\n", .{ line, slot.request_id });
    _ = slot.beginPrefill();
    _ = slot.in_pass.fetchAdd(1, .acq_rel);
    slot_admission.countHoldLocked(sch, slot);
    // `submit` reserved room for every in-flight slot.
    sch.prefilling.appendAssumeCapacity(slot);
    return slot;
}

/// The prefill pass over `slot` is over, however it ended.
fn endPrefillPass(sch: *Scheduler, slot: *Slot) void {
    closePrefill(slot);
    sch.queue_mu.lockUncancelable(sch.io);
    for (sch.prefilling.items, 0..) |s, i| {
        if (s != slot) continue;
        _ = sch.prefilling.swapRemove(i);
        break;
    }
    if (slot.in_pass.fetchSub(1, .seq_cst) == 1 and sch.pass_waiters.load(.seq_cst) > 0) {
        sch.pass_cond.broadcast(sch.io);
    }
    sch.queue_mu.unlock(sch.io);
}

/// t1 is on the host once an MTP prefill ends; the first round would only stream it after its
/// verify. An EOS t1 stays with the round, which ends the answer the usual way.
const handoverToken = token_sink.handoverToken;

/// The prefill of `slot` is over, however it ended: what it still holds is freed.
pub fn closePrefill(slot: *Slot) void {
    const sv = slotPrefillView(slot);
    SlotPrefill.close(&sv, &prefill_hooks);
}

/// Units a prefill has left, for the loop's pick: its chunks at its width, and what comes before them.
fn prefillUnitsLeft(slot: *const Slot) u32 {
    return SlotPrefill.unitsLeftParts(
        slot.prefillDriver(),
        slot.model.config,
        slot.full_prompt.len,
        slot.deferred_media != null,
    );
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

const FillWaitCtx = struct {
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
            runHostedSideTick(s, slots, slotOnEngine(slots[0])) catch |err| failTick(slots, err, "[hosted]");
            // Flush any open Cooler pass before `turn.end()` leaves the hosted model's turn.
            if (mlx.engine.hasOpenPass()) mlx.engine.submit() catch |err| {
                mlx.engine.close();
                failTick(slots, err, "[hosted]");
            };
            mlx.checkLatch() catch |err| failTick(slots, err, "[hosted]");
            mlx.dropLatchedErrorUnless(had_err);
            return decode_sw.read();
        }
    }.run);
}

pub fn runHostedSideTick(sch: *Scheduler, active: []*Slot, own: bool) !void {
    if (active.len == 0) return;
    defer publishLiveTokens(sch.metrics, active);
    for (active) |s| {
        if (s.legacy_gen) |*g| g.enterEpoch(sch.work_epoch);
        if (s.legacy_gen) |*g| g.spec_cost_solo = false;
    }
    runSideTick(sch, active, own) catch |e| return mlx.settledError(e);
}

fn runHostedNarrowTickWith(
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
    ranOther(sch);
    const h_ns = run_fn(runner_ctx, sch, picked);
    ranOther(sch);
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
    return prefillUnitWithHosted(sch, slot, null, null);
}

fn prefillUnitWithHosted(
    sch: *Scheduler,
    slot: *Slot,
    model_share_opt: ?*sched_policy.ModelDecodeShare,
    hosted_ns_out: ?*u64,
) !PrefillStep {
    const host = sch.prefillHost();
    const sv = slotPrefillView(slot);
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
        if (result) |_| {} else |_| sp.reset(&sv, &prefill_hooks);
        break :blk result;
    } catch |e| return mlx.settledError(e);
    mlx.checkLatch() catch |e| {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        sp.reset(&sv, &prefill_hooks);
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
        closePrefill(slot);
        _ = slot.enterDecoding();
    }
    return step;
}

/// A request's prefill run whole: its units in turn, and after an encode step or a chunk that is not its last the
/// ticks the loop owes the streams decoding. For a harness that holds the slot itself and counts those ticks; the loop
/// picks among several prefills and pays after every unit, the lookup too (`loopUnit`).
pub fn runPrefill(sch: *Scheduler, slot: *Slot) !void {
    defer closePrefill(slot);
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
                ranOther(sch);
                cullDecoding(sch);
            }
            break :blk try prefillUnitWithHosted(sch, slot, &model_share, &hosted_ns);
        };
        if (step == .done) return;
        share.prefillRan(sw.read() -| hosted_ns);
        // `runPrefill` honors its harness contract: interleave decode ticks only after an encode step or a non-last
        // chunk, not after lookup or the pre-`finish()` yield on `.prefix_done` (which `loopUnit` pays for).
        const sp = slot.prefillDriver().?;
        const at_last_chunk = if (sp.job) |*j| j.phase == .prefix_done else false;
        if (sp.looked_up or at_last_chunk) continue;
        while (prefillInterleaveEnabled() and share.owed(prefillDecodeShare()) and !slot.cancelled.load(.acquire)) {
            if (!decodeTick(sch, &active, &share, &model_share, &last_decode_model, slot)) break;
        }
    }
}

/// The loop ran something that is no request's own decode: every decode clock's open interval is no sample
/// (`sched_policy.EpochClock`).
fn ranOther(sch: *Scheduler) void {
    sch.work_epoch +%= 1;
}

/// Advances the live-token gauge by what each slot generated since it was last published. The gauge is the sum of
/// those steps, so a request's end (counted into the totals on another thread, at another time) never moves it.
/// Called on the inference thread only, over every slot that may have generated since the last call.
pub fn publishLiveTokens(metrics: ?*metrics_mod.Metrics, slots: anytype) void {
    const m = metrics orelse return;
    var step: u64 = 0;
    for (slots) |s| {
        step += s.completion_tokens -| s.live_published;
        s.live_published = @max(s.live_published, s.completion_tokens);
    }
    if (step > 0) m.generation_tokens_live.set(m.generation_tokens_live.load() + step);
}

/// The cleanup drain's request counts and the last of the drained slots' tokens: a reply cut by a stop sequence
/// enters the totals here, and the loop may park next, so the gauge follows now.
fn recordDrained(metrics: ?*metrics_mod.Metrics, drained: anytype) void {
    for (drained) |s| slot_outcome.recordSlotCleanup(metrics, s);
    publishLiveTokens(metrics, drained);
}

pub fn slotOnEngine(s: *Slot) bool {
    return arch_handle.onEngine(s.model.handle, s.model.config);
}

pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;
    sch.beginTickJoined();
    defer sch.publishTickJoined();
    defer for (active) |s| if (s.legacy_gen) |*g| {
        g.epoch_moved = false;
    };
    return decodeTickRows(sch, active);
}

/// `runDecodeTick` for rows of a tick that is already running (the planner's, over the rows it has left).
pub fn decodeTickRows(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;

    // Publish the live-token gauge after the whole tick (all decode work + any finishSlot calls) on every
    // return path: O(active), never per token. Finished slots are excluded, so the last slot's completion
    // drives the gauge to the total (live == total at rest).
    defer publishLiveTokens(sch.metrics, active);

    // Contention discipline for the spec cost model's kv term: it learns
    // from realized round times, and contention only ever ADDS time. Rather
    // than try to correct for it, a busy server simply stops sampling.
    for (active) |s| {
        if (s.legacy_gen) |*g| g.enterEpoch(sch.work_epoch);
        if (s.legacy_gen) |*g| g.spec_cost_solo = active.len == 1;
    }

    // A planner's round, a head detached and a group's forward are their model's work: each side's slots are a tick
    // of their own, in that side's turn. No latch outlives the tick, whatever its exit.
    arch_handle.perSide(*Slot, active, slotOnEngine, sch, runSideTick) catch |e| return mlx.settledError(e);
    try mlx.checkLatch();
}

/// One tick of the slots of one side: models on MLX (`own` false), or on the engine's own stream.
fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {
    // MLX's command buffers are a model on MLX's; the engine commits its own.
    const buffers: ?mlx.DecodeBuffers = if (own) null else .begin();
    defer if (buffers) |b| b.end();

    // The slots the planner's tick did not take: the regular path's.
    var active = all;
    if (Planner.enabled()) {
        for (all) |slot| if (slot.legacy_gen) |*gen| {
            gen.mtp_planner_width = null;
            gen.mtp_planner_probe = false;
            gen.mtp_planner_recovering = false;
            if (slot.exec_phase == .decoding) {
                slot.exec_phase.decoding.planner_plain_transition = false;
                slot.exec_phase.decoding.planner_force_plain = false;
            }
        };
        active = all[mtp_tick.runPlannerTicks(sch, all)..];
        // A slot the planner owns and did not take decodes plain this tick, not in a round of its own.
        for (active) |slot| if (slot.legacy_gen) |*gen| {
            if (gen.mtp_planner_owned) slot.setPlannerForcePlain(true);
        };
        if (active.len == 0) return;
    }
    defer if (Planner.enabled()) for (active) |slot| {
        slot.setPlannerForcePlain(false);
        if (slot.legacy_gen) |*gen| gen.mtp_planner_pending = false;
    };

    // Phase 3 gate: at len==1, route to legacy single-slot path. Bit-identical
    // to pre-Phase-2 behavior including PLD/drafter speculative decoding.
    // Phase A7 test hook: `SUSHI_FORCE_BATCHED=1` bypasses the gate so the
    // byte-equivalence test can run the batched kernel at active.len==1 and
    // assert it matches the single-slot path token-for-token.
    if (active.len == 1 and !sch.force_batched) {
        tickUnit(active[0..1], runSingleDecodeTick(sch, active[0]), "[scheduler] a row");
        return;
    }

    // active.len >= 2 (or force_batched at len==1): split into batchable +
    // non-batchable. Batchable slots share one `forwardBatchedDecode` call.
    // Non-batchable (slots running PLD/drafter or grammar-constrained) fall
    // back to legacy single-slot decode this tick.
    //
    // Plan 05 Phase D: batched decode requires all participating slots to
    // share a transformer. We partition `batchable` by `slot.model` and
    // emit one batched call per model. The non-batchable bucket doesn't
    // care — each slot runs against its own `slot.model.handle`.
    var batchable_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var batchable_n: usize = 0;
    defer for (batchable_buf[0..batchable_n]) |s| s.setMtpPlainTick(false);
    var mtp_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var mtp_n: usize = 0;
    var rows_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var rows_n: usize = 0;
    for (active) |s| {
        const why = sch.batchVerdict(s);
        switch (sched_policy.bucketOf(why, sched.tickClass(s), .{ .batch = batchable_n, .mtp = mtp_n, .rows = rows_n })) {
            .batch => {
                batchable_buf[batchable_n] = s;
                batchable_n += 1;
            },
            .mtp => {
                mtp_buf[mtp_n] = s;
                mtp_n += 1;
            },
            .rows => {
                rows_buf[rows_n] = s;
                rows_n += 1;
            },
            .serial => {
                // legacy single-slot for spec / grammar / overflow
                slot_admission.noteSerial(sch, s, why);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a serial row");
            },
        }
    }
    // A crowded MTP group (measured past 3 slots on the 27B) beats its sub-grouped verify
    // rounds with ONE plain batched tick; those slots keep their head resumable by
    // capturing the hidden the tick forwards (`mtp_plain_tick`).
    var mtp_group_n: usize = 0;
    {
        sched_policy.sortByModel(*Slot, mtp_buf[0..mtp_n]);
        var i: usize = 0;
        while (i < mtp_n) {
            const j = sched_policy.modelRunEnd(*Slot, mtp_buf[0..mtp_n], i);
            if (sched_policy.crowdFits(j - i, mtp_tick.mtpCrowdThresholdFor(mtp_buf[i]), batchable_n) and !mtp_tick.anyPenalised(mtp_buf[i..j])) {
                for (mtp_buf[i..j]) |slot| {
                    const gen = &slot.legacy_gen.?;
                    spec_dispatch.detachForPlainBatch(gen, slot.allocator, true) catch |e| {
                        slot.markError(mlx.settledErrorName(e));
                        continue;
                    };
                    gen.mtp_group_cap = 0;
                    slot.setMtpPlainTick(true);
                    batchable_buf[batchable_n] = slot;
                    batchable_n += 1;
                }
            } else {
                for (mtp_buf[i..j]) |slot| {
                    mtp_buf[mtp_group_n] = slot;
                    mtp_group_n += 1;
                }
            }
            i = j;
        }
    }
    mtp_tick.runMtpGroups(sch, mtp_buf[0..mtp_group_n]);
    // A DFlash2 GLM slot in company decodes as a plain row of the grouped tick (a row for another
    // request beats a draft row, glm5-arch#concurrency); alone it drafts.
    for (rows_buf[0..rows_n]) |slot| {
        if (sched.rowsInCompany(slot, rows_buf[0..rows_n], batchable_buf[0..batchable_n]) and batchable_n < batchable_buf.len) {
            batchable_buf[batchable_n] = slot;
            batchable_n += 1;
        } else tickUnit((&slot)[0..1], runSingleDecodeTick(sch, slot), "[scheduler] a row");
    }
    if (batchable_n == 0) return;

    // Group batchable slots by model pointer (in-place partition by sort).
    // The order of slots within a model doesn't matter for batched decode;
    // we only need contiguous runs per model.
    sched_policy.sortByModel(*Slot, batchable_buf[0..batchable_n]);

    var start: usize = 0;
    while (start < batchable_n) {
        const end = sched_policy.modelRunEnd(*Slot, batchable_buf[0..batchable_n], start);
        var group = batchable_buf[start..end];
        const row_cap = sched_policy.rowsKept(group.len, group[0].facts.row_cap);
        if (group.len > row_cap) {
            for (group[row_cap..]) |s| {
                s.setMtpPlainTick(false);
                slot_admission.noteSerial(sch, s, .row_cap);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the group's cap");
            }
            group = group[0..row_cap];
        }
        // One predicate for both halves of the pad-waste change: the kv-length rule and the sort.
        const gate_batch_kv_len = group[0].facts.long_ctx;
        // Per-row attention reads each slot's own cache: nothing pads.
        const pads = group[0].facts.pads_batch;
        // Cap the group by padding waste: the batched kernel pads every slot's
        // KV to the longest in the group, so one long-context stream would make
        // its short neighbours build a tensor orders of magnitude bigger than
        // they need. Sort ascending by kv_len and let `batchedKvKeepCount` say
        // how many still fit; the tail decodes serially this tick.
        if (pads and group.len >= 2) {
            var kv_lens: [32]u32 = undefined;
            const keep = slot_admission.padWasteKeepCount(group, gate_batch_kv_len, &kv_lens);
            if (keep < group.len) {
                if (!kv_skew_split_logged) {
                    kv_skew_split_logged = true;
                    log.info("[batched] pad-waste cap: kept {d} of {d} slots (waste {d:.2}x, kv_len {d}..{d}), rest serial\n", .{
                        keep,
                        group.len,
                        sched_policy.batchedPadWaste(kv_lens[0..group.len]),
                        kv_lens[0],
                        kv_lens[group.len - 1],
                    });
                }
                for (group[keep..]) |s| {
                    s.setMtpPlainTick(false);
                    slot_admission.noteSerial(sch, s, .pad_waste);
                    tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the pad-waste cap");
                }
                group = group[0..keep];
            }
        }
        // Honor force_batched even when only one slot is batchable so the
        // test hook actually exercises forwardBatchedDecode at N=1.
        if (group.len >= 2 or (sch.force_batched and group.len == 1)) {
            tickUnit(group, runBatchedDecodeTick(sch, group), "[batched] a joined group");
        } else if (group.len == 1) {
            group[0].setMtpPlainTick(false);
            tickUnit(group, runSingleDecodeTick(sch, group[0]), "[scheduler] a row");
        }
        start = end;
    }
}

pub fn finishWithDecision(sch: *Scheduler, slot: *Slot, d: token_sink.FinishDecision) void {
    if (d.details) |details| slot.finish_details = details;
    if (d.trim_start) |trim| slot.loop_trim_start = trim;
    if (d.stop_path.len > 0) slot.setStopPath(d.stop_path);
    slot_outcome.finishSlot(sch, slot, d.reason);
}

pub fn applyEmitOutcome(sch: *Scheduler, slot: *Slot, outcome: token_sink.EmitOutcome) bool {
    switch (outcome) {
        .continue_gen => return false,
        .finish => |d| {
            finishWithDecision(sch, slot, d);
            return true;
        },
    }
}

pub fn publishSpeculativeBlock(sch: *Scheduler, slot: *Slot, gen: *Generator, tokens: []const u32) void {
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitBlock(&target, gen, tokens));
}

pub fn publishSpeculativeResult(sch: *Scheduler, slot: *Slot, gen: *Generator, result: ?Generator.DrafterStepResult) void {
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitSpeculativeResult(&target, gen, result));
}

pub fn checkDispatchStop(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    var target = slot.sinkTarget();
    return applyEmitOutcome(sch, slot, try token_sink.checkDispatchStop(&target, gen));
}

pub const LoopAction = token_sink.LoopAction;
pub const loopRecoveryAction = token_sink.loopRecoveryAction;

/// Every single-slot decode tick funnels through here, so a decode-time MLX failure is
/// attributed to the slot whose forward raised it instead of the next request's prefill.
/// The repetition-loop and thinking-budget guard every decode tick runs first. True = the slot is finished or spent.
pub fn loopGuardTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    var target = slot.sinkTarget();
    switch (try token_sink.runLoopGuards(&target, gen, sch.in_hosted_tick, sch.services.thinking, sch.services.spec)) {
        .proceed => return false,
        .spent => return true,
        .finish => |d| {
            finishWithDecision(sch, slot, d);
            return true;
        },
    }
}

/// A fired bound decodes plain unless an MTP head or a block drafter resumed behind it (DFlash2 still decodes plain).
pub const thinkBoundForcesPlain = spec_dispatch.thinkBoundForcesPlain;

/// Drafts a thinking bound lets the slot's next MTP round carry, so it accepts no further than serial decode
/// closes the thought: null = unbounded, 0 = the room's last token runs plain. `observe` first.
pub const thinkBoundDraftLimit = spec_dispatch.thinkBoundDraftLimit;

/// A solo or grouped MTP round keeps the tighter of its own cap and the thought room, or runs the
/// last room token serial.
pub const capMtpRoundToThinkBound = spec_dispatch.capMtpRoundToThinkBound;

/// Drive one Generator step (regular / DFlash / MTP) and push emitted
/// tokens into the slot's output ring. Mirrors the existing
/// `StreamingTokenStream` adapter contract: 0..N tokens per call, with EOS
/// stopping the slot but NOT being emitted.
pub fn runSingleDecodeTick(sch: *Scheduler, slot: *Slot) !void {
    return runSingleTick(sch, slot, .run);
}

/// Whether a single-slot tick runs the per-tick guards (`loopGuardTick`), or finds them run for this tick already.
const Guards = enum { run, done };

fn runSingleTick(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    runSingleDecodeTickInner(sch, slot, guards) catch |e| switch (e) {
        // A reasoning-protocol dead end is this request's failure; the tick
        // error path would fail every active slot.
        error.NoValidProtocolToken, error.InvalidProtocolTransition, error.InvalidProtocolPayload => {
            log.err("[grammar] reasoning protocol failed ({s}); failing this request only req={d}\n", .{ @errorName(e), slot.request_id });
            slot.markError(@errorName(e));
        },
        else => inner_err = e,
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] decode aborted: MLX failure mid-generation ({s}) — failing this request, the server keeps serving req={d}\n", .{ @errorName(mlx_err), slot.request_id });
        slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runSingleDecodeTickInner(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const gen = if (slot.legacy_gen) |*g| g else {
        slot.markError("no_generator");
        return;
    };

    if (guards == .run and try loopGuardTick(sch, slot, gen)) return;
    if (Planner.enabled() and slot.plannerForcePlain()) {
        gen.mtp_hidden_stale = true;
    }
    if (slot.model.handle) |h| try arch_state.releaseGroup(arch_handle.trunk(h), &slot.ctx);

    // NOTE: no `!gen.spec_disabled_runtime` short-circuit here — the
    // paradigm runners handle the disabled fallback internally.
    const paradigm = spec_dispatch.tickParadigm(
        slot.enable_mtp,
        slot.enable_drafter,
        gen,
        Planner.enabled() and slot.plannerForcePlain(),
    );
    if (paradigm != .none) {
        const result = try spec_dispatch.soloStep(paradigm, gen, slot.allocator);
        defer if (result) |r| slot.allocator.free(r.tokens);
        publishSpeculativeResult(sch, slot, gen, result);
        if (paradigm == .parallel_block) {
            if (result) |r| sched.afterSpecBlock(slot, gen, r.tokens);
        }
        return;
    }

    // Regular path. A request that never armed MTP teaches the round-cost table what a plain
    // serial token costs; `observeSerialTick` owns the drop rules and `serialCellWanted`.
    const tick_on = generate_mod.tickUbenchArmed();
    var tick_sw = if (tick_on) io_util.Stopwatch.init(sch.io) else undefined;
    const tok_opt = try gen.next(slot.allocator);
    const next_ns: u64 = if (tick_on) tick_sw.read() else 0;
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitSerialToken(&target, gen, tok_opt, Planner.enabled() and slot.plannerForcePlain(), sch.services.spec));
    if (tok_opt != null and tick_on) {
        const rest_ns = tick_sw.read() - next_ns;
        log.info("[tick-ubench] sched next={d:.3} ms rest={d:.3} ms\n", .{
            @as(f64, @floatFromInt(next_ns)) / 1e6,
            @as(f64, @floatFromInt(rest_ns)) / 1e6,
        });
    }
}

const BatchedTickAction = struct { record: bool, publish: bool };

fn batchedTickAction(cancelled: bool) BatchedTickAction {
    // The KV row is already written, so the ledger records it even when cancelled.
    return .{ .record = true, .publish = !cancelled };
}

/// Batched decode kernel for >=2 active slots. All slots must have already
/// done a non-spec prefill (`skip_lazy_preforward = true`) so cache.step is
/// at prompt_len with `next_token_id` carrying t1. We forward those N tokens
/// in one kernel pass, sample per-slot, push the OLD next_token_id (= the
/// token we just committed to cache via the forward), and load the new
/// sampled id back into next_token_id.
const Planner = @import("mtp_group_planner.zig");
const sampler = @import("sampler.zig");

/// One joined tick of `active`. A group the filter leaves narrower than its arch's joined width ticks its one
/// survivor as a single row, outside the batched turn.
pub fn runBatchedDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (try runJoinedRows(sch, active)) |alone| {
        tickUnit((&alone)[0..1], runSingleTick(sch, alone, .done), "[batched] a row its group left alone");
    }
}

fn runJoinedRows(sch: *Scheduler, active: []*Slot) !?*Slot {
    const turn = arch_handle.turnFor(active[0].model.handle, active[0].model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    var alone: ?*Slot = null;
    if (runBatchedDecodeTickInner(sch, active)) |row| alone = row else |e| inner_err = e;
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] batched decode aborted: MLX failure ({s}) — failing all {d} slots in the group\n", .{ @errorName(mlx_err), active.len });
        for (active) |s| s.markError(@errorName(mlx_err));
        return null;
    };
    if (inner_err) |e| return e;
    return alone;
}

/// Count the pending token once, immediately before forwarding it. Sampling and
/// planner preflight must not count it: a slot may change decode paths between ticks.
fn batchEntryStops(gen: *Generator) !bool {
    return gen.checkStop();
}

/// The slots a plain batched tick forwards, in `live`: each past the per-tick guards every decode
/// path runs (loop stop, thinking budget), drained of its pipeline state, the ones that finish
/// or spend their tick left out.
pub fn batchedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    return try entryStopRows(sch, live[0..drained], &pads);
}

/// The first half of `batchedTickRows`: the guards and the drain, the rows that end there left out.
fn drainTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    var live_n: usize = 0;
    for (active) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else {
            slot.markError("no_generator");
            continue;
        };
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (gen.pending != null) {
            const emitted = gen.drainPipelineForBatch(slot.allocator) catch |err| {
                slot.markError(mlx.settledErrorName(err));
                continue;
            };
            var target = slot.sinkTarget();
            if (applyEmitOutcome(sch, slot, token_sink.emitPipelineDrain(&target, gen, emitted))) continue;
        }
        live[live_n] = slot;
        live_n += 1;
    }
    return live_n;
}

/// The second half of `batchedTickRows`: a drain sampled a NEW pending token, which needs the same accounting as a
/// token carried from a previous batch. Compacts `rows` to the ones that go on; `pads` takes each one's pad run from
/// before its count, so a row that then ticks alone can be counted again by its own path.
fn entryStopRows(sch: *Scheduler, rows: []*Slot, pads: []u32) !usize {
    var kept: usize = 0;
    for (rows) |slot| {
        const gen = &slot.legacy_gen.?;
        const pad = gen.consecutive_pad;
        var target = slot.sinkTarget();
        if (applyEmitOutcome(sch, slot, try token_sink.checkBatchEntryStop(&target, gen))) continue;
        rows[kept] = slot;
        pads[kept] = pad;
        kept += 1;
    }
    return kept;
}

const JoinedRows = union(enum) { none, alone: *Slot, joined: usize };

/// The rows of a joined tick of `active` after the filter, in `live`, against the narrowest forward the arch runs
/// (`width_min`, one or two): a row left alone ticks as a single slot, which runs the guards and counts its pending
/// token itself, so this leaves neither of them run.
fn joinedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot, width_min: usize) !JoinedRows {
    std.debug.assert(width_min >= 1 and width_min <= 2);
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const kept = if (drained >= width_min) try entryStopRows(sch, live[0..drained], &pads) else drained;
    if (kept >= width_min) return .{ .joined = kept };
    if (kept == 0) return .none;
    if (drained >= width_min) live[0].legacy_gen.?.consecutive_pad = pads[0];
    return .{ .alone = live[0] };
}

/// A GDN group with a slot that has no recurrent state yet cannot merge: it decodes serially this
/// tick (skipping would advance nothing, so a group that never becomes ready would spin). Decided
/// before `batchedTickRows` so a slot's pending token is stop-checked on exactly one path.
fn serialFallback(sch: *Scheduler, xfm: *const Trunk, active: []*Slot, comptime serial: anytype) !bool {
    const all_ready = for (active) |s| {
        const gen = if (s.legacy_gen) |*g| g else continue;
        if (!sched.readyToBatch(xfm, &gen.ctx)) break false;
    } else true;
    if (all_ready) return false;
    for (active) |s| s.setMtpPlainTick(false);
    for (active) |s| try serial(sch, s);
    return true;
}

fn runBatchedDecodeTickInner(sch: *Scheduler, active: []*Slot) !?*Slot {
    const N = active.len;
    if (N == 0) return null;
    defer for (active) |s| s.setMtpPlainTick(false);
    const allocator = sch.allocator;

    // Phase D: all batched slots must share the same model — the caller
    // (`runDecodeTick`) partitions by `slot.model` before dispatching here.
    // The first slot's transformer is authoritative; debug-assert the rest
    // match to surface partitioning bugs early.
    const xfm_ptr: *Trunk = arch_handle.trunk(active[0].model.handle.?);
    if (std.debug.runtime_safety) {
        for (active) |s| std.debug.assert(arch_handle.trunk(s.model.handle.?) == xfm_ptr);
    }

    if (try serialFallback(sch, xfm_ptr, active, runSingleDecodeTick)) return null;

    const observe_plain = Planner.enabled() and sched.plannerObservesPlainRows(xfm_ptr) and N <= Planner.MAX_ROWS;
    var price_watch = io_util.Stopwatch.init(active[0].io);
    var price_key: group_cost_mod.GroupShape = .{};
    var price_clean = observe_plain;
    if (observe_plain) {
        const zeros: [Planner.MAX_ROWS]u8 = @splat(0);
        price_key = mtp_tick.plannerShape(active, zeros[0..N]);
        xfm_ptr.spec.cost_trace = .{ .active = true };
        for (active) |slot| {
            const gen = &slot.legacy_gen.?;
            const plain_tr = if (slot.decodingPhase()) |d| d.planner_plain_transition else false;
            if (gen.pending != null or plain_tr or slot.mtpPlainTick() or gen.epoch_moved) price_clean = false;
        }
    }
    defer if (observe_plain) {
        xfm_ptr.spec.cost_trace.active = false;
    };

    // Legacy→batched transition: a slot arriving from a legacy single-slot
    // tick (or fresh from prefill) carries lazy pipeline state — a lookahead
    // token ALREADY FORWARDED into its KV cache plus `pending.logits` for
    // the position after it. Consume that state via `drainPipelineForBatch`
    // (emit the lookahead, sample the new next_token_id from the pending
    // logits). Dropping it and re-forwarding `next_token_id` — the pre-fix
    // behavior — appended a duplicate cache position and re-emitted an
    // already-emitted token, corrupting any stream whose slot joined a
    // batch mid-generation (tests/test_batched_transition.sh). Slots that
    // finish during the drain are excluded from the batch.
    if (N > sched_policy.MAX_BATCH_GROUP) return error.BatchGroupTooWide;
    var live_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    const live = live_buf[0..N];
    // The width the arch's joined forward runs is its own: a group the filter leaves narrower ticks its row alone.
    const tick_rows = try joinedTickRows(sch, active, live, if (sch.force_batched) 1 else sched.joinedRowsMin(xfm_ptr));
    const live_n = switch (tick_rows) {
        .none => return null,
        .alone => |slot| return slot,
        .joined => |n| n,
    };
    var batch = live[0..live_n];

    // Build inputs.
    var next_tokens_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const next_tokens = next_tokens_buf[0..live_n];
    var ctxs_buf: [sched_policy.MAX_BATCH_GROUP]*ForwardCtx = undefined;
    const ctxs = ctxs_buf[0..live_n];
    var rope_offsets_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const rope_offsets = rope_offsets_buf[0..live_n];

    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        next_tokens[i] = gen.next_token_id;
        ctxs[i] = &gen.ctx;
    }

    // The arch names the kernel the group takes; a slot that has not prefilled yet carries no recurrent state to
    // merge, so that tick stays serial rather than merging a wrong width.
    const arm_ready = sched.batchArm(xfm_ptr, ctxs);
    // Position source is per PATH: a GDN trunk positions from the slot's `moe_seq_offset` -- `KVCache.step` only
    // advances on layer 0, which is a linear layer there, so it reads 0 forever and every batched token was
    // roped at position 0.
    for (batch, 0..) |slot, i| rope_offsets[i] = @intCast(if (arm_ready != null and arm_ready.?.moe_positions) slot.moe_seq_offset else slot.cache.step);
    var want_hidden = false;
    for (batch) |slot| {
        const plain_tick = slot.mtpPlainTick();
        want_hidden = want_hidden or plain_tick;
        if (Planner.enabled() and slot.legacy_gen.?.mtp_planner_owned) {
            const gen = &slot.legacy_gen.?;
            if (plain_tick) gen.mtp_planner_prime_ticks += 1 else {
                gen.mtp_hidden_stale = true;
                gen.mtp_planner_plain_ticks += 1;
            }
        }
    }
    var hidden_rows: ?[]mlx.mlx_array = null;
    defer if (hidden_rows) |rows| {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        allocator.free(rows);
    };
    const arm = arm_ready orelse return error.NoBatchedKernel;
    sch.noteJoinedForward(batch.len);
    var tick_watch = io_util.Stopwatch.init(active[0].io);
    const logits_arr = try sched.batchedForward(sch, allocator, xfm_ptr, &batch, next_tokens, ctxs, rope_offsets, arm, if (want_hidden) &hidden_rows else null);
    defer {
        for (logits_arr) |a| _ = mlx.mlx_array_free(a);
        allocator.free(logits_arr);
    }
    if (hidden_rows) |rows| {
        for (batch, 0..) |slot, i| {
            if (!slot.mtpPlainTick()) continue;
            slot.setMtpPlainTick(false);
            const gen = &slot.legacy_gen.?;
            if (gen.has_last_hidden) _ = mlx.mlx_array_free(gen.last_hidden);
            gen.last_hidden = rows[i];
            rows[i] = mlx.mlx_array_new();
            gen.has_last_hidden = true;
            if (Planner.enabled()) gen.mtp_hidden_stale = false;
        }
    }
    for (batch) |slot| slot.setMtpPlainTick(false);
    // The batched forward advances only its scratch offset; each slot's own
    // position moves here so a slot leaving the batch resumes serial from
    // the right place (qwen4's QSA reads it for kv length + tail rule).
    if (arm.advances_offset) {
        for (batch) |slot| slot.moe_seq_offset += 1;
    }

    // `gen.sampling`, not `slot.sampling`: the Generator's copy passed
    // the initWithOptions chokepoint and carries the model's
    // reserved-token suppression mask; the slot's copy is the raw
    // request params.
    var sample_params: [sched_policy.MAX_BATCH_GROUP]sampler.SamplingParams = undefined;
    var sample_rows: [sched_policy.MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var sample_ids: [sched_policy.MAX_BATCH_GROUP]i32 = undefined;
    std.debug.assert(batch.len == logits_arr.len);
    std.debug.assert(batch.len <= sample_params.len);
    {
        var gens: [sched_policy.MAX_BATCH_GROUP]*generate_mod.Generator = undefined;
        for (batch, 0..) |slot, i| {
            gens[i] = &slot.legacy_gen.?;
            sample_params[i] = slot.legacy_gen.?.sampling;
            sample_rows[i] = logits_arr[i];
        }
        // An arch that plans its samples draws each row through its own request's root; every other load samples the
        // rows as one batch.
        const planned = try sched.sampleJoinedRows(xfm_ptr, gens[0..batch.len], sample_rows[0..batch.len], sample_params[0..batch.len], sample_ids[0..batch.len]);
        if (!planned and batch.len > 0) {
            try sampler.sampleRows(sample_ids[0..batch.len], sample_rows[0..batch.len], sample_params[0..batch.len], xfm_ptr.s);
        }
        for (batch, 0..) |slot, i| slot.legacy_gen.?.sampling.draw = sample_params[i].draw;
    }

    // Sample per slot, emit prev id, set new next_token_id.
    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        const act = batchedTickAction(slot.cancelled.load(.acquire));
        const sampled: ?i32 = if (act.publish) sample_ids[i] else null;

        const emit = gen.next_token_id;
        gen.generated_ids.append(slot.allocator, emit) catch |err| {
            slot.markError(@errorName(err));
            continue;
        };
        gen.advanceStep(1);
        // The tick forwarded `emit` and nothing past it: the trunk stands right behind the committed tokens.
        if (gen.end_point_armed) gen.trunk_stands_at = gen.ctx.moe_seq_offset.*;
        var target = slot.sinkTarget();
        if (applyEmitOutcome(sch, slot, token_sink.emitBatchedRow(&target, gen, emit, sampled))) continue;
    }
    sched.observeBatchedTick(xfm_ptr, tick_watch.read());
    if (price_clean and live_n == N) {
        for (batch) |slot| {
            if (slot.state != .decoding or slot.cancelled.load(.acquire)) return null;
        }
        price_key.attention = xfm_ptr.spec.cost_trace.attention;
        price_key.moe = xfm_ptr.spec.cost_trace.moe;
        const emitted: [Planner.MAX_ROWS]u32 = @splat(1);
        const ms = @as(f32, @floatFromInt(price_watch.read())) / std.time.ns_per_ms;
        _ = xfm_ptr.spec.mtp_group_cost.observeShape(price_key, ms, emitted[0..N], .round);
    }
    for (batch) |slot| slot.legacy_gen.?.epoch_moved = false;
    return null;
}

pub var queue_test_prompt: [4096]u32 = undefined;

pub const expectError = @import("test_expect.zig").expectError;

pub fn expectOutcomes(m: *const metrics_mod.Metrics, success: u64, cancelled: u64, failed: u64, rejected: u64) !void {
    try std.testing.expectEqual(success, m.requests_success_total.load());
    try std.testing.expectEqual(cancelled, m.requests_cancelled_total.load());
    try std.testing.expectEqual(failed, m.requests_failed_total.load());
    try std.testing.expectEqual(rejected, m.requests_rejected_total.load());
}

pub fn submitTestScheduler(allocator: std.mem.Allocator, queue_cap: u32) Scheduler {
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    sch.kv_quant = .dense;
    sch.queue_cap = queue_cap;
    return sch;
}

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
