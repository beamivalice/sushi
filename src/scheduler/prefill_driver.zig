//! Acyclic leaf owning the `SlotPrefill` state machine and prefill phase driver
//! (`restore -> encode -> plan -> chunks`), chunk-width pricing callbacks, interleave
//! budget switch, checkpoint/thought-point helpers, and prefill failure/QSA-retry teardown.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `scheduler.zig`, `server.zig`,
//! scheduler callers, or architecture modules. Consumes concrete slot/host views (`PrefillSlot`,
//! `PrefillHost`) and function-pointer hook bundles (`PrefillHooks`) with zero `anytype`.
const std = @import("std");
const build_options = @import("build_options");
const shared_cell = @import("../shared_cell.zig");
const arch_drafter = @import("../arch/drafter.zig");
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const err_name = @import("../err_name.zig");
const generate_mod = @import("../generate.zig");
const io_util = @import("../io_util.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const model_handle = @import("../model_handle.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const prefix_ops = @import("prefix_ops.zig");
const slot_exit = @import("slot_exit.zig");
const prefix_policy = @import("../prefix_policy.zig");
const prefill_job = @import("../prefill_job.zig");
const prefill_plan = @import("../prefill_plan.zig");
const restore_dump = @import("../restore_dump_client.zig");
const restore_tape_emit = @import("../restore_tape_emit.zig");
const sampler = @import("../sampler.zig");
const sched_policy = @import("../sched_policy.zig");
const services_mod = @import("services.zig");
const slot_mod = @import("slot.zig");
const token_sink = @import("token_sink.zig");
const trunk = @import("../trunk.zig");
const expectError = @import("../test_expect.zig").expectError;

const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;

pub const PrefillStep = enum { more, done };
pub const Phase = enum { restore, encode, plan, chunks };

/// TEST-ONLY: when true, `phases` records `mlx.engine.fault.sites` only inside `.restore`,
/// excluding post-restore `sp.plan` (`KVCache.growToReservation`) and `sp.chunk` allocations.
pub inline fn recordRestoreOnlyForTestPtr() *bool {
    return &@import("../test_seam_cells.zig").state().prefill_record_restore_only;
}

/// Where a hot-cache lookup restores an arch whose state is not the slot's SSM entries.
pub const RestoreTarget = @import("../arch/sched_types.zig").RestoreTarget;

/// A lookup's restore targets and its accumulated lookup/restore time.
pub const Lookup = struct {
    target: ?RestoreTarget,
    rec: prefix_cache_mod.Recurrent,
    mtp: ?generate_mod.MtpCacheRef = null,
    mtp_base: usize = 0,
    ns: u64 = 0,

    pub fn deinit(l: *Lookup) void {
        if (l.mtp) |*mc| mc.deinit();
    }
};

pub const SlotOpaque = prefix_ops.SlotOpaque;
pub const SchedOpaque = prefix_ops.SchedOpaque;

/// Concrete per-slot view consumed by `prefill_driver` without importing `scheduler.zig`.
pub const PrefillSlot = struct {
    ablated: bool = false,
    raw: *SlotOpaque,
    allocator: std.mem.Allocator,
    request_id: u64 = 0,
    model: *LoadedModel,
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    ctx: *model_handle.ForwardCtx,
    decode_state: *?Generator,
    facts: slot_mod.Facts = .{},
    full_prompt: []const u32 = &.{},
    prediction_ids: []const u32 = &.{},
    sampling: sampler.SamplingParams = .{},
    eos_token_ids: []const u32 = &.{},
    max_tokens: u32 = 0,
    has_tools: bool = false,
    enable_thinking: bool = false,
    enable_drafter: bool = false,
    enable_mtp: bool = false,
    return_progress: bool = false,
    mtp: ?arch_drafter.Drafter = null,
    spec_cfg: slot_mod.SpecConfig = .{},
    mrope: *slot_mod.MropeSpec,
    admission: *slot_mod.AdmissionHold,
    vision_embeddings: *?mlx.mlx_array,
    deferred_media: ?*anyopaque = null,
    vision_key: u64 = 0,
    no_store_prefix_cache: bool = false,
    media_start: ?usize = null,
    media_chain: []const prefix_policy.MediaSpan = &.{},
    ring_cps: *prefix_cache_mod.SlotRingCps,
    restored_entry: *u64,
    restored_whole: *bool,
    restored_disk: *?kv_disk_cache.RestoredRows,
    prefill_computed: *u32,
    cached_tokens: *u32,
    prompt_tokens: *u32,
    restore_ns: *?u64,
    prefill_progress: *slot_mod.PrefillProgress,
    cancelled: *std.atomic.Value(bool),
    state: *sched_policy.SlotState,
    handover_token: *?u32,
    top_logprobs: ?u32 = null,
    media_refusal: *?services_mod.MediaRefusal,
    memory_context_refusal: *?model_registry_mod.MemoryContextRefusal,
    /// Slot phase/output callbacks (explicitly wired by every production caller).
    get_driver: *const fn (*SlotOpaque) ?*anyopaque,
    set_driver: *const fn (*SlotOpaque, ?*anyopaque) void,
    skip_prefix_cache: *const fn (*SlotOpaque) bool,
    set_skip_prefix_cache: *const fn (*SlotOpaque, bool) void,
    cancelled_prefill_sink: *const fn (*SlotOpaque) ?*Generator.CancelledCheckpointSink,
    note_prefill_progress: *const fn (*SlotOpaque) void,
    release_vision_attach: *const fn (*SlotOpaque) void,
    push_token: *const fn (*SlotOpaque, u32) void,
    mark_error: *const fn (*SlotOpaque, []const u8) void,
    prefix_view: *const fn (*SlotOpaque) prefix_ops.PrefixSlot,

    pub fn forTest(overrides: anytype) PrefillSlot {
        comptime std.debug.assert(@import("builtin").is_test);
        const Defaults = struct {
            fn noopGetDriver(_: *SlotOpaque) ?*anyopaque {
                return null;
            }
            fn noopSetDriver(_: *SlotOpaque, _: ?*anyopaque) void {}
            fn noopBool(_: *SlotOpaque) bool {
                return false;
            }
            fn noopSetBool(_: *SlotOpaque, _: bool) void {}
            fn noopSink(_: *SlotOpaque) ?*Generator.CancelledCheckpointSink {
                return null;
            }
            fn noopUnary(_: *SlotOpaque) void {}
            fn noopPushToken(_: *SlotOpaque, _: u32) void {}
            fn noopMarkError(_: *SlotOpaque, _: []const u8) void {}

            pub const get_driver: *const fn (*SlotOpaque) ?*anyopaque = noopGetDriver;
            pub const set_driver: *const fn (*SlotOpaque, ?*anyopaque) void = noopSetDriver;
            pub const skip_prefix_cache: *const fn (*SlotOpaque) bool = noopBool;
            pub const set_skip_prefix_cache: *const fn (*SlotOpaque, bool) void = noopSetBool;
            pub const cancelled_prefill_sink: *const fn (*SlotOpaque) ?*Generator.CancelledCheckpointSink = noopSink;
            pub const note_prefill_progress: *const fn (*SlotOpaque) void = noopUnary;
            pub const release_vision_attach: *const fn (*SlotOpaque) void = noopUnary;
            pub const push_token: *const fn (*SlotOpaque, u32) void = noopPushToken;
            pub const mark_error: *const fn (*SlotOpaque, []const u8) void = noopMarkError;
        };
        return prefix_ops.buildForTest(PrefillSlot, Defaults, overrides);
    }

    pub fn skipPrefixCache(self: *const PrefillSlot) bool {
        return self.skip_prefix_cache(self.raw);
    }

    pub fn setSkipPrefixCache(self: *const PrefillSlot, skip: bool) void {
        self.set_skip_prefix_cache(self.raw, skip);
    }

    pub fn cancelledPrefillSink(self: *const PrefillSlot) ?*Generator.CancelledCheckpointSink {
        return self.cancelled_prefill_sink(self.raw);
    }

    pub fn pushToken(self: *const PrefillSlot, tok: u32) void {
        self.push_token(self.raw, tok);
    }

    pub fn markError(self: *const PrefillSlot, name: []const u8) void {
        self.mark_error(self.raw, name);
    }

    pub fn prefixSlot(self: *const PrefillSlot) prefix_ops.PrefixSlot {
        return self.prefix_view(self.raw);
    }
};

/// Concrete function-pointer hook table bridging `prefill_driver` to scheduler/arch/admission/vision.
/// Zero default initializers: every production wiring site must explicitly supply every hook.
pub const PrefillHooks = struct {
    prefix: *const prefix_ops.PrefixHooks,
    reset_for_retry: *const fn (slot: *SlotOpaque, xfm: *Trunk) void,
    restore_target: *const fn (slot: *SlotOpaque, xfm: *Trunk) ?RestoreTarget,
    restore_pause: *const fn (slot: *SlotOpaque, xfm: *Trunk) void,
    restore_resume: *const fn (slot: *SlotOpaque, xfm: *Trunk) void,
    restore_end: *const fn (slot: *SlotOpaque, xfm: *Trunk) void,
    publish_disk_stats: *const fn (sch: *SchedOpaque) void,
    publish_live_kv_residency: *const fn (sch: *SchedOpaque) void,
    publish_hot_cache_residency: *const fn (sch: *SchedOpaque) void,
    publish_model_reserved: *const fn (sch: *SchedOpaque, model: *LoadedModel) void,
    /// Returns skipped soft-token rows when every deferred media block lies inside the restored prefix; null if any block remains.
    skipped_media_all: *const fn (deferred_media: *anyopaque, consumed: usize) ?usize,
    free_vision_array: *const fn (ve: mlx.mlx_array) void,
    /// Initializes `*out_media` with a newly begun `MediaEncode` on success; does not read `*out_media` beforehand.
    begin_media_encode: *const fn (out_media: *anyopaque, sch: *SchedOpaque, model: *LoadedModel, deferred_media: *anyopaque, consumed: usize, cancel: *const std.atomic.Value(bool)) anyerror!void,
    admit_static_ledger: *const fn (sch: *SchedOpaque, slot: *SlotOpaque) anyerror!void,
    bind_mrope: *const fn (slot: *SlotOpaque) anyerror!void,
    release_group: *const fn (xfm: *Trunk, ctx: *model_handle.ForwardCtx) anyerror!void,
    add_live_shared: *const fn (allocator: std.mem.Allocator, sch: *SchedOpaque, model: usize, exclude_slot: *SlotOpaque, out: *std.ArrayList(u64)) anyerror!void,
    add_live: *const fn (allocator: std.mem.Allocator, sch: *SchedOpaque, model: usize, out: *std.ArrayList(u64)) anyerror!void,
    admission_pass_armed: *const fn (cfg: ?*const model_mod.ModelConfig) bool,
    fewer_checkpoints_to_admit: *const fn (cap: u32, ctx: ?*anyopaque, fits: *const fn (?*anyopaque, u32) bool) ?u32,
    log_checkpoints_kept: *const fn (slot: *SlotOpaque, kept: u32, cp_max: u32) void,
    post_eviction_prefill_chunk: *const fn (admitted: u32, reasked: u32) services_mod.PostEvictionWidth,
    growth_commit_at: *const fn (cfg: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, admitted_commit: u64, decision: services_mod.PostEvictionWidth, hot_matched: u32, capacity_tokens: u64, hot_checked_out: bool, enable_mtp: bool) u64,
    adaptive_chunk_width_for: *const fn (admission: services_mod.AdmissionHooks, cfg: ?*const model_mod.ModelConfig) bool,
    has_active_decoders: *const fn (sch: *SchedOpaque) bool,
    active_decoders: *const fn (sch: *SchedOpaque) u32,
    thought_grid: *const fn (slot: *SlotOpaque, gen: *const Generator) ?u32,
    arm_arch_thought_point: *const fn (slot: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void,
    arm_arch_decode_end_point: *const fn (slot: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void,

    pub fn forTest(overrides: anytype) PrefillHooks {
        comptime std.debug.assert(@import("builtin").is_test);
        const Defaults = struct {
            const default_prefix_hooks = prefix_ops.PrefixHooks.forTest(.{});
            fn noopSlotTrunk(_: *SlotOpaque, _: *Trunk) void {}
            fn noopRestoreTarget(_: *SlotOpaque, _: *Trunk) ?RestoreTarget {
                return null;
            }
            fn noopSch(_: *SchedOpaque) void {}
            fn noopSchModel(_: *SchedOpaque, _: *LoadedModel) void {}
            fn noopSkippedMedia(_: *anyopaque, _: usize) ?usize {
                return null;
            }
            fn noopFreeVision(_: mlx.mlx_array) void {}
            fn noopBeginMedia(_: *anyopaque, _: *SchedOpaque, _: *LoadedModel, _: *anyopaque, _: usize, _: *const std.atomic.Value(bool)) anyerror!void {}
            fn noopAdmitLedger(_: *SchedOpaque, _: *SlotOpaque) anyerror!void {}
            fn noopBindMrope(_: *SlotOpaque) anyerror!void {}
            fn noopReleaseGroup(_: *Trunk, _: *model_handle.ForwardCtx) anyerror!void {}
            fn noopAddLiveShared(_: std.mem.Allocator, _: *SchedOpaque, _: usize, _: *SlotOpaque, _: *std.ArrayList(u64)) anyerror!void {}
            fn noopAddLive(_: std.mem.Allocator, _: *SchedOpaque, _: usize, _: *std.ArrayList(u64)) anyerror!void {}
            fn noopAdmissionArmed(_: ?*const model_mod.ModelConfig) bool {
                return false;
            }
            fn noopFewerCps(_: u32, _: ?*anyopaque, _: *const fn (?*anyopaque, u32) bool) ?u32 {
                return null;
            }
            fn noopLogCps(_: *SlotOpaque, _: u32, _: u32) void {}
            fn defaultPostEviction(_: u32, reasked: u32) services_mod.PostEvictionWidth {
                return .{ .width = reasked, .widened = false, .moved = false };
            }
            fn defaultGrowthCommit(_: *const model_mod.ModelConfig, _: usize, _: u32, _: u64, admitted_commit: u64, _: services_mod.PostEvictionWidth, _: u32, _: u64, _: bool, _: bool) u64 {
                return admitted_commit;
            }
            fn noopAdaptiveWidth(_: services_mod.AdmissionHooks, _: ?*const model_mod.ModelConfig) bool {
                return false;
            }
            fn noopBoolSch(_: *SchedOpaque) bool {
                return false;
            }
            fn noopU32Sch(_: *SchedOpaque) u32 {
                return 0;
            }
            fn noopThoughtGrid(_: *SlotOpaque, _: *const Generator) ?u32 {
                return null;
            }
            fn noopArmPoint(_: *SlotOpaque, _: *Generator, _: bool) void {}

            pub const prefix: *const prefix_ops.PrefixHooks = &default_prefix_hooks;
            pub const reset_for_retry: *const fn (slot: *SlotOpaque, xfm: *Trunk) void = noopSlotTrunk;
            pub const restore_target: *const fn (slot: *SlotOpaque, xfm: *Trunk) ?RestoreTarget = noopRestoreTarget;
            pub const restore_pause: *const fn (slot: *SlotOpaque, xfm: *Trunk) void = noopSlotTrunk;
            pub const restore_resume: *const fn (slot: *SlotOpaque, xfm: *Trunk) void = noopSlotTrunk;
            pub const restore_end: *const fn (slot: *SlotOpaque, xfm: *Trunk) void = noopSlotTrunk;
            pub const publish_disk_stats: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const publish_live_kv_residency: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const publish_hot_cache_residency: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const publish_model_reserved: *const fn (sch: *SchedOpaque, model: *LoadedModel) void = noopSchModel;
            pub const skipped_media_all: *const fn (deferred_media: *anyopaque, consumed: usize) ?usize = noopSkippedMedia;
            pub const free_vision_array: *const fn (ve: mlx.mlx_array) void = noopFreeVision;
            pub const begin_media_encode: *const fn (media: *anyopaque, sch: *SchedOpaque, model: *LoadedModel, deferred_media: *anyopaque, consumed: usize, cancel: *const std.atomic.Value(bool)) anyerror!void = noopBeginMedia;
            pub const admit_static_ledger: *const fn (sch: *SchedOpaque, slot: *SlotOpaque) anyerror!void = noopAdmitLedger;
            pub const bind_mrope: *const fn (slot: *SlotOpaque) anyerror!void = noopBindMrope;
            pub const release_group: *const fn (xfm: *Trunk, ctx: *model_handle.ForwardCtx) anyerror!void = noopReleaseGroup;
            pub const add_live_shared: *const fn (allocator: std.mem.Allocator, sch: *SchedOpaque, model: usize, exclude_slot: *SlotOpaque, out: *std.ArrayList(u64)) anyerror!void = noopAddLiveShared;
            pub const add_live: *const fn (allocator: std.mem.Allocator, sch: *SchedOpaque, model: usize, out: *std.ArrayList(u64)) anyerror!void = noopAddLive;
            pub const admission_pass_armed: *const fn (cfg: ?*const model_mod.ModelConfig) bool = noopAdmissionArmed;
            pub const fewer_checkpoints_to_admit: *const fn (cap: u32, ctx: ?*anyopaque, fits: *const fn (?*anyopaque, u32) bool) ?u32 = noopFewerCps;
            pub const log_checkpoints_kept: *const fn (slot: *SlotOpaque, kept: u32, cp_max: u32) void = noopLogCps;
            pub const post_eviction_prefill_chunk: *const fn (admitted: u32, reasked: u32) services_mod.PostEvictionWidth = defaultPostEviction;
            pub const growth_commit_at: *const fn (cfg: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, admitted_commit: u64, decision: services_mod.PostEvictionWidth, hot_matched: u32, capacity_tokens: u64, hot_checked_out: bool, enable_mtp: bool) u64 = defaultGrowthCommit;
            pub const adaptive_chunk_width_for: *const fn (admission: services_mod.AdmissionHooks, cfg: ?*const model_mod.ModelConfig) bool = noopAdaptiveWidth;
            pub const has_active_decoders: *const fn (sch: *SchedOpaque) bool = noopBoolSch;
            pub const active_decoders: *const fn (sch: *SchedOpaque) u32 = noopU32Sch;
            pub const thought_grid: *const fn (slot: *SlotOpaque, gen: *const Generator) ?u32 = noopThoughtGrid;
            pub const arm_arch_thought_point: *const fn (slot: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void = noopArmPoint;
            pub const arm_arch_decode_end_point: *const fn (slot: *SlotOpaque, gen: *Generator, checkpoints_on: bool) void = noopArmPoint;
        };
        return prefix_ops.buildForTest(PrefillHooks, Defaults, overrides);
    }
};

/// Concrete scheduler view consumed by `prefill_driver`.
pub const PrefillHost = struct {
    raw: *SchedOpaque,
    allocator: std.mem.Allocator,
    io: std.Io,
    queue_mu: *std.Io.Mutex,
    metrics_enabled: bool = false,
    admission: services_mod.AdmissionHooks = .{},
    inflight_tokens: *std.atomic.Value(u64),
    inflight_expected: *std.atomic.Value(u64),
    restore_unit_bytes: u64 = sched_policy.RESTORE_UNIT_BYTES,
    readers: ?prefill_job.PrefillJob.Readers = null,
    source: ?PrefillSource = null,
    work_epoch: u64 = 0,
    cancel_after_chunks_for_test: ?u32 = null,
    hooks: *const PrefillHooks,
    /// The packed prefill group this host's prefill jobs may join (`PackedGroup.arrive`), and the scheduler's
    /// recruit chain that runs the next queued member's unit before the joint forwards. Live only while a group
    /// is forming on the inference thread; null runs every prefill solo.
    packed_group: ?*prefill_job.PackedGroup = null,
    packed_recruit: ?*const fn (ctx: *anyopaque) void = null,
    packed_recruit_ctx: *anyopaque = undefined,
};

/// Kill switch for prefill-side interleaving (`SUSHI_PREFILL_INTERLEAVE=0`: a prefill that started
/// runs to its end before another, at its own width, and streams tick once after each). Default ON.
/// `adaptive_interleave_cached` caches the opt-in `SUSHI_ADAPTIVE_INTERLEAVE` toggle (default OFF).
pub const SharedState = struct {
    prefill_interleave_cached: std.atomic.Value(u8) = .init(0),
    adaptive_interleave_cached: std.atomic.Value(u8) = .init(0),
};
pub const state_cell = shared_cell.SharedOwned(.scheduler, SharedState, "prefill_driver_state", .{});
inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn prefillInterleaveEnabled() bool {
    const s = shared();
    const cached = s.prefill_interleave_cached.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw = std.c.getenv("SUSHI_PREFILL_INTERLEAVE");
    const on = raw == null or !std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0");
    s.prefill_interleave_cached.store(if (on) 2 else 1, .release);
    return on;
}

pub fn swapPrefillInterleaveForTest(next: ?bool) ?bool {
    const encoded: u8 = if (next) |on| (if (on) 2 else 1) else 0;
    const prev = shared().prefill_interleave_cached.swap(encoded, .acq_rel);
    return switch (prev) {
        0 => null,
        1 => false,
        else => true,
    };
}

/// Maximum final-span token count (`prompt_ids.len - loop_end`) where a resident model runs
/// `PrefillJob.finish()` immediately at the end of its final prefix chunk instead of yielding `.more`
/// for a full `DecodeShare` round-trip. On DeepSeek-V4.1, `snapshotBackoff` leaves only 2–3 narrow
/// tokens; finishing immediately eliminates `.prefix_done` TTFT stalls and immediately graduates the
/// slot into the active decode batch, while models with wider final spans (e.g. 30-token backoff) or
/// SSD-streamed experts keep yielding cleanly.
pub const TINY_FINISH_SPAN_MAX: usize = 8;

/// Whether `SlotPrefill.chunk` yields `.more` after `PrefillJob.step` reaches `.done` (`.prefix_done`),
/// letting active decoders tick before `PrefillJob.finish()` runs the final span.
pub fn shouldYieldBeforeFinish(
    interleave_enabled: bool,
    ran_chunk: bool,
    has_active_decoders: bool,
    final_span_tokens: usize,
    experts_resident: bool,
) bool {
    if (!sched_policy.yieldBeforePrefillFinish(interleave_enabled, ran_chunk, has_active_decoders)) return false;
    if (experts_resident and final_span_tokens <= TINY_FINISH_SPAN_MAX) return false;
    return true;
}

/// Priority scan state for `InferenceLoop.pickPrefillSlot`: tracks the highest-priority
/// slot index across `cancelled > restoring > (whole ? started) > finishing (.prefix_done) > starved_started > unstarted`.
/// `starved_started` only preempts `unstarted` (never started-vs-started `sched_policy.pickPrefill`) so
/// continuous fresh arrivals cannot indefinitely starve an already-started prefill
/// (`SchedProgress.starvation_trace`).
pub const PrefillPriorityScan = struct {
    cancelled: ?usize = null,
    restoring: ?usize = null,
    finishing: ?usize = null,
    finishing_req_id: u64 = std.math.maxInt(u64),
    starved_started: ?usize = null,
    starved_passed: u32 = 0,
    starved_req_id: u64 = std.math.maxInt(u64),
    unstarted: ?usize = null,
    unstarted_req_id: u64 = std.math.maxInt(u64),
    started: ?usize = null,

    pub fn observe(
        self: *PrefillPriorityScan,
        idx: usize,
        request_id: u64,
        is_cancelled: bool,
        has_driver: bool,
        is_restoring: bool,
        is_prefix_done: bool,
    ) void {
        self.observeWithPassed(idx, request_id, is_cancelled, has_driver, is_restoring, is_prefix_done, 0);
    }

    pub fn observeWithPassed(
        self: *PrefillPriorityScan,
        idx: usize,
        request_id: u64,
        is_cancelled: bool,
        has_driver: bool,
        is_restoring: bool,
        is_prefix_done: bool,
        passed: u32,
    ) void {
        if (self.cancelled == null and is_cancelled) self.cancelled = idx;
        if (has_driver) {
            if (is_restoring) self.restoring = idx;
            if (is_prefix_done and (self.finishing == null or request_id < self.finishing_req_id)) {
                self.finishing = idx;
                self.finishing_req_id = request_id;
            }
            if (self.started == null) self.started = idx;
            if (passed >= sched_policy.MAX_FRESH_PREFILL_PASSES and
                (self.starved_started == null or passed > self.starved_passed or
                    (passed == self.starved_passed and request_id < self.starved_req_id)))
            {
                self.starved_started = idx;
                self.starved_passed = passed;
                self.starved_req_id = request_id;
            }
        } else {
            if (self.unstarted == null or request_id < self.unstarted_req_id) {
                self.unstarted = idx;
                self.unstarted_req_id = request_id;
            }
        }
    }

    pub fn pick(self: PrefillPriorityScan, whole_prefill: bool) ?usize {
        return self.cancelled orelse
            self.restoring orelse
            (if (whole_prefill) self.started else null) orelse
            self.finishing orelse
            (if (self.unstarted != null) self.starved_started orelse self.unstarted else null);
    }
};

pub fn shouldAbortEarlyOnCancel(phase: Phase, cancelled: bool) bool {
    return phase != .chunks and cancelled;
}

/// Transfers ownership out of an optional slot, clearing the source first so errdefers never double-free.
pub fn takeOwned(comptime T: type, held: *?T) ?T {
    defer held.* = null;
    return held.*;
}

/// What a prefill computed for: its units' time less its restore lookups (`Slot.restore_ns`, reported apart).
pub fn prefillComputeNs(units_ns: u64, restore_ns: ?u64) u64 {
    return units_ns -| (restore_ns orelse 0);
}

/// The SSM checkpoint stride a request's prefill walks at: the load's when a hot cache is attached, else 0.
pub fn walkCheckpointStride(model: *const LoadedModel) u32 {
    return if (model.prefix_cache != null) model.ssm_checkpoint_stride else 0;
}

/// The checkpoints a request may list when no write-through frees them as they land: with an SSD tier
/// behind the cache it holds at most `SSM_RESIDENT_MAX - 1` states.
pub fn ssmCheckpointCap(slot: *const PrefillSlot, cp_max: u32, write_through: bool) u32 {
    if (!ssmCheckpointCapped(slot, write_through)) return cp_max;
    const cap = trunk.SSM_RESIDENT_MAX - 1;
    return if (cp_max == 0) cap else @min(cp_max, cap);
}

pub fn ssmCheckpointCapped(slot: *const PrefillSlot, write_through: bool) bool {
    if (write_through or !slot.facts.caps_ssm_checkpoints) return false;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return false;
    return hc.disk != null;
}

/// Does this request's prefill move each checkpoint to SSD and free its RAM copy?
pub fn checkpointsRelease(slot: *const PrefillSlot, new_span: usize) bool {
    const pv = slot.prefixSlot();
    return slot.facts.releases_checkpoints and prefix_ops.writeThroughArmed(&pv, new_span);
}

/// The request shape that takes a thought point: admission bills the state from this answer, arming acts on it.
pub fn thoughtPointWanted(slot: *const PrefillSlot, checkpoints_on: bool) bool {
    if (!checkpoints_on or !slot.has_tools or !slot.enable_thinking) return false;
    if (slot.full_prompt.len < kv_disk_cache.MIN_PERSIST_TOKENS) return false;
    return switch (slot.facts.thought_point) {
        .off => false,
        .always => true,
        .with_mtp => slot.enable_mtp,
    };
}

/// Arms the thought restore point on `gen` right behind the generated `</think>` for recurrent archs.
pub fn armThoughtPoint(slot: *const PrefillSlot, gen: *Generator, checkpoints_on: bool, hooks: *const PrefillHooks) void {
    if (!thoughtPointWanted(slot, checkpoints_on)) return;
    const grid: u32 = hooks.thought_grid(slot.raw, gen) orelse if (gen.specParadigm() == .autoregressive_mtp and slot.ssm_entries != null)
        1
    else
        return;
    const tok = slot.model.tokenizer orelse return;
    const open = tok.specialTokenId("<think>") orelse return;
    const close = tok.specialTokenId("</think>") orelse return;
    if (std.mem.indexOfScalar(u32, slot.full_prompt[slot.full_prompt.len - 2 ..], open) == null) return;
    gen.thought_point = .{
        .closer = close,
        .grid = grid,
        .min_tokens = mtp_plan.thought_point_min_tokens,
        .base = slot.full_prompt.len,
    };
}

/// A request whose MTP head drafts for a recurrent trunk ends its reply on a restore point the next turn shares.
pub fn armDecodeEndPoint(slot: *const PrefillSlot, gen: *Generator, checkpoints_on: bool) void {
    if (!checkpoints_on or slot.ssm_entries == null) return;
    if (gen.specParadigm() != .autoregressive_mtp or gen.mtp_cache == null) return;
    gen.end_point_armed = true;
}

/// Context for a prefill's adaptive width pricing (`SlotPrefill.width`). Stores the admission hooks
/// directly so `prefill_driver` never depends on `Scheduler`.
pub const ChunkWidthCtx = struct {
    adapt: ?services_mod.AdaptWidthFn = null,
    widen_ok: ?services_mod.WidenOkFn = null,
    cfg: ?*const model_mod.ModelConfig = null,
    kv_bits: u64 = 16,
    /// This slot's own per-model cache; only `stagedHostBytes` is read on the inference thread.
    hc: ?*prefix_cache_mod.HotPrefixCache = null,
    loop_end: ?usize = null,
    room: trunk.Room = .{},
};

fn chunkWidthStagedBytes(wc: *ChunkWidthCtx) u64 {
    const hc = wc.hc orelse return 0;
    return hc.stagedHostBytes();
}

pub fn chunkWidenConfirmCb(opaque_ctx: *anyopaque, pos: usize, want: u32) bool {
    const wc: *ChunkWidthCtx = @ptrCast(@alignCast(opaque_ctx));
    const cfg = wc.cfg orelse return false;
    const ok = wc.widen_ok orelse return false;
    return ok(cfg, wc.kv_bits, pos, want, wc.loop_end != null, wc.loop_end orelse 0, &wc.room, chunkWidthStagedBytes(wc));
}

pub fn chunkWidthCb(
    opaque_ctx: *anyopaque,
    pos: usize,
    cur: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
) u32 {
    const wc: *ChunkWidthCtx = @ptrCast(@alignCast(opaque_ctx));
    const cfg = wc.cfg orelse return cur;
    const pick = wc.adapt orelse return cur;
    wc.loop_end = st.loop_end;
    wc.room = st.room;
    return pick(cfg, wc.kv_bits, pos, cur, cap, st, chunkWidthStagedBytes(wc));
}

fn discardKvpRestore(slot: *const PrefillSlot, hc: *prefix_cache_mod.HotPrefixCache, checked_out: bool) void {
    slot.moe_seq_offset.* = 0;
    hc.setLastRestored(.{});
    if (checked_out) hc.releaseCheckout(@intFromPtr(slot.raw), "kvp restore fallback");
    // discardRestore also owns the ring fork and clears the published tier and progress.
    const pv = slot.prefixSlot();
    prefix_ops.discardRestore(&pv);
}

/// Records a prefix restore on `slot` and updates prefill progress before publishing live residency.
pub fn publishRestoredPrefill(
    host: *const PrefillHost,
    slot: *const PrefillSlot,
    matched: u32,
    source: cache_stats.Source,
    watch_prefill: bool,
) void {
    if (matched > 0) {
        const pv = slot.prefixSlot();
        prefix_ops.noteRestore(&pv, matched, source);
    }
    if (watch_prefill) {
        slot.prefill_progress.processed.store(matched, .release);
        slot.prefill_progress.cache.store(matched, .release);
    }
    if (matched > 0 and host.metrics_enabled) {
        host.queue_mu.lockUncancelable(host.io);
        defer host.queue_mu.unlock(host.io);
        host.hooks.publish_live_kv_residency(host.raw);
    }
}

/// Fails a slot whose prefill erred: latches settled error name, closes `SlotPrefill`, releases
/// native/ledger state once, and transitions `exec_phase` to `.terminated`.
pub fn failPrefill(slot: *const PrefillSlot, err: anyerror, hooks: *const prefix_ops.PrefixHooks) void {
    var detail_buf: [512]u8 = undefined;
    const settled = mlx.settledErrorDetail(err, &detail_buf);
    const name = err_name.format(settled.err);
    if (settled.detail) |detail| {
        log.err("[scheduler] prefill failed for slot: {s} ({s}) req={d} arena={s}\n", .{ name, detail, slot.request_id, mlx.engine.sessionModeName() });
    } else {
        log.err("[scheduler] prefill failed for slot: {s} req={d}\n", .{ name, slot.request_id });
    }
    slot.markError(name);
    const pv = slot.prefixSlot();
    slot_exit.finalizeSlotWithoutCommitOnce(&pv, "slot release", hooks);
    // An execution a failed prefill left open would refuse the next unit: unwind it before it runs.
    if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after failed prefill\n", .{recovered});
}

/// Parses an opt-in boolean env value (`"1"`, `"true"`, `"yes"`, `"on"`, trimmed, case-insensitive -> true; else false).
pub fn parseAdaptiveInterleaveEnv(val: ?[]const u8) bool {
    const raw = val orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return false;
    return std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on");
}

/// Opt-in adaptive prefill interleave (`SUSHI_ADAPTIVE_INTERLEAVE=1|true|yes|on`). Default OFF.
pub fn adaptiveInterleaveEnabled() bool {
    const s = shared();
    const cached = s.adaptive_interleave_cached.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw: ?[]const u8 = if (std.c.getenv("SUSHI_ADAPTIVE_INTERLEAVE")) |v| std.mem.span(v) else null;
    const on = parseAdaptiveInterleaveEnv(raw);
    s.adaptive_interleave_cached.store(if (on) 2 else 1, .release);
    return on;
}

pub fn swapAdaptiveInterleaveForTest(next: ?bool) ?bool {
    const encoded: u8 = if (next) |on| (if (on) 2 else 1) else 0;
    const prev = shared().adaptive_interleave_cached.swap(encoded, .acq_rel);
    return switch (prev) {
        0 => null,
        1 => false,
        else => true,
    };
}

/// Minimum non-zero cap returned by `adaptiveInterleaveCap` (at `>= 9` active decoders).
pub const ADAPTIVE_INTERLEAVE_MIN_CAP: usize = 128;

pub fn adaptiveInterleaveCap(base_cap: usize, active_decoders: u32) usize {
    if (active_decoders <= 1) return base_cap;
    if (active_decoders <= 4) return @min(base_cap, 512);
    if (active_decoders <= 8) return @min(base_cap, 256);
    return @min(base_cap, ADAPTIVE_INTERLEAVE_MIN_CAP);
}

/// Narrowest non-zero chunk cap `interleaveCap` may impose on a future chunk of this prefill
/// (`0` = interleave does not cap this load). Bounds `PrefillJob.InitOptions.interleave_cap_floor`
/// so CED architectures (DeepSeek-V4.1 `tailUnread`) never skip decoder tails ahead of a chunk
/// that adaptive interleave can shrink to `<= sliding_window`.
pub fn interleaveCapFloor(base_cap: usize, interleave_on: bool, adaptive_on: bool) usize {
    if (base_cap == 0 or !interleave_on) return 0;
    if (!adaptive_on) return base_cap;
    return adaptiveInterleaveCap(base_cap, std.math.maxInt(u32));
}

/// Chunk width cap while another stream is decoding (0 = keep prefill's own width).
pub fn interleaveCap(host: *const PrefillHost, slot: *const PrefillSlot) usize {
    const cfg = slot.model.config orelse return 0;
    if (cfg.interleave_prefill_chunk == 0 or !prefillInterleaveEnabled()) return 0;
    const base_cap: usize = cfg.interleave_prefill_chunk;
    if (!adaptiveInterleaveEnabled()) {
        return if (host.hooks.has_active_decoders(host.raw)) base_cap else 0;
    }
    const decoders = host.hooks.active_decoders(host.raw);
    if (decoders == 0) return 0;
    return adaptiveInterleaveCap(base_cap, decoders);
}

/// Checkout slot identity handed to `HotPrefixCache.lookupImpl`: null when `no_store_prefix_cache`
/// is set (`read-only` / `bypass`) so a read-only hit restores as a shared view instead of checking
/// out and donating (destroying) the shared RAM entry on exit.
pub fn restoreCheckoutSlotId(slot: *const PrefillSlot) ?usize {
    return if (slot.no_store_prefix_cache) null else @intFromPtr(slot.raw);
}

/// Effective SSM/GDP/DSA checkpoint stride for `slot`: 0 when `no_store_prefix_cache` is set so
/// neither `read-only` nor `bypass` captures checkpoints, bills them in admission, or arms decode points.
pub fn effectiveCheckpointStride(slot: *const PrefillSlot) u32 {
    return if (slot.no_store_prefix_cache) 0 else walkCheckpointStride(slot.model);
}

/// The inference thread owns both jobs. Nothing borrowed here can survive the synchronous RAM lookup.
pub const PrefillSource = struct {
    job: *const prefill_job.PrefillJob,
    tokens: []u32,
    point: *const trunk.SSMCheckpoint,
    limit: usize = 0,
    has_tools: bool = false,
    vision_key: u64 = 0,
    media_start: ?usize = null,
    media_chain: []const prefix_cache_mod.MediaSpan = &.{},

    fn checkpointsFor(src: PrefillSource, target: *const trunk.SSMCheckpoint, a: std.mem.Allocator, point: *[1]trunk.SSMCheckpoint) !?[]trunk.SSMCheckpoint {
        // A mirrored lean point must keep its own state ID and the later row holder's distinct ID.
        if (target.tp_snap_id != 0) return src.job.ssm_checkpoints.items;
        point[0] = try src.job.borrowCheckpoint(a, target) orelse return null;
        return point;
    }

    fn checkpoints(src: PrefillSource, a: std.mem.Allocator, point: *[1]trunk.SSMCheckpoint) !?[]trunk.SSMCheckpoint {
        return src.checkpointsFor(src.point, a, point);
    }

    fn pickCheckpoints(src: PrefillSource, a: std.mem.Allocator, point: *[1]trunk.SSMCheckpoint) !?struct { cp: *const trunk.SSMCheckpoint, cps: []trunk.SSMCheckpoint } {
        if (try src.checkpointsFor(src.point, a, point)) |cps| return .{ .cp = src.point, .cps = cps };
        const max_pos = if (src.limit > 0) @min(src.limit, src.point.pos) else src.point.pos;
        var prev_pos: usize = src.point.pos;
        while (true) {
            var next: ?*const trunk.SSMCheckpoint = null;
            for (src.job.ssm_checkpoints.items) |*cand| {
                if (cand.pos > max_pos or cand.pos >= prev_pos) continue;
                if (!src.job.canBorrowCheckpoint(cand)) continue;
                if (next == null or cand.pos > next.?.pos) next = cand;
            }
            const cand = next orelse return null;
            if (try src.checkpointsFor(cand, a, point)) |cps| return .{ .cp = cand, .cps = cps };
            prev_pos = cand.pos;
        }
    }

    fn lend(src: PrefillSource, hc: *prefix_cache_mod.HotPrefixCache, point: *[1]trunk.SSMCheckpoint) !bool {
        const cache = src.job.ctx.cache;
        try hc.entries.ensureUnusedCapacity(hc.allocator, 1);
        const picked = try src.pickCheckpoints(hc.allocator, point) orelse return false;
        const media = prefix_cache_mod.truncatedMediaKey(src.media_chain, src.vision_key, src.media_start, picked.cp.pos);
        hc.entries.appendAssumeCapacity(.{
            .tokens = src.tokens[0..picked.cp.pos],
            .has_tools = src.has_tools,
            .vision_key = media.key,
            .media_start = if (media.start) |start| start else null,
            .quant_config = cache.config,
            .snapshot = .{ .entries = cache.entries, .step = picked.cp.pos, .allocator = cache.allocator, .config = cache.config },
            .ssm_checkpoints = picked.cps,
            .kv_bytes = 0,
            .last_used = 0,
        });
        return true;
    }
};

/// Runs `HotPrefixCache.lookupImpl` into `lk`, shielding any entries whose buffers live siblings still share.
pub fn restoreLookup(
    host: *const PrefillHost,
    slot: *const PrefillSlot,
    hc: *prefix_cache_mod.HotPrefixCache,
    lk: *Lookup,
    xfm_ptr: *Trunk,
    disk_arm: prefix_cache_mod.DiskArm,
) !prefix_cache_mod.LookupResult {
    const target = lk.target;
    const mtp_kv: ?*KVCache = if (lk.mtp) |*mc| mc.kv() else null;
    const mtp_head: ?*Trunk = if (lk.mtp) |*mc| mc.head() else null;
    var live_shared: std.ArrayList(u64) = .empty;
    defer live_shared.deinit(host.allocator);
    {
        host.queue_mu.lockUncancelable(host.io);
        defer host.queue_mu.unlock(host.io);
        try host.hooks.add_live_shared(host.allocator, host.raw, @intFromPtr(slot.model), slot.raw, &live_shared);
    }
    var point: [1]trunk.SSMCheckpoint = undefined;
    const lent = if (host.source) |src| !slot.skipPrefixCache() and (src.lend(hc, &point) catch |err| blk: {
        log.warn("[prefix] sibling checkpoint unavailable: {s}\n", .{mlx.settledErrorName(err)});
        break :blk false;
    }) else false;
    defer if (lent) {
        const src_tokens_ptr = host.source.?.tokens.ptr;
        var removed: ?prefix_cache_mod.Entry = null;
        const len = hc.entries.items.len;
        if (len > 0 and hc.entries.items[len - 1].id == 0 and hc.entries.items[len - 1].tokens.ptr == src_tokens_ptr) {
            removed = hc.entries.pop();
        } else {
            var idx = len;
            while (idx > 0) {
                idx -= 1;
                if (hc.entries.items[idx].id == 0 and hc.entries.items[idx].tokens.ptr == src_tokens_ptr) {
                    removed = hc.entries.orderedRemove(idx);
                    break;
                }
            }
        }
        if (removed) |entry| {
            if (entry.ssm_checkpoints) |cps| {
                if (cps.ptr == &point) point[0].deinit(hc.allocator);
            }
        }
    };
    return hc.lookupImpl(
        slot.cache,
        slot.moe_seq_offset,
        lk.rec,
        xfm_ptr.s,
        slot.full_prompt,
        slot.has_tools,
        slot.vision_key,
        slot.media_start,
        slot.media_chain,
        if (target == null or target.?.takes_mtp) (if (mtp_kv) |k| .{
            .cache = k,
            .base_pos = &lk.mtp_base,
            .head_arch = if (mtp_head) |h| h.arch else null,
            .head_ptr = if (mtp_head) |h| h.toOpaque() else null,
        } else null) else null,
        restoreCheckoutSlotId(slot),
        slot.skipPrefixCache(),
        live_shared.items,
        disk_arm,
    );
}

/// A request's prefill state machine across loop units: restore, media encode steps,
/// admission/plan, and prefix chunks. Lives on `Slot.exec_phase.prefilling.driver` from
/// its first unit until prefill completion or teardown.
///
/// Parameterized on `MediaEncode` so `SlotPrefill` carries zero comptime dependency on
/// `vision_queue.zig`, `Slot`, or `Scheduler`.
pub fn SlotPrefillFor(comptime MediaEncode: type) type {
    return struct {
        const Self = @This();
        pub const LookupState = Lookup;

        /// Exclusive phase-tagged state of a prefill driver: cross-phase payload combinations
        /// (e.g. live `Lookup` during `.chunks`, or `.chunks` without a `PrefillJob`) are unrepresentable.
        pub const PrefillState = union(Phase) {
            /// Initial/restore phase; payload is non-null while a stepped SSD prefix restore is in flight.
            restore: ?Lookup,
            /// Deferred media encoding phase; payload is non-null once `begin_media_encode` returned a live handle.
            encode: ?MediaEncode,
            /// Admission, eviction-to-admit, chunk-width sizing, and `PrefillJob.init` phase.
            plan: void,
            /// Active prefill chunking phase; always owns a live `PrefillJob`.
            chunks: prefill_job.PrefillJob,
        };

        const WakeCtx = struct {
            slot: *SlotOpaque,
            call: *const fn (*SlotOpaque) void,
            fn invoke(raw: *anyopaque) void {
                const w: *const WakeCtx = @ptrCast(@alignCast(raw));
                w.call(w.slot);
            }
        };

        /// Opaque scheduler pointer forwarded only to `hooks.publish_disk_stats` on pending-restore abort.
        sch_ctx: *SchedOpaque,
        /// Scheduler in-flight prefill gauges updated by `publish` and unwound by `reset`.
        inflight_tokens: *std.atomic.Value(u64),
        inflight_expected: *std.atomic.Value(u64),
        state: PrefillState = .{ .restore = null },
        /// The units' own compute+restore time; ticks between units are billed to decoding streams.
        ns: u64 = 0,
        /// A decode tick ran between two of this prefill's units.
        interleaved: bool = false,
        /// The last unit ran prefix lookup alone (a media request's, before its encode).
        looked_up: bool = false,
        /// Decode time run between units, for the `[interleave]` debug line.
        hosted_ns: u64 = 0,
        /// Last restore descriptor re-applied to `HotPrefixCache` before a later unit reads it.
        restored: prefix_cache_mod.HotPrefixCache.Restored = .{},
        qsa_gap_retried: bool = false,
        /// `--metrics` was active when prefill started, plus this prefill's contribution to in-flight gauges.
        observed: bool = false,
        gauge_tokens: u64 = 0,
        gauge_expected: u64 = 0,
        chunks_seen: u32 = 0,

        use_head_mtp: bool = false,
        use_drafter_rounds: bool = false,
        hot_matched: u32 = 0,
        /// Restored rows belong to this slot (checkout or SSD restore) and are credited in admission.
        hot_checked_out: bool = false,
        /// Spec caches restored with the prefix until `PrefillJob.init` adopts them.
        mtp_restored: ?generate_mod.MtpRestored = null,
        vision_consumed: usize = 0,
        vision_skipped: usize = 0,
        cp_stride: u32 = 0,
        write_through_on: bool = false,
        write_through: prefix_ops.WriteThroughCtx,
        wake: WakeCtx,
        width: ChunkWidthCtx,

        pub fn phase(sp: *const Self) Phase {
            return std.meta.activeTag(sp.state);
        }

        pub fn isRestoring(sp: *const Self) bool {
            return switch (sp.state) {
                .restore => |lk| lk != null,
                .encode, .plan, .chunks => false,
            };
        }

        pub fn activeJob(sp: *Self) ?*prefill_job.PrefillJob {
            return switch (sp.state) {
                .chunks => |*j| j,
                .restore, .encode, .plan => null,
            };
        }

        pub fn activeJobConst(sp: *const Self) ?*const prefill_job.PrefillJob {
            return switch (sp.state) {
                .chunks => |*j| j,
                .restore, .encode, .plan => null,
            };
        }

        pub fn sharedPrefix(sp: *const Self) bool {
            return if (sp.activeJobConst()) |job| job.shared_prefix else false;
        }

        pub fn isPrefixDone(sp: *const Self) bool {
            return if (sp.activeJobConst()) |j| j.phase == .prefix_done else false;
        }

        pub fn hasStartedWork(sp: *const Self) bool {
            return switch (sp.state) {
                .restore => |lk| lk != null,
                .chunks => true,
                .encode, .plan => false,
            };
        }

        pub fn driverOf(slot: *const PrefillSlot) ?*Self {
            const raw = slot.get_driver(slot.raw) orelse return null;
            return @ptrCast(@alignCast(raw));
        }

        pub fn of(host: *const PrefillHost, slot: *const PrefillSlot) !*Self {
            if (driverOf(slot)) |sp| return sp;
            const sp = try slot.allocator.create(Self);
            sp.* = .{
                .sch_ctx = host.raw,
                .inflight_tokens = host.inflight_tokens,
                .inflight_expected = host.inflight_expected,
                .write_through = .{
                    .slot = slot.raw,
                    .view_slot = slot.prefix_view,
                    .hooks = host.hooks.prefix,
                },
                .wake = .{
                    .slot = slot.raw,
                    .call = slot.note_prefill_progress,
                },
                .width = .{
                    .adapt = host.admission.adapt,
                    .widen_ok = host.admission.widen_ok,
                    .cfg = slot.model.config,
                    .kv_bits = 16,
                    .hc = null,
                },
            };
            slot.set_driver(slot.raw, sp);
            return sp;
        }

        /// Frees resources held by the active `PrefillState` payload and resets the driver to `.restore` (caller holds model turn).
        pub fn reset(sp: *Self, slot: *const PrefillSlot, hooks: *const PrefillHooks) void {
            switch (sp.state) {
                .restore => |*lk_opt| if (lk_opt.*) |*lk| {
                    if (slot.model.prefix_cache) |*hc| if (hc.pending_restore != null) {
                        const xfm = arch_handle.trunk(slot.model.handle.?);
                        const had_deferred = if (hc.disk) |*d| d.budget_deferred else false;
                        if (lk.target != null) hooks.restore_resume(slot.raw, xfm);
                        _ = hc.finishRestore(slot.moe_seq_offset, error.Cancelled);
                        if (had_deferred) hooks.publish_disk_stats(sp.sch_ctx);
                        if (lk.target != null) hooks.restore_end(slot.raw, xfm);
                    };
                    lk.deinit();
                },
                .encode => |*m_opt| if (m_opt.*) |*m| m.end(),
                .plan => {},
                .chunks => |*j| j.deinit(),
            }
            slot.release_vision_attach(slot.raw);
            if (sp.mtp_restored) |*mr| mr.cache.deinit();
            slot.cache.ring_marks = &.{};
            _ = sp.inflight_tokens.fetchSub(sp.gauge_tokens, .monotonic);
            _ = sp.inflight_expected.fetchSub(sp.gauge_expected, .monotonic);
            const kept = .{
                sp.sch_ctx,
                sp.inflight_tokens,
                sp.inflight_expected,
                sp.ns,
                sp.interleaved,
                sp.qsa_gap_retried,
                sp.width,
                sp.hosted_ns,
                sp.restored,
                sp.write_through.view_slot,
                sp.write_through.hooks,
                sp.wake.call,
            };
            sp.* = .{
                .sch_ctx = kept[0],
                .inflight_tokens = kept[1],
                .inflight_expected = kept[2],
                .ns = kept[3],
                .interleaved = kept[4],
                .qsa_gap_retried = kept[5],
                .write_through = .{
                    .slot = slot.raw,
                    .view_slot = kept[9],
                    .hooks = kept[10],
                },
                .wake = .{
                    .slot = slot.raw,
                    .call = kept[11],
                },
                .width = kept[6],
                .hosted_ns = kept[7],
                .restored = kept[8],
            };
        }

        /// Publishes this prefill's delta to the scheduler's in-flight token gauges.
        pub fn publish(sp: *Self, slot: *const PrefillSlot) void {
            if (!sp.observed) return;
            const tokens: u64 = slot.prefill_computed.*;
            const expected: u64 = if (sp.activeJobConst()) |j| j.loop_end else sp.gauge_expected;
            _ = sp.inflight_tokens.fetchAdd(tokens -% sp.gauge_tokens, .monotonic);
            _ = sp.inflight_expected.fetchAdd(expected -% sp.gauge_expected, .monotonic);
            sp.gauge_tokens = tokens;
            sp.gauge_expected = expected;
        }

        pub fn pricing(sp: *Self) ?Generator.WidthPricing {
            return if (sp.width.adapt != null) .{
                .ctx = &sp.width,
                .call = chunkWidthCb,
                .confirm = chunkWidenConfirmCb,
            } else null;
        }

        /// Closes and frees `slot`'s active `SlotPrefill` driver, if any. Idempotent.
        pub fn close(slot: *const PrefillSlot, hooks: *const PrefillHooks) void {
            const sp = driverOf(slot) orelse return;
            {
                const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
                defer turn.end();
                sp.reset(slot, hooks);
            }
            slot.allocator.destroy(sp);
            slot.set_driver(slot.raw, null);
        }

        /// Units a prefill has left for `sched_policy.pickPrefill`.
        pub fn unitsLeft(slot: *const PrefillSlot) u32 {
            return unitsLeftParts(driverOf(slot), slot.model.config, slot.full_prompt.len, slot.deferred_media != null);
        }

        pub fn unitsLeftParts(sp_opt: ?*const Self, cfg: ?*const model_mod.ModelConfig, prompt_len: usize, has_deferred_media: bool) u32 {
            const sp = sp_opt orelse return 1;
            const beside: usize = if (cfg) |c| c.interleave_prefill_chunk else 0;
            switch (sp.state) {
                .restore => return 1,
                .chunks => |*j| return j.stepsLeft(beside),
                .encode, .plan => {
                    const pinned: usize = if (cfg) |c| c.pinned_prefill_chunk else 0;
                    const own = if (pinned != 0) pinned else sched_policy.UNPINNED_PICK_WIDTH;
                    const width = if (beside != 0) @min(own, beside) else own;
                    const chunks = std.math.divCeil(usize, prompt_len -| sp.hot_matched, width) catch 1;
                    const before: usize = switch (sp.state) {
                        .encode => |*m_opt| if (m_opt.*) |*m| m.stepsLeft() else @intFromBool(has_deferred_media),
                        .plan => 0,
                        .restore, .chunks => unreachable,
                    };
                    return @intCast(@min(@max(chunks, 1) + before, std.math.maxInt(u32)));
                },
            }
        }

        /// Drops a restored prefix entry that tripped `QsaHistoryGap` and resets the slot for a cold prefill retry.
        pub fn retryQsaHistoryGap(sp: *Self, slot: *const PrefillSlot, hooks: *const PrefillHooks) void {
            const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
            defer turn.end();
            if (slot.model.prefix_cache) |*hc| {
                hc.releaseCheckout(@intFromPtr(slot.raw), "QSA history gap");
                hc.setLastRestored(sp.restored);
                _ = prefix_cache_mod.HotPrefixCache.dropQsaGapEntry(hc);
            }
            sp.restored = .{};
            hooks.prefix.sync_parked(slot.model);
            if (slot.ssm_entries) |ents| prefix_cache_mod.HotPrefixCache.resetSsmEntries(ents);
            if (slot.decode_state.*) |*g| {
                g.deinit(slot.allocator);
                slot.decode_state.* = null;
            }
            if (slot.model.handle) |h| {
                const xf = arch_handle.trunk(h);
                slot.cache.truncate(0, xf.s) catch |e| log.warn("[hot-cache] dropping the restored rows failed: {s}\n", .{mlx.settledErrorName(e)});
                hooks.prefix.reset_tables(xf);
                hooks.reset_for_retry(slot.raw, xf);
            }
            slot.moe_seq_offset.* = 0;
            const pv = slot.prefixSlot();
            prefix_ops.discardRestore(&pv);
            slot.prefill_computed.* = 0;
            slot.setSkipPrefixCache(true);
            log.warn("[hot-cache] restored entry failed the QSA history check — dropped, cold prefill\n", .{});
            sp.qsa_gap_retried = true;
        }

        /// Drives one unit of `slot`'s prefill state machine (`restore -> encode -> plan -> chunks`).
        pub fn phases(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot) !PrefillStep {
            sp.looked_up = false;
            // In `.chunks`, `PrefillJob.step` checks cancel itself so it can salvage forwarded progress and SSM checkpoints.
            // In every earlier phase no chunks have run yet: abort before evicting cache, donating checkouts, or encoding media.
            if (shouldAbortEarlyOnCancel(sp.phase(), slot.cancelled.load(.acquire))) return error.Cancelled;
            if (sp.state == .restore) {
                if (comptime build_options.test_seams) if (recordRestoreOnlyForTestPtr().*) {
                    mlx.engine.fault.setPaused(false);
                };
                defer if (comptime build_options.test_seams) if (recordRestoreOnlyForTestPtr().*) {
                    mlx.engine.fault.setPaused(true);
                };
                if (try sp.restore(host, slot) == .more) return .more;
                const has_media = if (slot.deferred_media) |d| blk: {
                    if (host.hooks.skipped_media_all(d, sp.vision_consumed)) |skipped_rows| {
                        if (slot.vision_embeddings.*) |old| {
                            host.hooks.free_vision_array(old);
                            slot.vision_embeddings.* = null;
                        }
                        sp.vision_skipped = skipped_rows;
                        slot.ctx.vision_embeddings = null;
                        break :blk false;
                    }
                    break :blk true;
                } else false;
                sp.state = if (has_media) .{ .encode = null } else .plan;
                // Restore + admit + first chunk run in one unit so another request cannot interleave between
                // restored state and first rows; media encode steps remain separate units.
                sp.looked_up = has_media;
                if (sp.looked_up) return .more;
            }
            if (sp.state == .encode) {
                if (slot.deferred_media) |d| return sp.encode(host, slot, d);
                slot.release_vision_attach(slot.raw);
                sp.state = .plan;
            }
            if (sp.state == .plan) {
                slot.release_vision_attach(slot.raw);
                try sp.plan(host, slot);
            }
            return sp.chunk(host, slot);
        }

        /// One step of deferred media encoding; yields back to the loop after each block so cancel stops promptly.
        pub fn encode(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot, d: *anyopaque) !PrefillStep {
            const media_slot: *?MediaEncode = switch (sp.state) {
                .encode => |*m| m,
                else => unreachable,
            };
            if (media_slot.* == null) {
                if (slot.vision_embeddings.*) |old| {
                    host.hooks.free_vision_array(old);
                    slot.vision_embeddings.* = null;
                }
                var started: MediaEncode = undefined;
                host.hooks.begin_media_encode(&started, host.raw, slot.model, d, sp.vision_consumed, slot.cancelled) catch |e| {
                    slot.release_vision_attach(slot.raw);
                    return e;
                };
                media_slot.* = started;
            }
            if (media_slot.*.?.step() == .more) return .more;
            // Move out of `sp.state.encode` before `defer` and `sp.state = .plan` so `end()` runs cleanly
            // without aliasing an inactive union arm or double-ending on `reset()`.
            var media = media_slot.*.?;
            media_slot.* = null;
            defer {
                media.end();
                slot.release_vision_attach(slot.raw);
            }
            const encoded = media.finish(slot.media_refusal) catch |err| {
                if (err == error.MediaRefused) log.warn("[scheduler] media refused: {s}\n", .{if (slot.media_refusal.*) |*r| r.text() else "no text"});
                return err;
            };
            slot.vision_embeddings.* = encoded.embeddings;
            sp.vision_skipped = encoded.skipped_rows;
            slot.ctx.vision_embeddings = slot.vision_embeddings.*;
            sp.state = .plan;
            return .more;
        }

        /// Before lookup: advertises live residency, admits on the static ledger, binds `ForwardCtx`, and wires spec modes.
        pub fn admit(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot) !void {
            const observe = host.metrics_enabled;
            if (observe) {
                sp.observed = true;
                host.queue_mu.lockUncancelable(host.io);
                defer host.queue_mu.unlock(host.io);
                host.hooks.publish_live_kv_residency(host.raw);
            }
            try host.hooks.admit_static_ledger(host.raw, slot.raw);
            try host.hooks.bind_mrope(slot.raw);
            const watch_prefill = slot.return_progress or observe;
            if (watch_prefill) {
                slot.prefill_progress.total.store(slot.full_prompt.len, .release);
                slot.prefill_progress.cache.store(0, .monotonic);
                slot.prefill_progress.processed.store(0, .monotonic);
                slot.prefill_progress.elapsed_ms.store(0, .monotonic);
            }

            slot.ctx.cache = slot.cache;
            slot.ctx.moe_seq_offset = slot.moe_seq_offset;
            slot.ctx.ssm_entries = slot.ssm_entries;
            slot.ctx.vision_embeddings = slot.vision_embeddings.*;
            slot.ctx.capture_hidden = null;
            slot.ctx.enable_thinking = slot.enable_thinking;
            if (slot.model.handle) |h| try host.hooks.release_group(arch_handle.trunk(h), slot.ctx);

            const owns_module_state = slot.model.handle != null and
                arch_handle.trunk(slot.model.handle.?).moduleSpecWiring();
            const module_spec_rollback = slot.model.handle != null and
                arch_handle.trunk(slot.model.handle.?).moduleStateSpecRollback();
            const wiring = sched_policy.specInitWiring(
                owns_module_state,
                module_spec_rollback,
                slot.enable_mtp,
                slot.mtp != null,
            );
            const use_mtp = wiring.use_mtp;
            const use_drafter_rounds = use_mtp and if (slot.mtp) |h| h.usesDrafterRounds() else false;
            const use_head_mtp = use_mtp and !use_drafter_rounds;
            log.debug("[spec-wiring] mtp={}\n", .{use_mtp});
            sp.use_head_mtp = use_head_mtp;
            sp.use_drafter_rounds = use_drafter_rounds;
        }

        /// First prefill phase: admits request, wires spec modes, and runs prefix-cache lookup / stepped SSD restore.
        pub fn restore(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot) !PrefillStep {
            const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
            const lk_slot: *?Lookup = switch (sp.state) {
                .restore => |*lk| lk,
                else => unreachable,
            };
            const stepping = lk_slot.* != null;
            if (!stepping) try sp.admit(host, slot);
            const hc = if (slot.model.prefix_cache) |*c| c else {
                sp.hot_matched = 0;
                sp.hot_checked_out = false;
                sp.vision_consumed = 0;
                return .done;
            };
            defer sp.restored = hc.lastRestored();
            // The stepped reader drops its protection before the sidecar hook can take a request pin.
            var flush_budget = false;
            defer if (flush_budget) {
                hc.flushDeferredBudget();
                host.hooks.publish_disk_stats(host.raw);
            };
            const sw = io_util.Stopwatch.init(host.io);
            var lookup_res: anyerror!prefix_cache_mod.LookupResult = undefined;
            if (!stepping) {
                const target = host.hooks.restore_target(slot.raw, xfm_ptr);
                lk_slot.* = .{ .target = target, .rec = if (target) |t| t.rec else if (slot.ssm_entries) |e| .{ .ssm = e } else .none };
                const lk = &lk_slot.*.?;
                if (sp.use_head_mtp and slot.mtp != null) lk.mtp = slot.mtp.?.makeCache(slot.allocator) catch null;
                lookup_res = restoreLookup(host, slot, hc, lk, xfm_ptr, .stepped);
                const pending = if (lookup_res) |r| r.pending else |_| false;
                if (pending) {
                    if (target != null) host.hooks.restore_pause(slot.raw, xfm_ptr);
                    lk.ns += sw.read();
                    return .more;
                }
            } else {
                const lk = &lk_slot.*.?;
                const failed: ?anyerror = if (hc.stepRestore(host.restore_unit_bytes)) |more| blk: {
                    if (more) {
                        lk.ns += sw.read();
                        return .more;
                    }
                    break :blk null;
                } else |err| err;
                if (lk.target != null) host.hooks.restore_resume(slot.raw, xfm_ptr);
                const finished = hc.finishRestoreHoldingBudget(slot.moe_seq_offset, failed);
                flush_budget = if (hc.disk) |*d| d.budget_deferred else false;
                lookup_res = finished orelse restoreLookup(host, slot, hc, lk, xfm_ptr, .off);
            }
            const lk = &lk_slot.*.?;
            defer {
                lk.deinit();
                lk_slot.* = null;
            }
            lk.ns += sw.read();
            const lookup_ns = lk.ns;
            slot.restore_ns.* = (slot.restore_ns.* orelse 0) + lookup_ns;
            const target = lk.target;
            if (target != null) host.hooks.restore_end(slot.raw, xfm_ptr);
            const watch_prefill = slot.return_progress or sp.observed;
            var hot_matched: u32 = 0;
            var hot_checked_out: bool = false;
            var mtp_restored: ?generate_mod.MtpRestored = null;
            errdefer if (mtp_restored) |*mr| mr.cache.deinit();
            var lookup = lookup_res catch |err| blk: {
                if (err == error.QsaHistoryGap) return err;
                log.warn("[hot-cache] lookup failed: {s} — proceeding with cold prefill\n", .{mlx.settledErrorName(err)});
                break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
            };
            if (target != null and slot.cache.step == 0) {
                if (lookup.checked_out) hc.releaseCheckout(@intFromPtr(slot.raw), "restoreEnd cold fallback");
                hc.setLastRestored(.{});
                lookup = .{ .matched = 0, .full_match = false };
            }
            var restore_line_buf: [192]u8 = undefined;
            if (prefix_cache_mod.restoreLogLine(
                &restore_line_buf,
                if (target) |t| t.log_tag else "[prefix]",
                lookup.matched,
                slot.full_prompt.len,
                if (lookup.matched == 0) "nothing" else if (hc.last_restored_live) "the live state" else if (hc.last_restored_held) "a held restore point (RAM)" else if (hc.last_restored_disk_id != null) "SSD" else "RAM",
                lookup_ns / std.time.ns_per_ms,
            )) |line| log.info("{s} req={d}\n", .{ line, slot.request_id }) else |_| {}
            if (lookup.matched > 0 and lookup.matched <= slot.full_prompt.len) {
                hot_matched = @intCast(lookup.matched);
                hot_checked_out = lookup.ownsRestoredRows();
                slot.restored_entry.* = lookup.entry_id;
                slot.restored_whole.* = lookup.entry_id != 0 and (lookup.checked_out or lookup.whole_entry);
                slot.restored_disk.* = lookup.disk_restore;
            }
            publishRestoredPrefill(host, slot, hot_matched, if (hot_matched > 0) hc.lastRestoredTier() else .hot, watch_prefill);
            if (!slot.no_store_prefix_cache and hot_matched >= prefix_cache_mod.RING_RESTORE_MIN_TOKENS and !lookup.full_match and slot.ring_cps.fork == null) {
                slot.ring_cps.fork = slot.cache.ringCheckpoint(hot_matched, xfm_ptr.s) catch |err| blk: {
                    log.warn("[hot-cache] ring checkpoint at the restore failed: {s}\n", .{mlx.settledErrorName(err)});
                    break :blk null;
                };
            }
            if (lk.mtp) |*mc| {
                if (lookup.mtp_base != null and lk.mtp_base + mc.step() == hot_matched) {
                    mtp_restored = .{ .cache = mc.*, .base = lk.mtp_base };
                } else {
                    mc.deinit();
                }
                lk.mtp = null;
            }
            if (hot_matched > 0) if (lookup.disk_restore) |dr| if (hc.disk) |*d| if (d.kvp_required) {
                const mtp_kv_ptr: ?*trunk.KVCache = if (mtp_restored) |*mr| mr.cache.kv() else null;
                const mtp_pos: usize = if (mtp_restored) |*mr| mr.cache.step() else 0;
                const ok = host.hooks.prefix.restore_kv_offload_sidecar(
                    slot.model.handle.?,
                    slot.cache,
                    slot.ssm_entries,
                    mtp_kv_ptr,
                    d,
                    dr.id,
                    hot_matched,
                    mtp_pos,
                    xfm_ptr.s,
                ) catch |err| blk: {
                    log.warn("[hot-cache] kv-offload .kvp restore e{d} failed: {s} — falling back to cold prefill\n", .{ dr.id, mlx.settledErrorName(err) });
                    break :blk false;
                };
                if (!ok) {
                    slot.cache.truncate(0, xfm_ptr.s) catch {};
                    if (slot.ssm_entries) |ents| prefix_cache_mod.HotPrefixCache.resetSsmEntries(ents);
                    if (mtp_restored) |*mr| {
                        mr.cache.deinit();
                        mtp_restored = null;
                    }
                    hot_matched = 0;
                    hot_checked_out = false;
                    discardKvpRestore(slot, hc, lookup.checked_out);
                    publishRestoredPrefill(host, slot, 0, .hot, watch_prefill);
                }
            };
            // Return any rejected spec-snap or lookup scratch buffers to Metal before `plan()` reserves.
            if (mlx.engine.isStream(xfm_ptr.s)) mlx.engine.trim();
            if (restore_tape_emit.tapeOn()) restore_tape_emit.tapeLookup(.{
                .hc = hc,
                .request = slot.request_id,
                .prompt = slot.full_prompt,
                .matched = hot_matched,
                .cache = slot.cache,
                .rec = lk.rec,
                .mtp = if (mtp_restored) |*m| &m.cache else null,
                .mtp_base = lookup.mtp_base,
                .entry_id = lookup.entry_id,
                .s = xfm_ptr.s,
            });
            sp.hot_matched = hot_matched;
            sp.hot_checked_out = hot_checked_out;
            sp.mtp_restored = takeOwned(generate_mod.MtpRestored, &mtp_restored);
            sp.vision_consumed = if (hot_matched > 0)
                prefill_plan.countSpliceRows(@ptrCast(slot.full_prompt[0..hot_matched]), xfm_ptr.config.image_token_id, xfm_ptr.config.video_token_id)
            else
                0;
            return .done;
        }

        /// Before the first chunk: runs the eviction-to-admit pass, picks chunk width and checkpoints,
        /// donates any checkout, and initializes `prefill_job.PrefillJob`.
        pub fn plan(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot) !void {
            const observe = sp.observed;
            const watch_prefill = slot.return_progress or observe;
            const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
            const hot_matched = sp.hot_matched;
            var hot_checked_out = sp.hot_checked_out;
            const prefill_tokens: []const u32 = slot.full_prompt[hot_matched..];
            if (slot.model.prefix_cache) |*hc| hc.setLastRestored(sp.restored);
            var cp_stride: u32 = effectiveCheckpointStride(slot);
            var cp_max: u32 = if (slot.no_store_prefix_cache) 0 else slot.model.ssm_checkpoint_max;

            var admitted_prefill_chunk: u32 = 0;
            var evicted_live_bytes: u64 = 0;
            if (host.hooks.admission_pass_armed(slot.model.config)) if (host.admission.fits) |fits_fn| {
                if (slot.model.config) |cfg| {
                    const Probe = struct {
                        cfg: *const model_mod.ModelConfig,
                        seq: usize,
                        max_tokens: u32,
                        kv_cfg: trunk.KVQuantConfig,
                        unchunked: bool,
                        warm_matched: u64,
                        warm_capacity: u64,
                        warm_will_donate: bool,
                        enable_mtp: bool,
                        checkpoints: services_mod.CheckpointPlan,
                        fits: services_mod.AdmissionFitsFn,
                        fn call(ctx: ?*anyopaque) callconv(.c) bool {
                            const self: *@This() = @ptrCast(@alignCast(ctx.?));
                            return self.fits(self.cfg, self.seq, self.max_tokens, &self.kv_cfg, self.unchunked, self.warm_matched, self.warm_capacity, self.warm_will_donate, self.enable_mtp, &self.checkpoints);
                        }
                        fn keeping(ctx: ?*anyopaque, n: u32) bool {
                            const self: *@This() = @ptrCast(@alignCast(ctx.?));
                            self.checkpoints.keep = n;
                            return call(ctx);
                        }
                    };
                    var probe = Probe{
                        .cfg = cfg,
                        .seq = slot.full_prompt.len,
                        .max_tokens = slot.max_tokens,
                        .kv_cfg = slot.cache.config,
                        .unchunked = prefill_plan.visionPrefillUnchunked(slot.vision_embeddings.* != null),
                        .warm_matched = hot_matched,
                        .warm_capacity = slot.cache.residentCapacityTokens(),
                        .warm_will_donate = hot_checked_out,
                        .enable_mtp = slot.enable_mtp,
                        .checkpoints = .{
                            .keep = if (slot.facts.bills_checkpoints and cp_stride > 0) cp_max else 0,
                            .released = checkpointsRelease(slot, slot.full_prompt.len - hot_matched),
                            .thought = thoughtPointWanted(slot, cp_stride > 0),
                            .ablated = slot.ablated,
                        },
                        .fits = fits_fn,
                    };
                    var fits = Probe.call(&probe);
                    var live_shared: std.ArrayList(u64) = .empty;
                    defer live_shared.deinit(host.allocator);
                    if (!fits and !hot_checked_out and hot_matched > 0 and !slot.no_store_prefix_cache) {
                        host.queue_mu.lockUncancelable(host.io);
                        defer host.queue_mu.unlock(host.io);
                        try host.hooks.add_live_shared(host.allocator, host.raw, @intFromPtr(slot.model), slot.raw, &live_shared);
                    }
                    if (!fits and !hot_checked_out and hot_matched > 0 and !slot.no_store_prefix_cache) if (slot.model.prefix_cache) |*hc| {
                        if (hc.checkoutRestored(@intFromPtr(slot.raw), false, live_shared.items)) {
                            hot_checked_out = true;
                            probe.warm_will_donate = true;
                            fits = Probe.call(&probe);
                        }
                    };
                    if (!fits) {
                        if (host.admission.request_chunk) |pick_pre| {
                            admitted_prefill_chunk = pick_pre(cfg, slot.full_prompt.len, slot.max_tokens, &slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp, slot.ablated);
                        }
                        var protect: std.ArrayList(u64) = .empty;
                        defer protect.deinit(host.allocator);
                        if (sp.restored.entry_id != 0) try protect.append(host.allocator, sp.restored.entry_id);
                        {
                            host.queue_mu.lockUncancelable(host.io);
                            defer host.queue_mu.unlock(host.io);
                            try host.hooks.add_live(host.allocator, host.raw, @intFromPtr(slot.model), &protect);
                            try host.hooks.add_live_shared(host.allocator, host.raw, @intFromPtr(slot.model), slot.raw, &protect);
                        }
                        var report = if (slot.model.prefix_cache) |*hc|
                            hc.evictLruToAdmitProtecting(slot.full_prompt.len, &probe, Probe.call, protect.items)
                        else
                            prefix_cache_mod.EvictionReport{ .admitted = false };
                        if (!report.admitted and !hot_checked_out and hot_matched > 0 and !slot.no_store_prefix_cache) if (slot.model.prefix_cache) |*hc| {
                            if (hc.checkoutRestored(@intFromPtr(slot.raw), true, live_shared.items)) {
                                hot_checked_out = true;
                                probe.warm_will_donate = true;
                                report.admitted = Probe.call(&probe);
                            }
                        };
                        host.hooks.publish_hot_cache_residency(host.raw);
                        host.hooks.publish_model_reserved(host.raw, slot.model);
                        evicted_live_bytes = report.bytes;
                        const kept: ?u32 = if (!report.admitted and slot.facts.bills_checkpoints and cp_stride > 0)
                            host.hooks.fewer_checkpoints_to_admit(cp_max, &probe, Probe.keeping)
                        else
                            null;
                        if (kept) |n| {
                            host.hooks.log_checkpoints_kept(slot.raw, n, cp_max);
                            cp_max = n;
                            if (n == 0) cp_stride = 0;
                        }
                        if (!report.admitted and kept == null) {
                            log.warn("[scheduler] prefill refused: {d} tokens do not fit after evicting every hot-cache entry but the one it restores from\n", .{slot.full_prompt.len});
                            if (host.admission.refused_log) |report_fn| {
                                var refusal: @import("../model_registry.zig").MemoryContextRefusal = undefined;
                                slot.memory_context_refusal.* = if (report_fn(cfg, slot.model, slot.full_prompt.len, slot.max_tokens, &slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp, &probe.checkpoints, &refusal)) refusal else null;
                            }
                            return error.PrefillDoesNotFit;
                        }
                    }
                }
            };

            const req_prefill_chunk: u32 = if (slot.model.config) |cfg| blk: {
                const pin = cfg.pinned_prefill_chunk;
                const pick = host.admission.request_chunk orelse break :blk pin;
                const reasked = pick(
                    cfg,
                    slot.full_prompt.len,
                    slot.max_tokens,
                    &slot.cache.config,
                    prefill_plan.visionPrefillUnchunked(slot.vision_embeddings.* != null),
                    hot_matched,
                    slot.cache.residentCapacityTokens(),
                    hot_checked_out,
                    slot.enable_mtp,
                    slot.ablated,
                );
                const decision = host.hooks.post_eviction_prefill_chunk(admitted_prefill_chunk, reasked);
                const kv_bits: u64 = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits;
                slot.admission.growth_commit = host.hooks.growth_commit_at(
                    cfg,
                    slot.full_prompt.len,
                    slot.max_tokens,
                    kv_bits,
                    slot.admission.growth_commit,
                    decision,
                    hot_matched,
                    slot.cache.residentCapacityTokens(),
                    hot_checked_out,
                    slot.enable_mtp,
                );
                if (decision.widened) {
                    log.info("[prefill] re-ask: width {d} -> {d} after the eviction pass returned {d} MB\n", .{ admitted_prefill_chunk, decision.width, evicted_live_bytes >> 20 });
                } else if (decision.moved) {
                    log.warn("[prefill] re-ask: width {d} is NARROWER than the admitted {d} after the eviction pass returned {d} MB — memory moved between the two reads; the re-ask is the live reading, so it runs\n", .{ decision.width, admitted_prefill_chunk, evicted_live_bytes >> 20 });
                }
                break :blk decision.width;
            } else 0;

            if (slot.model.prefix_cache) |*hc| {
                if (!hc.ram_enabled and hc.disk != null and slot.full_prompt.len +| slot.max_tokens < kv_disk_cache.MIN_PERSIST_TOKENS) {
                    cp_stride = 0;
                }
            }
            const pv = slot.prefixSlot();
            const write_through_on = prefix_ops.writeThroughArmed(&pv, prefill_tokens.len);
            cp_max = ssmCheckpointCap(slot, cp_max, write_through_on);
            // Lean prefill points are RAM-only (`hc.disk == null and hc.ram_enabled`): with an SSD tier
            // attached (non-offload RAM+SSD or SSD-only/offload), grid points write to disk whole.
            const lean_hc: ?*prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*hc| (if (hc.disk == null and hc.ram_enabled) hc else null) else null;
            const lean_points = if (lean_hc) |hc| hc.lean_points else null;
            const lean_max: u32 = if (lean_hc) |hc| hc.ssm_checkpoint_max else 0;
            sp.width = .{
                .adapt = host.admission.adapt,
                .widen_ok = host.admission.widen_ok,
                .cfg = slot.model.config,
                .kv_bits = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits,
                .hc = if (slot.model.prefix_cache) |*p| p else null,
            };

            if (!slot.no_store_prefix_cache and slot.model.prefix_cache != null and slot.cache.swa_ring_window > 0) {
                var at: [prefix_cache_mod.RING_MARKS_MAX]usize = undefined;
                const positions = if (slot.model.tokenizer.?.specialTokenId(prefix_cache_mod.RING_MARK_TOKEN)) |im_start|
                    prefix_cache_mod.ringMarkPositions(slot.full_prompt, hot_matched, im_start, &at)
                else
                    at[0..0];
                slot.ring_cps.armMarks(slot.cache, positions);
            }
            slot.cache.ring_marks = slot.ring_cps.markSlice();

            // Transfer ownership of restored spec caches before `PrefillJob.init` so errdefers never double-free.
            const mtp_pass = takeOwned(generate_mod.MtpRestored, &sp.mtp_restored);
            if (slot.model.prefix_cache) |*hc| hc.donateCheckout(@intFromPtr(slot.raw));
            if (hot_checked_out) slot.cache.adoptRestored();
            const pricing_opt = sp.pricing();
            sp.cp_stride = cp_stride;
            sp.write_through_on = write_through_on;
            // Evaluate `PrefillJob.init` into a local before transitioning `sp.state`: assigning
            // `sp.state = .{ .chunks = try ... }` lets Zig's result-location semantics write the
            // `.chunks` tag before the `try` returns, leaving an uninitialized `PrefillJob` for
            // `reset()` to `deinit()` on error.
            const job = try prefill_job.PrefillJob.init(
                host.io,
                slot.allocator,
                xfm_ptr,
                slot.model.tokenizer.?,
                prefill_tokens,
                slot.max_tokens,
                slot.sampling,
                slot.eos_token_ids,
                .{
                    .drafter_block_size = slot.spec_cfg.drafter_block_size,
                    .mtp_enabled = sp.use_head_mtp,
                    .mtp = if (sp.use_head_mtp) slot.mtp else null,
                    .model_has_mtp = slot.mtp != null,
                    .mtp_depth = slot.spec_cfg.mtp_depth,
                    .lookup_prompt = slot.full_prompt,
                    .prediction_ids = slot.prediction_ids,
                    .ctx = slot.ctx.*,
                    .skip_lazy_preforward = !sp.use_head_mtp,
                    .drafter_enabled = sp.use_drafter_rounds,
                    .ssm_checkpoint_stride = cp_stride,
                    .ssm_checkpoint_max = cp_max,
                    .lean_points = lean_points,
                    .lean_checkpoint_max = lean_max,
                    .ssm_checkpoint_pos_offset = hot_matched,
                    .vision_rows_before = if (slot.vision_embeddings.* != null) sp.vision_consumed - sp.vision_skipped else 0,
                    .pinned_prefill_chunk = req_prefill_chunk,
                    .mtp_cache_restored = mtp_pass,
                    .cancel_flag = slot.cancelled,
                    .cancelled_checkpoint_sink = slot.cancelledPrefillSink(),
                    .prefill_computed = slot.prefill_computed,
                    .prefill_progress_abs = if (watch_prefill) &slot.prefill_progress.processed else null,
                    .prefill_progress_ms = if (watch_prefill) &slot.prefill_progress.elapsed_ms else null,
                    .prefill_wake = if (slot.return_progress) .{ .ctx = &sp.wake, .call = WakeCtx.invoke } else null,
                    .write_through_hook = if (write_through_on)
                        .{ .ctx = &sp.write_through, .call = prefix_ops.prefillWriteThroughCb }
                    else
                        null,
                    .width_priced = pricing_opt != null,
                    .adaptive_chunk_width = host.hooks.adaptive_chunk_width_for(host.admission, sp.width.cfg),
                    .interleave_cap_floor = if (slot.model.config) |c|
                        interleaveCapFloor(c.interleave_prefill_chunk, prefillInterleaveEnabled(), adaptiveInterleaveEnabled())
                    else
                        0,
                    .top_logprobs = slot.top_logprobs,
                    .packed_group = host.packed_group,
                    .packed_recruit = host.packed_recruit,
                    .packed_recruit_ctx = host.packed_recruit_ctx,
                },
            );
            sp.state = .{ .chunks = job };
        }

        /// One chunk of the prefix; the last finishes the job and installs `slot.decode_state`.
        pub fn chunk(sp: *Self, host: *const PrefillHost, slot: *const PrefillSlot) !PrefillStep {
            const job: *prefill_job.PrefillJob = switch (sp.state) {
                .chunks => |*j| j,
                else => unreachable,
            };
            const pricing_opt = sp.pricing();
            if (pricing_opt) |p| {
                try job.repriceWidth(p);
                job.confirmWiden(p);
            }
            job.readers = host.readers;
            const pos_before = job.pos;
            const stepped = try job.step(interleaveCap(host, slot));
            const ran_chunk = job.pos > pos_before;
            const handoff = job.shared_prefix and ran_chunk;
            if (handoff and !sp.write_through_on) {
                prefix_ops.publishSharedTip(&sp.write_through, job.ssm_cp_offset + job.pos, job.ssm_checkpoints.items, stepped == .done);
            }
            const final_span_tokens = job.prompt_ids.len -| job.loop_end;
            const experts_resident = if (slot.model.config) |cfg| (!cfg.expert_streaming or cfg.expert_resident) else true;
            if (stepped == .more or handoff or shouldYieldBeforeFinish(
                prefillInterleaveEnabled(),
                ran_chunk,
                host.hooks.has_active_decoders(host.raw),
                final_span_tokens,
                experts_resident,
            )) {
                sp.chunks_seen += 1;
                host.queue_mu.lockUncancelable(host.io);
                defer host.queue_mu.unlock(host.io);
                if (comptime build_options.test_seams) if (host.cancel_after_chunks_for_test) |n| {
                    if (sp.chunks_seen == n) slot.cancelled.store(true, .release);
                };
                host.hooks.publish_live_kv_residency(host.raw);
                return .more;
            }
            if (job.shared_prefix) log.debug("[prefix] producer resuming after shared prefill req={d}\n", .{slot.request_id});
            var gen = try job.finish();
            job.deinit();
            sp.state = .plan;
            const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
            const hot_matched = sp.hot_matched;
            const cp_stride = sp.cp_stride;
            slot.cache.ring_marks = &.{};
            slot.ring_cps.keepCompleteMarks(slot.cache);
            gen.timeout_ns = slot.spec_cfg.timeout_ns;
            gen.work_epoch = host.work_epoch;

            slot.decode_state.* = gen;
            const installed = &slot.decode_state.*.?;
            host.hooks.arm_arch_thought_point(slot.raw, installed, sp.write_through_on and cp_stride > 0);
            armThoughtPoint(slot, installed, cp_stride > 0, host.hooks);
            armDecodeEndPoint(slot, installed, cp_stride > 0);
            host.hooks.arm_arch_decode_end_point(slot.raw, installed, cp_stride > 0);
            // Stream MTP handover t1 directly without transitioning `exec_phase` while `sp` is still live.
            if (token_sink.handoverToken(
                installed.specParadigm() == .autoregressive_mtp,
                installed.completion_tokens,
                installed.done,
                installed.next_token_id,
                slot.eos_token_ids,
            )) |t1| {
                slot.pushToken(t1);
                slot.handover_token.* = t1;
            }
            if (!slot.no_store_prefix_cache and slot.model.prefix_cache != null and slot.ring_cps.prompt_end == null) {
                slot.ring_cps.prompt_end = slot.cache.ringCheckpoint(slot.full_prompt.len, xfm_ptr.s) catch |err| blk: {
                    log.warn("[hot-cache] ring checkpoint failed: {s}; the entry restores at its end only\n", .{mlx.settledErrorName(err)});
                    break :blk null;
                };
            }
            if (slot.decode_state.*) |*g| g.clearPoolBeforeDecode();
            slot.cached_tokens.* = hot_matched;
            const pv = slot.prefixSlot();
            prefix_ops.recordKeptRestore(&pv);
            slot.prompt_tokens.* = gen.prompt_tokens + slot.cached_tokens.*;
            slot.state.* = .decoding;
            if (hot_matched == 0) {
                const cold_pos = if (slot.moe_seq_offset.* > 0) slot.moe_seq_offset.* else slot.cache.step;
                _ = restore_dump.dumpRestoreIfEnabled(slot.cache, slot.ssm_entries, xfm_ptr.s, .{
                    .kind = "cold",
                    .pos = cold_pos,
                    .source = "cold",
                });
            }
            return .done;
        }
    };
}

// ============================================================================
// Unit tests (MLX-free logic, run in `test-generate` or `test-host`)
// ============================================================================

const testing = std.testing;

test "shared prefill: a TP fork keeps the state and row snapshot IDs paired" {
    var points = [_]trunk.SSMCheckpoint{
        .{ .pos = 4096, .layers = &.{}, .tp_snap_id = 1, .tp_snap_epoch = 7, .lean = true },
        .{ .pos = 8192, .layers = &.{}, .tp_snap_id = 2, .tp_snap_epoch = 7 },
    };
    var job: prefill_job.PrefillJob = undefined;
    job.ssm_checkpoints = .initBuffer(&points);
    job.ssm_checkpoints.items.len = points.len;
    const src: PrefillSource = .{ .job = &job, .tokens = &.{}, .point = &points[0] };
    var scratch: [1]trunk.SSMCheckpoint = undefined;
    const pair = (try src.checkpoints(testing.allocator, &scratch)).?;
    try testing.expectEqual(@as(usize, 2), pair.len);
    try testing.expect(pair[0].lean and pair[0].tp_snap_id == 1);
    try testing.expect(!pair[1].lean and pair[1].tp_snap_id == 2);
}

test "shared prefill: PrefillSource stamps producer media metadata and skips released points" {
    const a = testing.allocator;
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    var kv = try KVCache.init(a, 0);
    defer kv.deinit();
    var tokens: [8192]u32 = @splat(7);
    var points = [_]trunk.SSMCheckpoint{
        .{ .pos = 2048, .layers = &.{} },
        .{ .pos = 4096, .layers = &.{}, .released = true },
    };
    var job: prefill_job.PrefillJob = undefined;
    job.xfm = &xfm;
    job.ctx = .{ .cache = &kv, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    job.ssm_checkpoints = .initBuffer(&points);
    job.ssm_checkpoints.items.len = points.len;
    try testing.expect(job.canBorrowCheckpoint(&points[0]));
    if (comptime @hasField(@import("../arch/meta.zig").Tag, "qwen4")) {
        try testing.expect(!job.canBorrowCheckpoint(&points[1]));
    }

    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(a, 0, 0);
    defer hc.deinit();
    const chain = [_]prefix_cache_mod.MediaSpan{.{ .start = 100, .key = 0xABCD }};
    const src: PrefillSource = .{
        .job = &job,
        .tokens = &tokens,
        .point = &points[1],
        .limit = 4096,
        .has_tools = true,
        .vision_key = 0xABCD,
        .media_start = 100,
        .media_chain = &chain,
    };
    var scratch: [1]trunk.SSMCheckpoint = undefined;
    try testing.expect(try src.lend(&hc, &scratch));
    defer {
        const entry = hc.entries.pop().?;
        if (entry.ssm_checkpoints.?.ptr == &scratch) scratch[0].deinit(a);
    }
    try testing.expectEqual(@as(usize, 2048), hc.entries.items[0].tokens.len);
    try testing.expect(hc.entries.items[0].has_tools);
    try testing.expectEqual(@as(u64, 0xABCD), hc.entries.items[0].vision_key);
    try testing.expectEqual(@as(?usize, 100), hc.entries.items[0].media_start);
}

test "prefill_driver: prefillComputeNs, interleave kill-switch, and takeOwned" {
    try testing.expectEqual(@as(u64, 700), prefillComputeNs(1000, 300));
    try testing.expectEqual(@as(u64, 1000), prefillComputeNs(1000, null));
    try testing.expectEqual(@as(u64, 0), prefillComputeNs(100, 300));

    const prev_interleave = swapPrefillInterleaveForTest(true);
    defer _ = swapPrefillInterleaveForTest(prev_interleave);
    try testing.expect(prefillInterleaveEnabled());
    _ = swapPrefillInterleaveForTest(false);
    try testing.expect(!prefillInterleaveEnabled());

    var held: ?u32 = 42;
    try testing.expectEqual(@as(?u32, 42), takeOwned(u32, &held));
    try testing.expect(held == null);
}

test "prefill_driver: shouldYieldBeforeFinish skips yield only for resident tiny final spans" {
    // Resident model with tiny final span (e.g. DeepSeek-V4.1 2-token `<｜Assistant｜><think>` backoff):
    // finish immediately instead of stalling behind DecodeShare / unstarted arrivals.
    try testing.expect(!shouldYieldBeforeFinish(true, true, true, 1, true));
    try testing.expect(!shouldYieldBeforeFinish(true, true, true, 2, true));
    try testing.expect(!shouldYieldBeforeFinish(true, true, true, TINY_FINISH_SPAN_MAX, true));

    // Wider final span (e.g. default 30-token snapshot_backoff) keeps yielding beside active decoders.
    try testing.expect(shouldYieldBeforeFinish(true, true, true, TINY_FINISH_SPAN_MAX + 1, true));
    try testing.expect(shouldYieldBeforeFinish(true, true, true, 30, true));

    // SSD-streamed model (e.g. M5 Max 128 GB) keeps yielding even on tiny final spans.
    try testing.expect(shouldYieldBeforeFinish(true, true, true, 2, false));

    // Single-stream (`has_active_decoders = false`), interleave off, or `ran_chunk = false` never yield.
    try testing.expect(!shouldYieldBeforeFinish(true, true, false, 30, false));
    try testing.expect(!shouldYieldBeforeFinish(false, true, true, 30, false));
    try testing.expect(!shouldYieldBeforeFinish(true, false, true, 30, false));
}

test "prefill_driver: PrefillPriorityScan prioritizes prefix_done finishing slots ahead of unstarted arrivals" {
    // Earliest `.prefix_done` slot beats both `unstarted` and mid-chunk `.stepping` slots.
    var scan: PrefillPriorityScan = .{};
    scan.observe(0, 1, false, true, false, false); // stepping
    scan.observe(1, 2, false, false, false, false); // unstarted
    scan.observe(2, 4, false, true, false, true); // prefix_done (later arrival)
    scan.observe(3, 3, false, true, false, true); // prefix_done (earlier arrival)
    try testing.expectEqual(@as(?usize, 3), scan.pick(false));

    // When interleave is OFF (`whole_prefill = true`), the first started slot still runs to completion.
    try testing.expectEqual(@as(?usize, 0), scan.pick(true));

    // Without any `.prefix_done` slot, earliest `unstarted` runs ahead of `.stepping`.
    var scan_unstarted: PrefillPriorityScan = .{};
    scan_unstarted.observe(0, 1, false, true, false, false);
    scan_unstarted.observe(1, 5, false, false, false, false);
    scan_unstarted.observe(2, 2, false, false, false, false);
    try testing.expectEqual(@as(?usize, 2), scan_unstarted.pick(false));

    // Restoring and cancelled still outrank `.prefix_done`.
    var scan_restore = scan;
    scan_restore.observe(4, 10, false, true, true, false);
    try testing.expectEqual(@as(?usize, 4), scan_restore.pick(false));

    var scan_cancel = scan_restore;
    scan_cancel.observe(5, 20, true, false, false, false);
    try testing.expectEqual(@as(?usize, 5), scan_cancel.pick(false));
}

test "prefill_driver: a load without a hot cache forwards only the prompt's last token in its final span" {
    var lm: LoadedModel = .{
        .allocator = testing.allocator,
        .id = "tail-test",
        .path = "/tmp/tail-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
        .ssm_checkpoint_stride = 8192,
    };
    const prompt_len: usize = 37_000;
    const arch_back: usize = 30;
    // The chain `PrefillJob.init` reads: stride -> checkpointing -> backoff -> final span of `backoff + 1` tokens.
    const off_stride = walkCheckpointStride(&lm);
    try testing.expectEqual(@as(u32, 0), off_stride);
    const off_cp = prefill_plan.shouldCheckpointSsmPrefill(off_stride, true, false);
    try testing.expect(!off_cp);
    try testing.expectEqual(@as(usize, 0), prefill_plan.snapshotBackoffOf(off_cp, prompt_len - 1, false, arch_back));

    lm.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        lm.prefix_cache.?.deinit();
        lm.prefix_cache = null;
    }
    const on_stride = walkCheckpointStride(&lm);
    try testing.expectEqual(@as(u32, 8192), on_stride);
    const on_cp = prefill_plan.shouldCheckpointSsmPrefill(on_stride, true, false);
    try testing.expect(on_cp);
    try testing.expectEqual(arch_back, prefill_plan.snapshotBackoffOf(on_cp, prompt_len - 1, false, arch_back));
}

test "prefill_driver: SlotPrefill lifecycle, gauge accounting, and prefillUnitsLeft" {
    const StubMedia = struct {
        steps: usize = 2,
        ended: bool = false,
        pub fn stepsLeft(self: *const @This()) usize {
            return self.steps;
        }
        pub fn end(self: *@This()) void {
            self.ended = true;
        }
    };
    const TestPrefill = SlotPrefillFor(StubMedia);

    const stub_prefix_hooks = prefix_ops.PrefixHooks.forTest(.{});
    const stub_prefill_hooks = PrefillHooks.forTest(.{ .prefix = &stub_prefix_hooks });

    const StubSlot = struct {
        allocator: std.mem.Allocator = testing.allocator,
        model: *LoadedModel,
        cache: KVCache,
        moe_seq_offset: usize = 0,
        ctx: model_handle.ForwardCtx = undefined,
        decode_state: ?Generator = null,
        full_prompt: []const u32 = &.{},
        mrope: slot_mod.MropeSpec = .{},
        deferred_media: ?*u8 = null,
        admission: slot_mod.AdmissionHold = .{},
        vision_embeddings: ?mlx.mlx_array = null,
        ring_cps: prefix_cache_mod.SlotRingCps = .{},
        restored_entry: u64 = 0,
        restored_whole: bool = false,
        restored_disk: ?kv_disk_cache.RestoredRows = null,
        prefill_computed: u32 = 0,
        cached_tokens: u32 = 0,
        prompt_tokens: u32 = 0,
        restore_ns: ?u64 = null,
        prefill_progress: slot_mod.PrefillProgress = .{},
        cancelled: std.atomic.Value(bool) = .init(false),
        detached: std.atomic.Value(bool) = .init(false),
        state: sched_policy.SlotState = .pending_prefill,
        finished: bool = false,
        error_code: ?[]const u8 = null,
        prefix_committed: bool = false,
        state_released: bool = false,
        handover_token: ?u32 = null,
        media_refusal: ?services_mod.MediaRefusal = null,
        memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
        driver: ?*TestPrefill = null,
        tier: ?cache_stats.Source = null,

        fn getDriver(raw: *SlotOpaque) ?*anyopaque {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return s.driver;
        }
        fn setDriver(raw: *SlotOpaque, drv: ?*anyopaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.driver = if (drv) |p| @ptrCast(@alignCast(p)) else null;
        }

        fn setTier(raw: *SlotOpaque, tier: ?cache_stats.Source) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.tier = tier;
        }

        fn prefixView(raw: *SlotOpaque) prefix_ops.PrefixSlot {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return prefix_ops.PrefixSlot.forTest(.{
                .raw = @as(*SlotOpaque, @ptrCast(s)),
                .set_restore_tier = setTier,
                .allocator = s.allocator,
                .model = s.model,
                .cache = &s.cache,
                .decode_state = &s.decode_state,
                .ring_cps = &s.ring_cps,
                .prefill_progress = &s.prefill_progress,
                .restored_disk = &s.restored_disk,
                .restored_entry = &s.restored_entry,
                .restored_whole = &s.restored_whole,
                .cached_tokens = &s.cached_tokens,
                .finished = &s.finished,
                .error_code = &s.error_code,
                .cancelled = &s.cancelled,
                .detached = &s.detached,
                .state = &s.state,
                .prefix_committed = &s.prefix_committed,
                .state_released = &s.state_released,
            });
        }
        fn view(self: *@This()) PrefillSlot {
            return PrefillSlot.forTest(.{
                .raw = @as(*SlotOpaque, @ptrCast(self)),
                .allocator = self.allocator,
                .model = self.model,
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .ctx = &self.ctx,
                .decode_state = &self.decode_state,
                .full_prompt = self.full_prompt,
                .mrope = &self.mrope,
                .admission = &self.admission,
                .vision_embeddings = &self.vision_embeddings,
                .deferred_media = self.deferred_media,
                .ring_cps = &self.ring_cps,
                .restored_entry = &self.restored_entry,
                .restored_whole = &self.restored_whole,
                .restored_disk = &self.restored_disk,
                .prefill_computed = &self.prefill_computed,
                .cached_tokens = &self.cached_tokens,
                .prompt_tokens = &self.prompt_tokens,
                .restore_ns = &self.restore_ns,
                .prefill_progress = &self.prefill_progress,
                .cancelled = &self.cancelled,
                .state = &self.state,
                .handover_token = &self.handover_token,
                .media_refusal = &self.media_refusal,
                .memory_context_refusal = &self.memory_context_refusal,
                .get_driver = getDriver,
                .set_driver = setDriver,
                .prefix_view = prefixView,
            });
        }
    };

    var cfg = model_mod.ModelConfig{ .pinned_prefill_chunk = 100 };
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("stub", "/stub", 1);
    model.config = &cfg;
    defer model.config = null;
    var queue_mu: std.Io.Mutex = .init;
    var inflight_tokens = std.atomic.Value(u64).init(0);
    var inflight_expected = std.atomic.Value(u64).init(0);
    var dummy_sch: u8 = 0;
    const host: PrefillHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &stub_prefill_hooks,
    };
    const prompt: [350]u32 = @splat(1);
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .full_prompt = &prompt,
    };

    const sv0 = slot.view();
    // A declined sidecar must undo even the bookkeeping published before the hook ran.
    {
        var hc = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 1, 0);
        defer hc.deinit();
        try hc.entries.append(testing.allocator, .{
            .tokens = &.{},
            .has_tools = false,
            .snapshot = try slot.cache.ringMark(16),
            .last_used = 1,
            .quant_config = .dense,
            .kv_bytes = 0,
            .checkout = .{ .slot = @intFromPtr(&slot), .kind = .whole },
        });
        hc.setLastRestored(.{ .entry_id = 1, .disk_id = 2, .shared = 16 });
        slot.moe_seq_offset = 16;
        slot.restored_entry = 1;
        slot.restored_whole = true;
        slot.restored_disk = .{ .id = 2, .rows = 16 };
        slot.ring_cps.fork = try slot.cache.ringMark(16);
        defer slot.ring_cps.deinit();
        publishRestoredPrefill(&host, &sv0, 16, .ssd, true);
        try testing.expect(slot.tier == .ssd and slot.cached_tokens == 16);
        discardKvpRestore(&sv0, &hc, true);
        try testing.expectEqual(0, slot.moe_seq_offset);
        try testing.expectEqualDeep(prefix_cache_mod.HotPrefixCache.Restored{}, hc.lastRestored());
        try testing.expect(hc.entries.items[0].checkout == null and slot.ring_cps.fork == null);
        try testing.expect(slot.tier == null and slot.cached_tokens == 0);
        try testing.expect(slot.restored_entry == 0 and !slot.restored_whole and slot.restored_disk == null);
        try testing.expectEqual(0, slot.prefill_progress.processed.load(.acquire));
        try testing.expectEqual(0, slot.prefill_progress.cache.load(.acquire));
    }

    // Unstarted slot is 1 unit; restore phase is 1 unit; plan phase scales by remaining chunks.
    try testing.expectEqual(@as(u32, 1), TestPrefill.unitsLeft(&sv0));
    const sp = try TestPrefill.of(&host, &sv0);
    defer TestPrefill.close(&sv0, &stub_prefill_hooks);
    try testing.expectEqual(@as(u32, 1), TestPrefill.unitsLeft(&sv0));

    sp.state = .plan;
    try testing.expectEqual(@as(u32, 4), TestPrefill.unitsLeft(&sv0));
    sp.hot_matched = 250;
    try testing.expectEqual(@as(u32, 1), TestPrefill.unitsLeft(&sv0));
    sp.hot_matched = 0;

    // Encode phase adds remaining media steps; plan phase adds none even with deferred_media present.
    var dummy_media: u8 = 0;
    slot.deferred_media = &dummy_media;
    const sv1 = slot.view();
    try testing.expectEqual(@as(u32, 4), TestPrefill.unitsLeft(&sv1));
    sp.state = .{ .encode = .{ .steps = 2 } };
    try testing.expectEqual(@as(u32, 6), TestPrefill.unitsLeft(&sv1));

    // Gauge publishing updates scheduler atomics and `close` unwinds them to 0 cleanly.
    sp.observed = true;
    sp.gauge_expected = 0;
    slot.prefill_computed = 128;
    sp.publish(&sv1);
    try testing.expectEqual(@as(u64, 128), inflight_tokens.load(.monotonic));
    TestPrefill.close(&sv1, &stub_prefill_hooks);
    try testing.expect(slot.driver == null);
    try testing.expectEqual(@as(u64, 0), inflight_tokens.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), inflight_expected.load(.monotonic));

    // `admit` invokes `bind_mrope` only after `admit_static_ledger` succeeds, mutates `*slot.mrope`, and propagates OOM.
    const AdmitState = struct {
        var ledger_fail: bool = false;
        var bind_oom: bool = false;
        var bind_calls: usize = 0;
        const pos = [_]i32{ 0, 1, 2 };

        fn admitLedger(_: *SchedOpaque, _: *SlotOpaque) anyerror!void {
            if (ledger_fail) return error.PrefillDoesNotFit;
        }
        fn bindMrope(raw: *SlotOpaque) anyerror!void {
            bind_calls += 1;
            if (bind_oom) return error.OutOfMemory;
            const s: *StubSlot = @ptrCast(@alignCast(raw));
            if (s.mrope.pos == null) s.mrope = .{ .pos = &pos, .total = 1, .delta = 7 };
        }
    };
    const admit_hooks = PrefillHooks.forTest(.{
        .prefix = &stub_prefix_hooks,
        .admit_static_ledger = AdmitState.admitLedger,
        .bind_mrope = AdmitState.bindMrope,
    });
    const admit_host: PrefillHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &admit_hooks,
    };
    const sv2 = slot.view();
    const sp2 = try TestPrefill.of(&admit_host, &sv2);
    defer TestPrefill.close(&sv2, &admit_hooks);

    AdmitState.ledger_fail = true;
    AdmitState.bind_oom = false;
    AdmitState.bind_calls = 0;
    try expectError(error.PrefillDoesNotFit, sp2.admit(&admit_host, &sv2));
    try testing.expectEqual(@as(usize, 0), AdmitState.bind_calls);
    try testing.expect(sv2.mrope.pos == null);

    AdmitState.ledger_fail = false;
    AdmitState.bind_oom = true;
    try expectError(error.OutOfMemory, sp2.admit(&admit_host, &sv2));
    try testing.expectEqual(@as(usize, 1), AdmitState.bind_calls);

    AdmitState.bind_oom = false;
    try sp2.admit(&admit_host, &sv2);
    try testing.expectEqual(@as(usize, 2), AdmitState.bind_calls);
    try testing.expectEqual(@as(usize, 1), sv2.mrope.total);
    try testing.expectEqual(@as(i32, 7), sv2.mrope.delta);
    try testing.expectEqual(&AdmitState.pos, sv2.mrope.pos.?);
}

test "prefill_driver: encode writes MediaEncode by value via begin_media_encode and cleans up on errors" {
    const State = struct {
        var begin_err: ?anyerror = null;
        var finish_err: ?anyerror = null;
        var end_calls: usize = 0;
        var step_calls: usize = 0;
        var seen_tag: u64 = 0;

        fn reset(b_err: ?anyerror, f_err: ?anyerror) void {
            begin_err = b_err;
            finish_err = f_err;
            end_calls = 0;
            step_calls = 0;
            seen_tag = 0;
        }
    };
    const StubMedia = struct {
        const TAG: u64 = 0x5a5a_a5a5_1234_5678;
        tag: u64,

        pub fn stepsLeft(_: *const @This()) usize {
            return 1;
        }
        pub fn step(self: *@This()) enum { more, done } {
            State.step_calls += 1;
            State.seen_tag = self.tag;
            return .done;
        }
        pub fn finish(_: *@This(), _: *?services_mod.MediaRefusal) anyerror!struct { embeddings: ?mlx.mlx_array, skipped_rows: usize } {
            if (State.finish_err) |e| return e;
            return .{ .embeddings = null, .skipped_rows = 3 };
        }
        pub fn end(_: *@This()) void {
            State.end_calls += 1;
        }
    };
    const TestPrefill = SlotPrefillFor(StubMedia);

    const hooks_impl = struct {
        fn beginMedia(raw_media: *anyopaque, _: *SchedOpaque, _: *LoadedModel, _: *anyopaque, _: usize, _: *const std.atomic.Value(bool)) anyerror!void {
            if (State.begin_err) |e| return e;
            const m: *StubMedia = @ptrCast(@alignCast(raw_media));
            m.* = .{ .tag = StubMedia.TAG };
        }
    };
    const stub_prefix_hooks = prefix_ops.PrefixHooks.forTest(.{});
    const stub_prefill_hooks = PrefillHooks.forTest(.{
        .prefix = &stub_prefix_hooks,
        .begin_media_encode = hooks_impl.beginMedia,
    });

    const StubSlot = struct {
        allocator: std.mem.Allocator = testing.allocator,
        model: *LoadedModel,
        cache: KVCache,
        moe_seq_offset: usize = 0,
        ctx: model_handle.ForwardCtx = undefined,
        decode_state: ?Generator = null,
        mrope: slot_mod.MropeSpec = .{},
        admission: slot_mod.AdmissionHold = .{},
        vision_embeddings: ?mlx.mlx_array = null,
        ring_cps: prefix_cache_mod.SlotRingCps = .{},
        restored_entry: u64 = 0,
        restored_whole: bool = false,
        restored_disk: ?kv_disk_cache.RestoredRows = null,
        prefill_computed: u32 = 0,
        cached_tokens: u32 = 0,
        prompt_tokens: u32 = 0,
        restore_ns: ?u64 = null,
        prefill_progress: slot_mod.PrefillProgress = .{},
        cancelled: std.atomic.Value(bool) = .init(false),
        state: sched_policy.SlotState = .pending_prefill,
        handover_token: ?u32 = null,
        media_refusal: ?services_mod.MediaRefusal = null,
        memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
        driver: ?*TestPrefill = null,

        fn getDriver(raw: *SlotOpaque) ?*anyopaque {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return s.driver;
        }
        fn setDriver(raw: *SlotOpaque, drv: ?*anyopaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.driver = if (drv) |p| @ptrCast(@alignCast(p)) else null;
        }
        fn prefixView(_: *SlotOpaque) prefix_ops.PrefixSlot {
            unreachable;
        }
        fn view(self: *@This()) PrefillSlot {
            return PrefillSlot.forTest(.{
                .raw = @as(*SlotOpaque, @ptrCast(self)),
                .allocator = self.allocator,
                .model = self.model,
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .ctx = &self.ctx,
                .decode_state = &self.decode_state,
                .mrope = &self.mrope,
                .admission = &self.admission,
                .vision_embeddings = &self.vision_embeddings,
                .ring_cps = &self.ring_cps,
                .restored_entry = &self.restored_entry,
                .restored_whole = &self.restored_whole,
                .restored_disk = &self.restored_disk,
                .prefill_computed = &self.prefill_computed,
                .cached_tokens = &self.cached_tokens,
                .prompt_tokens = &self.prompt_tokens,
                .restore_ns = &self.restore_ns,
                .prefill_progress = &self.prefill_progress,
                .cancelled = &self.cancelled,
                .state = &self.state,
                .handover_token = &self.handover_token,
                .media_refusal = &self.media_refusal,
                .memory_context_refusal = &self.memory_context_refusal,
                .get_driver = getDriver,
                .set_driver = setDriver,
                .prefix_view = prefixView,
            });
        }
    };

    var cfg = model_mod.ModelConfig{};
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 1, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("stub", "/stub", 1);
    model.config = &cfg;
    defer model.config = null;

    var queue_mu: std.Io.Mutex = .init;
    var inflight_tokens = std.atomic.Value(u64).init(0);
    var inflight_expected = std.atomic.Value(u64).init(0);
    var dummy_sch: u8 = 0;
    var dummy_media: u8 = 0;
    const host: PrefillHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &stub_prefill_hooks,
    };
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    };
    const sv = slot.view();
    const sp = try TestPrefill.of(&host, &sv);
    defer TestPrefill.close(&sv, &stub_prefill_hooks);

    // 1. begin_media_encode error: sp.state remains `.encode = null` and end() is not called.
    State.reset(error.MediaRefused, null);
    sp.state = .{ .encode = null };
    try expectError(error.MediaRefused, sp.encode(&host, &sv, &dummy_media));
    try testing.expect(sp.state == .encode and sp.state.encode == null);
    try testing.expectEqual(@as(usize, 0), State.end_calls);

    // 2. finish() error: sp.state.encode must be ended and cleared cleanly by encode() itself.
    State.reset(null, error.MediaRefused);
    try expectError(error.MediaRefused, sp.encode(&host, &sv, &dummy_media));
    try testing.expectEqual(StubMedia.TAG, State.seen_tag);
    try testing.expectEqual(@as(usize, 1), State.step_calls);
    try testing.expectEqual(@as(usize, 1), State.end_calls);
    try testing.expect(sp.state == .encode and sp.state.encode == null);

    // 3. Success path: ends media, updates vision_skipped, advances sp.state to .plan.
    State.reset(null, null);
    try testing.expectEqual(PrefillStep.more, try sp.encode(&host, &sv, &dummy_media));
    try testing.expectEqual(StubMedia.TAG, State.seen_tag);
    try testing.expectEqual(@as(usize, 1), State.step_calls);
    try testing.expectEqual(@as(usize, 1), State.end_calls);
    try testing.expectEqual(@as(usize, 3), sp.vision_skipped);
    try testing.expectEqual(Phase.plan, sp.phase());
}

test "prefill_driver: early cancel aborts restore, encode, and plan but lets chunks salvage" {
    for ([_]Phase{ .restore, .encode, .plan }) |ph| {
        try testing.expect(shouldAbortEarlyOnCancel(ph, true));
        try testing.expect(!shouldAbortEarlyOnCancel(ph, false));
    }
    try testing.expect(!shouldAbortEarlyOnCancel(.chunks, true));
    try testing.expect(!shouldAbortEarlyOnCancel(.chunks, false));
}

test "prefill_driver: starvation_trace bound lets aged started prefill beat fresh arrivals (proof/sched-batch/SchedProgress.lean)" {
    // Below bound: fresh unstarted arrival beats started prefill.
    var under: PrefillPriorityScan = .{};
    under.observeWithPassed(0, 1, false, true, false, false, sched_policy.MAX_FRESH_PREFILL_PASSES - 1);
    under.observeWithPassed(1, 2, false, false, false, false, 0);
    try testing.expectEqual(@as(?usize, 1), under.pick(false));

    // At bound: aged started prefill beats fresh arrival so continuous fresh 1-token arrivals cannot starve it.
    var aged: PrefillPriorityScan = .{};
    aged.observeWithPassed(0, 1, false, true, false, false, sched_policy.MAX_FRESH_PREFILL_PASSES);
    aged.observeWithPassed(1, 2, false, false, false, false, 0);
    try testing.expectEqual(@as(?usize, 0), aged.pick(false));

    // Among multiple starved started prefills, highest passed wins (earliest request_id breaks ties).
    aged.observeWithPassed(2, 0, false, true, false, false, sched_policy.MAX_FRESH_PREFILL_PASSES);
    try testing.expectEqual(@as(?usize, 2), aged.pick(false));
    aged.observeWithPassed(3, 9, false, true, false, false, sched_policy.MAX_FRESH_PREFILL_PASSES + 1);
    try testing.expectEqual(@as(?usize, 3), aged.pick(false));

    // Without any unstarted arrival, started-vs-started still defers to `sched_policy.pickPrefill` (returns null).
    var started_only: PrefillPriorityScan = .{};
    started_only.observeWithPassed(0, 1, false, true, false, false, sched_policy.MAX_FRESH_PREFILL_PASSES + 5);
    try testing.expectEqual(@as(?usize, null), started_only.pick(false));

    // Finishing (`.prefix_done`), restoring, and cancelled still outrank `starved_started`.
    aged.observeWithPassed(4, 10, false, true, false, true, 0);
    try testing.expectEqual(@as(?usize, 4), aged.pick(false));
    aged.observeWithPassed(5, 11, false, true, true, false, 0);
    try testing.expectEqual(@as(?usize, 5), aged.pick(false));
    aged.observeWithPassed(6, 12, true, false, false, false, 0);
    try testing.expectEqual(@as(?usize, 6), aged.pick(false));
}

test "prefill_driver: mid-encode cancel and begin_media_encode error release Line.vision_attach immediately without underflow" {
    const ledger = @import("../billing/ledger.zig");

    const attach: u64 = 512 << 20;
    const state_bytes: u64 = 256 << 20;
    const weights: u64 = 1 << 30;
    const budget: u64 = 4 << 30;

    const StubMedia = struct {
        ledger_ptr: ?*ledger.Ledger = null,
        attached: bool = false,

        pub fn stepsLeft(_: *const @This()) usize {
            return 1;
        }
        pub fn step(_: *@This()) enum { more, done } {
            return .more;
        }
        pub fn finish(_: *@This(), _: *?services_mod.MediaRefusal) anyerror!struct { embeddings: ?mlx.mlx_array, skipped_rows: usize } {
            return .{ .embeddings = null, .skipped_rows = 0 };
        }
        pub fn end(self: *@This()) void {
            if (!self.attached) return;
            self.attached = false;
            if (self.ledger_ptr) |l| {
                l.releaseVisionAttach();
                l.publish();
            }
        }
    };
    const TestPrefill = SlotPrefillFor(StubMedia);

    const State = struct {
        var fail_begin: bool = false;
        fn beginMedia(raw_media: *anyopaque, _: *SchedOpaque, model: *LoadedModel, _: *anyopaque, _: usize, _: *const std.atomic.Value(bool)) anyerror!void {
            if (fail_begin) return error.MediaRefused;
            const m: *StubMedia = @ptrCast(@alignCast(raw_media));
            const l = model.config.?.static_ledger.?;
            var why: ledger.Refusal = undefined;
            try l.acquireVisionAttach(attach, &why);
            m.* = .{ .ledger_ptr = l, .attached = true };
        }
    };

    const StubSlot = struct {
        allocator: std.mem.Allocator = testing.allocator,
        model: *LoadedModel,
        cache: KVCache,
        moe_seq_offset: usize = 0,
        ctx: model_handle.ForwardCtx = undefined,
        decode_state: ?Generator = null,
        mrope: slot_mod.MropeSpec = .{},
        admission: slot_mod.AdmissionHold = .{},
        vision_embeddings: ?mlx.mlx_array = null,
        deferred_media: ?*u8 = null,
        ring_cps: prefix_cache_mod.SlotRingCps = .{},
        restored_entry: u64 = 0,
        restored_whole: bool = false,
        restored_disk: ?kv_disk_cache.RestoredRows = null,
        prefill_computed: u32 = 0,
        cached_tokens: u32 = 0,
        prompt_tokens: u32 = 0,
        restore_ns: ?u64 = null,
        prefill_progress: slot_mod.PrefillProgress = .{},
        cancelled: std.atomic.Value(bool) = .init(false),
        state: sched_policy.SlotState = .pending_prefill,
        handover_token: ?u32 = null,
        media_refusal: ?services_mod.MediaRefusal = null,
        memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
        driver: ?*TestPrefill = null,
        ledger_hold: ?ledger.Reservation = null,

        fn getDriver(raw: *SlotOpaque) ?*anyopaque {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return s.driver;
        }
        fn setDriver(raw: *SlotOpaque, drv: ?*anyopaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.driver = if (drv) |p| @ptrCast(@alignCast(p)) else null;
        }
        fn releaseVisionAttach(raw: *SlotOpaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            const r = &(s.ledger_hold orelse return);
            if (r.vision_attach == 0) return;
            r.vision_attach = 0;
            const cfg = s.model.config orelse return;
            const l = cfg.static_ledger orelse return;
            l.releaseVisionAttach();
            l.publish();
        }
        fn simulateRequestEnded(self: *@This()) void {
            const cfg = self.model.config orelse return;
            const l = cfg.static_ledger orelse return;
            const r = self.ledger_hold orelse return;
            self.ledger_hold = null;
            l.replaceLine(&.{ .{ .state, r.state() }, .{ .media, r.media } }, .parked, 0);
            if (r.vision_attach > 0) l.releaseVisionAttach();
            l.publish();
        }
        fn prefixView(_: *SlotOpaque) prefix_ops.PrefixSlot {
            unreachable;
        }
        fn view(self: *@This()) PrefillSlot {
            return PrefillSlot.forTest(.{
                .raw = @as(*SlotOpaque, @ptrCast(self)),
                .allocator = self.allocator,
                .model = self.model,
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .ctx = &self.ctx,
                .decode_state = &self.decode_state,
                .mrope = &self.mrope,
                .admission = &self.admission,
                .vision_embeddings = &self.vision_embeddings,
                .deferred_media = self.deferred_media,
                .ring_cps = &self.ring_cps,
                .restored_entry = &self.restored_entry,
                .restored_whole = &self.restored_whole,
                .restored_disk = &self.restored_disk,
                .prefill_computed = &self.prefill_computed,
                .cached_tokens = &self.cached_tokens,
                .prompt_tokens = &self.prompt_tokens,
                .restore_ns = &self.restore_ns,
                .prefill_progress = &self.prefill_progress,
                .cancelled = &self.cancelled,
                .state = &self.state,
                .handover_token = &self.handover_token,
                .media_refusal = &self.media_refusal,
                .memory_context_refusal = &self.memory_context_refusal,
                .get_driver = getDriver,
                .set_driver = setDriver,
                .release_vision_attach = releaseVisionAttach,
                .prefix_view = prefixView,
            });
        }
    };

    var l: ledger.Ledger = .{};
    defer l.letGo();
    l.setBudget(budget);
    try l.reserve(.weights, weights, null);

    var cfg = model_mod.ModelConfig{ .static_ledger = &l };
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 1, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("stub", "/stub", 1);
    model.config = &cfg;
    defer model.config = null;

    var queue_mu: std.Io.Mutex = .init;
    var inflight_tokens = std.atomic.Value(u64).init(0);
    var inflight_expected = std.atomic.Value(u64).init(0);
    var dummy_sch: u8 = 0;
    var dummy_media: u8 = 0;
    const stub_prefix_hooks = prefix_ops.PrefixHooks.forTest(.{});
    const stub_prefill_hooks = PrefillHooks.forTest(.{
        .prefix = &stub_prefix_hooks,
        .begin_media_encode = State.beginMedia,
    });
    const host: PrefillHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &stub_prefill_hooks,
    };

    // Case 1: mid-encode cancel after admit (holder #1) + attachTower (holder #2).
    {
        State.fail_begin = false;
        var slot = StubSlot{
            .model = model,
            .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
            .deferred_media = &dummy_media,
        };
        var why: ledger.Refusal = undefined;
        const r: ledger.Reservation = .{ .reach = state_bytes, .vision_attach = attach };
        try r.take(&l, &why);
        slot.ledger_hold = r;
        try testing.expectEqual(@as(u32, 1), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(attach, l.of(.vision_attach));

        const sv = slot.view();
        const sp = try TestPrefill.of(&host, &sv);
        sp.state = .{ .encode = null };
        try testing.expectEqual(PrefillStep.more, try sp.phases(&host, &sv));
        try testing.expect(sp.state == .encode and sp.state.encode != null);
        try testing.expectEqual(@as(u32, 2), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(attach, l.of(.vision_attach));

        // Client disconnects mid-encode -> `phases()` aborts early with `error.Cancelled`.
        slot.cancelled.store(true, .release);
        try expectError(error.Cancelled, sp.phases(&host, &sv));
        try testing.expectEqual(@as(u32, 2), l.mut.vision_attach_holders.load(.monotonic));

        // `SlotPrefill.close()` must drop holders 2 -> 0 and clear `Line.vision_attach` immediately, before `requestEnded`.
        TestPrefill.close(&sv, &stub_prefill_hooks);
        try testing.expectEqual(@as(u32, 0), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), l.of(.vision_attach));
        try testing.expectEqual(@as(u64, 0), slot.ledger_hold.?.vision_attach);
        try testing.expectEqual(weights + state_bytes, l.committed());

        // Subsequent `requestEnded` releases `.state` with zero `release_underflows`.
        slot.simulateRequestEnded();
        try testing.expectEqual(@as(u64, 0), l.releaseUnderflows());
        try testing.expectEqual(@as(u32, 0), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), l.of(.vision_attach));
        try testing.expectEqual(@as(u64, 0), l.of(.state));
        try testing.expectEqual(weights, l.committed());
    }

    // Case 2: `begin_media_encode` error releases the slot's `Line.vision_attach` hold immediately.
    {
        State.fail_begin = true;
        var slot = StubSlot{
            .model = model,
            .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
            .deferred_media = &dummy_media,
        };
        var why: ledger.Refusal = undefined;
        const r: ledger.Reservation = .{ .reach = state_bytes, .vision_attach = attach };
        try r.take(&l, &why);
        slot.ledger_hold = r;
        try testing.expectEqual(@as(u32, 1), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(attach, l.of(.vision_attach));

        const sv = slot.view();
        const sp = try TestPrefill.of(&host, &sv);
        sp.state = .{ .encode = null };
        try expectError(error.MediaRefused, sp.encode(&host, &sv, &dummy_media));
        try testing.expect(sp.state == .encode and sp.state.encode == null);
        try testing.expectEqual(@as(u32, 0), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), l.of(.vision_attach));
        try testing.expectEqual(@as(u64, 0), slot.ledger_hold.?.vision_attach);

        TestPrefill.close(&sv, &stub_prefill_hooks);
        slot.simulateRequestEnded();
        try testing.expectEqual(@as(u64, 0), l.releaseUnderflows());
        try testing.expectEqual(@as(u32, 0), l.mut.vision_attach_holders.load(.monotonic));
        try testing.expectEqual(@as(u64, 0), l.of(.vision_attach));
        try testing.expectEqual(weights, l.committed());
    }
}

test "prefill_driver: hooks and slot callbacks have zero production defaults" {
    comptime {
        if (SlotOpaque == SchedOpaque) @compileError("SlotOpaque and SchedOpaque must be distinct types");
        const h_info = @typeInfo(PrefillHooks).@"struct";
        for (h_info.field_names, h_info.field_types, h_info.field_attrs) |fname, FType, fattrs| {
            if (fattrs.defaultValue(FType) != null) {
                @compileError("PrefillHooks." ++ fname ++ " must not have a production default");
            }
        }
        const s_info = @typeInfo(PrefillSlot).@"struct";
        for (s_info.field_names, s_info.field_types, s_info.field_attrs) |fname, FType, fattrs| {
            if (@typeInfo(FType) == .pointer and @typeInfo(@typeInfo(FType).pointer.child) == .@"fn") {
                if (fattrs.defaultValue(FType) != null) {
                    @compileError("PrefillSlot." ++ fname ++ " callback must not have a production default");
                }
            }
        }
    }
}

test "prefill_driver: parseAdaptiveInterleaveEnv is strictly opt-in" {
    try testing.expect(!parseAdaptiveInterleaveEnv(null));
    try testing.expect(!parseAdaptiveInterleaveEnv(""));
    try testing.expect(!parseAdaptiveInterleaveEnv("   \t\n"));
    try testing.expect(!parseAdaptiveInterleaveEnv("0"));
    try testing.expect(!parseAdaptiveInterleaveEnv(" 0 "));
    try testing.expect(!parseAdaptiveInterleaveEnv("false"));
    try testing.expect(!parseAdaptiveInterleaveEnv("FALSE"));
    try testing.expect(!parseAdaptiveInterleaveEnv("off"));
    try testing.expect(!parseAdaptiveInterleaveEnv("no"));
    try testing.expect(!parseAdaptiveInterleaveEnv("2"));
    try testing.expect(!parseAdaptiveInterleaveEnv("enabled"));

    try testing.expect(parseAdaptiveInterleaveEnv("1"));
    try testing.expect(parseAdaptiveInterleaveEnv(" 1 "));
    try testing.expect(parseAdaptiveInterleaveEnv("true"));
    try testing.expect(parseAdaptiveInterleaveEnv("TRUE"));
    try testing.expect(parseAdaptiveInterleaveEnv("True"));
    try testing.expect(parseAdaptiveInterleaveEnv("yes"));
    try testing.expect(parseAdaptiveInterleaveEnv("YES"));
    try testing.expect(parseAdaptiveInterleaveEnv("on"));
    try testing.expect(parseAdaptiveInterleaveEnv(" ON\n"));
}

test "prefill_driver: adaptiveInterleaveCap and interleaveCapFloor scale by active decoders and clamp to base_cap" {
    try testing.expectEqual(@as(usize, 2048), adaptiveInterleaveCap(2048, 0));
    try testing.expectEqual(@as(usize, 2048), adaptiveInterleaveCap(2048, 1));
    try testing.expectEqual(@as(usize, 512), adaptiveInterleaveCap(2048, 2));
    try testing.expectEqual(@as(usize, 512), adaptiveInterleaveCap(2048, 4));
    try testing.expectEqual(@as(usize, 256), adaptiveInterleaveCap(2048, 5));
    try testing.expectEqual(@as(usize, 256), adaptiveInterleaveCap(2048, 8));
    try testing.expectEqual(@as(usize, 128), adaptiveInterleaveCap(2048, 9));
    try testing.expectEqual(@as(usize, 128), adaptiveInterleaveCap(2048, 16));

    // Narrow base_cap is never widened.
    try testing.expectEqual(@as(usize, 512), adaptiveInterleaveCap(512, 1));
    try testing.expectEqual(@as(usize, 512), adaptiveInterleaveCap(512, 4));
    try testing.expectEqual(@as(usize, 256), adaptiveInterleaveCap(512, 5));
    try testing.expectEqual(@as(usize, 128), adaptiveInterleaveCap(512, 9));
    try testing.expectEqual(@as(usize, 256), adaptiveInterleaveCap(256, 4));
    try testing.expectEqual(@as(usize, 128), adaptiveInterleaveCap(256, 12));
    try testing.expectEqual(@as(usize, 64), adaptiveInterleaveCap(64, 16));
    try testing.expectEqual(@as(usize, 0), adaptiveInterleaveCap(0, 16));

    // `interleaveCapFloor` reports the narrowest future cap for CED `ahead_min_rows` safety.
    try testing.expectEqual(@as(usize, 0), interleaveCapFloor(0, true, false));
    try testing.expectEqual(@as(usize, 0), interleaveCapFloor(0, true, true));
    try testing.expectEqual(@as(usize, 0), interleaveCapFloor(2048, false, false));
    try testing.expectEqual(@as(usize, 0), interleaveCapFloor(2048, false, true));
    try testing.expectEqual(@as(usize, 2048), interleaveCapFloor(2048, true, false));
    try testing.expectEqual(@as(usize, 128), interleaveCapFloor(2048, true, true));
    try testing.expectEqual(@as(usize, 128), interleaveCapFloor(512, true, true));
    try testing.expectEqual(@as(usize, 64), interleaveCapFloor(64, true, true));
}

test "prefill_driver: interleaveCap enforces single lock, adaptive toggle, decoder tiers, and base_cap clamping" {
    const prev_interleave = swapPrefillInterleaveForTest(true);
    defer _ = swapPrefillInterleaveForTest(prev_interleave);
    const prev_adaptive = swapAdaptiveInterleaveForTest(false);
    defer _ = swapAdaptiveInterleaveForTest(prev_adaptive);

    const Probe = struct {
        decoders: u32 = 0,
        has_calls: usize = 0,
        count_calls: usize = 0,

        fn resetCalls(self: *@This()) void {
            self.has_calls = 0;
            self.count_calls = 0;
        }
        fn hasActive(raw: *SchedOpaque) bool {
            const p: *@This() = @ptrCast(@alignCast(raw));
            p.has_calls += 1;
            return p.decoders > 0;
        }
        fn activeCount(raw: *SchedOpaque) u32 {
            const p: *@This() = @ptrCast(@alignCast(raw));
            p.count_calls += 1;
            return p.decoders;
        }
    };

    var probe: Probe = .{};
    const hooks = PrefillHooks.forTest(.{
        .has_active_decoders = Probe.hasActive,
        .active_decoders = Probe.activeCount,
    });
    var queue_mu: std.Io.Mutex = .init;
    var inflight_tokens = std.atomic.Value(u64).init(0);
    var inflight_expected = std.atomic.Value(u64).init(0);
    const host: PrefillHost = .{
        .raw = @ptrCast(&probe),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &hooks,
    };

    var cfg = model_mod.ModelConfig{ .interleave_prefill_chunk = 2048 };
    var model: LoadedModel = .{
        .allocator = testing.allocator,
        .id = "interleave-cap-test",
        .path = "/tmp/interleave-cap-test",
        .bytes_on_disk = null,
        .arch_hint = .{},
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = .init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    var cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    var moe_seq_offset: usize = 0;
    var ctx: model_handle.ForwardCtx = undefined;
    var decode_state: ?Generator = null;
    var mrope: slot_mod.MropeSpec = .{};
    var admission: slot_mod.AdmissionHold = .{};
    var vision_embeddings: ?mlx.mlx_array = null;
    var ring_cps: prefix_cache_mod.SlotRingCps = .{};
    var restored_entry: u64 = 0;
    var restored_whole = false;
    var restored_disk: ?kv_disk_cache.RestoredRows = null;
    var prefill_computed: u32 = 0;
    var cached_tokens: u32 = 0;
    var prompt_tokens: u32 = 0;
    var restore_ns: ?u64 = null;
    var prefill_progress: slot_mod.PrefillProgress = .{};
    var cancelled = std.atomic.Value(bool).init(false);
    var state: sched_policy.SlotState = .pending_prefill;
    var handover_token: ?u32 = null;
    var media_refusal: ?services_mod.MediaRefusal = null;
    var memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null;
    var dummy_slot: u8 = 0;
    const prefixView = struct {
        fn call(_: *SlotOpaque) prefix_ops.PrefixSlot {
            unreachable;
        }
    }.call;
    const slot = PrefillSlot.forTest(.{
        .raw = @as(*SlotOpaque, @ptrCast(&dummy_slot)),
        .allocator = testing.allocator,
        .model = &model,
        .cache = &cache,
        .moe_seq_offset = &moe_seq_offset,
        .ctx = &ctx,
        .decode_state = &decode_state,
        .mrope = &mrope,
        .admission = &admission,
        .vision_embeddings = &vision_embeddings,
        .ring_cps = &ring_cps,
        .restored_entry = &restored_entry,
        .restored_whole = &restored_whole,
        .restored_disk = &restored_disk,
        .prefill_computed = &prefill_computed,
        .cached_tokens = &cached_tokens,
        .prompt_tokens = &prompt_tokens,
        .restore_ns = &restore_ns,
        .prefill_progress = &prefill_progress,
        .cancelled = &cancelled,
        .state = &state,
        .handover_token = &handover_token,
        .media_refusal = &media_refusal,
        .memory_context_refusal = &memory_context_refusal,
        .prefix_view = prefixView,
    });

    // 1. Null config, zero interleave_prefill_chunk, or interleave kill-switch off return 0 with zero hook calls.
    model.config = null;
    probe.decoders = 4;
    probe.resetCalls();
    try testing.expectEqual(@as(usize, 0), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 0), probe.has_calls);
    try testing.expectEqual(@as(usize, 0), probe.count_calls);

    model.config = &cfg;
    cfg.interleave_prefill_chunk = 0;
    try testing.expectEqual(@as(usize, 0), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 0), probe.has_calls);
    try testing.expectEqual(@as(usize, 0), probe.count_calls);

    cfg.interleave_prefill_chunk = 2048;
    _ = swapPrefillInterleaveForTest(false);
    try testing.expectEqual(@as(usize, 0), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 0), probe.has_calls);
    try testing.expectEqual(@as(usize, 0), probe.count_calls);
    _ = swapPrefillInterleaveForTest(true);

    // 2. Adaptive OFF (default): calls only `has_active_decoders` once, returning 0 or base_cap.
    _ = swapAdaptiveInterleaveForTest(false);
    try testing.expect(!adaptiveInterleaveEnabled());
    probe.decoders = 0;
    probe.resetCalls();
    try testing.expectEqual(@as(usize, 0), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 1), probe.has_calls);
    try testing.expectEqual(@as(usize, 0), probe.count_calls);

    for ([_]u32{ 1, 2, 4, 5, 8, 9, 16 }) |n| {
        probe.decoders = n;
        probe.resetCalls();
        try testing.expectEqual(@as(usize, 2048), interleaveCap(&host, &slot));
        try testing.expectEqual(@as(usize, 1), probe.has_calls);
        try testing.expectEqual(@as(usize, 0), probe.count_calls);
    }

    // 3. Adaptive ON: calls only `active_decoders` once (single queue_mu lock, zero `has_active_decoders` calls).
    _ = swapAdaptiveInterleaveForTest(true);
    try testing.expect(adaptiveInterleaveEnabled());
    const expected_2048 = [_]struct { n: u32, cap: usize }{
        .{ .n = 0, .cap = 0 },
        .{ .n = 1, .cap = 2048 },
        .{ .n = 2, .cap = 512 },
        .{ .n = 4, .cap = 512 },
        .{ .n = 5, .cap = 256 },
        .{ .n = 8, .cap = 256 },
        .{ .n = 9, .cap = 128 },
        .{ .n = 16, .cap = 128 },
    };
    for (expected_2048) |tc| {
        probe.decoders = tc.n;
        probe.resetCalls();
        try testing.expectEqual(tc.cap, interleaveCap(&host, &slot));
        try testing.expectEqual(@as(usize, 0), probe.has_calls);
        try testing.expectEqual(@as(usize, 1), probe.count_calls);
    }

    // 4. Adaptive ON respects narrow `base_cap` clamping (never widens past `interleave_prefill_chunk`).
    cfg.interleave_prefill_chunk = 256;
    probe.decoders = 4;
    probe.resetCalls();
    try testing.expectEqual(@as(usize, 256), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 0), probe.has_calls);
    try testing.expectEqual(@as(usize, 1), probe.count_calls);

    probe.decoders = 9;
    probe.resetCalls();
    try testing.expectEqual(@as(usize, 128), interleaveCap(&host, &slot));
    try testing.expectEqual(@as(usize, 0), probe.has_calls);
    try testing.expectEqual(@as(usize, 1), probe.count_calls);
}

test "issue #1656: no_store_prefix_cache suppresses RAM checkout identity and checkpoint stride" {
    var model: LoadedModel = undefined;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();
    model.ssm_checkpoint_stride = 4096;

    var dummy: u8 = 0;
    var kv: KVCache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    var moe_off: usize = 0;
    var ctx: model_handle.ForwardCtx = undefined;
    var gen: ?Generator = null;
    var mrope: slot_mod.MropeSpec = .{};
    var adm: slot_mod.AdmissionHold = .{};
    var ve: ?mlx.mlx_array = null;
    var ring: prefix_cache_mod.SlotRingCps = .{};
    var re: u64 = 0;
    var rw: bool = false;
    var rd: ?kv_disk_cache.RestoredRows = null;
    var pc: u32 = 0;
    var ct: u32 = 0;
    var pt: u32 = 0;
    var rns: ?u64 = null;
    var prog: slot_mod.PrefillProgress = .{};
    var cancelled: std.atomic.Value(bool) = .init(false);
    var st: sched_policy.SlotState = .pending_prefill;
    var ho: ?u32 = null;
    var mref: ?services_mod.MediaRefusal = null;
    var memref: ?model_registry_mod.MemoryContextRefusal = null;
    const prefixView = struct {
        fn call(_: *SlotOpaque) prefix_ops.PrefixSlot {
            unreachable;
        }
    }.call;

    var slot = PrefillSlot.forTest(.{
        .raw = @as(*SlotOpaque, @ptrCast(&dummy)),
        .allocator = testing.allocator,
        .model = &model,
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .ctx = &ctx,
        .decode_state = &gen,
        .mrope = &mrope,
        .admission = &adm,
        .vision_embeddings = &ve,
        .ring_cps = &ring,
        .restored_entry = &re,
        .restored_whole = &rw,
        .restored_disk = &rd,
        .prefill_computed = &pc,
        .cached_tokens = &ct,
        .prompt_tokens = &pt,
        .restore_ns = &rns,
        .prefill_progress = &prog,
        .cancelled = &cancelled,
        .state = &st,
        .handover_token = &ho,
        .media_refusal = &mref,
        .memory_context_refusal = &memref,
        .prefix_view = prefixView,
    });
    try testing.expectEqual(@as(?usize, @intFromPtr(&dummy)), restoreCheckoutSlotId(&slot));
    try testing.expectEqual(@as(u32, 4096), effectiveCheckpointStride(&slot));

    slot.no_store_prefix_cache = true;
    try testing.expectEqual(@as(?usize, null), restoreCheckoutSlotId(&slot));
    try testing.expectEqual(@as(u32, 0), effectiveCheckpointStride(&slot));
}

test "prefill_driver: failed PrefillJob.init in plan leaves sp.state at .plan so reset does not deinit garbage" {
    const StubMedia = struct {
        pub fn step(_: *@This()) enum { more, done } {
            return .done;
        }
        pub fn finish(_: *@This(), _: *?services_mod.MediaRefusal) anyerror!struct { embeddings: ?mlx.mlx_array, skipped_rows: usize } {
            return .{ .embeddings = null, .skipped_rows = 0 };
        }
        pub fn end(_: *@This()) void {}
        pub fn stepsLeft(_: *const @This()) usize {
            return 0;
        }
    };
    const TestPrefill = SlotPrefillFor(StubMedia);
    const stub_hooks = PrefillHooks.forTest(.{});

    const StubSlot = struct {
        allocator: std.mem.Allocator = testing.allocator,
        model: *LoadedModel,
        cache: KVCache,
        moe_seq_offset: usize = 0,
        ctx: model_handle.ForwardCtx = undefined,
        decode_state: ?Generator = null,
        mrope: slot_mod.MropeSpec = .{},
        admission: slot_mod.AdmissionHold = .{},
        vision_embeddings: ?mlx.mlx_array = null,
        ring_cps: prefix_cache_mod.SlotRingCps = .{},
        restored_entry: u64 = 0,
        restored_whole: bool = false,
        restored_disk: ?kv_disk_cache.RestoredRows = null,
        prefill_computed: u32 = 0,
        cached_tokens: u32 = 0,
        prompt_tokens: u32 = 0,
        restore_ns: ?u64 = null,
        prefill_progress: slot_mod.PrefillProgress = .{},
        cancelled: std.atomic.Value(bool) = .init(false),
        detached: std.atomic.Value(bool) = .init(false),
        finished: bool = false,
        error_code: ?[]const u8 = null,
        prefix_committed: bool = false,
        state_released: bool = false,
        state: sched_policy.SlotState = .pending_prefill,
        handover_token: ?u32 = null,
        media_refusal: ?services_mod.MediaRefusal = null,
        memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null,
        driver: ?*TestPrefill = null,

        fn getDriver(raw: *SlotOpaque) ?*anyopaque {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return s.driver;
        }
        fn setDriver(raw: *SlotOpaque, drv: ?*anyopaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.driver = if (drv) |p| @ptrCast(@alignCast(p)) else null;
        }
        fn prefixView(raw: *SlotOpaque) prefix_ops.PrefixSlot {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return prefix_ops.PrefixSlot.forTest(.{
                .raw = raw,
                .allocator = s.allocator,
                .model = s.model,
                .cache = &s.cache,
                .decode_state = &s.decode_state,
                .ring_cps = &s.ring_cps,
                .prefill_progress = &s.prefill_progress,
                .restored_disk = &s.restored_disk,
                .restored_entry = &s.restored_entry,
                .restored_whole = &s.restored_whole,
                .cached_tokens = &s.cached_tokens,
                .finished = &s.finished,
                .error_code = &s.error_code,
                .cancelled = &s.cancelled,
                .detached = &s.detached,
                .state = &s.state,
                .prefix_committed = &s.prefix_committed,
                .state_released = &s.state_released,
                .no_store_prefix_cache = true,
            });
        }
        fn view(self: *@This()) PrefillSlot {
            return PrefillSlot.forTest(.{
                .raw = @as(*SlotOpaque, @ptrCast(self)),
                .allocator = self.allocator,
                .model = self.model,
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .ctx = &self.ctx,
                .decode_state = &self.decode_state,
                .mrope = &self.mrope,
                .admission = &self.admission,
                .vision_embeddings = &self.vision_embeddings,
                .ring_cps = &self.ring_cps,
                .restored_entry = &self.restored_entry,
                .restored_whole = &self.restored_whole,
                .restored_disk = &self.restored_disk,
                .prefill_computed = &self.prefill_computed,
                .cached_tokens = &self.cached_tokens,
                .prompt_tokens = &self.prompt_tokens,
                .restore_ns = &self.restore_ns,
                .prefill_progress = &self.prefill_progress,
                .cancelled = &self.cancelled,
                .state = &self.state,
                .handover_token = &self.handover_token,
                .media_refusal = &self.media_refusal,
                .memory_context_refusal = &self.memory_context_refusal,
                .get_driver = getDriver,
                .set_driver = setDriver,
                .prefix_view = prefixView,
                .full_prompt = &.{},
                .no_store_prefix_cache = true,
            });
        }
    };

    var cfg = model_mod.ModelConfig{};
    var dummy_xfm: Trunk = undefined;
    var dummy_tok: @typeInfo(@typeInfo(@FieldType(LoadedModel, "tokenizer")).optional.child).pointer.child = undefined;
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 1, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("stub", "/stub", 1);
    model.config = &cfg;
    model.handle = arch_handle.fixtureHandle(&dummy_xfm);
    model.tokenizer = &dummy_tok;
    defer {
        model.tokenizer = null;
        model.handle = null;
        model.config = null;
    }

    var queue_mu: std.Io.Mutex = .init;
    var inflight_tokens = std.atomic.Value(u64).init(0);
    var inflight_expected = std.atomic.Value(u64).init(0);
    var dummy_sch: u8 = 0;
    const host: PrefillHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .inflight_tokens = &inflight_tokens,
        .inflight_expected = &inflight_expected,
        .hooks = &stub_hooks,
    };
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    };
    const sv = slot.view();
    const sp = try TestPrefill.of(&host, &sv);
    defer TestPrefill.close(&sv, &stub_hooks);

    // Poison union payload bytes (matching the 0x02 pattern seen in SEGV crash logs) before
    // entering `.plan`: if `plan()` flipped `sp.state` to `.chunks` before `PrefillJob.init`
    // failed, `sp.phase()` would be `.chunks` and `reset()` would dereference 0x0202020202020202.
    @memset(std.mem.asBytes(&sp.state), 0x02);
    sp.state = .plan;
    try expectError(error.EmptyPrompt, sp.plan(&host, &sv));
    try testing.expectEqual(Phase.plan, sp.phase());
    sp.reset(&sv, &stub_hooks);
    try testing.expectEqual(Phase.restore, sp.phase());
}
