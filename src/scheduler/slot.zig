//! Concrete per-request `Slot` state, `SubmitParams`, the tagged `ExecPhase`
//! lifecycle union, and the idempotent `runFinalizeOnce` finalization core.
const std = @import("std");
const request_parse = @import("../request_parse.zig");
const arch_drafter = @import("../arch/drafter.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_prefix = @import("../arch/prefix.zig");
const cache_stats = @import("../cache_stats.zig");
const forward_refusal_mod = @import("../forward_refusal.zig");
const generate_mod = @import("../generate.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const model_handle = @import("../model_handle.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefill_driver = @import("prefill_driver.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const prefix_policy = @import("../prefix_policy.zig");
const rp_mod = @import("../text_chat.zig").reasoning_protocol;
const sampler = @import("../sampler.zig");
const sched = @import("../arch/sched.zig");
const sched_policy = @import("../sched_policy.zig");
const split = @import("../unit_split.zig");
const scheduler_call = @import("../scheduler_call.zig");
const services_mod = @import("services.zig");
const slot_outcome = @import("../slot_outcome.zig");
const spec_stats = @import("../spec_stats.zig");
const ledger_mod = @import("../billing/ledger.zig");
const token_sink = @import("token_sink.zig");
const trunk = @import("../trunk.zig");
const vision_queue = @import("../media_types.zig");

const LoadedModel = model_registry_mod.LoadedModel;
const ModelConfig = model_mod.ModelConfig;
const KVCache = trunk.KVCache;
const KVQuantConfig = trunk.KVQuantConfig;
const SSMCacheEntry = trunk.SSMCacheEntry;
const ForwardCtx = model_handle.ForwardCtx;
const Generator = generate_mod.Generator;
const TokenLogprob = generate_mod.TokenLogprob;
const LogprobEntry = generate_mod.LogprobEntry;
const CancelledCheckpointSink = generate_mod.Generator.CancelledCheckpointSink;
const SpecMode = generate_mod.Generator.SpecMode;
const SamplingParams = sampler.SamplingParams;
const Drafter = arch_drafter.Drafter;
const MlxArray = mlx.mlx_array;
const NativeRequest = sched.NativeRequest;
const DeferredMedia = vision_queue.DeferredMedia;
const LedgerReservation = ledger_mod.Reservation;
const Head = slot_outcome.Head;
const SlotPrefill = prefill_driver.SlotPrefillFor(vision_queue.MediaEncode);
const RingCps = prefix_cache_mod.SlotRingCps;
const RestoredRows = kv_disk_cache.RestoredRows;
const MemoryContextRefusal = model_registry_mod.MemoryContextRefusal;

fn defaultDeinitSalvage(sink: *CancelledCheckpointSink) void {
    sink.deinit();
}

const SlotHostTestCtx = struct {
    var cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.heap.page_allocator, .config = .dense };
    var offset: usize = 0;
};

fn initCache(allocator: std.mem.Allocator, config: *const ModelConfig, kv_quant_config: KVQuantConfig) !KVCache {
    var cache = try KVCache.initWithConfig(allocator, config.num_hidden_layers, kv_quant_config);
    if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);
    return cache;
}

fn initSsmEntries(allocator: std.mem.Allocator, config: *const ModelConfig) !?[]SSMCacheEntry {
    if (!config.needsSsmEntries()) return null;
    const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
    for (entries) |*e| {
        e.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
        };
    }
    return entries;
}

fn freeSsmEntries(allocator: std.mem.Allocator, model: *LoadedModel, entries: []SSMCacheEntry, on_deinit: bool) void {
    if (on_deinit) {
        if (model.handle) |h| arch_handle.dropGroup(arch_handle.trunk(h), entries) catch |err| {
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

fn buildForwardCtx(
    cfg: ?*const ModelConfig,
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]SSMCacheEntry,
    req: ?*NativeRequest,
    vision_embeddings: ?MlxArray,
    mrope: MropeSpec,
) ForwardCtx {
    var ctx = ForwardCtx{
        .cache = cache,
        .moe_seq_offset = moe_seq_offset,
        .ssm_entries = ssm_entries,
        .ssm_member_gen = trunk.nextSsmMemberGen(),
        .arch_ctx = arch_handle.ctxForSlot(req),
        .vision_embeddings = vision_embeddings,
        .capture_hidden = null,
    };
    if (mrope.pos != null or ctx.arch_ctx.tag != null) {
        if (cfg) |c| arch_handle.setMrope(c, &ctx.arch_ctx, mrope.pos, mrope.total, mrope.delta);
    }
    return ctx;
}

fn bindForwardCtx(
    cfg: ?*const ModelConfig,
    ctx: *ForwardCtx,
    cache: *KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]SSMCacheEntry,
    vision_embeddings: ?MlxArray,
    mrope: MropeSpec,
) void {
    ctx.cache = cache;
    ctx.moe_seq_offset = moe_seq_offset;
    ctx.ssm_entries = ssm_entries;
    ctx.vision_embeddings = vision_embeddings;
    ctx.capture_hidden = null;
    if (mrope.pos != null or ctx.arch_ctx.tag != null) {
        if (cfg) |c| arch_handle.setMrope(c, &ctx.arch_ctx, mrope.pos, mrope.total, mrope.delta);
    }
}

/// The error name latched when the real one cannot be copied; `Slot.deinit` must not free it.
pub const static_error_name: []const u8 = "OutOfMemory";

/// Test seam: the next slot submitted under `cache_key` ends after `after` tokens as on its end-of-turn token
/// (one-shot), so a served test can end a tiny's turn inside its thought and no other request.
pub const EndTurnForTest = struct { cache_key: u64, after: u32 };

/// Result of `Slot.waitNext`. Driven by the inference thread; consumed by the connection thread.
pub const NextResult = union(enum) {
    /// Next decoded token id.
    token: u32,
    /// Generation completed (EOS, max_tokens, timeout, etc.). `finish_reason` is set on the slot.
    done: void,
    /// Another caller cancelled the slot before it finished; a pass may still hold it (`Scheduler.quiesce`).
    cancelled: void,
    /// Generation errored. `error_code` is set on the slot; caller surfaces it and calls `complete(slot)`.
    err: void,
};

/// Live prefill progress, written atomically by the inference thread while a `return_progress` stream
/// or metrics live-row reader observes it.
pub const PrefillProgress = struct {
    /// Prompt tokens to process (`slot.full_prompt.len`, updated atomically if `respellPrompt` rewrites it).
    total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Absolute prompt tokens processed: restored prefix plus tail forwarded so far, never below `cache`.
    processed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Wall-clock milliseconds the prefill has spent forwarding, as of `processed`.
    elapsed_ms: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Prompt tokens the prefix lookup restored, published once before the chunk loop starts.
    cache: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
};

/// Why a slot stopped running. Normal finished or errored completions detach via
/// `Slot.detached` with `cancelReason() == .none`; only client cancellations, stop
/// sequences, or server shutdowns carry a non-`.none` reason.
pub const CancelReason = enum(u8) {
    none = 0,
    client_cancel = 1,
    stop_sequence = 2,
    shutdown = 3,
};

/// Interleaved M-RoPE position-id table (flat [3 x total]) + decode delta.
/// Owned by the slot; `pos` freed in `deinit`.
pub const MropeSpec = struct {
    pos: ?[]const i32 = null,
    total: usize = 0,
    delta: i32 = 0,
};

/// Per-request generation timeout and speculative-drafter sizing options.
pub const SpecConfig = struct {
    timeout_ns: u64 = 0,
    drafter_block_size: u32 = 4,
    mtp_depth: u32 = 0,
};

/// Admission-billed memory commitment and live-hold tracking for a slot.
pub const AdmissionHold = struct {
    /// Bytes of cache growth admission priced that the request had not allocated yet.
    growth_commit: u64 = 0,
    /// Peak memory the admission bill priced (margin excluded); released on slot free.
    admitted_held: u64 = 0,
    /// Counted in `Scheduler.live_hold` from admission until free.
    hold_counted: bool = false,
};

/// Reasoning-protocol payload boundary published by the inference thread before the token
/// carrying it is pushed. Single-writer atomics; `at == maxInt(u32)` means not started.
pub const ConstraintPayload = struct {
    at: std.atomic.Value(u32) = std.atomic.Value(u32).init(std.math.maxInt(u32)),
    offset: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn publish(self: *ConstraintPayload, token_index: u32, byte_offset: u32) void {
        self.offset.store(byte_offset, .release);
        self.at.store(token_index, .release);
    }

    pub fn start(self: *const ConstraintPayload) ?rp_mod.ConstraintSpan {
        const idx = self.at.load(.acquire);
        if (idx == std.math.maxInt(u32)) return null;
        return .{ .token_index = idx, .byte_offset = self.offset.load(.acquire) };
    }
};

/// Finish deferred by a hosted narrow tick inside another model's SSD fill wait;
/// settled by top-level `cullDecodingWith` (or `cleanupSlot` on race).
pub const DeferredFinish = struct {
    reason: []const u8,
    error_name: ?[]const u8 = null,
};

/// Phase-exclusive state while the slot waits in `Scheduler.pending`.
pub const PendingPhase = struct {
    /// Client sent explicit token ids: `respellPrompt` leaves them untouched.
    keep_ids: bool = false,
    /// Last `HotPrefixCache.recordsStamp` seen by `respellPrompt` (0 before first read).
    respell_stamp: u64 = 0,
    /// Bypass prefix-cache lookup on prefill (carried into `PrefillingPhase` at admission).
    skip_prefix_cache: bool = false,
    /// One-shot `[queue]` log guard while waiting in `pending`.
    queue_logged: bool = false,
    /// One-shot `[admission] held` log guard while memory-held in `pending`.
    memory_hold_logged: bool = false,
};

/// Phase-exclusive state while the slot is admitted in `Scheduler.prefilling`.
pub const PrefillingPhase = struct {
    /// Active prefill state machine between units, from first unit to prefill end.
    driver: ?*SlotPrefill = null,
    /// Units of other prefills that ran while this one waited (`sched_policy.pickPrefill`).
    passed: u32 = 0,
    /// Bypass prefix-cache lookup (set before admission or on QSA history gap retry).
    skip_prefix_cache: bool = false,
    /// Prefix tier restored from, until prefill completes and counts the kept hit.
    restore_tier: ?cache_stats.Source = null,
    /// Salvaged SSM stride checkpoints from a mid-prefill cancel (`error.Cancelled`).
    cancelled_salvage: CancelledCheckpointSink = .{},
};

/// Phase-exclusive state while the slot is actively decoding in `Scheduler.decoding`.
pub const DecodingPhase = struct {
    /// Batched plain tick while MTP head is armed: capture hidden for solo resume.
    mtp_plain_tick: bool = false,
    planner_plain_transition: bool = false,
    planner_price_transition: bool = false,
    planner_last_width: u8 = 255,
    /// Last width the planner's info line named for this row.
    planner_logged_width: u8 = 255,
    /// Order-independent signature of the slot group for which `planner_last_width` was chosen as
    /// a non-probe decision (0 = none / invalidated on membership change, drain, probe, or fallback).
    planner_last_group_sig: u64 = 0,
    planner_force_plain: bool = false,
    /// `decode_ns` at this slot's last publish (`plannerOutputClock`).
    mtp_publish_decode_ns: u64 = 0,
    /// Hosted narrow tick deferred forced-token injection to the next top-level tick.
    hosted_needs_toplevel: bool = false,
    /// Hosted narrow tick deferred finish/error until top-level cull settles it.
    deferred_finish: ?DeferredFinish = null,
    /// One-shot `[batched] slot serial` log guard.
    serial_reason_logged: bool = false,
    /// True while every generated token so far is pad (token id 0).
    was_pad_only: bool = true,
    /// `"spec"` or `"batch"` where the finishing tick knew; empty derives from slot mode.
    stop_path: []const u8 = "",
    /// Plain-slot token pre-sampled inside `group_sched.evalGroupVerdictsWithPlain` so `decode_tick`
    /// consumes it without a second `beginSample` scope or 3rd GPU wait.
    fused_sample: ?i32 = null,
};

/// Phase-exclusive state once the slot has been finalized or terminated.
/// Retains only the post-termination fields deferred cleanup commit or stop logging reads;
/// active prefill drivers, pending queue guards, and hosted-tick flags are unrepresentable here.
pub const TerminatedPhase = struct {
    /// Preserved from `.decoding` so deferred cleanup commit still declines pad-only replies.
    was_pad_only: bool = false,
    /// Preserved from `.prefilling` if cancelled mid-prefill before commit consumes it.
    cancelled_salvage: CancelledCheckpointSink = .{},
    /// Preserved from `.decoding` for stop-line logging.
    stop_path: []const u8 = "",
    /// True once `runFinalizeOnce` has driven teardown into this terminal state.
    finalized: bool = false,
};

/// Tagged execution phase of a `Slot`. Cross-phase states (e.g. holding an active `SlotPrefill`
/// driver while decoding/terminated, or holding hosted deferred-finish/planner flags while
/// pending/prefilling) are unrepresentable at compile time.
pub const ExecPhase = union(enum) {
    pending: PendingPhase,
    prefilling: PrefillingPhase,
    decoding: DecodingPhase,
    terminated: TerminatedPhase,

    const Self = @This();

    /// Transitions `.pending -> .prefilling`, carrying `skip_prefix_cache`.
    /// Idempotent if already `.prefilling`.
    pub fn beginPrefill(self: *Self) *PrefillingPhase {
        switch (self.*) {
            .pending => |p| {
                self.* = .{ .prefilling = .{ .skip_prefix_cache = p.skip_prefix_cache } };
                return &self.prefilling;
            },
            .prefilling => |*p| return p,
            .decoding, .terminated => unreachable,
        }
    }

    /// Transitions `.prefilling` (after `driver` is closed) or `.pending` (test harness
    /// bypassing prefill) into `.decoding`, invoking `deinit_salvage` on any unconsumed salvage.
    pub fn enterDecodingWith(self: *Self, deinit_salvage: *const fn (*CancelledCheckpointSink) void) *DecodingPhase {
        switch (self.*) {
            .pending => {
                self.* = .{ .decoding = .{} };
                return &self.decoding;
            },
            .prefilling => |*p| {
                std.debug.assert(p.driver == null);
                deinit_salvage(&p.cancelled_salvage);
                self.* = .{ .decoding = .{} };
                return &self.decoding;
            },
            .decoding => |*d| return d,
            .terminated => unreachable,
        }
    }

    /// Transitions `.pending` directly into `.decoding` without referencing prefill salvage
    /// teardown (keeps MLX-free host test binaries decoupled from `libmlxc` in `Debug` builds).
    pub fn enterDecodingFromPending(self: *Self) *DecodingPhase {
        std.debug.assert(std.meta.activeTag(self.*) == .pending);
        self.* = .{ .decoding = .{} };
        return &self.decoding;
    }

    /// Transitions `.prefilling` (after `driver` is closed) or `.pending` into `.decoding`.
    pub fn enterDecoding(self: *Self) *DecodingPhase {
        return self.enterDecodingWith(defaultDeinitSalvage);
    }

    /// Transitions any phase into `.terminated`, asserting no active `SlotPrefill` remains
    /// and preserving deferred-commit fields (`was_pad_only`, `cancelled_salvage`, `stop_path`).
    /// Strictly idempotent when already `.terminated`.
    pub fn enterTerminated(self: *Self) *TerminatedPhase {
        switch (self.*) {
            .pending => {
                self.* = .{ .terminated = .{ .was_pad_only = false, .finalized = true } };
                return &self.terminated;
            },
            .prefilling => |*p| {
                std.debug.assert(p.driver == null);
                const salvage = p.cancelled_salvage;
                p.cancelled_salvage = .{};
                self.* = .{ .terminated = .{
                    .was_pad_only = false,
                    .cancelled_salvage = salvage,
                    .finalized = true,
                } };
                return &self.terminated;
            },
            .decoding => |d| {
                self.* = .{ .terminated = .{
                    .was_pad_only = d.was_pad_only,
                    .stop_path = d.stop_path,
                    .finalized = true,
                } };
                return &self.terminated;
            },
            .terminated => |*t| {
                t.finalized = true;
                return t;
            },
        }
    }

    /// Frees any unconsumed cancelled-prefill checkpoint salvage using `deinit_salvage`.
    pub fn deinitSalvageWith(self: *Self, deinit_salvage: *const fn (*CancelledCheckpointSink) void) void {
        switch (self.*) {
            .prefilling => |*p| deinit_salvage(&p.cancelled_salvage),
            .terminated => |*t| deinit_salvage(&t.cancelled_salvage),
            .pending, .decoding => {},
        }
    }

    /// Frees any unconsumed cancelled-prefill checkpoint salvage held by the current phase.
    pub fn deinitSalvage(self: *Self) void {
        self.deinitSalvageWith(defaultDeinitSalvage);
    }

    comptime {
        // Cross-phase states are unrepresentable at compile time.
        for (.{ "driver", "deferred_finish", "planner_force_plain", "hosted_needs_toplevel" }) |f| {
            if (@hasField(PendingPhase, f)) @compileError("PendingPhase must not carry field '" ++ f ++ "'");
        }
        for (.{ "respell_stamp", "queue_logged", "deferred_finish", "planner_force_plain", "hosted_needs_toplevel" }) |f| {
            if (@hasField(PrefillingPhase, f)) @compileError("PrefillingPhase must not carry field '" ++ f ++ "'");
        }
        for (.{ "driver", "respell_stamp", "cancelled_salvage", "restore_tier" }) |f| {
            if (@hasField(DecodingPhase, f)) @compileError("DecodingPhase must not carry field '" ++ f ++ "'");
        }
        for (.{ "driver", "deferred_finish", "hosted_needs_toplevel", "respell_stamp" }) |f| {
            if (@hasField(TerminatedPhase, f)) @compileError("TerminatedPhase must not carry field '" ++ f ++ "'");
        }
    }
};

/// Whether and when an arch records a thought restore point behind `</think>`.
pub const ThoughtPoint = @import("../arch/sched_types.zig").ThoughtPoint;

/// Per-config facts the scheduler reads on every tick, so a slot holds them from admission (`Slot.facts`).
pub const Facts = @import("../arch/sched_types.zig").Facts;

/// Options governing one `finalizeSlotOnce` / `runFinalizeOnce` invocation.
pub const FinalizeMode = struct {
    /// Stage 1 (`commitOrSpill`): close any active `SlotPrefill` driver before commit/release/phase transition.
    close_prefill: bool = true,
    /// Stage 1 (`commitOrSpill`): commit prefix state at most once (`slot.prefix_committed`), strictly before release.
    commit: bool = false,
    /// Stage 1 (`commitOrSpill`): flush pending SSD prefix writes and sync parked ledger after commit.
    flush_disk_on_commit: bool = false,
    /// Stage 2 (`recordOutcome`): emit cancelled-slot spec stats and arch meters before release.
    record_cancelled_spec: bool = false,
    /// Stage 2 (`recordOutcome`): emit cleanup-path spec stats on errored slots before release.
    record_cleanup_spec: bool = false,
    /// Stage 3 (`recycleSlot`): release native request state, prefix-cache checkout, and ledger reservation at most once.
    release: bool = true,
    release_reason: []const u8 = "slot release",
    /// Stage 3 (`recycleSlot`): reset arch tables before release, then close request config state and publish reserved bytes.
    cleanup_model_state: bool = false,
    /// Stage 3 (`recycleSlot`): transition `slot.exec_phase` to `.terminated` once teardown steps complete.
    terminate_phase: bool = true,
};

/// Concrete finalization target and callback bundle for `runFinalizeOnce`.
pub const FinalizeOps = struct {
    sch: ?*anyopaque = null,
    slot: *anyopaque,
    prefix_committed: *bool,
    state_released: *bool,
    begin_turn: ?*const fn (slot: *anyopaque) void = null,
    end_turn: ?*const fn (slot: *anyopaque) void = null,
    close_prefill: ?*const fn (slot: *anyopaque) void = null,
    commit: ?*const fn (sch: ?*anyopaque, slot: *anyopaque) void = null,
    flush_disk: ?*const fn (sch: ?*anyopaque, slot: *anyopaque) void = null,
    record_outcome: ?*const fn (sch: ?*anyopaque, slot: *anyopaque) void = null,
    before_release: ?*const fn (sch: ?*anyopaque, slot: *anyopaque) void = null,
    release: *const fn (slot: *anyopaque, reason: []const u8) void,
    after_release: ?*const fn (sch: ?*anyopaque, slot: *anyopaque) void = null,
    enter_terminated: ?*const fn (slot: *anyopaque) void = null,
};

/// Unified idempotent 3-stage slot exit core shared by production `slot_exit.finalizeSlotOnce`
/// and host-tier unit tests. Enforces strict stage ordering under the model's engine turn:
///   1. `commitOrSpill`: close active `SlotPrefill` -> prefix commit at most once (`prefix_committed`) -> optional disk flush
///   2. `recordOutcome`: record spec/finish/error outcome accounting while slot state is still intact
///   3. `recycleSlot`: pre-release table reset -> request/checkout/ledger release at most once (`state_released`) -> post-release model close/publish -> `.terminated` phase transition
pub fn runFinalizeOnce(ops: FinalizeOps, mode: FinalizeMode) void {
    if (ops.begin_turn) |begin| begin(ops.slot);
    defer if (ops.end_turn) |end| end(ops.slot);

    // Stage 1: commitOrSpill
    if (mode.close_prefill) if (ops.close_prefill) |close| close(ops.slot);
    if (mode.commit and !ops.prefix_committed.*) {
        ops.prefix_committed.* = true;
        if (ops.commit) |commit| commit(ops.sch, ops.slot);
    }
    if (mode.flush_disk_on_commit) if (ops.flush_disk) |flush| flush(ops.sch, ops.slot);

    // Stage 2: recordOutcome
    if (ops.record_outcome) |record| record(ops.sch, ops.slot);

    // Stage 3: recycleSlot
    if (mode.cleanup_model_state) if (ops.before_release) |before| before(ops.sch, ops.slot);
    if (mode.release and !ops.state_released.*) {
        ops.state_released.* = true;
        ops.release(ops.slot, mode.release_reason);
    }
    if (mode.cleanup_model_state) if (ops.after_release) |after| after(ops.sch, ops.slot);
    if (mode.terminate_phase) if (ops.enter_terminated) |term| term(ops.slot);
}

/// First dynamic image or video placeholder in `tokens`; null when the prompt carries no media.
pub fn firstMediaPlaceholder(
    has_media: bool,
    tokens: []const u32,
    image_token_id: u32,
    video_token_id: u32,
) ?usize {
    // The placeholder ids are ordinary vocabulary entries, so a text-only
    // prompt can contain one; a boundary exists only where media rows do.
    if (!has_media) return null;
    const V = @Vector(8, u32);
    const B = @Vector(8, u1);
    const img: V = @splat(image_token_id);
    const vid: V = @splat(video_token_id);
    const img_on: B = @splat(@intFromBool(image_token_id > 0));
    const vid_on: B = @splat(@intFromBool(video_token_id > 0));
    var i: usize = 0;
    while (i + 8 <= tokens.len) : (i += 8) {
        const v: V = tokens[i..][0..8].*;
        const is_img: B = @bitCast(v == img);
        const is_vid: B = @bitCast(v == vid);
        const hit: @Vector(8, bool) = @bitCast((img_on & is_img) | (vid_on & is_vid));
        if (std.simd.firstTrue(hit)) |lane| return i + lane;
    }
    while (i < tokens.len) : (i += 1) {
        const token = tokens[i];
        if ((image_token_id > 0 and token == image_token_id) or
            (video_token_id > 0 and token == video_token_id)) return i;
    }
    return null;
}

/// Submit-time parameters for a request slot.
/// `full_prompt` (falling back to `prompt_ids`) and `eos_token_ids` are duped into the slot;
/// `vision_embeddings`, `deferred_media`, and `mrope_pos` transfer ownership on success.
pub const SubmitParams = struct {
    /// Request id taken when reading the request; null mints one at `submit`.
    request_id: ?u64 = null,
    prompt_ids: []const u32,
    /// Full original prompt for lookup/prefill; defaults to `prompt_ids` when null.
    full_prompt: ?[]const u32 = null,
    /// Optional tokenized OpenAI `prediction` content for lossless BurstEdit lookup drafting.
    prediction_ids: []const u32 = &.{},
    cached_tokens: u32 = 0,
    has_tools: bool = false,
    /// Final resolved thinking mode after request overrides and model defaults.
    enable_thinking: bool = false,
    sampling: SamplingParams,
    eos_token_ids: []const u32,
    max_tokens: u32,
    timeout_ns: u64 = 0,
    enable_drafter: bool = false,
    drafter_block_size: u32 = 4,
    enable_mtp: bool = false,
    allow_batch_mtp: bool = true,
    return_progress: bool = false,
    mtp: ?Drafter = null,
    /// 0 = auto (resolved in `generate.resolveMtpDepthCap`).
    mtp_depth: u32 = 0,
    /// Vision embeddings spliced at image-token positions; ownership transfers to slot.
    vision_embeddings: ?MlxArray = null,
    /// Request media encoded after prefix restore; ownership transfers to slot.
    deferred_media: ?*DeferredMedia = null,
    /// Prefix-cache key for media under placeholder tokens (0 = none).
    vision_key: u64 = 0,
    /// Per media block of `full_prompt`, its start and chained key. Borrowed; duped into slot.
    media_chain: []const prefix_policy.MediaSpan = &.{},
    /// Workload key for hot-cache eviction (0 = anonymous).
    session_tag: [32]u8 = @splat(0),
    ablation: ?@import("../arch/handle.zig").ablation.Active = null,
    cache_key: u64 = 0,
    /// Client supplied token ids directly: never respelled by `respellPrompt`.
    keep_ids: bool = false,
    /// Per-request prefix-cache policy override (null = inherit connection-thread mode).
    prefix_cache_mode: ?request_parse.PrefixCacheMode = null,
    /// Interleaved M-RoPE table + decode delta; `mrope_pos` ownership transfers to slot.
    mrope_pos: ?[]const i32 = null,
    mrope_total: usize = 0,
    mrope_delta: i32 = 0,
    /// Per-request override of the process-default KV-cache quant scheme.
    kv_quant_config: ?KVQuantConfig = null,
    /// Target model for this request (refcount held by conn thread until `complete`).
    model: *LoadedModel,
    /// Turn may end inside thought and continue via a second slot (`slot_outcome.settleHeld`).
    may_continue: bool = false,
    /// Set on a continuation slot: the reply head whose request it counts and logs as.
    continuation_of: ?Head = null,
    /// Per-token top-k logprobs requested (`/v1/completions`); null = disabled.
    top_logprobs: ?u32 = null,
};

const ExecPhaseType = ExecPhase;

/// Per-request state owned by the Scheduler from `submit` until `complete` drain.
/// Phase-only fields live inside `exec_phase: ExecPhase` so cross-phase states are unrepresentable.
pub const Slot = struct {
    const Self = @This();
    pub const ExecPhase = ExecPhaseType;
    pub const DecodeState = Generator;
    pub const SpecState = generate_mod.SpecState;

    comptime {
        const cl = std.atomic.cache_line;
        if (@alignOf(Self) < cl) @compileError("Slot alignment must be at least one cache line");
        const isolated = [_][]const u8{ "out_mu", "cancelled" };
        for (isolated, 0..) |name_a, i| {
            const a_start = @offsetOf(Self, name_a) / cl;
            const a_end = (@offsetOf(Self, name_a) + @sizeOf(@FieldType(Self, name_a)) - 1) / cl;
            for (isolated[i + 1 ..]) |name_b| {
                const b_start = @offsetOf(Self, name_b) / cl;
                const b_end = (@offsetOf(Self, name_b) + @sizeOf(@FieldType(Self, name_b)) - 1) / cl;
                if (!(a_end < b_start or b_end < a_start)) {
                    @compileError("Slot." ++ name_a ++ " and Slot." ++ name_b ++ " share a cache line");
                }
            }
            for (@typeInfo(Self).@"struct".field_names) |fname| {
                const fsize = @sizeOf(@FieldType(Self, fname));
                if (fsize == 0) continue;
                if (std.mem.eql(u8, fname, name_a)) continue;
                const f_start = @offsetOf(Self, fname) / cl;
                const f_end = (@offsetOf(Self, fname) + fsize - 1) / cl;
                if (!(a_end < f_start or f_end < a_start)) {
                    @compileError("Slot." ++ name_a ++ " shares a cache line with Slot." ++ fname);
                }
            }
        }
    }

    // ── Hot cross-thread synchronization fields (each on its own cache line) ──
    // Isolated at `2 * cache_line` ahead of the `cache_line`-aligned `allocator` sentinel so
    // Zig's unstable alignment sort can never place `out_mu` or `cancelled` last and pack
    // unaligned slot fields onto their lines, while keeping inference-only stats compact in L1D.
    out_mu: std.Io.Mutex align(2 * std.atomic.cache_line),
    cancelled: std.atomic.Value(bool) align(2 * std.atomic.cache_line),

    // ── Core handles & identity (trailing aligned sentinel for remaining slot state) ──
    allocator: std.mem.Allocator align(std.atomic.cache_line),
    io: std.Io,
    model: *LoadedModel,
    /// Monotonic submit sequence stamped under `queue_mu`; immutable after assignment.
    request_id: u64 = 0,

    // ── Per-slot model/KV/arch state (owned by the slot) ──
    cache: KVCache,
    moe_seq_offset: usize,
    ssm_entries: ?[]SSMCacheEntry,
    /// Arch per-request state beside the KV cache (`ctx.arch_ctx` points here).
    request: ?NativeRequest = null,
    /// Per-config arch facts resolved once at admission.
    facts: Facts = .{},
    /// Ringed cache restore points (`.fork` and `.prompt_end`); moved on commit or freed in `deinit`.
    ring_cps: RingCps = .{},
    ctx: ForwardCtx,

    // ── Prefix, media & M-RoPE state ──
    vision_embeddings: ?MlxArray,
    /// Retained to slot end so a retried cold prefill can re-encode from the start.
    deferred_media: ?*DeferredMedia = null,
    /// Set with `error.MediaRefused` for 4xx/5xx client response.
    media_refusal: ?services_mod.MediaRefusal = null,
    /// Refusal text captured when a forward refused mid-request for memory.
    forward_refusal: ?forward_refusal_mod.Text = null,
    vision_key: u64,
    cache_key: u64 = 0,
    /// True when the request asked not to persist its KV/SSM state (`read-only` or `bypass`).
    no_store_prefix_cache: bool = false,
    /// Hot-cache entry restored from (`LookupResult.entry_id`).
    restored_entry: u64 = 0,
    /// True when `restored_entry` was restored whole so reservation covers `e.tokens.len`.
    restored_whole: bool = false,
    /// SSD entry and rows this prefix was restored from.
    restored_disk: ?RestoredRows = null,
    /// First dynamic image/video placeholder in `full_prompt`.
    media_start: ?usize,
    /// Owned copy of `SubmitParams.media_chain`.
    media_chain: []const prefix_policy.MediaSpan,
    mrope: MropeSpec = .{},

    // ── Unified decode state (owned by Slot; field kept named `legacy_gen` for external compat) ──
    legacy_gen: ?DecodeState,

    // ── Submission config (owned slices freed in `deinit`) ──
    full_prompt: []u32,
    prediction_ids: []u32 = &.{},
    sampling: SamplingParams,
    eos_token_ids: []u32,
    max_tokens: u32,
    has_tools: bool,
    enable_thinking: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    return_progress: bool,
    mtp: ?Drafter,
    spec_cfg: SpecConfig = .{},

    // ── Admission & ledger accounting ──
    ledger: ?LedgerReservation = null,
    admission: AdmissionHold = .{},

    // ── Tagged execution phase (collapses 22 phase-exclusive fields) ──
    exec_phase: ExecPhaseType = .{ .pending = .{} },

    // ── State + output channel ──
    state: sched_policy.SlotState,
    out_cond: std.Io.Condition,
    /// Wake signal for timed waits (`waitNextTimeout`), set alongside every `out_cond` broadcast.
    out_event: std.Io.Event,
    out_buf: std.ArrayList(u32),
    out_logprobs: std.ArrayList(TokenLogprob) = .empty,
    top_logprobs: ?u32 = null,
    out_idx: usize,
    finished: bool,
    error_code: ?[]const u8,
    memory_context_refusal: ?MemoryContextRefusal = null,
    finish_reason: []const u8,
    /// Static detail string set only by the degenerate-tail guard; never freed.
    finish_details: ?[]const u8,
    /// Index into emitted tokens where a degenerate loop began (for non-streaming trim).
    loop_trim_start: ?usize,
    /// t1 streamed at MTP prefill handover; its first-block echo is swallowed once.
    handover_token: ?u32 = null,
    constraint_payload: ConstraintPayload = .{},

    // ── Teardown, cancellation, continuation & pass synchronization ──
    /// Server shutdown ended this slot: readers observe `.err`, never `.done`.
    shutdown_cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    cancel_reason: std.atomic.Value(u8) = std.atomic.Value(u8).init(@backingInt(CancelReason.none)),
    /// Set once the connection thread detaches via `Scheduler.complete`.
    detached: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Set by conn thread when a request stop sequence matched before calling cancel.
    stop_hit: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Inference passes holding this slot (taken under `queue_mu`); `complete()` waits until 0.
    in_pass: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    /// Inference thread: prefix commit has run (or been skipped terminally).
    prefix_committed: bool = false,
    /// Inference thread: request/checkout/ledger state has been released.
    state_released: bool = false,
    /// Outcome has been counted in `Metrics` (by inference thread, `settleHeld`, or drain).
    metrics_recorded: bool = false,
    /// `SubmitParams.may_continue` and whether finish deferred metrics to `settleHeld`.
    may_continue: bool = false,
    record_held: bool = false,
    continuation_of: ?Head = null,
    /// Test builds: cap ends turn as EOS (`end_turn_for_test`).
    end_turn_at_cap_for_test: bool = false,

    // ── Intrusive queue links (`queue_mu`) ──
    abandoned_next: ?*Self = null,
    cleanup_next: ?*Self = null,

    // ── Stats & timings ──
    cached_tokens: u32,
    prompt_tokens: u32,
    /// Written via `@atomicStore` on inference thread so `queueWaitLocked` may `@atomicLoad`.
    completion_tokens: u32,
    /// Completion tokens already added to `generation_tokens_live` (inference thread).
    live_published: u32 = 0,
    /// Prompt tail tokens forwarded by prefill (excluding restored prefix).
    prefill_computed: u32 = 0,
    /// Monotonic arrival timestamp captured in `Slot.init`, before queue wait.
    request_start_ts: std.Io.Timestamp,
    /// Elapsed ns from `request_start_ts` to prefill completion (queue_wait + prefill).
    first_token_ns: u64,
    /// Compute ns spent forwarding the uncached prompt tail (excludes hosted ticks and restore).
    prefill_ns: u64,
    /// Lookup + restore ns timed apart from `prefill_ns`; null until a lookup ran.
    restore_ns: ?u64 = null,
    /// Wall-clock ns spent in decode ticks; written via `@atomicStore` on inference thread.
    decode_ns: u64,
    spec_mode: SpecMode = .none,
    spec_totals: spec_stats.Totals = .{},
    spec_recorded: bool = false,
    prefill_progress: PrefillProgress = .{},

    // ── Lifecycle construction / destruction ──

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        config: *const ModelConfig,
        params: SubmitParams,
        kv_quant_config: KVQuantConfig,
    ) !*Self {
        const slot = try allocator.create(Self);
        errdefer allocator.destroy(slot);

        var cache = try initCache(allocator, config, kv_quant_config);
        errdefer cache.deinit();

        const ssm_entries = try initSsmEntries(allocator, config);
        errdefer if (ssm_entries) |entries| freeSsmEntries(allocator, params.model, entries, false);

        var slot_request = try sched.initRequest(allocator, config);
        if (slot_request) |*req| @import("../arch/handle.zig").stamp(req, params.ablation, params.session_tag);
        errdefer if (slot_request) |*req| req.deinit();

        const full_prompt_src = params.full_prompt orelse params.prompt_ids;
        const full_prompt_owned = try allocator.dupe(u32, full_prompt_src);
        errdefer allocator.free(full_prompt_owned);
        const prediction_owned: []u32 = if (params.prediction_ids.len > 0) try allocator.dupe(u32, params.prediction_ids) else &.{};
        errdefer if (prediction_owned.len > 0) allocator.free(prediction_owned);
        const media_chain_owned = try allocator.dupe(prefix_policy.MediaSpan, params.media_chain);
        errdefer allocator.free(media_chain_owned);
        const media_start = firstMediaPlaceholder(
            params.vision_embeddings != null or params.deferred_media != null,
            full_prompt_owned,
            config.image_token_id,
            config.video_token_id,
        );
        const eos_owned = try allocator.dupe(u32, params.eos_token_ids);
        errdefer allocator.free(eos_owned);

        const cache_mode = params.prefix_cache_mode orelse request_parse.current_prefix_cache_mode;
        slot.* = .{
            .allocator = allocator,
            .io = io,
            .model = params.model,
            .cache = cache,
            .moe_seq_offset = 0,
            .ssm_entries = ssm_entries,
            .request = slot_request,
            .facts = sched.facts(config),
            .vision_embeddings = params.vision_embeddings,
            .deferred_media = params.deferred_media,
            .vision_key = params.vision_key,
            .cache_key = params.cache_key,
            .no_store_prefix_cache = cache_mode != .read_write,
            .may_continue = params.may_continue,
            .continuation_of = params.continuation_of,
            .media_start = media_start,
            .media_chain = media_chain_owned,
            .mrope = .{
                .pos = params.mrope_pos,
                .total = params.mrope_total,
                .delta = params.mrope_delta,
            },
            .ctx = undefined, // bound below once slot is in stable heap storage
            .legacy_gen = null,
            .full_prompt = full_prompt_owned,
            .prediction_ids = prediction_owned,
            .sampling = params.sampling,
            .eos_token_ids = eos_owned,
            .max_tokens = params.max_tokens,
            .has_tools = params.has_tools,
            .enable_thinking = params.enable_thinking,
            .enable_drafter = params.enable_drafter,
            .enable_mtp = params.enable_mtp,
            .allow_batch_mtp = params.allow_batch_mtp,
            .return_progress = params.return_progress,
            .mtp = params.mtp,
            .spec_cfg = .{
                .timeout_ns = params.timeout_ns,
                .drafter_block_size = params.drafter_block_size,
                .mtp_depth = params.mtp_depth,
            },
            .exec_phase = .{ .pending = .{ .keep_ids = params.keep_ids, .skip_prefix_cache = cache_mode == .bypass } },
            .cached_tokens = params.cached_tokens,
            .state = .pending_prefill,
            .out_mu = .init,
            .out_cond = .init,
            .out_event = .unset,
            .out_buf = std.ArrayList(u32).empty,
            .out_logprobs = std.ArrayList(TokenLogprob).empty,
            .top_logprobs = params.top_logprobs,
            .out_idx = 0,
            .finished = false,
            .error_code = null,
            .finish_reason = "length",
            .finish_details = null,
            .loop_trim_start = null,
            .cancelled = std.atomic.Value(bool).init(false),
            .shutdown_cancelled = std.atomic.Value(bool).init(false),
            .cancel_reason = std.atomic.Value(u8).init(@backingInt(CancelReason.none)),
            .detached = std.atomic.Value(bool).init(false),
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .request_start_ts = std.Io.Timestamp.now(io, .boot),
            .first_token_ns = 0,
            .prefill_ns = 0,
            .decode_ns = 0,
            .prefill_progress = .{ .total = std.atomic.Value(u64).init(full_prompt_owned.len) },
        };

        slot.ctx = buildForwardCtx(
            slot.model.config,
            &slot.cache,
            &slot.moe_seq_offset,
            slot.ssm_entries,
            if (slot.request) |*req| req else null,
            slot.vision_embeddings,
            slot.mrope,
        );
        return slot;
    }

    /// Free everything the slot owns. Safe only on the inference thread after `complete`
    /// has waited out all passes and queued the slot for cleanup.
    pub fn deinit(self: *Self) void {
        if (comptime split.call_scheduler_extern) {
            scheduler_call.schedulerClosePrefill(self);
        } else {
            @import("module_root").scheduler_backend.scheduler.closePrefill(self);
        }
        if (self.model.handle) |h| arch_handle.markTablesStale(arch_handle.trunk(h));
        if (self.legacy_gen) |*gen| gen.deinit(self.allocator);
        self.exec_phase.deinitSalvage();
        self.ring_cps.deinit();
        self.cache.deinit();
        if (self.request) |*req| req.deinit();
        if (self.ssm_entries) |entries| freeSsmEntries(self.allocator, self.model, entries, true);
        if (self.vision_embeddings) |ve| vision_queue.freeVisionArray(ve);
        if (self.deferred_media) |d| d.deinit();
        if (self.mrope.pos) |mp| self.allocator.free(mp);
        self.allocator.free(self.full_prompt);
        if (self.prediction_ids.len > 0) self.allocator.free(self.prediction_ids);
        self.allocator.free(self.media_chain);
        self.allocator.free(self.eos_token_ids);
        if (self.error_code) |code| {
            if (code.ptr != static_error_name.ptr) self.allocator.free(code);
        }
        for (self.out_logprobs.items) |lp| lp.deinit(self.allocator);
        self.out_logprobs.deinit(self.allocator);
        self.out_buf.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    // ── ExecPhase transitions & phase-scoped accessors ──

    pub fn beginPrefill(self: *Self) *PrefillingPhase {
        return self.exec_phase.beginPrefill();
    }

    pub fn enterDecoding(self: *Self) *DecodingPhase {
        return self.exec_phase.enterDecoding();
    }

    pub fn enterTerminated(self: *Self) *TerminatedPhase {
        return self.exec_phase.enterTerminated();
    }

    pub fn prefillDriver(self: *const Self) ?*SlotPrefill {
        return switch (self.exec_phase) {
            .prefilling => |p| p.driver,
            .pending, .decoding, .terminated => null,
        };
    }

    pub fn setPrefillDriver(self: *Self, driver: ?*SlotPrefill) void {
        if (driver) |sp| {
            self.beginPrefill().driver = sp;
        } else {
            switch (self.exec_phase) {
                .prefilling => |*p| p.driver = null,
                .pending, .decoding, .terminated => {},
            }
        }
    }

    pub fn prefillPassed(self: *const Self) u32 {
        return switch (self.exec_phase) {
            .prefilling => |p| p.passed,
            .pending, .decoding, .terminated => 0,
        };
    }

    pub fn setPrefillPassed(self: *Self, n: u32) void {
        switch (self.exec_phase) {
            .prefilling => |*p| p.passed = n,
            .pending => {
                self.beginPrefill().passed = n;
            },
            .decoding, .terminated => {},
        }
    }

    pub fn skipPrefixCache(self: *const Self) bool {
        return switch (self.exec_phase) {
            .pending => |p| p.skip_prefix_cache,
            .prefilling => |p| p.skip_prefix_cache,
            .decoding, .terminated => false,
        };
    }

    pub fn setSkipPrefixCache(self: *Self, skip: bool) void {
        switch (self.exec_phase) {
            .pending => |*p| p.skip_prefix_cache = skip,
            .prefilling => |*p| p.skip_prefix_cache = skip,
            .decoding, .terminated => unreachable,
        }
    }

    pub fn keepIds(self: *const Self) bool {
        return switch (self.exec_phase) {
            .pending => |p| p.keep_ids,
            .prefilling, .decoding, .terminated => false,
        };
    }

    pub fn respellStamp(self: *const Self) u64 {
        return switch (self.exec_phase) {
            .pending => |p| p.respell_stamp,
            .prefilling, .decoding, .terminated => 0,
        };
    }

    pub fn setRespellStamp(self: *Self, stamp: u64) void {
        switch (self.exec_phase) {
            .pending => |*p| p.respell_stamp = stamp,
            .prefilling, .decoding, .terminated => {},
        }
    }

    /// Atomically installs a respelled prompt along with its relocated media coordinates
    /// and adjusted `max_tokens`, freeing the replaced owned buffers and updating
    /// `prefill_progress.total`.
    pub fn installRespelledPrompt(
        self: *Self,
        next_tokens: []u32,
        next_chain: ?[]prefix_policy.MediaSpan,
        next_media_start: ?usize,
        next_max_tokens: u32,
    ) void {
        self.allocator.free(self.full_prompt);
        self.full_prompt = next_tokens;
        if (next_chain) |chain| {
            if (self.media_chain.len > 0) self.allocator.free(self.media_chain);
            self.media_chain = chain;
        }
        self.media_start = next_media_start;
        self.max_tokens = next_max_tokens;
        self.prefill_progress.total.store(next_tokens.len, .release);
    }

    pub fn isQueueLogged(self: *const Self) bool {
        return switch (self.exec_phase) {
            .pending => |p| p.queue_logged,
            .prefilling, .decoding, .terminated => false,
        };
    }

    pub fn setQueueLogged(self: *Self, logged: bool) void {
        switch (self.exec_phase) {
            .pending => |*p| p.queue_logged = logged,
            .prefilling, .decoding, .terminated => {},
        }
    }

    pub fn isMemoryHoldLogged(self: *const Self) bool {
        return switch (self.exec_phase) {
            .pending => |p| p.memory_hold_logged,
            .prefilling, .decoding, .terminated => false,
        };
    }

    pub fn setMemoryHoldLogged(self: *Self, logged: bool) void {
        switch (self.exec_phase) {
            .pending => |*p| p.memory_hold_logged = logged,
            .prefilling, .decoding, .terminated => {},
        }
    }

    pub fn restoreTier(self: *const Self) ?cache_stats.Source {
        return switch (self.exec_phase) {
            .prefilling => |p| p.restore_tier,
            .pending, .decoding, .terminated => null,
        };
    }

    pub fn setRestoreTier(self: *Self, tier: ?cache_stats.Source) void {
        switch (self.exec_phase) {
            .prefilling => |*p| p.restore_tier = tier,
            .pending => if (tier != null) {
                self.beginPrefill().restore_tier = tier;
            },
            .decoding, .terminated => {},
        }
    }

    pub fn takeRestoreTier(self: *Self) ?cache_stats.Source {
        return switch (self.exec_phase) {
            .prefilling => |*p| blk: {
                const t = p.restore_tier;
                p.restore_tier = null;
                break :blk t;
            },
            .pending, .decoding, .terminated => null,
        };
    }

    pub fn cancelledPrefillSalvage(self: *Self) ?*CancelledCheckpointSink {
        return switch (self.exec_phase) {
            .prefilling => |*p| &p.cancelled_salvage,
            .terminated => |*t| &t.cancelled_salvage,
            .pending, .decoding => null,
        };
    }

    pub fn cancelledPrefillSink(self: *Self) *CancelledCheckpointSink {
        return &self.beginPrefill().cancelled_salvage;
    }

    pub fn clearCancelledPrefill(self: *Self) void {
        switch (self.exec_phase) {
            .prefilling => |*p| p.cancelled_salvage = .{},
            .terminated => |*t| t.cancelled_salvage = .{},
            .pending, .decoding => {},
        }
    }

    pub fn decodingPhase(self: *const Self) ?*const DecodingPhase {
        return switch (self.exec_phase) {
            .decoding => |*d| d,
            .pending, .prefilling, .terminated => null,
        };
    }

    /// Returns the mutable `.decoding` state, transitioning `.pending` (test fixture bypassing
    /// prefill) or `.prefilling` (only if `driver == null`) into `.decoding`.
    pub fn ensureDecoding(self: *Self) *DecodingPhase {
        return self.exec_phase.enterDecoding();
    }

    pub fn isSerialReasonLogged(self: *const Self) bool {
        return if (self.decodingPhase()) |d| d.serial_reason_logged else false;
    }

    pub fn markSerialReasonLogged(self: *Self) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.serial_reason_logged = true,
            .pending => self.exec_phase.enterDecodingFromPending().serial_reason_logged = true,
            .prefilling, .terminated => {},
        }
    }

    pub fn wasPadOnly(self: *const Self) bool {
        return switch (self.exec_phase) {
            .decoding => |d| d.was_pad_only,
            .terminated => |t| t.was_pad_only,
            .pending, .prefilling => false,
        };
    }

    pub fn stopPath(self: *const Self) []const u8 {
        return switch (self.exec_phase) {
            .decoding => |d| d.stop_path,
            .terminated => |t| t.stop_path,
            .pending, .prefilling => "",
        };
    }

    pub fn setStopPath(self: *Self, path: []const u8) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.stop_path = path,
            .terminated => |*t| t.stop_path = path,
            .pending => self.exec_phase.enterDecodingFromPending().stop_path = path,
            .prefilling => {},
        }
    }

    pub fn hasDeferredFinish(self: *const Self) bool {
        return if (self.decodingPhase()) |d| d.deferred_finish != null else false;
    }

    pub fn deferredFinish(self: *const Self) ?DeferredFinish {
        return if (self.decodingPhase()) |d| d.deferred_finish else null;
    }

    pub fn deferFinish(self: *Self, reason: []const u8, error_name: ?[]const u8) void {
        const df: DeferredFinish = .{
            .reason = reason,
            .error_name = error_name,
        };
        switch (self.exec_phase) {
            .decoding => |*d| d.deferred_finish = df,
            .pending => self.exec_phase.enterDecodingFromPending().deferred_finish = df,
            .prefilling, .terminated => {},
        }
    }

    pub fn takeDeferredFinish(self: *Self) ?DeferredFinish {
        return switch (self.exec_phase) {
            .decoding => |*d| blk: {
                const out = d.deferred_finish;
                d.deferred_finish = null;
                break :blk out;
            },
            .pending, .prefilling, .terminated => null,
        };
    }

    pub fn hostedNeedsToplevel(self: *const Self) bool {
        return if (self.decodingPhase()) |d| d.hosted_needs_toplevel else false;
    }

    pub fn setHostedNeedsToplevel(self: *Self, needed: bool) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.hosted_needs_toplevel = needed,
            .pending => if (needed) {
                self.exec_phase.enterDecodingFromPending().hosted_needs_toplevel = true;
            },
            .prefilling, .terminated => {},
        }
    }

    pub fn plannerForcePlain(self: *const Self) bool {
        return if (self.decodingPhase()) |d| d.planner_force_plain else false;
    }

    pub fn setPlannerForcePlain(self: *Self, force: bool) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.planner_force_plain = force,
            .pending => if (force) {
                self.exec_phase.enterDecodingFromPending().planner_force_plain = true;
            },
            .prefilling, .terminated => {},
        }
    }

    pub fn mtpPlainTick(self: *const Self) bool {
        return if (self.decodingPhase()) |d| d.mtp_plain_tick else false;
    }

    pub fn setMtpPlainTick(self: *Self, plain: bool) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.mtp_plain_tick = plain,
            .pending => if (plain) {
                self.exec_phase.enterDecodingFromPending().mtp_plain_tick = true;
            },
            .prefilling, .terminated => {},
        }
    }

    pub fn setFusedSample(self: *Self, token: ?i32) void {
        switch (self.exec_phase) {
            .decoding => |*d| d.fused_sample = token,
            .pending => if (token) |tok| {
                self.exec_phase.enterDecodingFromPending().fused_sample = tok;
            },
            .prefilling, .terminated => {},
        }
    }

    pub fn takeFusedSample(self: *Self) ?i32 {
        return switch (self.exec_phase) {
            .decoding => |*d| blk: {
                const tok = d.fused_sample;
                d.fused_sample = null;
                break :blk tok;
            },
            else => null,
        };
    }

    // ── Telemetry atomic helpers ──

    pub fn setCompletionTokens(self: *Self, n: u32) void {
        @atomicStore(u32, &self.completion_tokens, n, .monotonic);
    }

    pub fn incCompletionTokens(self: *Self) void {
        const cur = @atomicLoad(u32, &self.completion_tokens, .monotonic);
        @atomicStore(u32, &self.completion_tokens, cur + 1, .monotonic);
    }

    pub fn setDecodeNs(self: *Self, ns: u64) void {
        @atomicStore(u64, &self.decode_ns, ns, .monotonic);
    }

    pub fn addDecodeNs(self: *Self, ns: u64) void {
        const cur = @atomicLoad(u64, &self.decode_ns, .monotonic);
        @atomicStore(u64, &self.decode_ns, cur +| ns, .monotonic);
    }

    pub fn publishConstraintSpan(self: *Self, token_index: u32, byte_offset: u32) void {
        self.constraint_payload.publish(token_index, byte_offset);
    }

    pub fn constraintPayloadStart(self: *const Self) ?rp_mod.ConstraintSpan {
        return self.constraint_payload.start();
    }

    // ── Output channel ──

    pub fn takeHandoverEcho(self: *Self, t: u32) bool {
        return token_sink.takeHandoverEcho(&self.handover_token, t);
    }

    pub fn pushToken(self: *Self, t: u32) void {
        self.pushTokenWithLogprob(t, null);
    }

    /// The placeholder that occupies an `out_logprobs` slot for a token pushed without
    /// logprobs, keeping `out_logprobs` index-aligned with `out_buf`.
    fn emptyLogprob() TokenLogprob {
        return .{ .token_id = std.math.maxInt(u32), .logprob = 0.0, .top = &.{} };
    }

    pub fn pushTokenWithLogprob(self: *Self, t: u32, lp_opt: ?TokenLogprob) void {
        if (self.takeHandoverEcho(t)) {
            if (lp_opt) |lp| lp.deinit(self.allocator);
            return;
        }
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.out_buf.ensureUnusedCapacity(self.allocator, 1) catch {
            if (lp_opt) |lp| lp.deinit(self.allocator);
            self.latchErrorLocked("OutOfMemory");
            self.out_cond.broadcast(self.io);
            self.out_event.set(self.io);
            return;
        };
        // `takeLogprob` indexes `out_logprobs` by the delivered-token index, so every
        // pushed token must occupy a slot here whenever the slot collects logprobs —
        // including unlogged tokens (forced, MTP handover, constrained decode) and
        // unlogged tokens pushed before the first logged token when `top_logprobs == null`.
        if (lp_opt != null or self.top_logprobs != null) {
            const pad = self.out_buf.items.len - self.out_logprobs.items.len;
            self.out_logprobs.ensureUnusedCapacity(self.allocator, pad + 1) catch {
                if (lp_opt) |lp| lp.deinit(self.allocator);
                self.latchErrorLocked("OutOfMemory");
                self.out_cond.broadcast(self.io);
                self.out_event.set(self.io);
                return;
            };
            for (0..pad) |_| self.out_logprobs.appendAssumeCapacity(emptyLogprob());
            self.out_logprobs.appendAssumeCapacity(lp_opt orelse emptyLogprob());
        }
        self.out_buf.appendAssumeCapacity(t);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    fn pushTokenOpaque(ctx: *anyopaque, t: u32) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.pushToken(t);
    }

    fn pushTokenLogprobOpaque(ctx: *anyopaque, t: u32, lp_opt: ?TokenLogprob) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.pushTokenWithLogprob(t, lp_opt);
    }

    fn publishConstraintSpanOpaque(ctx: *anyopaque, token_index: u32, byte_offset: u32) void {
        const self: *Self = @ptrCast(@alignCast(ctx));
        self.publishConstraintSpan(token_index, byte_offset);
    }

    pub fn sinkTarget(self: *Self) token_sink.Target {
        const dec = self.ensureDecoding();
        return .{
            .ctx = self,
            .push_token = pushTokenOpaque,
            .push_token_logprob = pushTokenLogprobOpaque,
            .publish_constraint_span = publishConstraintSpanOpaque,
            .allocator = self.allocator,
            .request_id = self.request_id,
            .model = self.model,
            .full_prompt = self.full_prompt,
            .enable_thinking = self.enable_thinking,
            .eos_token_ids = self.eos_token_ids,
            .max_tokens = self.max_tokens,
            .end_turn_at_cap_for_test = self.end_turn_at_cap_for_test,
            .cancelled = &self.cancelled,
            .decode_ns = &self.decode_ns,
            .mtp_publish_decode_ns = &dec.mtp_publish_decode_ns,
            .completion_tokens = &self.completion_tokens,
            .was_pad_only = &dec.was_pad_only,
            .handover_token = &self.handover_token,
            .hosted_needs_toplevel = &dec.hosted_needs_toplevel,
        };
    }

    /// Returns a mutable pointer to this slot's unified decode state, or null before prefill completes.
    pub fn decodeState(self: *Self) ?*DecodeState {
        return if (self.legacy_gen) |*g| g else null;
    }

    /// Returns a const pointer to this slot's unified decode state, or null before prefill completes.
    pub fn decodeStateConst(self: *const Self) ?*const DecodeState {
        return if (self.legacy_gen) |*g| g else null;
    }

    /// True once prefill has installed this slot's decode state.
    pub fn hasDecodeState(self: *const Self) bool {
        return self.legacy_gen != null;
    }

    /// Installs `state` as this slot's owned decode state and returns a pointer to it.
    /// Asserts no live decode state is overwritten without first being released or cleared.
    pub fn installDecodeState(self: *Self, state: DecodeState) *DecodeState {
        std.debug.assert(self.legacy_gen == null);
        self.legacy_gen = state;
        return &self.legacy_gen.?;
    }

    /// Clears this slot's decode state without calling `deinit` (caller already released or moved it).
    pub fn clearDecodeState(self: *Self) void {
        self.legacy_gen = null;
    }

    /// Pointer to the underlying optional decode state storage (for prefill/prefix view structs).
    pub fn decodeStateSlot(self: *Self) *?DecodeState {
        return &self.legacy_gen;
    }

    /// Authoritative tagged speculation runtime state owned by this slot's decode state.
    pub fn specState(self: *Self) SpecState {
        const g = self.decodeState() orelse return .none;
        return g.specState();
    }

    /// Active sampling parameters (live decode state when decoding, else submit-time params).
    pub fn activeSampling(self: *const Self) SamplingParams {
        return if (self.decodeStateConst()) |g| g.sampling else self.sampling;
    }

    /// True when the scheduler's work epoch advanced since this slot's last tick.
    pub fn epochMoved(self: *const Self) bool {
        return if (self.decodeStateConst()) |g| g.epoch_moved else false;
    }

    /// Clears `epoch_moved` once the first tick/observation after an epoch move completes.
    pub fn clearEpochMoved(self: *Self) void {
        if (self.decodeState()) |g| g.epoch_moved = false;
    }

    /// Records the scheduler's current work epoch on this slot's decode state.
    pub fn enterEpoch(self: *Self, epoch: u64) void {
        if (self.decodeState()) |g| g.enterEpoch(epoch);
    }

    /// Marks a suspended decode slot as epoch-moved and non-solo during a hosted narrow tick.
    pub fn markHostedYield(self: *Self) void {
        if (self.decodeState()) |g| {
            g.epoch_moved = true;
            g.spec_cost_solo = false;
        }
    }

    /// Sets whether this slot is currently the sole decoding stream for cost-table observations.
    pub fn setSpecCostSolo(self: *Self, solo: bool) void {
        if (self.decodeState()) |g| g.spec_cost_solo = solo;
    }

    /// True when parallel block-drafter speculation is currently active on this slot.
    pub fn isDrafterActive(self: *const Self) bool {
        return if (self.decodeStateConst()) |g| g.drafter_on else false;
    }

    /// Returns this slot's block-drafter policy when block drafting is active.
    pub fn drafterPolicy(self: *Self) ?*@import("../drafter_rows.zig").Policy {
        const g = self.decodeState() orelse return null;
        return if (g.drafter_on) &g.drafter_policy else null;
    }

    /// Returns this slot's block-drafter telemetry stats when block drafting is active.
    pub fn drafterStats(self: *Self) ?*DecodeState.DrafterStats {
        const g = self.decodeState() orelse return null;
        return if (g.drafter_on) &g.drafter_stats else null;
    }

    /// Drops any pending lazy lookahead handles owned by this slot's decode state.
    pub fn dropPendingDecode(self: *Self) void {
        if (self.decodeState()) |g| g.dropPending();
    }

    /// The end-of-turn token (or pad) that ended the turn, never pushed or counted.
    pub fn stopToken(self: *const Self) ?u32 {
        return if (self.decodeStateConst()) |g| g.stop_token else null;
    }

    /// Connection thread: take ownership of logprob at `idx` (0-based token index).
    pub fn takeLogprob(self: *Self, idx: usize, dst_alloc: std.mem.Allocator) !?TokenLogprob {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (idx >= self.out_logprobs.items.len) return null;
        const src = self.out_logprobs.items[idx];
        if (src.top.len == 0 and src.token_id == std.math.maxInt(u32)) return null;
        const dup = try dst_alloc.dupe(LogprobEntry, src.top);
        src.deinit(self.allocator);
        self.out_logprobs.items[idx] = emptyLogprob();
        return .{ .token_id = src.token_id, .logprob = src.logprob, .top = dup };
    }

    /// True while the tick loop still drives this slot: not cancelled, detached, finished,
    /// deferred-finish, or errored.
    pub fn joinsTick(self: *const Self) bool {
        return !self.hasDeferredFinish() and
            sched_policy.joinsTick(
                self.cancelled.load(.acquire) or self.detached.load(.acquire),
                self.finished,
                self.error_code != null,
            );
    }

    /// Inference thread: signal normal completion (idempotent on `finished`).
    pub fn markFinished(self: *Self, reason: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.state = sched_policy.finishState(self.finished) orelse return;
        self.finished = true;
        self.finish_reason = reason;
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    pub fn errorNameIsMemory(name: []const u8) bool {
        return std.mem.eql(u8, name, "OutOfMemory") or
            std.mem.eql(u8, name, "InsufficientMemory");
    }

    pub fn errorNameIs(self: *Self, name: []const u8) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const have = self.error_code orelse return false;
        return std.mem.eql(u8, have, name);
    }

    pub fn errorIsMemory(self: *Self) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        const name = self.error_code orelse return false;
        return errorNameIsMemory(name);
    }

    /// Caller holds `out_mu`. Falls back to `static_error_name` if duping `name` OOMs.
    pub fn latchErrorLocked(self: *Self, name: []const u8) void {
        if (self.error_code == null) {
            if (std.mem.eql(u8, name, "PrefillChunkDoesNotFit") or std.mem.eql(u8, name, "PrefillDoesNotFit")) {
                self.forward_refusal = forward_refusal_mod.take();
            }
            self.error_code = self.allocator.dupe(u8, name) catch static_error_name;
            log.err("[slot] request {d} failed ({s}): {s}\n", .{ self.request_id, @tagName(self.state), name });
        }
        self.state = .errored;
    }

    pub fn markError(self: *Self, name: []const u8) void {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        if (!sched_policy.errorLands(self.error_code != null, self.finished)) return;
        self.latchErrorLocked(name);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    /// Connection thread: block until next token or terminal event (`.done`/`.cancelled`/`.err`).
    pub fn waitNext(self: *Self) NextResult {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        while (true) {
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                return .{ .token = t };
            }
            if (self.error_code != null) return .{ .err = {} };
            if (self.finished) return .{ .done = {} };
            if (self.cancelled.load(.acquire)) return self.cancelledResult();
            self.out_cond.waitUncancelable(self.io, &self.out_mu);
        }
    }

    /// Connection thread: like `waitNext`, waking with `null` after `timeout_ms` of silence.
    pub fn waitNextTimeout(self: *Self, timeout_ms: i64) ?NextResult {
        return self.waitNextTimed(timeout_ms, false);
    }

    /// `waitNextTimeout` for readers watching `prefill_progress`: a progress wake returns `null`.
    pub fn waitNextProgressTimeout(self: *Self, timeout_ms: i64) ?NextResult {
        return self.waitNextTimed(timeout_ms, true);
    }

    fn waitNextTimed(self: *Self, timeout_ms: i64, progress_wake: bool) ?NextResult {
        while (true) {
            self.out_mu.lockUncancelable(self.io);
            if (self.out_idx < self.out_buf.items.len) {
                const t = self.out_buf.items[self.out_idx];
                self.out_idx += 1;
                self.out_mu.unlock(self.io);
                return .{ .token = t };
            }
            if (self.error_code != null) {
                self.out_mu.unlock(self.io);
                return .{ .err = {} };
            }
            if (self.finished) {
                self.out_mu.unlock(self.io);
                return .{ .done = {} };
            }
            if (self.cancelled.load(.acquire)) {
                self.out_mu.unlock(self.io);
                return self.cancelledResult();
            }
            self.out_event.reset();
            self.out_mu.unlock(self.io);
            self.out_event.waitTimeout(self.io, .{ .duration = .{
                .raw = .fromMilliseconds(timeout_ms),
                .clock = .awake,
            } }) catch return null;
            if (progress_wake and !self.hasReadableState()) return null;
        }
    }

    fn hasReadableState(self: *Self) bool {
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        return self.out_idx < self.out_buf.items.len or
            self.error_code != null or
            self.finished or
            self.cancelled.load(.acquire);
    }

    pub fn notePrefillProgress(self: *Self) void {
        self.out_mu.lockUncancelable(self.io);
        self.out_event.set(self.io);
        self.out_mu.unlock(self.io);
    }

    pub fn cancelledResult(self: *Self) NextResult {
        return if (self.cancelReason() == .shutdown) .{ .err = {} } else .{ .cancelled = {} };
    }

    /// Records cancellation cause atomically: preserves `.stop_sequence`/`.shutdown` against
    /// later `.client_cancel` while allowing escalation `.client_cancel -> .stop_sequence` or `.shutdown`.
    pub fn recordCancelReason(self: *Self, reason: CancelReason) void {
        if (reason == .none) return;
        const target = @backingInt(reason);
        while (true) {
            const cur = self.cancel_reason.load(.acquire);
            if (cur == target) return;
            if (cur != @backingInt(CancelReason.none) and
                reason != .shutdown and
                !(cur == @backingInt(CancelReason.client_cancel) and reason == .stop_sequence))
            {
                return;
            }
            if (self.cancel_reason.cmpxchgWeak(cur, target, .acq_rel, .acquire) == null) return;
        }
    }

    pub fn cancelReason(self: *const Self) CancelReason {
        if (self.shutdown_cancelled.load(.acquire)) return .shutdown;
        const recorded: CancelReason = switch (self.cancel_reason.load(.acquire)) {
            @backingInt(CancelReason.client_cancel) => .client_cancel,
            @backingInt(CancelReason.stop_sequence) => .stop_sequence,
            @backingInt(CancelReason.shutdown) => .shutdown,
            else => .none,
        };
        if (recorded != .none) return recorded;
        if (self.stop_hit.load(.acquire) and self.cancelled.load(.acquire)) return .stop_sequence;
        if (self.cancelled.load(.acquire)) return .client_cancel;
        return .none;
    }

    pub fn isCancelled(self: *const Self) bool {
        return self.cancelReason() != .none;
    }

    pub fn isDetached(self: *const Self) bool {
        return self.detached.load(.acquire);
    }

    /// Connection thread: request's own stop sequence completed; end generation as a normal stop.
    pub fn cancelOnStop(self: *Self) void {
        self.stop_hit.store(true, .release);
        self.recordCancelReason(.stop_sequence);
        self.cancel();
    }

    pub fn cancelForShutdown(self: *Self) void {
        self.shutdown_cancelled.store(true, .release);
        self.recordCancelReason(.shutdown);
        self.cancel();
    }

    pub fn cancel(self: *Self) void {
        self.recordCancelReason(.client_cancel);
        self.cancelled.store(true, .release);
        self.out_mu.lockUncancelable(self.io);
        defer self.out_mu.unlock(self.io);
        self.out_cond.broadcast(self.io);
        self.out_event.set(self.io);
    }

    // ── Test helpers ──

    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator, model: *LoadedModel) Self {
        return .{
            .allocator = allocator,
            .io = io,
            .model = model,
            .cache = KVCache{ .entries = &.{}, .step = 0, .allocator = allocator, .config = .dense },
            .moe_seq_offset = 0,
            .ssm_entries = null,
            .request = null,
            .facts = .{},
            .ring_cps = .{},
            .vision_embeddings = null,
            .deferred_media = null,
            .media_refusal = null,
            .forward_refusal = null,
            .vision_key = 0,
            .cache_key = 0,
            .restored_entry = 0,
            .restored_whole = false,
            .restored_disk = null,
            .media_start = null,
            .media_chain = &.{},
            .mrope = .{},
            .ctx = ForwardCtx{ .cache = &SlotHostTestCtx.cache, .moe_seq_offset = &SlotHostTestCtx.offset, .ssm_entries = null, .vision_embeddings = null, .capture_hidden = null },
            .legacy_gen = null,
            .full_prompt = &.{},
            .sampling = .{},
            .eos_token_ids = &.{},
            .max_tokens = 0,
            .has_tools = false,
            .enable_thinking = false,
            .enable_drafter = false,
            .enable_mtp = false,
            .allow_batch_mtp = false,
            .return_progress = false,
            .mtp = null,
            .spec_cfg = .{ .timeout_ns = 0, .drafter_block_size = 0, .mtp_depth = 0 },
            .ledger = null,
            .admission = .{},
            .exec_phase = .{ .pending = .{} },
            .state = .pending_prefill,
            .out_mu = .init,
            .out_cond = .init,
            .out_event = .unset,
            .out_buf = .empty,
            .out_logprobs = .empty,
            .top_logprobs = null,
            .out_idx = 0,
            .finished = false,
            .error_code = null,
            .memory_context_refusal = null,
            .finish_reason = "length",
            .finish_details = null,
            .loop_trim_start = null,
            .handover_token = null,
            .constraint_payload = .{},
            .cancelled = std.atomic.Value(bool).init(false),
            .shutdown_cancelled = std.atomic.Value(bool).init(false),
            .cancel_reason = std.atomic.Value(u8).init(@backingInt(CancelReason.none)),
            .detached = std.atomic.Value(bool).init(false),
            .prefix_committed = false,
            .state_released = false,
            .cached_tokens = 0,
            .metrics_recorded = false,
            .live_published = 0,
            .may_continue = false,
            .record_held = false,
            .continuation_of = null,
            .stop_hit = std.atomic.Value(bool).init(false),
            .in_pass = std.atomic.Value(u32).init(0),
            .end_turn_at_cap_for_test = false,
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .request_id = 0,
            .abandoned_next = null,
            .cleanup_next = null,
            .request_start_ts = std.Io.Timestamp.now(io, .boot),
            .first_token_ns = 0,
            .prefill_ns = 0,
            .restore_ns = null,
            .spec_mode = .none,
            .spec_totals = .{},
            .prefill_computed = 0,
            .spec_recorded = false,
            .decode_ns = 0,
            .prefill_progress = .{},
        };
    }

    pub fn enterDecodingWith(self: *Self, deinit_salvage: *const fn (*CancelledCheckpointSink) void) *DecodingPhase {
        return self.exec_phase.enterDecodingWith(deinit_salvage);
    }

    pub fn bindCtxForTest(self: *Self) void {
        const cfg = if (self.mrope.pos != null or self.ctx.arch_ctx.tag != null) self.model.config else null;
        bindForwardCtx(cfg, &self.ctx, &self.cache, &self.moe_seq_offset, self.ssm_entries, self.vision_embeddings, self.mrope);
    }
};

// ============================================================================
// Host-tier unit tests (MLX-free, compiled and run in `zig build test-host`)
// ============================================================================

const testing = std.testing;

fn hostTestModel() LoadedModel {
    var m: LoadedModel = undefined;
    m.id = "host/test";
    m.path = "";
    m.config = null;
    m.handle = null;
    m.prefix_cache = null;
    return m;
}

const HostSalvageSpy = struct {
    var frees: u32 = 0;
    fn deinit(sink: *CancelledCheckpointSink) void {
        if (sink.forwarded > 0) frees += 1;
        sink.* = .{};
    }
};

const HostSlot = Slot;

test "slot: ExecPhase transitions preserve carry-over state and are idempotent" {
    var model = hostTestModel();
    var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
    try testing.expectEqual(std.meta.Tag(HostSlot.ExecPhase).pending, std.meta.activeTag(s.exec_phase));

    // Pending flags live only in `.pending`; `skip_prefix_cache` carries into `.prefilling`.
    s.setQueueLogged(true);
    s.setMemoryHoldLogged(true);
    s.setRespellStamp(17);
    s.setSkipPrefixCache(true);
    try testing.expect(s.isQueueLogged());
    try testing.expect(s.isMemoryHoldLogged());
    try testing.expectEqual(@as(u64, 17), s.respellStamp());

    var drv: SlotPrefill = undefined;
    const pre = s.beginPrefill();
    try testing.expectEqual(std.meta.Tag(HostSlot.ExecPhase).prefilling, std.meta.activeTag(s.exec_phase));
    try testing.expect(s.skipPrefixCache());
    try testing.expect(!s.isQueueLogged());
    try testing.expectEqual(@as(u64, 0), s.respellStamp());
    pre.driver = &drv;
    pre.passed = 3;
    s.setRestoreTier(.ssd);
    try testing.expect(s.prefillDriver() == &drv);
    try testing.expectEqual(@as(u32, 3), s.prefillPassed());
    try testing.expectEqual(@as(?cache_stats.Source, .ssd), s.takeRestoreTier());
    try testing.expect(s.restoreTier() == null);

    // Close driver before transitioning `.prefilling -> .decoding`.
    s.setPrefillDriver(null);
    HostSalvageSpy.frees = 0;
    s.cancelledPrefillSink().* = .{ .forwarded = 100 };
    const dec = s.enterDecodingWith(HostSalvageSpy.deinit);
    try testing.expectEqual(std.meta.Tag(HostSlot.ExecPhase).decoding, std.meta.activeTag(s.exec_phase));
    try testing.expectEqual(@as(u32, 1), HostSalvageSpy.frees);
    try testing.expect(s.prefillDriver() == null);
    try testing.expect(s.wasPadOnly());
    dec.was_pad_only = false;
    dec.stop_path = "spec";
    s.deferFinish("stop", null);
    try testing.expect(s.hasDeferredFinish());
    try testing.expect(!s.joinsTick());
    const df = s.takeDeferredFinish().?;
    try testing.expectEqualStrings("stop", df.reason);
    try testing.expect(df.error_name == null);
    try testing.expect(s.joinsTick());

    // `.decoding -> .terminated` preserves `was_pad_only` and `stop_path` and is idempotent.
    const term = s.enterTerminated();
    try testing.expectEqual(std.meta.Tag(HostSlot.ExecPhase).terminated, std.meta.activeTag(s.exec_phase));
    try testing.expect(term.finalized);
    try testing.expect(!s.wasPadOnly());
    try testing.expectEqualStrings("spec", s.stopPath());
    try testing.expect(s.enterTerminated().finalized);

    // `.prefilling -> .terminated` preserves unconsumed salvage for deferred cancelled-prefill commit.
    var s2 = HostSlot.initForTest(testing.io, testing.allocator, &model);
    _ = s2.beginPrefill();
    HostSalvageSpy.frees = 0;
    s2.cancelledPrefillSink().* = .{ .forwarded = 320 };
    _ = s2.enterTerminated();
    try testing.expectEqual(@as(u32, 0), HostSalvageSpy.frees);
    try testing.expectEqual(@as(usize, 320), s2.cancelledPrefillSalvage().?.forwarded);
    s2.exec_phase.deinitSalvageWith(HostSalvageSpy.deinit);
    try testing.expectEqual(@as(u32, 1), HostSalvageSpy.frees);
}

test "slot: firstMediaPlaceholder finds every dynamic media kind and ignores disabled ids" {
    const tokens = [_]u32{ 0, 11, 22, 33, 44 };
    try testing.expectEqual(@as(?usize, 2), firstMediaPlaceholder(true, &tokens, 22, 0));
    try testing.expectEqual(@as(?usize, 4), firstMediaPlaceholder(true, &tokens, 0, 44));
    try testing.expectEqual(@as(?usize, 2), firstMediaPlaceholder(true, &tokens, 22, 44));
    try testing.expect(firstMediaPlaceholder(true, &tokens, 0, 0) == null);
    try testing.expect(firstMediaPlaceholder(false, &tokens, 22, 44) == null);
}

// The scalar early-exit scan the 8-lane block compare must reproduce.
fn firstMediaPlaceholderScalar(has_media: bool, tokens: []const u32, image_token_id: u32, video_token_id: u32) ?usize {
    if (!has_media) return null;
    for (tokens, 0..) |token, i| {
        if ((image_token_id > 0 and token == image_token_id) or
            (video_token_id > 0 and token == video_token_id)) return i;
    }
    return null;
}

test "slot: firstMediaPlaceholder's 8-lane scan matches the scalar over edge lengths and placements" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x5e01_9a3c);
    const rnd = prng.random();
    for (lens) |n| {
        const tokens = try a.alloc(u32, n);
        defer a.free(tokens);
        for (0..5) |kind| {
            for (tokens, 0..) |*x, i| {
                x.* = switch (kind) {
                    // no placeholder at all
                    0 => @intCast(i),
                    // every token is the image placeholder
                    1 => 22,
                    // every token is the video placeholder
                    2 => 44,
                    // placeholders only at the very end
                    3 => if (i + 1 == n) 22 else @intCast(i),
                    // random mix
                    else => rnd.intRangeAtMost(u32, 0, 50),
                };
            }
            for ([_]u32{ 0, 1, 22, 44 }) |img| {
                for ([_]u32{ 0, 1, 22, 44 }) |vid| {
                    try t.expectEqual(
                        firstMediaPlaceholderScalar(true, tokens, img, vid),
                        firstMediaPlaceholder(true, tokens, img, vid),
                    );
                    try t.expectEqual(@as(?usize, null), firstMediaPlaceholder(false, tokens, img, vid));
                }
            }
        }
    }
    // A placeholder exactly at a lane boundary and one just past the last full block.
    const boundary = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 0, 44 };
    try t.expectEqual(@as(?usize, 7), firstMediaPlaceholder(true, &boundary, 22, 44));
    try t.expectEqual(@as(?usize, 16), firstMediaPlaceholder(true, &boundary, 0, 44));
}

test "slot: out_logprobs stays index-aligned with out_buf across unlogged tokens" {
    var model = hostTestModel();
    var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
    defer s.out_buf.deinit(testing.allocator);
    defer s.out_logprobs.deinit(testing.allocator);
    s.top_logprobs = 5;

    // An unlogged token (forced token, MTP handover, constrained decode) must still occupy
    // an `out_logprobs` slot, or every later `takeLogprob` shifts by one.
    s.pushToken(100);
    s.pushTokenWithLogprob(200, .{ .token_id = 200, .logprob = -0.5, .top = &.{} });
    try testing.expectEqual(@as(usize, 2), s.out_logprobs.items.len);
    try testing.expectEqual(@as(usize, 2), s.out_buf.items.len);
    try testing.expect((try s.takeLogprob(0, testing.allocator)) == null);
    const lp = (try s.takeLogprob(1, testing.allocator)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 200), lp.token_id);
    try testing.expectApproxEqAbs(@as(f32, -0.5), lp.logprob, 1e-6);
    lp.deinit(testing.allocator);
    // A second take of the same index is empty, and a slot without logprobs never grows.
    try testing.expect((try s.takeLogprob(1, testing.allocator)) == null);

    var plain = HostSlot.initForTest(testing.io, testing.allocator, &model);
    defer plain.out_buf.deinit(testing.allocator);
    defer plain.out_logprobs.deinit(testing.allocator);
    plain.pushToken(7);
    try testing.expectEqual(@as(usize, 0), plain.out_logprobs.items.len);
    // Even with `top_logprobs == null`, a later logged token must backfill the gap so
    // `takeLogprob(idx)` stays aligned with `out_buf[idx]`.
    plain.pushTokenWithLogprob(8, .{ .token_id = 8, .logprob = -0.25, .top = &.{} });
    try testing.expectEqual(@as(usize, 2), plain.out_logprobs.items.len);
    try testing.expect((try plain.takeLogprob(0, testing.allocator)) == null);
    const lp_plain = (try plain.takeLogprob(1, testing.allocator)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 8), lp_plain.token_id);
    lp_plain.deinit(testing.allocator);
}

test "slot: CancelReason precedence, output channel draining, and finish/error latches" {
    var model = hostTestModel();
    var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
    defer s.out_buf.deinit(testing.allocator);

    try testing.expectEqual(CancelReason.none, s.cancelReason());
    s.cancel();
    try testing.expectEqual(CancelReason.client_cancel, s.cancelReason());
    // Stop sequence escalates over generic client cancel, and a later cancel() preserves stop_sequence.
    s.cancelOnStop();
    try testing.expectEqual(CancelReason.stop_sequence, s.cancelReason());
    s.cancel();
    try testing.expectEqual(CancelReason.stop_sequence, s.cancelReason());
    // Shutdown escalates over stop_sequence and surfaces as `.err` to readers.
    s.cancelForShutdown();
    try testing.expectEqual(CancelReason.shutdown, s.cancelReason());
    try testing.expectEqual(NextResult{ .err = {} }, s.waitNext());

    // Buffered tokens drain before terminator, and `markFinished` / `markError` are idempotent.
    var s2 = HostSlot.initForTest(testing.io, testing.allocator, &model);
    defer s2.out_buf.deinit(testing.allocator);
    s2.publishConstraintSpan(1, 7);
    const span = s2.constraintPayloadStart().?;
    try testing.expectEqual(@as(u32, 1), span.token_index);
    try testing.expectEqual(@as(u32, 7), span.byte_offset);
    s2.pushToken(10);
    s2.pushToken(20);
    s2.markFinished("stop");
    s2.markFinished("length");
    s2.markError("OutOfMemory");
    try testing.expectEqualStrings("stop", s2.finish_reason);
    try testing.expect(s2.error_code == null);
    try testing.expectEqual(NextResult{ .token = 10 }, s2.waitNext());
    try testing.expectEqual(NextResult{ .token = 20 }, s2.waitNext());
    try testing.expectEqual(NextResult{ .done = {} }, s2.waitNext());

    try testing.expect(HostSlot.errorNameIsMemory("OutOfMemory"));
    try testing.expect(HostSlot.errorNameIsMemory("InsufficientMemory"));
    try testing.expect(!HostSlot.errorNameIsMemory("TensorFailure"));
}

test "slot: runFinalizeOnce enforces close->commit->release->terminate ordering and strict idempotency across all terminal paths" {
    const Trace = struct {
        events: [16]u8 = undefined,
        len: usize = 0,
        commits: usize = 0,
        releases: usize = 0,
        closes: usize = 0,
        turns: usize = 0,

        fn push(self: *@This(), ch: u8) void {
            if (self.len < self.events.len) {
                self.events[self.len] = ch;
                self.len += 1;
            }
        }
        fn str(self: *const @This()) []const u8 {
            return self.events[0..self.len];
        }
    };
    const Ops = struct {
        var trace: *Trace = undefined;
        fn beginTurn(_: *anyopaque) void {
            trace.turns += 1;
        }
        fn closePrefill(raw: *anyopaque) void {
            const slot: *HostSlot = @ptrCast(@alignCast(raw));
            if (slot.prefillDriver() != null) {
                slot.setPrefillDriver(null);
                trace.closes += 1;
                trace.push('P');
            }
        }
        fn commit(_: ?*anyopaque, _: *anyopaque) void {
            trace.commits += 1;
            trace.push('C');
        }
        fn release(_: *anyopaque, _: []const u8) void {
            trace.releases += 1;
            trace.push('R');
        }
        fn enterTerminated(raw: *anyopaque) void {
            const slot: *HostSlot = @ptrCast(@alignCast(raw));
            _ = slot.enterTerminated();
        }
        fn forSlot(tr: *Trace, slot: *HostSlot) FinalizeOps {
            return .{
                .sch = tr,
                .slot = slot,
                .prefix_committed = &slot.prefix_committed,
                .state_released = &slot.state_released,
                .begin_turn = beginTurn,
                .close_prefill = closePrefill,
                .commit = commit,
                .release = release,
                .enter_terminated = enterTerminated,
            };
        }
    };

    var model = hostTestModel();

    // 1. Prefill abort (`error.Cancelled`): closes SlotPrefill -> commits salvage -> releases state -> terminates; repeat is no-op.
    {
        var tr = Trace{};
        Ops.trace = &tr;
        var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
        var drv: SlotPrefill = undefined;
        s.setPrefillDriver(&drv);
        s.cancelledPrefillSink().* = .{ .forwarded = 512 };
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = true, .release_reason = "cancelled" });
        try testing.expectEqual(@as(u32, 1), tr.closes);
        try testing.expect(s.prefillDriver() == null);
        try testing.expect(s.prefix_committed);
        try testing.expect(s.state_released);
        try testing.expectEqual(std.meta.Tag(HostSlot.ExecPhase).terminated, std.meta.activeTag(s.exec_phase));
        try testing.expectEqualStrings("PCR", tr.str());

        // Subsequent cleanup call is strictly idempotent.
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = true, .release_reason = "slot cleanup" });
        try testing.expectEqualStrings("PCR", tr.str());
    }

    // 2. EOS / timeout / decode completion: commit strictly before release, second finalize no-ops.
    for ([_][]const u8{ "stop", "length", "timeout" }) |reason| {
        var tr = Trace{};
        Ops.trace = &tr;
        var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
        const dec = s.enterDecodingWith(HostSalvageSpy.deinit);
        dec.was_pad_only = false;
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = true, .release_reason = reason });
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = true, .release_reason = "slot cleanup" });
        try testing.expectEqualStrings("CR", tr.str());
        try testing.expect(!s.wasPadOnly());
    }

    // 3. Error path: releases without committing, then cleanup no-ops.
    {
        var tr = Trace{};
        Ops.trace = &tr;
        var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
        defer if (s.error_code) |c| if (c.ptr != static_error_name.ptr) testing.allocator.free(c);
        var drv: SlotPrefill = undefined;
        s.setPrefillDriver(&drv);
        s.markError("OutOfMemory");
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = false, .release = true, .release_reason = "prefill error" });
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = false, .release = true, .release_reason = "slot cleanup" });
        try testing.expectEqualStrings("PR", tr.str());
        try testing.expect(!s.prefix_committed);
        try testing.expect(s.state_released);
    }

    // 4. Non-shared decode cancel: cull releases first (`commit=false`), cleanup commits later once (`commit=true`).
    {
        var tr = Trace{};
        Ops.trace = &tr;
        var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
        const dec = s.enterDecodingWith(HostSalvageSpy.deinit);
        dec.was_pad_only = false;
        s.cancel();
        // Cull releases state and transitions to `.terminated` while preserving `was_pad_only == false`.
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = false, .release = true, .release_reason = "slot release" });
        try testing.expectEqualStrings("R", tr.str());
        try testing.expect(!s.prefix_committed);
        try testing.expect(s.state_released);
        try testing.expect(!s.wasPadOnly());
        // Cleanup commits once and skips redundant release.
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = false });
        runFinalizeOnce(Ops.forSlot(&tr, &s), .{ .commit = true, .release = true, .release_reason = "slot cleanup" });
        try testing.expectEqualStrings("RC", tr.str());
        try testing.expect(s.prefix_committed);
    }
}

test "slot: finalizeSlotOnce preserves heldExclusive, record_held/may_continue, and in_pass guard invariants" {
    const DummyOps = struct {
        fn closePrefill(raw: *anyopaque) void {
            const slot: *HostSlot = @ptrCast(@alignCast(raw));
            if (slot.prefillDriver() != null) {
                slot.setPrefillDriver(null);
            }
        }
        fn commit(_: ?*anyopaque, _: *anyopaque) void {}
        fn release(_: *anyopaque, _: []const u8) void {}
        fn enterTerminated(raw: *anyopaque) void {
            const slot: *HostSlot = @ptrCast(@alignCast(raw));
            _ = slot.enterTerminated();
        }
        fn forSlot(slot: *HostSlot) FinalizeOps {
            return .{
                .slot = slot,
                .prefix_committed = &slot.prefix_committed,
                .state_released = &slot.state_released,
                .close_prefill = closePrefill,
                .commit = commit,
                .release = release,
                .enter_terminated = enterTerminated,
            };
        }
    };

    // Invariant A: `heldExclusive` over prefilling, decoding, and intrusive `cleanup_head`.
    // Cancelled exclusive slots still hold admission (`!finished and error_code == null`) across
    // cull/complete until drained; finished or errored slots release admission immediately.
    {
        var excl_model = hostTestModel();
        var pre = HostSlot.initForTest(testing.io, testing.allocator, &excl_model);
        _ = pre.beginPrefill();
        var dec_live = HostSlot.initForTest(testing.io, testing.allocator, &excl_model);
        _ = dec_live.enterDecodingWith(HostSalvageSpy.deinit);
        var dec_cancelled = HostSlot.initForTest(testing.io, testing.allocator, &excl_model);
        _ = dec_cancelled.enterDecodingWith(HostSalvageSpy.deinit);
        dec_cancelled.cancel();
        runFinalizeOnce(DummyOps.forSlot(&dec_cancelled), .{ .commit = false, .release = true });
        // Cancelled slot has finalized state release, yet remains uncommitted/unfinished in cleanup_head.
        var finished_q = HostSlot.initForTest(testing.io, testing.allocator, &excl_model);
        _ = finished_q.enterDecodingWith(HostSalvageSpy.deinit);
        runFinalizeOnce(DummyOps.forSlot(&finished_q), .{ .commit = true, .release = true });
        finished_q.markFinished("stop");
        var errored_q = HostSlot.initForTest(testing.io, testing.allocator, &excl_model);
        defer if (errored_q.error_code) |c| if (c.ptr != static_error_name.ptr) testing.allocator.free(c);
        errored_q.markError("TensorFailure");
        runFinalizeOnce(DummyOps.forSlot(&errored_q), .{ .commit = false, .release = true });

        // Link cleanup_head: dec_cancelled -> finished_q -> errored_q.
        dec_cancelled.cleanup_next = &finished_q;
        finished_q.cleanup_next = &errored_q;
        errored_q.cleanup_next = null;

        const pre_list = [_]*const HostSlot{&pre};
        const dec_list = [_]*const HostSlot{&dec_live};
        var held: usize = 0;
        for ([_][]const *const HostSlot{ &pre_list, &dec_list }) |list| {
            for (list) |s| {
                if (sched_policy.holdsAdmission(s.finished, s.error_code != null) and s.model == &excl_model) held += 1;
            }
        }
        var cur: ?*const HostSlot = &dec_cancelled;
        while (cur) |s| : (cur = s.cleanup_next) {
            if (sched_policy.holdsAdmission(s.finished, s.error_code != null) and s.model == &excl_model) held += 1;
        }
        // pre + dec_live + dec_cancelled (3); finished_q and errored_q do not hold admission.
        try testing.expectEqual(@as(usize, 3), held);
    }

    // Invariant B: `may_continue` / `record_held` survives `runFinalizeOnce` and counts once across
    // hold -> settleHeld, hold -> handOver, and non-stop finish.
    {
        const Recorder = struct {
            counted: u32 = 0,
            fn finish(self: *@This(), slot: *HostSlot, reason: []const u8) void {
                runFinalizeOnce(DummyOps.forSlot(slot), .{ .commit = true, .release = true, .release_reason = reason });
                if (slot.may_continue and std.mem.eql(u8, reason, "stop")) {
                    slot.record_held = true;
                } else if (!slot.metrics_recorded) {
                    slot.metrics_recorded = true;
                    self.counted += 1;
                }
                slot.markFinished(reason);
            }
            fn settleHeld(self: *@This(), slot: *HostSlot) void {
                if (!slot.record_held) return;
                slot.record_held = false;
                if (!slot.metrics_recorded) {
                    slot.metrics_recorded = true;
                    self.counted += 1;
                }
            }
            fn handOver(slot: *HostSlot) void {
                slot.record_held = false;
                slot.metrics_recorded = true;
            }
            fn cleanupCount(self: *@This(), slot: *HostSlot) void {
                runFinalizeOnce(DummyOps.forSlot(slot), .{ .commit = false, .release = true });
                if (!slot.metrics_recorded) {
                    slot.metrics_recorded = true;
                    self.counted += 1;
                }
            }
        };

        var model = hostTestModel();
        var rec = Recorder{};
        // Case 1: may_continue stop -> held -> settled by conn thread -> cleanup skips.
        var s_settle = HostSlot.initForTest(testing.io, testing.allocator, &model);
        s_settle.may_continue = true;
        _ = s_settle.enterDecodingWith(HostSalvageSpy.deinit);
        rec.finish(&s_settle, "stop");
        try testing.expect(s_settle.record_held and !s_settle.metrics_recorded);
        try testing.expectEqual(@as(u32, 0), rec.counted);
        rec.settleHeld(&s_settle);
        rec.settleHeld(&s_settle);
        rec.cleanupCount(&s_settle);
        try testing.expectEqual(@as(u32, 1), rec.counted);

        // Case 2: may_continue stop -> held -> handed over to continuation -> cleanup skips head.
        var s_cont = HostSlot.initForTest(testing.io, testing.allocator, &model);
        s_cont.may_continue = true;
        _ = s_cont.enterDecodingWith(HostSalvageSpy.deinit);
        rec.finish(&s_cont, "stop");
        try testing.expect(s_cont.record_held);
        Recorder.handOver(&s_cont);
        rec.cleanupCount(&s_cont);
        try testing.expectEqual(@as(u32, 1), rec.counted);

        // Case 3: may_continue length -> NOT held, counted immediately once.
        var s_len = HostSlot.initForTest(testing.io, testing.allocator, &model);
        s_len.may_continue = true;
        _ = s_len.enterDecodingWith(HostSalvageSpy.deinit);
        rec.finish(&s_len, "length");
        try testing.expect(!s_len.record_held and s_len.metrics_recorded);
        rec.cleanupCount(&s_len);
        try testing.expectEqual(@as(u32, 2), rec.counted);
    }

    // Invariant C: `in_pass` blocks a concurrent waiter until `runFinalizeOnce` finishes and
    // `leavePass` drops `in_pass` to 0 and wakes `pass_cond`.
    {
        var model = hostTestModel();
        var s = HostSlot.initForTest(testing.io, testing.allocator, &model);
        _ = s.enterDecodingWith(HostSalvageSpy.deinit);
        _ = s.in_pass.fetchAdd(1, .seq_cst);

        const Sync = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            waiters: std.atomic.Value(u32) = .init(0),
            finalized_before_wake: bool = false,
            slot: *HostSlot,

            fn waiter(self: *@This()) void {
                self.mu.lockUncancelable(testing.io);
                defer self.mu.unlock(testing.io);
                if (self.slot.in_pass.load(.acquire) != 0) {
                    _ = self.waiters.fetchAdd(1, .seq_cst);
                    defer _ = self.waiters.fetchSub(1, .seq_cst);
                    while (self.slot.in_pass.load(.seq_cst) != 0) {
                        self.cond.waitUncancelable(testing.io, &self.mu);
                    }
                }
                self.finalized_before_wake = self.slot.state_released and
                    std.meta.activeTag(self.slot.exec_phase) == .terminated;
            }
        };

        var sync = Sync{ .slot = &s };
        const t = try std.Thread.spawn(.{}, Sync.waiter, .{&sync});
        var wait: @import("../test_wait.zig").Bounded = .{ .what = "slot in_pass waiter" };
        while (sync.waiters.load(.seq_cst) == 0) try wait.tick();

        // Inference thread runs finalization while holding `in_pass == 1`, then releases pass.
        runFinalizeOnce(DummyOps.forSlot(&s), .{ .commit = true, .release = true, .release_reason = "stop" });
        s.markFinished("stop");
        if (s.in_pass.fetchSub(1, .seq_cst) == 1 and sync.waiters.load(.seq_cst) > 0) {
            sync.mu.lockUncancelable(testing.io);
            sync.cond.broadcast(testing.io);
            sync.mu.unlock(testing.io);
        }
        t.join();
        try testing.expect(sync.finalized_before_wake);
        try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    }
}

/// Shared dummy `LoadedModel` for host-tier unit tests that construct a `Slot` via `initForTest`.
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

test "slot: installRespelledPrompt replaces prompt and media coordinates without leaking" {
    const a = testing.allocator;
    var model = hostTestModel();
    const orig_chain = [_]prefix_policy.MediaSpan{
        .{ .start = 4, .len = 2, .key = 0x1111 },
        .{ .start = 9, .len = 3, .key = 0x2222 },
    };
    var slot_val = HostSlot.initForTest(testing.io, a, &model);
    slot_val.full_prompt = try a.dupe(u32, &.{ 1, 2, 3, 4, 500, 500, 7, 8, 9, 500, 500, 500 });
    slot_val.media_chain = try a.dupe(prefix_policy.MediaSpan, &orig_chain);
    slot_val.max_tokens = 10;
    slot_val.vision_key = 0x2222;
    slot_val.prefill_progress.total.store(slot_val.full_prompt.len, .release);
    const slot = &slot_val;
    defer {
        a.free(slot.full_prompt);
        a.free(slot.media_chain);
    }
    slot.media_start = 4;

    // 1. Replacing prompt + media_chain + media_start + max_tokens frees old buffers and updates total.
    const next_tokens = try a.dupe(u32, &.{ 1, 2, 30, 31, 4, 500, 500, 7, 8, 9, 500, 500, 500 });
    const next_chain = try a.dupe(prefix_policy.MediaSpan, &.{
        .{ .start = 5, .len = 2, .key = 0x1111 },
        .{ .start = 10, .len = 3, .key = 0x2222 },
    });
    slot.installRespelledPrompt(next_tokens, next_chain, 5, 9);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 30, 31, 4, 500, 500, 7, 8, 9, 500, 500, 500 }, slot.full_prompt);
    try testing.expectEqual(@as(usize, 2), slot.media_chain.len);
    try testing.expectEqual(@as(usize, 5), slot.media_chain[0].start);
    try testing.expectEqual(@as(usize, 2), slot.media_chain[0].len);
    try testing.expectEqual(@as(u64, 0x1111), slot.media_chain[0].key);
    try testing.expectEqual(@as(usize, 10), slot.media_chain[1].start);
    try testing.expectEqual(@as(usize, 3), slot.media_chain[1].len);
    try testing.expectEqual(@as(u64, 0x2222), slot.media_chain[1].key);
    try testing.expectEqual(@as(?usize, 5), slot.media_start);
    try testing.expectEqual(@as(u64, 0x2222), slot.vision_key);
    try testing.expectEqual(@as(u32, 9), slot.max_tokens);
    try testing.expectEqual(@as(u64, 13), slot.prefill_progress.total.load(.acquire));

    // 2. Passing null `next_chain` keeps the existing `media_chain` intact while updating prompt & media_start.
    const third_tokens = try a.dupe(u32, &.{ 1, 2, 30, 31, 32, 4, 500, 500, 7, 8, 9, 500, 500, 500 });
    slot.installRespelledPrompt(third_tokens, null, 6, 8);
    try testing.expectEqual(@as(usize, 14), slot.full_prompt.len);
    try testing.expectEqual(@as(usize, 2), slot.media_chain.len);
    try testing.expectEqual(@as(?usize, 6), slot.media_start);
    try testing.expectEqual(@as(u32, 8), slot.max_tokens);
    try testing.expectEqual(@as(u64, 14), slot.prefill_progress.total.load(.acquire));
}

test "repro: generate commitForcedTokens checks stop on pending==null spec/batched exit" {
    const a = testing.allocator;
    const eos = [_]u32{2};
    const forced = [_]u32{ 99, 100 };

    // 1. Pending EOS with pending == null (spec/batched exit): must stop without forwarding or emitting.
    {
        var gen: Generator = undefined;
        gen.pending = null;
        gen.next_token_id = 2;
        gen.eos_token_ids = &eos;
        gen.step = 5;
        gen.max_tokens = 100;
        gen.completion_tokens = 5;
        gen.consecutive_pad = 0;
        gen.done = false;
        gen.finish_reason = "stop";
        gen.finish_details = null;
        gen.stop_token = null;
        gen.timeout_ns = 0;
        gen.generated_ids = .empty;
        gen.stall = .{};
        defer gen.generated_ids.deinit(a);

        const res = try gen.commitForcedTokens(a, &forced);
        defer a.free(res.emitted);
        try testing.expect(res.stopped);
        try testing.expectEqual(@as(usize, 0), res.emitted.len);
        try testing.expect(gen.done);
        try testing.expectEqualStrings("stop", gen.finish_reason);
        try testing.expectEqual(@as(?u32, 2), gen.stop_token);
        try testing.expectEqual(@as(u32, 5), gen.step);
        try testing.expectEqual(@as(usize, 0), gen.generated_ids.items.len);
    }

    // 2. step == max_tokens with pending == null: must stop with finish_reason="length".
    {
        var gen: Generator = undefined;
        gen.pending = null;
        gen.next_token_id = 42;
        gen.eos_token_ids = &eos;
        gen.step = 10;
        gen.max_tokens = 10;
        gen.completion_tokens = 10;
        gen.consecutive_pad = 0;
        gen.done = false;
        gen.finish_reason = "stop";
        gen.finish_details = null;
        gen.stop_token = null;
        gen.timeout_ns = 0;
        gen.generated_ids = .empty;
        gen.stall = .{};
        defer gen.generated_ids.deinit(a);

        const res = try gen.commitForcedTokens(a, &forced);
        defer a.free(res.emitted);
        try testing.expect(res.stopped);
        try testing.expectEqual(@as(usize, 0), res.emitted.len);
        try testing.expect(gen.done);
        try testing.expectEqualStrings("length", gen.finish_reason);
        try testing.expectEqual(@as(?u32, null), gen.stop_token);
        try testing.expectEqual(@as(u32, 10), gen.step);
        try testing.expectEqual(@as(usize, 0), gen.generated_ids.items.len);
    }

    // 3. 3rd consecutive pad (token 0) with pending == null: must stop without emitting pad or forced tokens.
    {
        var gen: Generator = undefined;
        gen.pending = null;
        gen.next_token_id = 0;
        gen.eos_token_ids = &eos;
        gen.step = 5;
        gen.max_tokens = 100;
        gen.completion_tokens = 5;
        gen.consecutive_pad = 2;
        gen.done = false;
        gen.finish_reason = "stop";
        gen.finish_details = null;
        gen.stop_token = null;
        gen.timeout_ns = 0;
        gen.generated_ids = .empty;
        gen.stall = .{};
        defer gen.generated_ids.deinit(a);

        const res = try gen.commitForcedTokens(a, &forced);
        defer a.free(res.emitted);
        try testing.expect(res.stopped);
        try testing.expectEqual(@as(usize, 0), res.emitted.len);
        try testing.expect(gen.done);
        try testing.expectEqualStrings("stop", gen.finish_reason);
        try testing.expectEqual(@as(?u32, 0), gen.stop_token);
        try testing.expectEqual(@as(u32, 5), gen.step);
        try testing.expectEqual(@as(usize, 0), gen.generated_ids.items.len);
    }
}

test "repro: spec logprobs and tiny residual host-tier parity (V1-29, V1-33, V1-34)" {
    const a = testing.allocator;
    const spec_commit = @import("../spec/commit.zig");

    // V1-29: chosen_id past defined_vocab must return -1e9, never positive logprob.
    const padded = [_]f32{ 1.0, 3.0, 2.0, 100.0 };
    const oob = try generate_mod.computeTokenLogprobFromSlice(a, &padded, 3, 2, 3);
    defer oob.deinit(a);
    try testing.expectEqual(@as(f64, -1e9), oob.logprob);

    // V1-34: large tied logits preserve -log(2) in both chosen logprob and top entries.
    const tied = [_]f32{ 1e20, 1e20 };
    const lp = try generate_mod.computeTokenLogprobFromSlice(a, &tied, 0, 2, 2);
    defer lp.deinit(a);
    try testing.expectApproxEqAbs(@log(@as(f64, 0.5)), lp.logprob, 1e-12);
    try testing.expectApproxEqAbs(@log(@as(f64, 0.5)), lp.top[0].logprob, 1e-12);
    try testing.expectApproxEqAbs(@log(@as(f64, 0.5)), lp.top[1].logprob, 1e-12);

    // V1-33: tiny positive residual <= 1e-12 samples positive-residual token 2 across dense & sparse paths.
    const p_dense_l = [_]f32{ 0.0, -200.0, -27.8, -200.0 };
    const q_dense_l = [_]f32{ 0.0, -27.8, -200.0, -200.0 };
    const v_dense = p_dense_l ++ p_dense_l;
    const rv_dense = try spec_commit.rejectionSampleVerdict(a, &v_dense, &q_dense_l, &.{1}, p_dense_l.len, .{ .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 }, null, 42, 0);
    try testing.expectEqual(@as(u32, 0), rv_dense.accepted);
    try testing.expectEqual(@as(u32, 2), rv_dense.pending);

    const p_sparse_l = [_]f32{ 0.0, -200.0, -27.8, -200.0, -300.0 };
    const q_sparse_l = [_]f32{ 0.0, -27.8, -200.0, -200.0, -300.0 };
    const v_sparse = p_sparse_l ++ p_sparse_l;
    const rv_sparse = try spec_commit.rejectionSampleVerdict(a, &v_sparse, &q_sparse_l, &.{1}, p_sparse_l.len, .{ .temperature = 1.0, .top_k = 4, .top_p = 1.0, .min_p = 0.0 }, null, 42, 0);
    try testing.expectEqual(@as(u32, 0), rv_sparse.accepted);
    try testing.expectEqual(@as(u32, 2), rv_sparse.pending);
}
