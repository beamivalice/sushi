//! Arch-facing scheduler data types and zero-allocation slot/model views.
//!
//! Imported by `src/<arch>/*_sched.zig`, `src/arch/cooler_kit.zig`, `src/group_sched.zig`,
//! `src/arch/vtable.zig`, and `src/arch/sched.zig`. NEVER imports `src/scheduler.zig`,
//! `src/scheduler/*`, `src/model_registry.zig`, `src/arch/registry.zig`, or any `src/<arch>/`.
const std = @import("std");
const handles = @import("handles.zig");
const meta = @import("meta.zig");
const prefix_aux = @import("prefix_aux_types.zig");
const model = @import("../model.zig");
const trunk = @import("../trunk.zig");
const model_handle = @import("../model_handle.zig");
const generate = @import("../generate.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const prefix_policy = @import("../prefix_policy.zig");
const sampler = @import("../sampler.zig");
const sched_policy = @import("../sched_policy.zig");

pub const Tag = meta.Tag;
pub const NativeRequest = handles.SlotRequest;
pub const TickClass = sched_policy.TickClass;

/// Whether and when an arch records a thought restore point behind `</think>`.
pub const ThoughtPoint = enum {
    off,
    always,
    /// Only a request that runs the arch's MTP head.
    with_mtp,
};

/// Per-config facts the scheduler reads on every tick, so a slot holds them from admission (`Slot.facts`).
pub const Facts = struct {
    /// Batched rows pad to the attention layers' true kv length, and the pad-waste cap sorts by it.
    long_ctx: bool = false,
    /// With an SSD tier behind the cache, a request lists at most `SSM_RESIDENT_MAX` checkpoints.
    caps_ssm_checkpoints: bool = false,
    thought_point: ThoughtPoint = .off,
    /// Admission bills the request's recurrent checkpoints, and fewer where they do not fit.
    bills_checkpoints: bool = false,
    /// A write-through prefill moves each checkpoint to SSD and drops its RAM copy.
    releases_checkpoints: bool = false,
    /// A restore point is a full copy of the state, so it goes to SSD however short the new span.
    always_write_through: bool = false,
    /// The rows one batched forward carries, when the arch bounds it (`rowCap`).
    row_cap: ?usize = null,
    /// A batched group's forward pads every slot to the longest (`padsBatch`).
    pads_batch: bool = true,
};

/// The batched kernel a group takes this tick. `arm` is the arch's own id for it, handed back to `batchedForward`.
pub const BatchArm = struct {
    arm: u8 = 0,
    /// Rows are positioned by each slot's `moe_seq_offset`, not by `cache.step`.
    moe_positions: bool = true,
    /// The batched forward leaves each slot's `moe_seq_offset` where it was; the tick moves it by one.
    advances_offset: bool = true,
};

/// Where a hot-cache lookup restores an arch whose state is not the slot's SSM entries.
pub const RestoreTarget = struct {
    rec: pc.Recurrent,
    /// The restore carries the MTP head's history.
    takes_mtp: bool = false,
    /// The restore log line's prefix.
    log_tag: []const u8 = "[prefix]",
};

/// Serving memory requirement summary computed during model preflight/load.
pub const LoadServingBill = struct {
    requested_context: u32,
    needed: u64,
    max_context: u32,
    kv_bits: u64,
    chunk: u64,
};

/// Callback computing a model's serving memory requirement at a given budget.
pub const LoadServingBillFn = *const fn (config: *const model.ModelConfig, budget: u64) ?LoadServingBill;

/// What a loaded model's cold-load bill needs from the loader.
pub const ColdLoad = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *model.ModelConfig,
    path: []const u8,
    load_vision: bool,
    mtp_on: bool,
    load_serving_bill: ?LoadServingBillFn = null,
};

/// The committed MTP head of an arch whose head rides the trunk's own cache.
pub const HeadParts = struct {
    entry: ?*const trunk.SSMCacheEntry = null,
    pos_base: c_int = 0,
    marks: []const prefix_aux.QsaHeadMark = &.{},
};

/// What one forward of a Sushi Cooler load carries: its rows, and at one, why.
pub const CoolerRows = struct {
    rows: usize,
    /// Why the load serves one row; null when it serves more.
    why: ?[]const u8 = null,
    /// What serving more rows costs or changes, for the load line; null when nothing.
    note: ?[]const u8 = null,
};

/// An arch-explicit decode row cap below the hardware joined-row ceiling (`hwJoinedRowsMax`), with the reason.
pub const RowCapOverride = struct {
    rows: usize,
    why: []const u8,
};

/// Hardware ceiling on joined decode rows:
/// 64 with matrix units (NAX; EXL3 chunks 17..64 over its 16-row BF16 / 32-row INT8 arms), 16 without (SIMD).
pub fn hwJoinedRowsMax() usize {
    return @intCast(@import("sushi_trellis").project_rows.rowsMax(.{ .exact = true, .wide = true }));
}

/// Extra working-set headroom multiplier for uncached experts on streamed MoE caches.
pub const streamed_cold_headroom: usize = 3;

/// Maximum joined decode rows for a streamed Cooler load whose expert cache holds `slots` experts per layer.
pub fn streamedRowsCap(experts: usize, top_k: usize, slots: usize, hw_max: usize) usize {
    if (experts == 0 or top_k == 0 or hw_max <= 1) return 1;
    const cold_excess = (experts -| slots) -| top_k;
    const per_row = top_k + (streamed_cold_headroom * top_k * cold_excess) / experts;
    const by_slots = slots / per_row;
    if (by_slots < 2) return 1;
    return @min(hw_max, by_slots);
}

/// Inputs to `joinedCoolerRows`: the single row-width & streamed-cap policy for Cooler loads that join decode rows.
pub const JoinedRowsSpec = struct {
    expert_resident: bool,
    experts: usize,
    top_k: usize,
    cache_slots: usize,
    on_engine: bool,
    width_exact: bool = true,
    width_exact_why: []const u8 = "",
    override: ?RowCapOverride = null,
    resident_note: ?[]const u8 = null,
    streamed_note: ?[]const u8 = null,
    streamed_why: []const u8,
    mlx_why: []const u8,
};

/// Shared row-width & streamed-cap policy for Cooler loads that join concurrent decode rows.
pub fn joinedCoolerRows(spec: JoinedRowsSpec) CoolerRows {
    const hw_max = hwJoinedRowsMax();
    const hw = if (spec.override) |ov| @min(hw_max, ov.rows) else hw_max;
    const stream_cap = if (!spec.expert_resident)
        streamedRowsCap(spec.experts, spec.top_k, spec.cache_slots, hw_max)
    else
        hw_max;
    if (!spec.expert_resident and stream_cap <= 1) return .{ .rows = 1, .why = spec.streamed_why };
    if (!spec.on_engine) return .{ .rows = 1, .why = spec.mlx_why };
    if (!spec.width_exact) return .{ .rows = 1, .why = spec.width_exact_why };
    if (hw <= 1) return .{ .rows = 1, .why = if (spec.override) |ov| ov.why else spec.mlx_why };
    return .{
        .rows = if (!spec.expert_resident) @min(stream_cap, hw) else hw,
        .note = if (!spec.expert_resident) spec.streamed_note else spec.resident_note,
    };
}

/// What admission asks a model's parked state for: the bytes a waiting request is short of, and its prompt, whose own
/// conversation an arch that parks several gives up last.
pub const ParkedAsk = struct {
    bytes: u64 = std.math.maxInt(u64),
    prompt: []const u32 = &.{},
    has_tools: bool = false,
    media_limits: kv_disk_cache.MediaLimits = .{},
    kv: ?kv_quant.KVQuantConfig = null,
    protect_ids: []const u64 = &.{},
};

/// Minimal scheduler context passed to arch `publishLive` hooks without exposing `*Scheduler`.
pub const PublishCtx = struct {
    io: std.Io,
    live_unflushed: *std.atomic.Value(bool),
};

/// Minimal scheduler context passed to arch `batchedForward` hooks without exposing `*Scheduler`.
pub const BatchCtx = struct {
    io: std.Io,
    sch_raw: ?*anyopaque = null,
    publish_spec_block_fn: ?*const fn (sch_raw: *anyopaque, slot_raw: *anyopaque, gen: *generate.Generator, tokens: []const u32) void = null,

    pub fn publishSpeculativeBlock(self: BatchCtx, slot: *SlotView, gen: *generate.Generator, tokens: []const u32) void {
        if (self.publish_spec_block_fn) |f| {
            if (self.sch_raw) |sr| f(sr, slot.raw, gen, tokens);
        }
    }
};

/// Minimal view of a `model_registry.LoadedModel` passed across the arch boundary without importing `model_registry.zig`.
pub const LoadedView = struct {
    raw: ?*anyopaque = null,
    config: ?*const model.ModelConfig = null,
    trunk: ?*trunk.Trunk = null,
    prefix_cache: ?*pc.HotPrefixCache = null,
    tokenizer: ?*const @import("../text/tokenizer.zig").Tokenizer = null,
    sync_parked_fn: ?*const fn (*anyopaque) void = null,

    pub fn syncParked(self: LoadedView) void {
        if (self.sync_parked_fn) |f| {
            if (self.raw) |r| f(r);
        }
    }
};

/// Minimal stack-constructed view of a `scheduler.Slot` passed across the arch boundary.
/// Arch schedulers and `group_sched` operate purely on `*SlotView` / `*const SlotView`,
/// never importing `src/scheduler.zig`, `src/scheduler/*`, or `src/model_registry.zig`.
pub const SlotView = struct {
    /// Underlying `*Slot` pointer (opaque identity for checkout/owner comparison).
    raw: *anyopaque,
    /// Original index inside the caller's batch slice (used by `arch/sched.batchedForward` to map back).
    orig_idx: u16 = 0,
    model: LoadedView = .{},
    allocator: std.mem.Allocator = undefined,
    eos_token_ids: []const u32 = &.{},
    request_id: u64 = 0,
    cache: *trunk.KVCache,
    moe_seq_offset: *usize,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    request: *?NativeRequest,
    ctx: *model_handle.ForwardCtx,
    legacy_gen: *?generate.Generator,
    full_prompt: []const u32 = &.{},
    sampling: sampler.SamplingParams = .{},
    max_tokens: u32 = 0,
    has_tools: bool = false,
    enable_thinking: bool = false,
    enable_mtp: bool = false,
    has_mtp: bool = false,
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    media_start: ?usize = null,
    media_chain: []const prefix_policy.MediaSpan = &.{},
    mrope_pos: ?[]const i32 = null,
    has_vision_embeddings: bool = false,
    has_deferred_media: bool = false,
    prefill_driver_started: bool = false,
    prefill_hot_matched: bool = false,
    /// Mutable pointer to `slot.exec_phase.prefilling.skip_prefix_cache` when in `.prefilling`, else null.
    skip_prefix_cache: ?*bool = null,
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    top_logprobs: ?u32 = null,
    error_code: *?[]const u8,
    cancelled: *const std.atomic.Value(bool),
    is_decoding: bool = true,
    finished: bool = false,
    cached_tokens: usize = 0,
    /// `slot.ledger.?.state()` when a ledger reservation is attached, else 0.
    ledger_state_bytes: u64 = 0,
    /// Callback forwarding `slot.setFusedSample(tok)` back onto the concrete `Slot`.
    set_fused_sample_fn: ?*const fn (raw: *anyopaque, token: ?i32) void = null,

    pub fn decodeState(self: *SlotView) ?*generate.Generator {
        return if (self.legacy_gen.*) |*g| g else null;
    }

    pub fn decodeStateConst(self: *const SlotView) ?*const generate.Generator {
        return if (self.legacy_gen.*) |*g| g else null;
    }

    pub fn activeSampling(self: *const SlotView) sampler.SamplingParams {
        return if (self.decodeStateConst()) |g| g.sampling else self.sampling;
    }

    pub fn epochMoved(self: *const SlotView) bool {
        return if (self.decodeStateConst()) |g| g.epoch_moved else false;
    }

    pub fn setFusedSample(self: *SlotView, token: ?i32) void {
        if (self.set_fused_sample_fn) |f| f(self.raw, token);
    }

    pub fn asConst(self: *const SlotView) SlotConstView {
        return .{
            .orig_idx = self.orig_idx,
            .model = self.model,
            .request_id = self.request_id,
            .cache = self.cache,
            .moe_seq_offset = self.moe_seq_offset,
            .ssm_entries = self.ssm_entries,
            .request = self.request,
            .ctx = self.ctx,
            .legacy_gen = self.legacy_gen,
            .full_prompt = self.full_prompt,
            .sampling = self.sampling,
            .max_tokens = self.max_tokens,
            .has_tools = self.has_tools,
            .enable_thinking = self.enable_thinking,
            .enable_mtp = self.enable_mtp,
            .has_mtp = self.has_mtp,
            .vision_key = self.vision_key,
            .media_start = self.media_start,
            .media_chain = self.media_chain,
            .mrope_pos = self.mrope_pos,
            .has_vision_embeddings = self.has_vision_embeddings,
            .has_deferred_media = self.has_deferred_media,
            .prefill_driver_started = self.prefill_driver_started,
            .prefill_hot_matched = self.prefill_hot_matched,
            .restored_disk = self.restored_disk,
            .top_logprobs = self.top_logprobs,
            .cancelled = self.cancelled,
            .is_decoding = self.is_decoding,
            .finished = self.finished,
            .cached_tokens = self.cached_tokens,
            .ledger_state_bytes = self.ledger_state_bytes,
        };
    }
};

/// Read-only view of a `Slot` constructed from `*const Slot` without `@constCast`.
pub const SlotConstView = struct {
    orig_idx: u16 = 0,
    model: LoadedView = .{},
    allocator: std.mem.Allocator = undefined,
    eos_token_ids: []const u32 = &.{},
    request_id: u64 = 0,
    cache: *const trunk.KVCache,
    moe_seq_offset: *const usize,
    ssm_entries: ?[]const trunk.SSMCacheEntry = null,
    request: *const ?NativeRequest,
    ctx: *const model_handle.ForwardCtx,
    legacy_gen: *const ?generate.Generator,
    full_prompt: []const u32 = &.{},
    sampling: sampler.SamplingParams = .{},
    max_tokens: u32 = 0,
    has_tools: bool = false,
    enable_thinking: bool = false,
    enable_mtp: bool = false,
    has_mtp: bool = false,
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    media_start: ?usize = null,
    media_chain: []const prefix_policy.MediaSpan = &.{},
    mrope_pos: ?[]const i32 = null,
    has_vision_embeddings: bool = false,
    has_deferred_media: bool = false,
    prefill_driver_started: bool = false,
    prefill_hot_matched: bool = false,
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    top_logprobs: ?u32 = null,
    cancelled: *const std.atomic.Value(bool),
    is_decoding: bool = true,
    finished: bool = false,
    cached_tokens: usize = 0,
    ledger_state_bytes: u64 = 0,

    pub fn decodeStateConst(self: *const SlotConstView) ?*const generate.Generator {
        return if (self.legacy_gen.*) |*g| g else null;
    }

    pub fn activeSampling(self: *const SlotConstView) sampler.SamplingParams {
        return if (self.decodeStateConst()) |g| g.sampling else self.sampling;
    }

    pub fn epochMoved(self: *const SlotConstView) bool {
        return if (self.decodeStateConst()) |g| g.epoch_moved else false;
    }
};

pub const RequestChunkFn = *const fn (
    config: *const model.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
) u32;
