//! Arch-facing scheduler data types and zero-allocation slot/model views.
//!
//! Imported by `src/<arch>/*_sched.zig`, `src/arch/cooler_kit.zig`, `src/group_sched.zig`,
//! `src/arch/vtable.zig`, and `src/arch/sched.zig`. NEVER imports `src/scheduler.zig`,
//! `src/scheduler/*`, `src/model_registry.zig`, `src/arch/registry.zig`, or any `src/<arch>/`.
const std = @import("std");
const sched_abi = @import("sched_abi.zig");
const model = @import("../model.zig");
const trunk = @import("../trunk.zig");
const model_handle = @import("../model_handle.zig");
const generate = @import("../generate.zig");
const pc = @import("../prefix_cache_client.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const prefix_policy = @import("../prefix_policy.zig");
const sampler = @import("../sampler_types.zig");

pub const Tag = sched_abi.Tag;
pub const NativeRequest = sched_abi.NativeRequest;
pub const TickClass = sched_abi.TickClass;
pub const BatchCtxOpaque = sched_abi.BatchCtxOpaque;
pub const LoadedViewOpaque = sched_abi.LoadedViewOpaque;
pub const SlotViewOpaque = sched_abi.SlotViewOpaque;
pub const SlotConstViewOpaque = sched_abi.SlotConstViewOpaque;
pub const ThoughtPoint = sched_abi.ThoughtPoint;
pub const Facts = sched_abi.Facts;
pub const BatchArm = sched_abi.BatchArm;
pub const RestoreTarget = sched_abi.RestoreTarget;
pub const LoadServingBill = sched_abi.LoadServingBill;
pub const LoadServingBillFn = sched_abi.LoadServingBillFn;
pub const ColdLoad = sched_abi.ColdLoad;
pub const HeadParts = sched_abi.HeadParts;
pub const CoolerRows = sched_abi.CoolerRows;
pub const RowCapOverride = sched_abi.RowCapOverride;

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

pub const ParkedAsk = sched_abi.ParkedAsk;
pub const PublishCtx = sched_abi.PublishCtx;

/// Minimal scheduler context passed to arch `batchedForward` hooks without exposing `*Scheduler`.
pub const BatchCtx = struct {
    pub inline fn toOpaqueConst(self: *const BatchCtx) *const BatchCtxOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaqueConst(p: *const BatchCtxOpaque) *const BatchCtx {
        return @ptrCast(@alignCast(p));
    }

    io: std.Io,
    sch_raw: ?*anyopaque = null,
    publish_spec_block_fn: ?*const fn (sch_raw: *anyopaque, slot_raw: *anyopaque, gen: *generate.Generator, tokens_ptr: [*]const u32, tokens_len: usize) callconv(.c) void = null,

    pub fn publishSpeculativeBlock(self: BatchCtx, slot: *SlotView, gen: *generate.Generator, tokens: []const u32) void {
        if (self.publish_spec_block_fn) |f| {
            if (self.sch_raw) |sr| f(sr, slot.raw, gen, tokens.ptr, tokens.len);
        }
    }
};

/// Minimal view of a `model_registry.LoadedModel` passed across the arch boundary without importing `model_registry.zig`.
pub const LoadedView = struct {
    pub inline fn toOpaqueConst(self: *const LoadedView) *const LoadedViewOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaqueConst(p: *const LoadedViewOpaque) *const LoadedView {
        return @ptrCast(@alignCast(p));
    }

    raw: ?*anyopaque = null,
    config: ?*const model.ModelConfig = null,
    trunk: ?*trunk.Trunk = null,
    prefix_cache: ?*pc.HotPrefixCache = null,
    tokenizer: ?*const @import("../text_chat.zig").tokenizer.Tokenizer = null,
    sync_parked_fn: ?*const fn (*anyopaque) callconv(.c) void = null,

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
    pub inline fn toOpaque(self: *SlotView) *SlotViewOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *SlotViewOpaque) *SlotView {
        return @ptrCast(@alignCast(p));
    }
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
    share_prefill: bool = false,
    /// Mutable pointer to `slot.exec_phase.prefilling.skip_prefix_cache` when in `.prefilling`, else null.
    skip_prefix_cache: ?*bool = null,
    /// True when the request asked not to persist KV/SSM state or occupy a live seat (`read-only` or `bypass`).
    no_store_prefix_cache: bool = false,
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
    set_fused_sample_fn: ?*const fn (raw: *anyopaque, has_token: bool, token: i32) callconv(.c) void = null,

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
        if (self.set_fused_sample_fn) |f| f(self.raw, token != null, token orelse 0);
    }

    pub fn asConst(self: *const SlotView) SlotConstView {
        return .{
            .orig_idx = self.orig_idx,
            .model = self.model,
            .allocator = self.allocator,
            .eos_token_ids = self.eos_token_ids,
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
            .cache_key = self.cache_key,
            .media_start = self.media_start,
            .media_chain = self.media_chain,
            .mrope_pos = self.mrope_pos,
            .has_vision_embeddings = self.has_vision_embeddings,
            .has_deferred_media = self.has_deferred_media,
            .prefill_driver_started = self.prefill_driver_started,
            .prefill_hot_matched = self.prefill_hot_matched,
            .skip_prefix_cache = if (self.skip_prefix_cache) |sp| sp.* else false,
            .no_store_prefix_cache = self.no_store_prefix_cache,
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
    pub inline fn toOpaqueConst(self: *const SlotConstView) *const SlotConstViewOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaqueConst(p: *const SlotConstViewOpaque) *const SlotConstView {
        return @ptrCast(@alignCast(p));
    }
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
    /// Optional output, valid only during the synchronous packed eligibility check.
    packed_tokens_hint: ?*usize = null,
    prefill_driver_started: bool = false,
    prefill_hot_matched: bool = false,
    skip_prefix_cache: bool = false,
    no_store_prefix_cache: bool = false,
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

pub const RequestChunkFn = sched_abi.RequestChunkFn;
