//! Scheduler prefix-cache commit, write-through, and restore bookkeeping.
//! Slot exit orchestration (`commitOrSpill -> recordOutcome -> recycleSlot`,
//! `finalizeSlotOnce`, `cullDecodingWith`, `cleanupSlot`) lives in `slot_exit.zig`.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, or architecture modules. Consumes concrete slot/host view structs
//! (`PrefixSlot`, `PrefixHost`, `CullTarget`) and function-pointer hook bundles (`PrefixHooks`)
//! with zero `anytype` parameters.
const std = @import("std");
const testing = std.testing;
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const generate_mod = @import("../generate.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const prefix_policy = @import("../prefix_policy.zig");
const sched_policy = @import("../sched_policy.zig");
const slot_mod = @import("slot.zig");
const spec_types = @import("../spec_types.zig");
const trunk = @import("../trunk.zig");

const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;

/// The write-through hook's per-call flush bound: one byte, so the chunk loop stops after the first chunk it writes.
pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = 1;

pub const FinalizeMode = slot_mod.FinalizeMode;

/// The committed MTP head of an arch whose head rides the trunk's own cache.
pub const HeadParts = @import("../arch/sched_types.zig").HeadParts;

/// Type-erased handle to a concrete scheduler slot (`*Slot`), distinct from `*SchedOpaque`.
pub const SlotOpaque = opaque {};
/// Type-erased handle to a concrete scheduler (`*Scheduler`), distinct from `*SlotOpaque`.
pub const SchedOpaque = opaque {};

/// Custom commit callback passed by cull/cleanup callers (`ctx`, `sch.raw`, `slot.raw`).
pub const CommitHook = struct {
    ctx: ?*const anyopaque = null,
    call: *const fn (ctx: ?*const anyopaque, sch: *SchedOpaque, slot: *SlotOpaque) void,

    pub fn invoke(self: CommitHook, sch: *SchedOpaque, slot: *SlotOpaque) void {
        self.call(self.ctx, sch, slot);
    }
};

/// Concrete per-slot view consumed by `prefix_ops` without importing `scheduler.zig`.
pub const PrefixSlot = struct {
    /// Underlying `*Slot` pointer: checkout identity (`@intFromPtr(raw)`) and arch-hook handle.
    raw: *SlotOpaque,
    allocator: std.mem.Allocator,
    model: *LoadedModel,
    cache: *trunk.KVCache,
    decode_state: *?Generator,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    full_prompt: []const u32 = &.{},
    eos_token_ids: []const u32 = &.{},
    media_chain: []const prefix_policy.MediaSpan = &.{},
    ring_cps: *prefix_cache_mod.SlotRingCps,
    prefill_progress: *slot_mod.PrefillProgress,
    facts: slot_mod.Facts = .{},
    share_prefill: bool = false,
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    no_store_prefix_cache: bool = false,
    media_start: ?usize = null,
    has_tools: bool = false,
    restored_disk: *?kv_disk_cache.RestoredRows,
    restored_entry: *u64,
    restored_whole: *bool,
    cached_tokens: *u32,
    finished: *const bool,
    error_code: *?[]const u8,
    cancelled: *const std.atomic.Value(bool),
    detached: *const std.atomic.Value(bool),
    state: *sched_policy.SlotState,
    prefix_committed: *bool,
    state_released: *bool,
    was_pad_only: bool = true,
    cancelled_salvage: ?*Generator.CancelledCheckpointSink = null,
    /// Slot phase/state callbacks (explicitly wired by every production caller).
    set_restore_tier: *const fn (*SlotOpaque, ?cache_stats.Source) void,
    take_restore_tier: *const fn (*SlotOpaque) ?cache_stats.Source,
    mark_error: *const fn (*SlotOpaque, []const u8) void,
    take_deferred_finish: *const fn (*SlotOpaque) ?slot_mod.DeferredFinish,
    enter_terminated: *const fn (*SlotOpaque) void,
    clear_cancelled_prefill: *const fn (*SlotOpaque) void,
    request_resident_bytes: *const fn (*SlotOpaque) u64,
    has_ledger: *const fn (*SlotOpaque) bool,

    pub fn forTest(overrides: anytype) PrefixSlot {
        comptime std.debug.assert(@import("builtin").is_test);
        const Defaults = struct {
            fn noopUnary(_: *SlotOpaque) void {}
            fn noopSetRestoreTier(_: *SlotOpaque, _: ?cache_stats.Source) void {}
            fn noopTakeRestoreTier(_: *SlotOpaque) ?cache_stats.Source {
                return null;
            }
            fn noopMarkError(_: *SlotOpaque, _: []const u8) void {}
            fn noopTakeDeferredFinish(_: *SlotOpaque) ?slot_mod.DeferredFinish {
                return null;
            }
            fn noopBytes(_: *SlotOpaque) u64 {
                return 0;
            }
            fn noopBool(_: *SlotOpaque) bool {
                return false;
            }

            pub const set_restore_tier: *const fn (*SlotOpaque, ?cache_stats.Source) void = noopSetRestoreTier;
            pub const take_restore_tier: *const fn (*SlotOpaque) ?cache_stats.Source = noopTakeRestoreTier;
            pub const mark_error: *const fn (*SlotOpaque, []const u8) void = noopMarkError;
            pub const take_deferred_finish: *const fn (*SlotOpaque) ?slot_mod.DeferredFinish = noopTakeDeferredFinish;
            pub const enter_terminated: *const fn (*SlotOpaque) void = noopUnary;
            pub const clear_cancelled_prefill: *const fn (*SlotOpaque) void = noopUnary;
            pub const request_resident_bytes: *const fn (*SlotOpaque) u64 = noopBytes;
            pub const has_ledger: *const fn (*SlotOpaque) bool = noopBool;
        };
        return buildForTest(PrefixSlot, Defaults, overrides);
    }

    pub fn isCancelled(self: *const PrefixSlot) bool {
        return self.cancelled.load(.acquire);
    }

    pub fn setRestoreTier(self: *const PrefixSlot, tier: ?cache_stats.Source) void {
        self.set_restore_tier(self.raw, tier);
    }

    pub fn takeRestoreTier(self: *const PrefixSlot) ?cache_stats.Source {
        return self.take_restore_tier(self.raw);
    }

    pub fn markError(self: *const PrefixSlot, name: []const u8) void {
        self.mark_error(self.raw, name);
    }

    pub fn takeDeferredFinish(self: *const PrefixSlot) ?slot_mod.DeferredFinish {
        return self.take_deferred_finish(self.raw);
    }

    pub fn enterTerminated(self: *const PrefixSlot) void {
        self.enter_terminated(self.raw);
    }

    pub fn clearCancelledPrefill(self: *const PrefixSlot) void {
        self.clear_cancelled_prefill(self.raw);
    }

    pub fn requestResidentBytes(self: *const PrefixSlot) u64 {
        return self.request_resident_bytes(self.raw);
    }

    pub fn hasLedger(self: *const PrefixSlot) bool {
        return self.has_ledger(self.raw);
    }
};

/// Concrete function-pointer hook table bridging `prefix_ops` to scheduler/arch/bill operations.
/// Zero default initializers: every production wiring site must explicitly supply every hook.
pub const PrefixHooks = struct {
    close_prefill: ?*const fn (slot: *SlotOpaque) void,
    prepare_commit: *const fn (slot: *SlotOpaque) anyerror!void,
    prepare_commit_label: *const fn (slot: *SlotOpaque) []const u8,
    publish_live: *const fn (sch: *SchedOpaque, slot: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, total_tokens: []const u32) void,
    take_decode_end_point: *const fn (slot: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, gen: *Generator) ?mtp_plan.EndPoint,
    commit_own: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *SlotOpaque, gen_opt: ?*Generator, total_tokens: []const u32, ssm_cps: ?[]trunk.SSMCheckpoint, prompt_len: usize) bool,
    mtp_head_commit: *const fn (slot: *SlotOpaque, t: *trunk.Trunk, own_rows: bool) ?HeadParts,
    handoff_history: *const fn (slot: *SlotOpaque, cps: []trunk.SSMCheckpoint) void,
    cancelled_needs_checkpoints: *const fn (slot: *SlotOpaque) bool,
    cancelled_entry_label: *const fn (slot: *SlotOpaque) []const u8,
    write_through: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *SlotOpaque, entry_id: *?u64, tokens: []const u32, media: prefix_cache_mod.MediaStamp, cps: []trunk.SSMCheckpoint, prompt_end: bool, s: mlx.mlx_stream) bool,
    commits_at_cull: *const fn (slot: *SlotOpaque) bool,
    release_state: *const fn (slot: *SlotOpaque) void,
    request_ended: *const fn (slot: *SlotOpaque) void,
    sync_parked: *const fn (model: *LoadedModel) void,
    publish_hot_cache_residency: *const fn (sch: *SchedOpaque) void,
    publish_live_kv_residency: *const fn (sch: *SchedOpaque) void,
    ran_other: *const fn (sch: *SchedOpaque) void,
    finish_slot: *const fn (sch: *SchedOpaque, slot: *SlotOpaque, reason: []const u8) void,
    finish_spec: *const fn (slot: *SlotOpaque, g: *Generator) void,
    finish_spec_at_cleanup: *const fn (slot: *SlotOpaque) void,
    reset_tables: *const fn (xfm: *trunk.Trunk) void,
    close_request: *const fn (cfg: *const model_mod.ModelConfig) void,
    publish_model_reserved: *const fn (sch: *SchedOpaque, model: *LoadedModel) void,
    mark_live_unflushed: *const fn (sch: *SchedOpaque) void,
    commit_kv_offload_sidecar: *const fn (h: arch_handle.Handle, cache: *trunk.KVCache, mtp_cache: ?*const trunk.KVCache, mtp_pos: usize, tier: *kv_disk_cache.DiskTier, entry_id: u64, limit_pos: usize, s: mlx.mlx_stream) void,
    restore_kv_offload_sidecar: *const fn (h: arch_handle.Handle, cache: *trunk.KVCache, ssm_entries: ?[]trunk.SSMCacheEntry, mtp_cache: ?*trunk.KVCache, tier: *kv_disk_cache.DiskTier, entry_id: u64, restored_tokens: usize, mtp_tokens: usize, s: mlx.mlx_stream) anyerror!bool,

    pub fn forTest(overrides: anytype) PrefixHooks {
        comptime std.debug.assert(@import("builtin").is_test);
        const Defaults = struct {
            fn noopPrepareCommit(_: *SlotOpaque) anyerror!void {}
            fn defaultLabel(_: *SlotOpaque) []const u8 {
                return "";
            }
            fn noopPublishLive(_: *SchedOpaque, _: *SlotOpaque, _: *prefix_cache_mod.HotPrefixCache, _: []const u32) void {}
            fn noopTakeDecodeEndPoint(_: *SlotOpaque, _: *prefix_cache_mod.HotPrefixCache, _: *Generator) ?mtp_plan.EndPoint {
                return null;
            }
            fn noopCommitOwn(_: *prefix_cache_mod.HotPrefixCache, _: *SlotOpaque, _: ?*Generator, _: []const u32, _: ?[]trunk.SSMCheckpoint, _: usize) bool {
                return false;
            }
            fn noopMtpHeadCommit(_: *SlotOpaque, _: *trunk.Trunk, _: bool) ?HeadParts {
                return null;
            }
            fn noopHandoffHistory(_: *SlotOpaque, _: []trunk.SSMCheckpoint) void {}
            fn noopBoolSlot(_: *SlotOpaque) bool {
                return false;
            }
            fn noopWriteThrough(_: *prefix_cache_mod.HotPrefixCache, _: *SlotOpaque, _: *?u64, _: []const u32, _: prefix_cache_mod.MediaStamp, _: []trunk.SSMCheckpoint, _: bool, _: mlx.mlx_stream) bool {
                return false;
            }
            fn noopSlot(_: *SlotOpaque) void {}
            fn noopModel(_: *LoadedModel) void {}
            fn noopSch(_: *SchedOpaque) void {}
            fn noopFinishSlot(_: *SchedOpaque, _: *SlotOpaque, _: []const u8) void {}
            fn noopFinishSpec(_: *SlotOpaque, _: *Generator) void {}
            fn noopTrunk(_: *trunk.Trunk) void {}
            fn noopConfig(_: *const model_mod.ModelConfig) void {}
            fn noopSchModel(_: *SchedOpaque, _: *LoadedModel) void {}
            fn noopCommitKvOffloadSidecar(_: arch_handle.Handle, _: *trunk.KVCache, _: ?*const trunk.KVCache, _: usize, _: *kv_disk_cache.DiskTier, _: u64, _: usize, _: mlx.mlx_stream) void {}
            fn noopRestoreKvOffloadSidecar(_: arch_handle.Handle, _: *trunk.KVCache, _: ?[]trunk.SSMCacheEntry, _: ?*trunk.KVCache, _: *kv_disk_cache.DiskTier, _: u64, _: usize, _: usize, _: mlx.mlx_stream) anyerror!bool {
                return false;
            }

            pub const close_prefill: ?*const fn (slot: *SlotOpaque) void = null;
            pub const prepare_commit: *const fn (slot: *SlotOpaque) anyerror!void = noopPrepareCommit;
            pub const prepare_commit_label: *const fn (slot: *SlotOpaque) []const u8 = defaultLabel;
            pub const publish_live: *const fn (sch: *SchedOpaque, slot: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, total_tokens: []const u32) void = noopPublishLive;
            pub const take_decode_end_point: *const fn (slot: *SlotOpaque, hc: *prefix_cache_mod.HotPrefixCache, gen: *Generator) ?mtp_plan.EndPoint = noopTakeDecodeEndPoint;
            pub const commit_own: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *SlotOpaque, gen_opt: ?*Generator, total_tokens: []const u32, ssm_cps: ?[]trunk.SSMCheckpoint, prompt_len: usize) bool = noopCommitOwn;
            pub const mtp_head_commit: *const fn (slot: *SlotOpaque, t: *trunk.Trunk, own_rows: bool) ?HeadParts = noopMtpHeadCommit;
            pub const handoff_history: *const fn (slot: *SlotOpaque, cps: []trunk.SSMCheckpoint) void = noopHandoffHistory;
            pub const cancelled_needs_checkpoints: *const fn (slot: *SlotOpaque) bool = noopBoolSlot;
            pub const cancelled_entry_label: *const fn (slot: *SlotOpaque) []const u8 = defaultLabel;
            pub const write_through: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *SlotOpaque, entry_id: *?u64, tokens: []const u32, media: prefix_cache_mod.MediaStamp, cps: []trunk.SSMCheckpoint, prompt_end: bool, s: mlx.mlx_stream) bool = noopWriteThrough;
            pub const commits_at_cull: *const fn (slot: *SlotOpaque) bool = noopBoolSlot;
            pub const release_state: *const fn (slot: *SlotOpaque) void = noopSlot;
            pub const request_ended: *const fn (slot: *SlotOpaque) void = noopSlot;
            pub const sync_parked: *const fn (model: *LoadedModel) void = noopModel;
            pub const publish_hot_cache_residency: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const publish_live_kv_residency: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const ran_other: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const finish_slot: *const fn (sch: *SchedOpaque, slot: *SlotOpaque, reason: []const u8) void = noopFinishSlot;
            pub const finish_spec: *const fn (slot: *SlotOpaque, g: *Generator) void = noopFinishSpec;
            pub const finish_spec_at_cleanup: *const fn (slot: *SlotOpaque) void = noopSlot;
            pub const reset_tables: *const fn (xfm: *trunk.Trunk) void = noopTrunk;
            pub const close_request: *const fn (cfg: *const model_mod.ModelConfig) void = noopConfig;
            pub const publish_model_reserved: *const fn (sch: *SchedOpaque, model: *LoadedModel) void = noopSchModel;
            pub const mark_live_unflushed: *const fn (sch: *SchedOpaque) void = noopSch;
            pub const commit_kv_offload_sidecar: *const fn (h: arch_handle.Handle, cache: *trunk.KVCache, mtp_cache: ?*const trunk.KVCache, mtp_pos: usize, tier: *kv_disk_cache.DiskTier, entry_id: u64, limit_pos: usize, s: mlx.mlx_stream) void = noopCommitKvOffloadSidecar;
            pub const restore_kv_offload_sidecar: *const fn (h: arch_handle.Handle, cache: *trunk.KVCache, ssm_entries: ?[]trunk.SSMCacheEntry, mtp_cache: ?*trunk.KVCache, tier: *kv_disk_cache.DiskTier, entry_id: u64, restored_tokens: usize, mtp_tokens: usize, s: mlx.mlx_stream) anyerror!bool = noopRestoreKvOffloadSidecar;
        };
        return buildForTest(PrefixHooks, Defaults, overrides);
    }
};

/// Test-only helper constructing `Self` from `overrides`, falling back to `Defaults` declarations
/// then struct field defaults. Rejected at comptime outside tests or on unknown/missing fields.
pub fn buildForTest(comptime Self: type, comptime Defaults: type, overrides: anytype) Self {
    comptime std.debug.assert(@import("builtin").is_test);
    const O = @TypeOf(overrides);
    comptime {
        const o_info = @typeInfo(O).@"struct";
        for (o_info.field_names) |fname| {
            if (!@hasField(Self, fname)) {
                @compileError(@typeName(Self) ++ ".forTest: unknown field '" ++ fname ++ "'");
            }
        }
    }
    const s_info = @typeInfo(Self).@"struct";
    var out: Self = undefined;
    inline for (s_info.field_names, s_info.field_types, s_info.field_attrs) |fname, FType, fattrs| {
        if (comptime @hasField(O, fname)) {
            @field(out, fname) = @field(overrides, fname);
        } else if (comptime @hasDecl(Defaults, fname)) {
            @field(out, fname) = @field(Defaults, fname);
        } else if (comptime fattrs.defaultValue(FType)) |def| {
            @field(out, fname) = def;
        } else {
            @compileError(@typeName(Self) ++ ".forTest: missing required field '" ++ fname ++ "'");
        }
    }
    return out;
}

/// Concrete scheduler view consumed by `prefix_ops` commit/finalize/cleanup paths.
pub const PrefixHost = struct {
    raw: *SchedOpaque,
    allocator: std.mem.Allocator,
    io: std.Io,
    queue_mu: *std.Io.Mutex,
    hooks: *const PrefixHooks,
};

/// Concrete decoding-queue cull view for `cullDecodingWith`.
pub const CullTarget = struct {
    host: PrefixHost,
    /// Called outside `queue_mu`; locks `queue_mu`, removes non-joining decoding slots,
    /// increments each dropped slot's `in_pass`, resets joined gauge when empty, publishes live KV residency,
    /// and appends dropped slot pointers to `out`.
    collect_droppable: *const fn (sch: *SchedOpaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void,
    leave_pass_batch: *const fn (sch: *SchedOpaque, slots: []const *anyopaque) void,
    view_slot: *const fn (slot: *anyopaque) PrefixSlot,
};

/// Concrete write-through context stored inside `SlotPrefill` so `prefill_driver.zig`
/// and `prefix_ops.zig` remain independent of the concrete `Slot` type.
pub const WriteThroughCtx = struct {
    slot: *SlotOpaque,
    view_slot: *const fn (*SlotOpaque) PrefixSlot,
    hooks: *const PrefixHooks,
    chunks: u32 = 0,
    /// The SSD entry this prefill is writing, for an arch whose entry grows across chunks.
    entry_id: ?u64 = null,
};

/// Only an all-pad generation poisons the prefix; a zero-token one still holds a real prefill.
pub fn commitDeclinesPadOnly(n_gen: usize, all_pad: bool) bool {
    return n_gen > 0 and all_pad;
}

/// Whether the slot carries a loaded Cooler model, where a request reserved its last row.
pub fn coolerSlot(slot: *const PrefixSlot) bool {
    return slot.model.handle != null and slot.model.config != null;
}

/// A Sushi Cooler request reserved its last row, and a hot-cache entry bills the capacity of its buffers: the cache is cut
/// to the rows it holds before it is committed (`KVCache.shrinkToRows`, priced by `bills.commitTrimBytes`).
/// Skipped when RAM prefix caching is off (`!hc.ram_enabled`), since SSD-only commits slice `0..step` rows directly and
/// `slot.cache` is released when the slot drains.
pub fn shrinkForCommit(slot: *const PrefixSlot, hc: *const prefix_cache_mod.HotPrefixCache) !void {
    if (!hc.ram_enabled or !coolerSlot(slot)) return;
    if (hc.disk) |*d| if (d.kvp_required) return;
    try slot.cache.shrinkToRows(arch_handle.trunk(slot.model.handle.?).s);
}

/// Logical committed length for a cancelled-prefill commit: the tokens
/// actually forwarded into the KV when the chunk loop aborted, clamped to
/// the prompt and gated on the floor below which an entry is LRU pollution
/// rather than saved work. Pure so the policy is unit-testable without a slot.
pub fn cancelledPrefillCommitLen(step: usize, prompt_len: usize) ?usize {
    const len = @min(step, prompt_len);
    if (len < prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS) return null;
    return len;
}

/// The write-through only pays when this turn's prefill produces at least one whole disk
/// chunk: below that it persisted a warm turn's whole restored prefix inside TTFT
/// (+183/+369/+737 ms at 16k/32k/64k) for a prefix the end-of-request commit persists anyway.
pub fn writeThroughSpanReached(new_span: usize, chunk_tokens: u32) bool {
    return new_span >= chunk_tokens;
}

var write_through_span_declined_logged = std.atomic.Value(bool).init(false);

/// The one gate for the write-through: SSD-first + a live writer + a disk tier + a new span
/// worth at least one chunk.
pub fn writeThroughArmed(slot: *const PrefixSlot, new_span: usize) bool {
    if (slot.no_store_prefix_cache) return false;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return false;
    if (!hc.ssd_first) return false;
    const d = if (hc.disk) |*dd| dd else return false;
    if (d.writer == null) return false;
    if (slot.facts.always_write_through) return true;
    if (!writeThroughSpanReached(new_span, d.chunk_tokens)) {
        if (!write_through_span_declined_logged.swap(true, .monotonic)) {
            log.info("  [disk-cache] prefill write-through declined: {d} new tokens is under one chunk ({d}) — the end-of-request commit persists this turn\n", .{ new_span, d.chunk_tokens });
        }
        return false;
    }
    return true;
}

/// SSD-first write-through: persist each completed prefill chunk as the prefill produces it,
/// so a cancelled or killed prefill leaves a restorable prefix, to its last point on the tier's grid.
/// Armed only with a live background writer, so the inference thread never pays the file write.
/// `prompt_end`: this call's position is the prompt's end, where a point off the grid may be the request's tip.
pub fn prefillWriteThroughCb(
    opaque_ctx: *anyopaque,
    abs_kv_pos: usize,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
) void {
    const wc: *WriteThroughCtx = @ptrCast(@alignCast(opaque_ctx));
    const slot = wc.view_slot(wc.slot);
    prefillWriteThroughImpl(wc.hooks, &slot, &wc.chunks, &wc.entry_id, abs_kv_pos, cps, prompt_end);
}

/// A RAM-first cache with an SSD writer publishes only the requested tip, leaving older RAM points intact.
pub fn publishSharedTip(wc: *WriteThroughCtx, pos: usize, cps: []trunk.SSMCheckpoint, prompt_end: bool) void {
    if (cps.len == 0 or cps[cps.len - 1].pos != pos or cps[cps.len - 1].isReleased()) return;
    prefillWriteThroughCb(wc, pos, cps[cps.len - 1 ..], prompt_end);
}

fn prefillWriteThroughImpl(
    hooks: *const PrefixHooks,
    slot: *const PrefixSlot,
    chunks: *u32,
    entry_id: *?u64,
    abs_kv_pos: usize,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
) void {
    if (slot.no_store_prefix_cache) return;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (!hc.ssd_first and !slot.share_prefill) return;

    const d = if (hc.disk) |*dd| dd else return;
    if (d.writer == null) return;
    if (abs_kv_pos == 0 or abs_kv_pos > slot.full_prompt.len) return;
    const s = if (slot.model.handle) |h| arch_handle.stream(h) else return;
    // A chunk record covers a prefix, so it may claim only the media blocks inside it.
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, abs_kv_pos);
    if (hooks.write_through(hc, slot.raw, entry_id, slot.full_prompt[0..abs_kv_pos], media, cps, prompt_end, s)) {
        chunks.* += 1;
        return;
    }
    if (d.kvp_required) return;
    chunks.* += 1;
    // RAM-backed mode banks one chunk as crash salvage. SSD-only mode must keep pace with
    // prefill or the first completed turn can leave most of its prefix unavailable after restart.
    hc.writeThroughHybridWithChain(
        slot.cache.entries,
        slot.cache.config,
        slot.full_prompt[0..abs_kv_pos],
        slot.has_tools,
        media,
        slot.media_chain,
        slot.restored_disk.*,
        cps,
        slot.ssm_entries orelse &.{},
        if (hc.ram_enabled and !slot.share_prefill) WRITE_THROUGH_FLUSH_BOUND_BYTES else std.math.maxInt(u64),
        s,
    );
}

/// A restore that landed `matched` tokens from `source`: on the slot at once, so a live row shows it through the
/// prefill. `discardRestore` takes it back.
pub fn noteRestore(slot: *const PrefixSlot, matched: u32, source: cache_stats.Source) void {
    slot.cached_tokens.* = matched;
    slot.setRestoreTier(source);
}

/// Counts the tier hit of the restore a request keeps, once its prefill completes: a restore a retry or an abort throws
/// away is no hit, so hits never exceed the requests that logged `cached_tokens`.
pub fn recordKeptRestore(slot: *const PrefixSlot) void {
    const tier = slot.takeRestoreTier() orelse return;
    cache_stats.shared().process.recordHit(tier);
}

/// The cold re-prefill of a request whose restore failed its check: nothing it restored stays.
pub fn discardRestore(slot: *const PrefixSlot) void {
    slot.setRestoreTier(null);
    slot.cached_tokens.* = 0;
    slot.restored_entry.* = 0;
    slot.restored_whole.* = false;
    slot.restored_disk.* = null;
    slot.cache.ring_marks = &.{};
    slot.ring_cps.deinit();
    slot.prefill_progress.processed.store(0, .monotonic);
    slot.prefill_progress.cache.store(0, .monotonic);
}

/// Does the next prompt repeat `generated` token for token? Read off the edges the template trims.
pub fn replyReRendered(slot: *const PrefixSlot, generated: []const u32) bool {
    const tok = slot.model.tokenizer orelse return false;
    const a = slot.allocator;
    const first = tok.decode(a, generated[0..1]) catch return false;
    defer a.free(first);
    const last = tok.decode(a, generated[generated.len - 1 ..]) catch return false;
    defer a.free(last);
    var answer: ?[]u8 = null;
    defer if (answer) |t| a.free(t);
    if (tok.specialTokenId("</think>")) |close| if (std.mem.indexOfScalar(u32, generated, close)) |at| {
        if (at < 2) return false;
        const tail = tok.decode(a, generated[at - 2 .. at]) catch return false;
        defer a.free(tail);
        if (!mtp_plan.thoughtEdgesSurvive(.newline_before_closer, first, tail)) return false;
        answer = tok.decode(a, generated[at + 1 .. @min(at + 3, generated.len)]) catch return false;
    };
    return mtp_plan.replyEdgesSurvive(first, answer, last);
}

/// At a natural finish the slot's state stands right behind its reply, which the next prompt repeats: it becomes the
/// entry's newest restore point. Null when the request armed none.
pub fn takeDecodeEndPoint(slot: *const PrefixSlot, gen: *Generator) ?mtp_plan.EndPoint {
    if (!gen.end_point_armed) return null;
    const stop = gen.stop_token orelse return .not_eos;
    if (slot.isCancelled() or !spec_types.isEosId(stop, slot.eos_token_ids)) return .not_eos;
    const generated = gen.generated_ids.items;
    if (generated.len == 0) return .not_eos;
    if (!replyReRendered(slot, generated)) return .edges;
    // The template writes `<|im_end|>` after the reply: only that stop is the next prompt's token at the point.
    const im_end = if (slot.model.tokenizer) |tok| tok.specialTokenId("<|im_end|>") else null;
    return gen.handOverEndPoint(slot.full_prompt.len + generated.len, if (im_end == stop) stop else null);
}

/// A thought the next prompt would re-render differently is no restore point: its state is dropped before the commit.
pub fn settleThoughtPoint(slot: *const PrefixSlot, gen: *Generator) void {
    const tp = gen.thought_point orelse return;
    if (tp.state != .taken) return;
    const tok = slot.model.tokenizer orelse return gen.dropThoughtPoint();
    const generated = gen.generated_ids.items;
    const end = std.mem.indexOfScalar(u32, generated, tp.closer) orelse return gen.dropThoughtPoint();
    if (end < 2) return gen.dropThoughtPoint();
    const first = tok.decode(slot.allocator, generated[0..1]) catch return gen.dropThoughtPoint();
    defer slot.allocator.free(first);
    const tail = tok.decode(slot.allocator, generated[end - 2 .. end]) catch return gen.dropThoughtPoint();
    defer slot.allocator.free(tail);
    const style: mtp_plan.CloserStyle = .newline_before_closer;
    if (!mtp_plan.thoughtEdgesSurvive(style, first, tail)) {
        log.info("[prefix] no thought restore point: the template re-renders the thought's edges\n", .{});
        gen.dropThoughtPoint();
    }
}

/// Commit the forwarded prefix of a prefill the client disconnected from
/// (error.Cancelled out of `Generator.initWithOptions`; `decode_state` was
/// never assigned). The partial KV in `slot.cache` is valid — every chunk
/// that ran was a real forward — so the next request sharing this prefix
/// skips exactly those chunks.
pub fn commitCancelledPrefillSlot(slot: *const PrefixSlot, hc: *prefix_cache_mod.HotPrefixCache, hooks: *const PrefixHooks) void {
    if (slot.no_store_prefix_cache) return;
    const salvage = slot.cancelled_salvage orelse return;
    if (slot.ssm_entries != null and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no stride checkpoints — a hybrid entry would restore as a miss; not committed\n", .{});
        return;
    }
    if (hooks.cancelled_needs_checkpoints(slot.raw) and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no checkpoints — {s} would restore as a miss; not committed\n", .{hooks.cancelled_entry_label(slot.raw)});
        return;
    }
    const len = cancelledPrefillCommitLen(salvage.forwarded, slot.full_prompt.len) orelse {
        log.debug("[hot-cache] cancelled prefill forwarded < {d} tokens — below the commit floor; not committed\n", .{prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS});
        return;
    };
    const cps: ?[]trunk.SSMCheckpoint = if (salvage.checkpoints.len > 0) salvage.checkpoints else null;
    hooks.prepare_commit(slot.raw) catch return;
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, len);
    const media_start: ?usize = if (media.start) |v| @as(usize, v) else null;
    slot.clearCancelledPrefill();
    if (hooks.commit_own(hc, slot.raw, null, slot.full_prompt[0..len], cps, len)) return;
    const st = hc.commitWithMediaStateMeta(
        slot.cache,
        slot.full_prompt[0..len],
        slot.has_tools,
        media.key,
        slot.cache_key,
        media_start,
        cps,
        null,
        len,
        .{
            .restored = slot.restored_disk.*,
            .media_chain = slot.media_chain,
            .slot_id = @intFromPtr(slot.raw),
        },
    ) catch |err| {
        log.warn("[hot-cache] cancelled-prefill commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    switch (st) {
        .ok => |n| log.info("[hot-cache] committed {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .disk_only => |n| {
            log.info("[disk-cache] captured {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len });
            if (hc.disk) |*d| if (d.kvp_required) if (slot.model.handle) |h| {
                const s = arch_handle.stream(h);
                hc.flushPendingDisk(s);
                if (hc.disk_only_written_id orelse d.last_store_id) |eid| {
                    const store_len: usize = for (d.entries.items) |*e| {
                        if (e.id == eid) break @min(len, @as(usize, e.kv_len));
                    } else len;
                    hooks.commit_kv_offload_sidecar(h, slot.cache, null, 0, d, eid, store_len, s);
                }
            };
        },
        .kept_resident => |n| log.info("[hot-cache] kept resident {d}-token entry; oversized candidate declined\n", .{n}),
        .declined => {},
    }
}

/// Phase A6: commit a slot's KV cache to the hot prefix cache.
/// Called from the inference thread BEFORE `markFinished` broadcasts, or at cull/cleanup on cancelled paths.
/// Skipped for pad-only generations, errored slots, and unreadable Metal error latches.
pub fn commitSlotIfApplicable(host: PrefixHost, slot: *const PrefixSlot) void {
    if (slot.no_store_prefix_cache) return;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (slot.error_code.* != null) return;
    if (mlx.errorPending()) return;
    defer mlx.settleHandled("[hot-cache] the commit");
    const gen_ptr = if (slot.decode_state.*) |*g| g else {
        commitCancelledPrefillSlot(slot, hc, host.hooks);
        host.hooks.publish_hot_cache_residency(host.raw);
        return;
    };
    const n_gen = gen_ptr.generated_ids.items.len;
    if (commitDeclinesPadOnly(n_gen, slot.was_pad_only)) return;

    const total_len = slot.full_prompt.len + gen_ptr.generated_ids.items.len;
    host.hooks.prepare_commit(slot.raw) catch |err| {
        log.warn("[hot-cache] {s} failed: {s} — not committed\n", .{ host.hooks.prepare_commit_label(slot.raw), mlx.settledErrorName(err) });
        return;
    };
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    const total_tokens = host.allocator.alloc(u32, total_len) catch return;
    defer host.allocator.free(total_tokens);
    @memcpy(total_tokens[0..slot.full_prompt.len], slot.full_prompt);
    @memcpy(total_tokens[slot.full_prompt.len..], gen_ptr.generated_ids.items);
    host.hooks.publish_live(host.raw, slot.raw, hc, total_tokens);

    var end_note: []const u8 = "";
    if (host.hooks.take_decode_end_point(slot.raw, hc, gen_ptr) orelse takeDecodeEndPoint(slot, gen_ptr)) |end| {
        end_note = end.label();
        if (end == .taken) {
            log.info("[prefix] decode-end restore point at {d}\n", .{total_len});
        } else {
            log.info("[prefix] no decode-end restore point: {s}\n", .{end.label()});
        }
    }
    settleThoughtPoint(slot, gen_ptr);
    const ssm_cps_slice = gen_ptr.takeSsmCheckpoints();
    const ssm_cps_opt: ?[]trunk.SSMCheckpoint = if (ssm_cps_slice.len > 0) ssm_cps_slice else null;
    if (ssm_cps_slice.len == 0 and gen_ptr.ssm_checkpoint_alloc != null) {
        gen_ptr.ssm_checkpoint_alloc.?.free(ssm_cps_slice);
    }
    if (host.hooks.commit_own(hc, slot.raw, gen_ptr, total_tokens, ssm_cps_opt, slot.full_prompt.len)) {
        host.hooks.publish_hot_cache_residency(host.raw);
        return;
    }
    const mtp_commit: ?prefix_cache_mod.SpecCommit = blk: {
        const mc = if (gen_ptr.mtp_cache) |*m| m else break :blk null;
        if (gen_ptr.mtp_head_released) break :blk null;
        const committed = gen_ptr.mtpCommittedHistoryLen();
        if (committed == 0) break :blk null;
        mc.truncate(committed, arch_handle.trunk(slot.model.handle.?).s) catch |err| {
            log.warn("[hot-cache] mtp history trim failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
        const kvp_required = if (hc.disk) |*d| d.kvp_required else false;
        const own_rows = hc.ram_enabled and !kvp_required and coolerSlot(slot);
        if (own_rows) if (mc.kv()) |head_kv| head_kv.shrinkToRows(arch_handle.trunk(slot.model.handle.?).s) catch |err| {
            log.warn("[hot-cache] cutting the mtp history to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
        mc.activate();
        const head = mc.head();
        var head_entry: ?*const trunk.SSMCacheEntry = null;
        var head_pos_base: c_int = 0;
        var head_marks: []const trunk.QsaHeadMark = &.{};
        if (head) |t| {
            const parts = host.hooks.mtp_head_commit(slot.raw, t, own_rows) orelse break :blk null;
            head_entry = parts.entry;
            head_pos_base = parts.pos_base;
            head_marks = parts.marks;
        }
        break :blk .{
            .cache = mc.kv() orelse break :blk null,
            .base_pos = gen_ptr.mtp_position_base,
            .head = head_entry,
            .head_pos_base = head_pos_base,
            .head_marks = head_marks,
        };
    };
    if (ssm_cps_opt) |cps| host.hooks.handoff_history(slot.raw, cps);
    const ring_cps = slot.ring_cps.*;
    slot.ring_cps.* = .{};
    const finish_st = hc.commitWithRingMeta(
        slot.cache,
        total_tokens,
        slot.has_tools,
        slot.vision_key,
        slot.cache_key,
        slot.media_start,
        ssm_cps_opt,
        mtp_commit,
        slot.full_prompt.len,
        ring_cps,
        .{
            .end_note = end_note,
            .restored = slot.restored_disk.*,
            .media_chain = slot.media_chain,
            .slot_id = @intFromPtr(slot.raw),
        },
    ) catch |err| {
        log.warn("[hot-cache] commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    if (finish_st == .disk_only) {
        if (hc.disk) |*d| if (d.kvp_required) if (slot.model.handle) |h| {
            const s = arch_handle.stream(h);
            hc.flushPendingDisk(s);
            if (hc.disk_only_written_id orelse d.last_store_id) |eid| {
                const mtp_kv: ?*const trunk.KVCache = if (mtp_commit) |mc| mc.cache else null;
                const mtp_pos: usize = if (mtp_commit) |mc| mc.cache.step else 0;
                const store_len: usize = for (d.entries.items) |*e| {
                    if (e.id == eid) break @min(total_len, @as(usize, e.kv_len));
                } else total_len;
                host.hooks.commit_kv_offload_sidecar(h, slot.cache, mtp_kv, mtp_pos, d, eid, store_len, s);
            }
        };
    }
    host.hooks.publish_hot_cache_residency(host.raw);
}

// ============================================================================
// Unit Tests
// ============================================================================

const StubSlot = struct {
    allocator: std.mem.Allocator = testing.allocator,
    model: *LoadedModel,
    cache: trunk.KVCache,
    decode_state: ?Generator = null,
    request_bytes: u64 = 0,
    ledger: ?*anyopaque = null,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    cancelled_prefill: Generator.CancelledCheckpointSink = .{},
    full_prompt: []const u32 = &.{},
    eos_token_ids: []const u32 = &.{},
    media_chain: []const prefix_policy.MediaSpan = &.{},
    ring_cps: prefix_cache_mod.SlotRingCps = .{},
    prefill_progress: slot_mod.PrefillProgress = .{},
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    no_store_prefix_cache: bool = false,
    media_start: ?usize = null,
    has_tools: bool = false,
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    restored_entry: u64 = 0,
    restored_whole: bool = false,
    was_pad_only: bool = true,
    finished: bool = false,
    error_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    detached: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_pass: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    state: sched_policy.SlotState = .decoding,
    prefix_committed: bool = false,
    state_released: bool = false,
    deferred_finish_reason: ?[]const u8 = null,
    deferred_finish_error: ?[]const u8 = null,
    facts: slot_mod.Facts = .{},
    restore_tier: ?cache_stats.Source = null,
    cached_tokens: u32 = 0,

    pub fn joinsTick(self: *const @This()) bool {
        return self.deferred_finish_reason == null and
            sched_policy.joinsTick(self.cancelled.load(.acquire) or self.detached.load(.acquire), self.finished, self.error_code != null);
    }

    pub fn markError(self: *@This(), name: []const u8) void {
        if (self.error_code != null or self.finished) return;
        self.error_code = name;
        self.state = .errored;
    }

    fn setRestoreTierCb(raw: *SlotOpaque, tier: ?cache_stats.Source) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.restore_tier = tier;
    }
    fn takeRestoreTierCb(raw: *SlotOpaque) ?cache_stats.Source {
        const s: *@This() = @ptrCast(@alignCast(raw));
        const t = s.restore_tier;
        s.restore_tier = null;
        return t;
    }
    fn markErrorCb(raw: *SlotOpaque, name: []const u8) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.markError(name);
    }
    fn takeDeferredFinishCb(raw: *SlotOpaque) ?slot_mod.DeferredFinish {
        const s: *@This() = @ptrCast(@alignCast(raw));
        const reason = s.deferred_finish_reason orelse {
            if (s.deferred_finish_error) |err_name| {
                s.deferred_finish_error = null;
                return .{ .reason = "", .error_name = err_name };
            }
            return null;
        };
        const err_name = s.deferred_finish_error;
        s.deferred_finish_reason = null;
        s.deferred_finish_error = null;
        return .{ .reason = reason, .error_name = err_name };
    }
    fn clearCancelledPrefillCb(raw: *SlotOpaque) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.cancelled_prefill = .{};
    }
    fn requestResidentBytesCb(raw: *SlotOpaque) u64 {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.request_bytes;
    }
    fn hasLedgerCb(raw: *SlotOpaque) bool {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.ledger != null;
    }

    fn view(self: *@This()) PrefixSlot {
        return PrefixSlot.forTest(.{
            .raw = @as(*SlotOpaque, @ptrCast(self)),
            .allocator = self.allocator,
            .model = self.model,
            .cache = &self.cache,
            .decode_state = &self.decode_state,
            .ssm_entries = self.ssm_entries,
            .full_prompt = self.full_prompt,
            .eos_token_ids = self.eos_token_ids,
            .media_chain = self.media_chain,
            .ring_cps = &self.ring_cps,
            .prefill_progress = &self.prefill_progress,
            .facts = self.facts,
            .vision_key = self.vision_key,
            .cache_key = self.cache_key,
            .no_store_prefix_cache = self.no_store_prefix_cache,
            .media_start = self.media_start,
            .has_tools = self.has_tools,
            .restored_disk = &self.restored_disk,
            .restored_entry = &self.restored_entry,
            .restored_whole = &self.restored_whole,
            .cached_tokens = &self.cached_tokens,
            .finished = &self.finished,
            .error_code = &self.error_code,
            .cancelled = &self.cancelled,
            .detached = &self.detached,
            .state = &self.state,
            .prefix_committed = &self.prefix_committed,
            .state_released = &self.state_released,
            .was_pad_only = self.was_pad_only,
            .cancelled_salvage = &self.cancelled_prefill,
            .set_restore_tier = setRestoreTierCb,
            .take_restore_tier = takeRestoreTierCb,
            .mark_error = markErrorCb,
            .take_deferred_finish = takeDeferredFinishCb,
            .clear_cancelled_prefill = clearCancelledPrefillCb,
            .request_resident_bytes = requestResidentBytesCb,
            .has_ledger = hasLedgerCb,
        });
    }

    fn viewOpaque(raw: *SlotOpaque) PrefixSlot {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.view();
    }
};

const StubOpsState = struct {
    var write_through_calls: usize = 0;
    var write_through_handled: bool = false;
    var write_through_last_len: usize = 0;
    var prompt_end: bool = false;
    var commit_own_calls: usize = 0;

    fn reset() void {
        write_through_calls = 0;
        write_through_handled = false;
        write_through_last_len = 0;
        commit_own_calls = 0;
    }
};

const StubOps = struct {
    fn writeThrough(
        _: *prefix_cache_mod.HotPrefixCache,
        _: *SlotOpaque,
        entry_id: *?u64,
        tokens: []const u32,
        _: prefix_cache_mod.MediaStamp,
        _: []trunk.SSMCheckpoint,
        prompt_end: bool,
        _: mlx.mlx_stream,
    ) bool {
        StubOpsState.prompt_end = prompt_end;
        StubOpsState.write_through_calls += 1;
        StubOpsState.write_through_last_len = tokens.len;
        entry_id.* = 42;
        return StubOpsState.write_through_handled;
    }

    fn commitOwn(
        _: *prefix_cache_mod.HotPrefixCache,
        _: *SlotOpaque,
        _: ?*Generator,
        _: []const u32,
        _: ?[]trunk.SSMCheckpoint,
        _: usize,
    ) bool {
        StubOpsState.commit_own_calls += 1;
        return true;
    }
};

fn stubHooks() PrefixHooks {
    return PrefixHooks.forTest(.{
        .write_through = StubOps.writeThrough,
        .commit_own = StubOps.commitOwn,
    });
}

fn stubLoadedModel(reg: *model_registry_mod.ModelRegistry, id: []const u8, cfg: ?*model_mod.ModelConfig) !*LoadedModel {
    const m = try reg.registerStub(id, id, 1);
    m.config = cfg;
    return m;
}

test "prefix_ops: cancelled-prefill commit length floor, clamp, and zero" {
    try testing.expect(cancelledPrefillCommitLen(0, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(1, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(255, 1000) == null);
    try testing.expectEqual(@as(?usize, 256), cancelledPrefillCommitLen(256, 1000));
    try testing.expectEqual(@as(?usize, 300), cancelledPrefillCommitLen(300, 1000));
    try testing.expectEqual(@as(?usize, 1000), cancelledPrefillCommitLen(5000, 1000));
    try testing.expect(cancelledPrefillCommitLen(50, 50) == null);
}

test "prefix_ops: pad-only and write-through gates" {
    try testing.expect(!commitDeclinesPadOnly(0, true));
    try testing.expect(!commitDeclinesPadOnly(4, false));
    try testing.expect(commitDeclinesPadOnly(1, true));

    try testing.expect(writeThroughSpanReached(1024, 1024));
    try testing.expect(!writeThroughSpanReached(1023, 1024));
    try testing.expect(writeThroughSpanReached(65_665, 1024));
    try testing.expect(writeThroughSpanReached(4096, 4096));
    try testing.expect(!writeThroughSpanReached(4095, 4096));

    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const model = try stubLoadedModel(reg, "wt", null);
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    };
    const sv = slot.view();
    try testing.expect(!writeThroughArmed(&sv, 4096));
}

test "prefix_ops: noteRestore, discardRestore, and recordKeptRestore track kept hits once" {
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const model = try stubLoadedModel(reg, "nr", null);
    const before = cache_stats.shared().process.snapshot();
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .restored_entry = 99,
        .restored_whole = true,
    };
    const sv = slot.view();
    noteRestore(&sv, 900, .held);
    try testing.expectEqual(@as(u32, 900), slot.cached_tokens);
    try testing.expectEqual(@as(?cache_stats.Source, .held), slot.restore_tier);
    discardRestore(&sv);
    try testing.expectEqual(@as(u32, 0), slot.cached_tokens);
    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    recordKeptRestore(&sv);

    var kept = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .restore_tier = .ssd,
        .cached_tokens = 900,
    };
    const kv = kept.view();
    recordKeptRestore(&kv);
    recordKeptRestore(&kv);
    var cold = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    };
    const cv = cold.view();
    recordKeptRestore(&cv);
    const after = cache_stats.shared().process.snapshot();
    try testing.expectEqual(before.hits[0], after.hits[0]);
    try testing.expectEqual(before.hits[1] + 1, after.hits[1]);
}

test "prefix_ops: writeThroughArmed and prefillWriteThroughCb gate and dispatch" {
    try mlx.requireGpu();
    StubOpsState.reset();
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const m_gpu = try stubLoadedModel(reg, "gpu", null);
    m_gpu.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        m_gpu.prefix_cache.?.deinit();
        m_gpu.prefix_cache = null;
    }
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var pslot = StubSlot{
        .model = m_gpu,
        .cache = try trunk.KVCache.init(testing.allocator, 2),
        .cancelled_prefill = .{ .forwarded = 320 },
        .full_prompt = &tokens,
        .was_pad_only = true,
    };
    defer pslot.cache.deinit();
    const pv = pslot.view();

    const test_support = @import("../test_support.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    var xfm = test_support.testTrunk("qwen3");
    m_gpu.handle = arch_handle.fixtureHandle(&xfm);
    defer m_gpu.handle = null;
    m_gpu.prefix_cache.?.ssd_first = true;
    m_gpu.prefix_cache.?.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "fp-wt", 0, 256);
    m_gpu.prefix_cache.?.disk.?.enableBackgroundWriter();
    defer {
        m_gpu.prefix_cache.?.disk.?.deinit();
        m_gpu.prefix_cache.?.disk = null;
    }
    try testing.expect(!writeThroughArmed(&pv, 200));
    try testing.expect(writeThroughArmed(&pv, 256));
    var pv_no_store = pv;
    pv_no_store.no_store_prefix_cache = true;
    try testing.expect(!writeThroughArmed(&pv_no_store, 256));
    const hooks = stubHooks();
    var wt_ctx = WriteThroughCtx{
        .slot = @ptrCast(&pslot),
        .view_slot = StubSlot.viewOpaque,
        .hooks = &hooks,
    };
    StubOpsState.write_through_handled = true;
    prefillWriteThroughCb(&wt_ctx, 256, &.{}, false);
    try testing.expectEqual(@as(u32, 1), wt_ctx.chunks);
    try testing.expectEqual(@as(usize, 1), StubOpsState.write_through_calls);
    try testing.expectEqual(@as(usize, 256), StubOpsState.write_through_last_len);
    try testing.expectEqual(@as(?u64, 42), wt_ctx.entry_id);

    // `no_store_prefix_cache` blocks write-through dispatch, cancelled-prefill commit, and normal commit.
    pslot.no_store_prefix_cache = true;
    prefillWriteThroughCb(&wt_ctx, 256, &.{}, false);
    try testing.expectEqual(@as(u32, 1), wt_ctx.chunks);
    try testing.expectEqual(@as(usize, 1), StubOpsState.write_through_calls);
    pslot.cancelled_prefill.forwarded = 256;
    const pv_cancelled = pslot.view();
    commitCancelledPrefillSlot(&pv_cancelled, &m_gpu.prefix_cache.?, &hooks);
    try testing.expectEqual(@as(usize, 0), StubOpsState.commit_own_calls);
    try testing.expectEqual(@as(usize, 0), m_gpu.prefix_cache.?.entries.items.len);
    var queue_mu: std.Io.Mutex = .init;
    var sch_dummy: u8 = 0;
    const host: PrefixHost = .{
        .raw = @ptrCast(&sch_dummy),
        .allocator = testing.allocator,
        .io = testing.io,
        .queue_mu = &queue_mu,
        .hooks = &hooks,
    };
    commitSlotIfApplicable(host, &pv_cancelled);
    try testing.expectEqual(@as(usize, 0), StubOpsState.commit_own_calls);
    try testing.expectEqual(@as(usize, 0), m_gpu.prefix_cache.?.entries.items.len);

    xfm.s = mlx.gpuStream();
    pslot.no_store_prefix_cache = false;
    var interior = [_]trunk.SSMCheckpoint{.{ .pos = 384, .layers = &.{} }};
    publishSharedTip(&wt_ctx, 384, &interior, false);
    try testing.expectEqual(@as(usize, 384), StubOpsState.write_through_last_len);
    try testing.expect(!StubOpsState.prompt_end);

    // A requested tip needs both KV chunks even when the cache also retains RAM entries.
    try @import("../prefix_cache_helpers_test.zig").testFillCache(&pslot.cache, xfm.s, 2, tokens.len);
    StubOpsState.write_through_handled = false;
    wt_ctx.view_slot = struct {
        fn shared(raw: *SlotOpaque) PrefixSlot {
            var view = StubSlot.viewOpaque(raw);
            view.share_prefill = true;
            return view;
        }
    }.shared;
    prefillWriteThroughCb(&wt_ctx, tokens.len, &.{}, true);
    const disk = &m_gpu.prefix_cache.?.disk.?;
    try testing.expectEqual(@as(usize, 1), disk.entries.items.len);
    try testing.expectEqual(tokens.len, disk.entries.items[0].kv_len);
}

test "prefix_ops: SlotOpaque and SchedOpaque are distinct and hooks have zero production defaults" {
    comptime {
        if (SlotOpaque == SchedOpaque) @compileError("SlotOpaque and SchedOpaque must be distinct types");
        const h_info = @typeInfo(PrefixHooks).@"struct";
        for (h_info.field_names, h_info.field_types, h_info.field_attrs) |fname, FType, fattrs| {
            if (fattrs.defaultValue(FType) != null) {
                @compileError("PrefixHooks." ++ fname ++ " must not have a production default");
            }
        }
        const s_info = @typeInfo(PrefixSlot).@"struct";
        for (s_info.field_names, s_info.field_types, s_info.field_attrs) |fname, FType, fattrs| {
            if (@typeInfo(FType) == .pointer and @typeInfo(@typeInfo(FType).pointer.child) == .@"fn") {
                if (fattrs.defaultValue(FType) != null) {
                    @compileError("PrefixSlot." ++ fname ++ " callback must not have a production default");
                }
            }
        }
    }
}
