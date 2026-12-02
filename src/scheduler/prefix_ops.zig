//! Scheduler prefix-cache commit, write-through, restore bookkeeping, cull/cleanup
//! orchestration, and unified idempotent slot finalization (`finalizeSlotOnce`).
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, or architecture modules. Consumes concrete slot/host view structs
//! (`PrefixSlot`, `PrefixHost`, `CullTarget`) and function-pointer hook bundles (`PrefixHooks`)
//! with zero `anytype` parameters.
const std = @import("std");
const testing = std.testing;
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const cooler_side = @import("../cooler_side.zig");
const generate_mod = @import("../generate.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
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
pub const HeadParts = struct {
    entry: ?*const trunk.SSMCacheEntry = null,
    pos_base: c_int = 0,
    marks: []const trunk.QsaHeadMark = &.{},
};

/// Custom commit callback passed by cull/cleanup callers (`ctx`, `sch.raw`, `slot.raw`).
pub const CommitHook = struct {
    ctx: ?*const anyopaque = null,
    call: *const fn (ctx: ?*const anyopaque, sch: *anyopaque, slot: *anyopaque) void,

    pub fn invoke(self: CommitHook, sch: *anyopaque, slot: *anyopaque) void {
        self.call(self.ctx, sch, slot);
    }
};

/// Concrete per-slot view consumed by `prefix_ops` without importing `scheduler.zig`.
pub const PrefixSlot = struct {
    /// Underlying `*Slot` pointer: checkout identity (`@intFromPtr(raw)`) and arch-hook handle.
    raw: *anyopaque,
    allocator: std.mem.Allocator,
    model: *LoadedModel,
    cache: *trunk.KVCache,
    legacy_gen: *?Generator,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    full_prompt: []const u32 = &.{},
    eos_token_ids: []const u32 = &.{},
    media_chain: []const prefix_policy.MediaSpan = &.{},
    ring_cps: *prefix_cache_mod.SlotRingCps,
    prefill_progress: *slot_mod.PrefillProgress,
    facts: slot_mod.Facts = .{},
    vision_key: u64 = 0,
    cache_key: u64 = 0,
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
    /// Slot phase/state callbacks.
    set_restore_tier: *const fn (*anyopaque, ?cache_stats.Source) void = noopSetRestoreTier,
    take_restore_tier: *const fn (*anyopaque) ?cache_stats.Source = noopTakeRestoreTier,
    mark_error: *const fn (*anyopaque, []const u8) void = noopMarkError,
    take_deferred_finish: *const fn (*anyopaque) ?slot_mod.DeferredFinish = noopTakeDeferredFinish,
    enter_terminated: *const fn (*anyopaque) void = noopUnary,
    clear_cancelled_prefill: *const fn (*anyopaque) void = noopUnary,
    request_resident_bytes: *const fn (*anyopaque) u64 = noopBytes,
    has_ledger: *const fn (*anyopaque) bool = noopBool,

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

    fn noopUnary(_: *anyopaque) void {}
    fn noopSetRestoreTier(_: *anyopaque, _: ?cache_stats.Source) void {}
    fn noopTakeRestoreTier(_: *anyopaque) ?cache_stats.Source {
        return null;
    }
    fn noopMarkError(_: *anyopaque, _: []const u8) void {}
    fn noopTakeDeferredFinish(_: *anyopaque) ?slot_mod.DeferredFinish {
        return null;
    }
    fn noopBytes(_: *anyopaque) u64 {
        return 0;
    }
    fn noopBool(_: *anyopaque) bool {
        return false;
    }
};

/// Concrete function-pointer hook table bridging `prefix_ops` to scheduler/arch/bill operations.
pub const PrefixHooks = struct {
    close_prefill: ?*const fn (slot: *anyopaque) void = null,
    prepare_commit: *const fn (slot: *anyopaque) anyerror!void = noopPrepareCommit,
    prepare_commit_label: *const fn (slot: *anyopaque) []const u8 = defaultLabel,
    publish_live: *const fn (sch: *anyopaque, slot: *anyopaque, hc: *prefix_cache_mod.HotPrefixCache, total_tokens: []const u32) void = noopPublishLive,
    commit_own: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *anyopaque, gen_opt: ?*Generator, total_tokens: []const u32, ssm_cps: ?[]trunk.SSMCheckpoint, prompt_len: usize) bool = noopCommitOwn,
    mtp_head_commit: *const fn (slot: *anyopaque, t: *trunk.Trunk, own_rows: bool) ?HeadParts = noopMtpHeadCommit,
    handoff_history: *const fn (slot: *anyopaque, cps: []trunk.SSMCheckpoint) void = noopHandoffHistory,
    cancelled_needs_checkpoints: *const fn (slot: *anyopaque) bool = noopBoolSlot,
    cancelled_entry_label: *const fn (slot: *anyopaque) []const u8 = defaultLabel,
    write_through: *const fn (hc: *prefix_cache_mod.HotPrefixCache, slot: *anyopaque, entry_id: *?u64, tokens: []const u32, media: prefix_cache_mod.MediaStamp, cps: []trunk.SSMCheckpoint, prompt_end: bool, s: mlx.mlx_stream) bool = noopWriteThrough,
    commits_at_cull: *const fn (slot: *anyopaque) bool = noopBoolSlot,
    release_state: *const fn (slot: *anyopaque) void = noopSlot,
    request_ended: *const fn (slot: *anyopaque) void = noopSlot,
    sync_parked: *const fn (model: *LoadedModel) void = noopModel,
    publish_hot_cache_residency: *const fn (sch: *anyopaque) void = noopSch,
    publish_live_kv_residency: *const fn (sch: *anyopaque) void = noopSch,
    ran_other: *const fn (sch: *anyopaque) void = noopSch,
    finish_slot: *const fn (sch: *anyopaque, slot: *anyopaque, reason: []const u8) void = noopFinishSlot,
    finish_spec: *const fn (slot: *anyopaque, g: *Generator) void = noopFinishSpec,
    finish_spec_at_cleanup: *const fn (slot: *anyopaque) void = noopSlot,
    reset_tables: *const fn (xfm: *trunk.Trunk) void = noopTrunk,
    close_request: *const fn (cfg: *const model_mod.ModelConfig) void = noopConfig,
    publish_model_reserved: *const fn (sch: *anyopaque, model: *LoadedModel) void = noopSchModel,

    fn noopPrepareCommit(_: *anyopaque) anyerror!void {}
    fn defaultLabel(_: *anyopaque) []const u8 {
        return "";
    }
    fn noopPublishLive(_: *anyopaque, _: *anyopaque, _: *prefix_cache_mod.HotPrefixCache, _: []const u32) void {}
    fn noopCommitOwn(_: *prefix_cache_mod.HotPrefixCache, _: *anyopaque, _: ?*Generator, _: []const u32, _: ?[]trunk.SSMCheckpoint, _: usize) bool {
        return false;
    }
    fn noopMtpHeadCommit(_: *anyopaque, _: *trunk.Trunk, _: bool) ?HeadParts {
        return null;
    }
    fn noopHandoffHistory(_: *anyopaque, _: []trunk.SSMCheckpoint) void {}
    fn noopBoolSlot(_: *anyopaque) bool {
        return false;
    }
    fn noopWriteThrough(_: *prefix_cache_mod.HotPrefixCache, _: *anyopaque, _: *?u64, _: []const u32, _: prefix_cache_mod.MediaStamp, _: []trunk.SSMCheckpoint, _: bool, _: mlx.mlx_stream) bool {
        return false;
    }
    fn noopSlot(_: *anyopaque) void {}
    fn noopModel(_: *LoadedModel) void {}
    fn noopSch(_: *anyopaque) void {}
    fn noopFinishSlot(_: *anyopaque, _: *anyopaque, _: []const u8) void {}
    fn noopFinishSpec(_: *anyopaque, _: *Generator) void {}
    fn noopTrunk(_: *trunk.Trunk) void {}
    fn noopConfig(_: *const model_mod.ModelConfig) void {}
    fn noopSchModel(_: *anyopaque, _: *LoadedModel) void {}
};

/// Concrete scheduler view consumed by `prefix_ops` commit/finalize/cleanup paths.
pub const PrefixHost = struct {
    raw: *anyopaque,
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
    collect_droppable: *const fn (sch: *anyopaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void,
    leave_pass_batch: *const fn (sch: *anyopaque, slots: []const *anyopaque) void,
    view_slot: *const fn (slot: *anyopaque) PrefixSlot,
};

/// Concrete write-through context stored inside `SlotPrefill` so `prefill_driver.zig`
/// and `prefix_ops.zig` remain independent of the concrete `Slot` type.
pub const WriteThroughCtx = struct {
    slot: *anyopaque,
    view_slot: *const fn (*anyopaque) PrefixSlot,
    hooks: *const PrefixHooks,
    chunks: u32 = 0,
    /// The SSD entry this prefill is writing, for an arch whose entry grows across chunks.
    entry_id: ?u64 = null,
};

pub fn dflashContextCoversPrefix(context_len: usize, prefix_len: usize) bool {
    return context_len == prefix_len;
}

/// Only an all-pad generation poisons the prefix; a zero-token one still holds a real prefill.
pub fn commitDeclinesPadOnly(n_gen: usize, all_pad: bool) bool {
    return n_gen > 0 and all_pad;
}

/// Whether the slot's model runs on Sushi Cooler, where a request reserved its last row.
pub fn coolerSlot(slot: *const PrefixSlot) bool {
    const config = slot.model.config orelse return false;
    return cooler_side.onEngine(config);
}

/// A Sushi Cooler request reserved its last row, and a hot-cache entry bills the capacity of its buffers: the cache is cut
/// to the rows it holds before it is committed (`KVCache.shrinkToRows`, priced by `bills.commitTrimBytes`).
/// Skipped when RAM prefix caching is off (`!hc.ram_enabled`), since SSD-only commits slice `0..step` rows directly and
/// `slot.cache` is released when the slot drains.
pub fn shrinkForCommit(slot: *const PrefixSlot, hc: *const prefix_cache_mod.HotPrefixCache) !void {
    if (!hc.ram_enabled or !coolerSlot(slot)) return;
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

fn prefillWriteThroughImpl(
    hooks: *const PrefixHooks,
    slot: *const PrefixSlot,
    chunks: *u32,
    entry_id: *?u64,
    abs_kv_pos: usize,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
) void {
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (!hc.ssd_first) return;
    const d = if (hc.disk) |*dd| dd else return;
    if (d.writer == null) return;
    if (abs_kv_pos == 0 or abs_kv_pos > slot.full_prompt.len) return;
    const s = if (slot.model.handle) |h| arch_handle.stream(h) else return;
    chunks.* += 1;
    // A chunk record covers a prefix, so it may claim only the media blocks inside it.
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, abs_kv_pos);
    if (hooks.write_through(hc, slot.raw, entry_id, slot.full_prompt[0..abs_kv_pos], media, cps, prompt_end, s)) return;
    hc.commit_media_chain = slot.media_chain;
    // RAM-backed mode banks one chunk as crash salvage. SSD-only mode must keep pace with
    // prefill or the first completed turn can leave most of its prefix unavailable after restart.
    hc.writeThroughHybrid(
        slot.cache.entries,
        slot.cache.config,
        slot.full_prompt[0..abs_kv_pos],
        slot.has_tools,
        media,
        slot.restored_disk.*,
        cps,
        slot.ssm_entries orelse &.{},
        if (hc.ram_enabled) WRITE_THROUGH_FLUSH_BOUND_BYTES else std.math.maxInt(u64),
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
    cache_stats.process.recordHit(tier);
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
    const style: mtp_plan.CloserStyle = if (gen.native_dflash.enabled) .bare_closer else .newline_before_closer;
    if (!mtp_plan.thoughtEdgesSurvive(style, first, tail)) {
        log.info("[prefix] no thought restore point: the template re-renders the thought's edges\n", .{});
        gen.dropThoughtPoint();
    }
}

/// Commit the forwarded prefix of a prefill the client disconnected from
/// (error.Cancelled out of `Generator.initWithOptions`; `legacy_gen` was
/// never assigned). The partial KV in `slot.cache` is valid — every chunk
/// that ran was a real forward — so the next request sharing this prefix
/// skips exactly those chunks.
pub fn commitCancelledPrefillSlot(slot: *const PrefixSlot, hc: *prefix_cache_mod.HotPrefixCache, hooks: *const PrefixHooks) void {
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
    defer _ = hc.takeCommitMeta();
    if (hooks.commit_own(hc, slot.raw, null, slot.full_prompt[0..len], cps, len)) return;
    hc.commit_restored = slot.restored_disk.*;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot.raw);
    const st = hc.commitWithMediaState(slot.cache, slot.full_prompt[0..len], slot.has_tools, media.key, slot.cache_key, media_start, cps, null, null, len) catch |err| {
        log.warn("[hot-cache] cancelled-prefill commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    switch (st) {
        .ok => |n| log.info("[hot-cache] committed {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .disk_only => |n| log.info("[disk-cache] captured {d}/{d} prompt tokens from a cancelled prefill\n", .{ n, slot.full_prompt.len }),
        .kept_resident => |n| log.info("[hot-cache] kept resident {d}-token entry; oversized candidate declined\n", .{n}),
        .declined => {},
    }
}

/// Phase A6: commit a slot's KV cache to the hot prefix cache.
/// Called from the inference thread BEFORE `markFinished` broadcasts, or at cull/cleanup on cancelled paths.
/// Skipped for pad-only generations, errored slots, and unreadable Metal error latches.
pub fn commitSlotIfApplicable(host: PrefixHost, slot: *const PrefixSlot) void {
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (slot.error_code.* != null) return;
    if (mlx.errorPending()) return;
    defer mlx.settleHandled("[hot-cache] the commit");
    defer _ = hc.takeCommitMeta();
    const gen_ptr = if (slot.legacy_gen.*) |*g| g else {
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

    if (takeDecodeEndPoint(slot, gen_ptr)) |end| {
        hc.commit_end_note = end.label();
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
    const mtp_commit: ?prefix_cache_mod.DflashCommit = blk: {
        const mc = if (gen_ptr.mtp_cache) |*m| m else break :blk null;
        if (gen_ptr.mtp_head_released) break :blk null;
        const committed = gen_ptr.mtpCommittedHistoryLen();
        if (committed == 0) break :blk null;
        mc.truncate(committed, arch_handle.trunk(slot.model.handle.?).s) catch |err| {
            log.warn("[hot-cache] mtp history trim failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
        const own_rows = hc.ram_enabled and coolerSlot(slot);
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
    const dflash_commit: ?prefix_cache_mod.DflashCommit = if (gen_ptr.dflash_ctx) |*dc|
        if (dflashContextCoversPrefix(dc.absLen(), total_len))
            .{ .cache = &dc.cache, .base_pos = dc.base_pos }
        else
            null
    else
        null;
    const ring_cps = slot.ring_cps.*;
    slot.ring_cps.* = .{};
    hc.commit_restored = slot.restored_disk.*;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot.raw);
    const finish_st = hc.commitWithRing(slot.cache, total_tokens, slot.has_tools, slot.vision_key, slot.cache_key, slot.media_start, ssm_cps_opt, dflash_commit, mtp_commit, slot.full_prompt.len, ring_cps) catch |err| {
        log.warn("[hot-cache] commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    host.hooks.publish_hot_cache_residency(host.raw);
    _ = finish_st;
}

/// The end of a request's native state, the one sequence of every path that ends one: its prefix-cache checkout is
/// released (so an entry it held counts as parked and evictable), its state is freed or parked on the model, and its
/// reservation gives way to what the model now parks (`requestEnded`, or `syncParked` if a checkout/state moved without
/// a live ledger reservation). The bill reads the parked bytes after the state moved, never before. A no-op second call
/// on an already-ended slot changes no ledger line.
pub fn releaseRequestState(slot: *const PrefixSlot, why: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.legacy_gen.*) |*g| g.dropPending();
    slot.cache.releaseSharedViews();
    const released_checkout = if (slot.model.prefix_cache) |*hc| hc.releaseCheckoutMoved(@intFromPtr(slot.raw), why) else false;
    slot.restored_entry.* = 0;
    slot.restored_whole.* = false;
    const state_before = slot.requestResidentBytes();
    hooks.release_state(slot.raw);
    const state_after = slot.requestResidentBytes();
    const had_ledger = slot.hasLedger();
    hooks.request_ended(slot.raw);
    if (!had_ledger and (released_checkout or state_before != state_after)) hooks.sync_parked(slot.model);
}

/// Idempotently releases request/checkout/ledger state at most once per slot (`slot.state_released`), inside
/// the model's engine turn. Used directly by error/retry paths that do not hold a `Scheduler`.
pub fn releaseStateOnce(slot: *const PrefixSlot, reason: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.state_released.*) return;
    slot.state_released.* = true;
    releaseRequestState(slot, reason, hooks);
}

const FinalizeBridge = struct {
    host: ?PrefixHost,
    hooks: *const PrefixHooks,
    slot: *const PrefixSlot,
    custom_commit: ?CommitHook,

    fn closePrefill(raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        if (b.hooks.close_prefill) |f| f(b.slot.raw);
    }
    fn commit(_: ?*anyopaque, raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        const host = b.host orelse return;
        if (b.custom_commit) |cb| {
            cb.invoke(host.raw, b.slot.raw);
        } else {
            commitSlotIfApplicable(host, b.slot);
        }
    }
    fn release(raw: *anyopaque, why: []const u8) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        releaseRequestState(b.slot, why, b.hooks);
    }
    fn enterTerminated(raw: *anyopaque) void {
        const b: *const @This() = @ptrCast(@alignCast(raw));
        b.slot.enterTerminated();
    }
};

/// Unified idempotent slot finalizer for paths without a `Scheduler` handle (e.g. `failPrefill`,
/// `releaseNativeState`): closes any active `SlotPrefill`, releases request/checkout/ledger state
/// once, and transitions `exec_phase` to `.terminated`. Never commits prefix state.
pub fn finalizeSlotWithoutCommitOnce(slot: *const PrefixSlot, reason: []const u8, hooks: *const PrefixHooks) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var bridge: FinalizeBridge = .{
        .host = null,
        .hooks = hooks,
        .slot = slot,
        .custom_commit = null,
    };
    slot_mod.runFinalizeOnce(.{
        .slot = &bridge,
        .prefix_committed = slot.prefix_committed,
        .state_released = slot.state_released,
        .close_prefill = FinalizeBridge.closePrefill,
        .commit = null,
        .release = FinalizeBridge.release,
        .enter_terminated = FinalizeBridge.enterTerminated,
    }, .{
        .close_prefill = true,
        .commit = false,
        .release = true,
        .release_reason = reason,
        .terminate_phase = true,
    });
}

/// Unified idempotent finalizer for every slot termination path (`finishSlot`, `postPrefillTerminalWith`,
/// `cullDecodingWith`, `commitCancelledAtCleanup`, `cleanupSlot`). Delegates to `slot.runFinalizeOnce`,
/// enforcing `closePrefill -> commit -> release -> enterTerminated` ordering under the model's engine
/// turn and latching `prefix_committed` and `state_released` independently so each runs at most once.
pub fn finalizeSlotOnce(
    host: PrefixHost,
    slot: *const PrefixSlot,
    mode: FinalizeMode,
    custom_commit: ?CommitHook,
) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var bridge: FinalizeBridge = .{
        .host = host,
        .hooks = host.hooks,
        .slot = slot,
        .custom_commit = custom_commit,
    };
    slot_mod.runFinalizeOnce(.{
        .slot = &bridge,
        .prefix_committed = slot.prefix_committed,
        .state_released = slot.state_released,
        .close_prefill = FinalizeBridge.closePrefill,
        .commit = FinalizeBridge.commit,
        .release = FinalizeBridge.release,
        .enter_terminated = FinalizeBridge.enterTerminated,
    }, mode);
}

/// A cancelled decode-phase slot commits at the cull when its state is not the slot's own, or is reset right after
/// (`sched.commitsAtCull`), or its model runs on the static ledger (so `static_bill.requestEnded` observes the
/// committed prefix-cache entry before releasing the slot's reservation).
pub fn commitsAtCull(slot: *const PrefixSlot, hooks: *const PrefixHooks) bool {
    if (!sched_policy.cancelOpen(slot.isCancelled(), slot.finished.*, slot.error_code.* != null)) return false;
    if (slot.model.config) |c| if (c.static_ledger != null) return true;
    return hooks.commits_at_cull(slot.raw);
}

/// A slot cancelled as its prefill ends joins neither `decoding` nor the cleanup queue until its connection completes
/// it, so the next exclusive request may take the state first: it commits here (when `commitsAtCull`), before the
/// release, as a cull does.
pub fn postPrefillTerminalWith(
    host: PrefixHost,
    slot: *const PrefixSlot,
    commit: CommitHook,
) bool {
    if (slot.state.* == .errored) return true;
    if (!slot.isCancelled()) return false;
    finalizeSlotOnce(
        host,
        slot,
        .{
            .commit = commitsAtCull(slot, host.hooks),
            .release = true,
            .release_reason = "slot release",
        },
        commit,
    );
    return true;
}

/// Drops finished/errored/detached/cancelled slots from `decoding`, settling any deferred finish and committing
/// cancelled slots whose native state is shared or ledger-billed before releasing their request state.
pub fn cullDecodingWith(
    target: CullTarget,
    commit: CommitHook,
) void {
    const host = target.host;
    var dropped: std.ArrayList(*anyopaque) = .empty;
    defer dropped.deinit(host.allocator);
    target.collect_droppable(host.raw, &dropped, host.allocator);
    defer target.leave_pass_batch(host.raw, dropped.items);

    for (dropped.items) |raw_s| {
        const s = target.view_slot(raw_s);
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        if (s.takeDeferredFinish()) |df| {
            if (df.error_name) |name| {
                s.markError(name);
                finalizeSlotOnce(host, &s, .{ .commit = false, .release = true, .release_reason = "slot release" }, null);
            } else if (s.error_code.* != null) {
                finalizeSlotOnce(host, &s, .{ .commit = false, .release = true, .release_reason = "slot release" }, null);
            } else if (s.isCancelled()) {
                finalizeSlotOnce(host, &s, .{ .commit = commitsAtCull(&s, host.hooks), .release = true, .release_reason = "slot release" }, commit);
            } else {
                host.hooks.finish_slot(host.raw, s.raw, df.reason);
            }
            continue;
        }
        finalizeSlotOnce(host, &s, .{ .commit = commitsAtCull(&s, host.hooks), .release = true, .release_reason = "slot release" }, commit);
    }
    if (dropped.items.len > 0) {
        host.queue_mu.lockUncancelable(host.io);
        host.hooks.publish_live_kv_residency(host.raw);
        host.queue_mu.unlock(host.io);
        host.hooks.ran_other(host.raw);
    }
}

pub fn commitCancelledAtCleanup(
    host: PrefixHost,
    slot: *const PrefixSlot,
    commit: CommitHook,
) void {
    finalizeSlotOnce(host, slot, .{ .commit = true, .release = false }, commit);
}

/// Inference-thread cleanup step for one completed slot before `deinit`.
/// Applies any deferred hosted error before checking commit eligibility, commits a genuine
/// unfinished cancellation if not already committed at cull, flushes pending disk writes, and
/// idempotently releases request/ledger state.
pub fn cleanupSlot(host: PrefixHost, s: *const PrefixSlot) void {
    const turn = arch_handle.turnFor(s.model.handle, s.model.config);
    defer turn.end();
    if (s.takeDeferredFinish()) |df| {
        if (df.error_name) |name| s.markError(name);
    }
    if (s.isCancelled() and !s.finished.* and s.error_code.* == null) {
        if (s.legacy_gen.*) |*g| {
            host.hooks.finish_spec(s.raw, g);
            g.logArchMeters();
        }
        finalizeSlotOnce(host, s, .{ .commit = true, .release = false }, null);
        if (s.model.prefix_cache) |*hc| {
            if (s.model.handle) |h| {
                const flushed = hc.disk_dirty;
                hc.flushPendingDisk(arch_handle.stream(h));
                if (flushed) host.hooks.sync_parked(s.model);
            }
        }
        mlx.settleHandled("[disk-cache] a cancelled request's flush");
    }
    host.hooks.finish_spec_at_cleanup(s.raw);
    if (s.model.handle) |h| host.hooks.reset_tables(arch_handle.trunk(h));
    finalizeSlotOnce(host, s, .{ .commit = false, .release = true, .release_reason = "slot cleanup" }, null);
    if (s.model.config) |c| host.hooks.close_request(c);
    host.hooks.publish_model_reserved(host.raw, s.model);
}

// ============================================================================
// Unit Tests
// ============================================================================

const StubSlot = struct {
    allocator: std.mem.Allocator = testing.allocator,
    model: *LoadedModel,
    cache: trunk.KVCache,
    legacy_gen: ?Generator = null,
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

    fn setRestoreTierCb(raw: *anyopaque, tier: ?cache_stats.Source) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.restore_tier = tier;
    }
    fn takeRestoreTierCb(raw: *anyopaque) ?cache_stats.Source {
        const s: *@This() = @ptrCast(@alignCast(raw));
        const t = s.restore_tier;
        s.restore_tier = null;
        return t;
    }
    fn markErrorCb(raw: *anyopaque, name: []const u8) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.markError(name);
    }
    fn takeDeferredFinishCb(raw: *anyopaque) ?slot_mod.DeferredFinish {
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
    fn clearCancelledPrefillCb(raw: *anyopaque) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.cancelled_prefill = .{};
    }
    fn requestResidentBytesCb(raw: *anyopaque) u64 {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.request_bytes;
    }
    fn hasLedgerCb(raw: *anyopaque) bool {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.ledger != null;
    }

    fn view(self: *@This()) PrefixSlot {
        return .{
            .raw = self,
            .allocator = self.allocator,
            .model = self.model,
            .cache = &self.cache,
            .legacy_gen = &self.legacy_gen,
            .ssm_entries = self.ssm_entries,
            .full_prompt = self.full_prompt,
            .eos_token_ids = self.eos_token_ids,
            .media_chain = self.media_chain,
            .ring_cps = &self.ring_cps,
            .prefill_progress = &self.prefill_progress,
            .facts = self.facts,
            .vision_key = self.vision_key,
            .cache_key = self.cache_key,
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
        };
    }

    fn viewOpaque(raw: *anyopaque) PrefixSlot {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.view();
    }
};

const StubSch = struct {
    allocator: std.mem.Allocator = testing.allocator,
    io: std.Io = testing.io,
    queue_mu: std.Io.Mutex = .init,
    decoding: std.ArrayList(*StubSlot) = .empty,
    joined_resets: usize = 0,
    leave_pass_calls: usize = 0,

    fn host(self: *@This()) PrefixHost {
        return .{
            .raw = self,
            .allocator = self.allocator,
            .io = self.io,
            .queue_mu = &self.queue_mu,
            .hooks = &stub_hooks,
        };
    }

    fn cullTarget(self: *@This()) CullTarget {
        return .{
            .host = self.host(),
            .collect_droppable = collectDroppable,
            .leave_pass_batch = leavePassBatch,
            .view_slot = StubSlot.viewOpaque,
        };
    }

    fn collectDroppable(raw: *anyopaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        var i: usize = 0;
        while (i < self.decoding.items.len) {
            const s = self.decoding.items[i];
            const drop = !s.joinsTick();
            if (drop and if (out.append(allocator, s)) true else |_| false) {
                _ = self.decoding.orderedRemove(i);
                _ = s.in_pass.fetchAdd(1, .seq_cst);
            } else i += 1;
        }
        if (self.decoding.items.len == 0) self.joined_resets += 1;
    }

    fn leavePassBatch(raw: *anyopaque, slots: []const *anyopaque) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        for (slots) |rs| {
            const s: *StubSlot = @ptrCast(@alignCast(rs));
            _ = s.in_pass.fetchSub(1, .seq_cst);
            self.leave_pass_calls += 1;
        }
    }
};

const StubOpsState = struct {
    var commits: usize = 0;
    var release_state_calls: usize = 0;
    var request_ended_calls: usize = 0;
    var sync_parked_calls: usize = 0;
    var write_through_calls: usize = 0;
    var write_through_handled: bool = false;
    var write_through_last_len: usize = 0;
    var commits_at_cull_val: bool = false;
    var publish_hot_calls: usize = 0;
    var finish_slot_calls: usize = 0;
    var finish_spec_calls: usize = 0;
    var reset_tables_calls: usize = 0;
    var close_request_calls: usize = 0;
    var publish_reserved_calls: usize = 0;
    var events: [16]u8 = undefined;
    var events_len: usize = 0;

    fn reset() void {
        commits = 0;
        release_state_calls = 0;
        request_ended_calls = 0;
        sync_parked_calls = 0;
        write_through_calls = 0;
        write_through_handled = false;
        write_through_last_len = 0;
        commits_at_cull_val = false;
        publish_hot_calls = 0;
        finish_slot_calls = 0;
        finish_spec_calls = 0;
        reset_tables_calls = 0;
        close_request_calls = 0;
        publish_reserved_calls = 0;
        events_len = 0;
    }

    fn pushEvent(ch: u8) void {
        if (events_len < events.len) {
            events[events_len] = ch;
            events_len += 1;
        }
    }
};

const StubOps = struct {
    fn writeThrough(
        _: *prefix_cache_mod.HotPrefixCache,
        _: *anyopaque,
        entry_id: *?u64,
        tokens: []const u32,
        _: prefix_cache_mod.MediaStamp,
        _: []trunk.SSMCheckpoint,
        _: bool,
        _: mlx.mlx_stream,
    ) bool {
        StubOpsState.write_through_calls += 1;
        StubOpsState.write_through_last_len = tokens.len;
        entry_id.* = 42;
        return StubOpsState.write_through_handled;
    }
    fn commitsAtCull(_: *anyopaque) bool {
        return StubOpsState.commits_at_cull_val;
    }
    fn releaseState(raw: *anyopaque) void {
        const slot: *StubSlot = @ptrCast(@alignCast(raw));
        StubOpsState.release_state_calls += 1;
        StubOpsState.pushEvent('R');
        slot.request_bytes = 0;
    }
    fn requestEnded(raw: *anyopaque) void {
        const slot: *StubSlot = @ptrCast(@alignCast(raw));
        StubOpsState.request_ended_calls += 1;
        StubOpsState.pushEvent('E');
        slot.ledger = null;
    }
    fn syncParked(_: *LoadedModel) void {
        StubOpsState.sync_parked_calls += 1;
        StubOpsState.pushEvent('S');
    }
    fn publishHotCacheResidency(_: *anyopaque) void {
        StubOpsState.publish_hot_calls += 1;
    }
    fn finishSlot(_: *anyopaque, raw: *anyopaque, _: []const u8) void {
        const slot: *StubSlot = @ptrCast(@alignCast(raw));
        StubOpsState.finish_slot_calls += 1;
        slot.finished = true;
    }
    fn finishSpecAtCleanup(_: *anyopaque) void {
        StubOpsState.finish_spec_calls += 1;
    }
    fn resetTables(_: *trunk.Trunk) void {
        StubOpsState.reset_tables_calls += 1;
    }
    fn closeRequest(_: *const model_mod.ModelConfig) void {
        StubOpsState.close_request_calls += 1;
    }
    fn publishModelReserved(_: *anyopaque, _: *LoadedModel) void {
        StubOpsState.publish_reserved_calls += 1;
    }
};

const stub_hooks: PrefixHooks = .{
    .write_through = StubOps.writeThrough,
    .commits_at_cull = StubOps.commitsAtCull,
    .release_state = StubOps.releaseState,
    .request_ended = StubOps.requestEnded,
    .sync_parked = StubOps.syncParked,
    .publish_hot_cache_residency = StubOps.publishHotCacheResidency,
    .finish_slot = StubOps.finishSlot,
    .finish_spec_at_cleanup = StubOps.finishSpecAtCleanup,
    .reset_tables = StubOps.resetTables,
    .close_request = StubOps.closeRequest,
    .publish_model_reserved = StubOps.publishModelReserved,
};

fn stubCustomCommitCall(_: ?*const anyopaque, _: *anyopaque, _: *anyopaque) void {
    StubOpsState.commits += 1;
    StubOpsState.pushEvent('C');
}

const stubCustomCommit: CommitHook = .{ .call = stubCustomCommitCall };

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

test "prefix_ops: pad-only, dflash-coverage, and write-through gates" {
    try testing.expect(!commitDeclinesPadOnly(0, true));
    try testing.expect(!commitDeclinesPadOnly(4, false));
    try testing.expect(commitDeclinesPadOnly(1, true));

    try testing.expect(dflashContextCoversPrefix(128, 128));
    try testing.expect(!dflashContextCoversPrefix(120, 128));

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
    const before = cache_stats.process.snapshot();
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
    const after = cache_stats.process.snapshot();
    try testing.expectEqual(before.hits[0], after.hits[0]);
    try testing.expectEqual(before.hits[1] + 1, after.hits[1]);
}

test "prefix_ops: finalizeSlotOnce commits before releasing and is strictly idempotent" {
    StubOpsState.reset();
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var sch = StubSch{};
    const model = try stubLoadedModel(reg, "fin", null);
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request_bytes = 4096,
    };
    var gen: Generator = undefined;
    gen.pending = .{ .logits = mlx.mlx_array_new() };
    slot.legacy_gen = gen;

    const sv = slot.view();
    finalizeSlotOnce(sch.host(), &sv, .{ .commit = true, .release = true, .release_reason = "finish" }, stubCustomCommit);
    try testing.expect(slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
    try testing.expect(slot.legacy_gen.?.pending == null);
    try testing.expectEqualStrings("CRES", StubOpsState.events[0..StubOpsState.events_len]);

    // Second call (e.g. cleanup after finish/cull) must skip both commit and release.
    finalizeSlotOnce(sch.host(), &sv, .{ .commit = true, .release = true, .release_reason = "slot cleanup" }, stubCustomCommit);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
}

test "prefix_ops: release at cull leaves deferred cleanup commit able to run once" {
    StubOpsState.reset();
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var sch = StubSch{};
    var cfg = model_mod.ModelConfig{};
    const model = try stubLoadedModel(reg, "cull", &cfg);
    defer model.config = null;
    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request_bytes = 2048,
        .cancelled = .init(true),
    };
    defer sch.decoding.deinit(testing.allocator);
    try sch.decoding.append(testing.allocator, &slot);

    // `commitsAtCull == false`: cull drops & releases state (`state_released = true`), leaving `prefix_committed = false`.
    cullDecodingWith(sch.cullTarget(), stubCustomCommit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(usize, 1), sch.leave_pass_calls);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
    try testing.expect(!slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expectEqual(@as(usize, 0), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);

    // Deferred cleanup commit runs once via commitCancelledAtCleanup and skips redundant release.
    const sv = slot.view();
    commitCancelledAtCleanup(sch.host(), &sv, stubCustomCommit);
    commitCancelledAtCleanup(sch.host(), &sv, stubCustomCommit);
    finalizeSlotOnce(sch.host(), &sv, .{ .commit = false, .release = true, .release_reason = "slot cleanup" }, null);
    try testing.expect(slot.prefix_committed);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
}

test "prefix_ops: releaseRequestState keeps parked ledger accurate and clears restored state" {
    const ledger_mod = @import("../ledger.zig");
    StubOpsState.reset();
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var led = ledger_mod.Ledger{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 128 * 1024);

    var cfg = model_mod.ModelConfig{};
    cfg.static_ledger = &led;
    const model = try stubLoadedModel(reg, "rel", &cfg);
    defer model.config = null;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        model.prefix_cache.?.deinit();
        model.prefix_cache = null;
    }

    var slot = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .restored_entry = 7,
        .restored_whole = true,
        .ledger = null,
        .request_bytes = 0,
    };
    const sv = slot.view();

    // No checkout and no state delta -> `requestEnded` runs, `syncParked` does not.
    releaseRequestState(&sv, "slot cleanup", &stub_hooks);
    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    try testing.expectEqual(@as(usize, 1), StubOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 0), StubOpsState.sync_parked_calls);

    // Adding an active checkout causes `releaseRequestState` to release it and sync `.parked`.
    const hc = &model.prefix_cache.?;
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 64 * 1024,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    prefix_cache_mod.HotPrefixCache.beginCheckout(&hc.entries.items[0], @intFromPtr(&slot), .whole);
    releaseRequestState(&sv, "slot cleanup", &stub_hooks);
    try testing.expect(hc.entries.items[0].checkout == null);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
}

test "prefix_ops: postPrefillTerminalWith, deferred_finish_error cleanup, and cancelled prefill commit" {
    StubOpsState.reset();
    StubOpsState.commits_at_cull_val = true;
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    var sch = StubSch{};
    const model = try stubLoadedModel(reg, "post", null);

    var cancelled_pre = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
    };
    const cpv = cancelled_pre.view();
    try testing.expect(postPrefillTerminalWith(sch.host(), &cpv, stubCustomCommit));
    try testing.expect(cancelled_pre.prefix_committed);
    try testing.expect(cancelled_pre.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);

    // Cleanup with a deferred finish error must apply error before commit check and leave `prefix_committed` false.
    var err_race = StubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
        .deferred_finish_reason = "stop",
        .deferred_finish_error = "MlxError",
    };
    const erv = err_race.view();
    cleanupSlot(sch.host(), &erv);
    try testing.expectEqualStrings("MlxError", err_race.error_code.?);
    try testing.expect(!err_race.prefix_committed);
    try testing.expect(err_race.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);

    // Cancelled prefill without Generator commits forwarded chunks when MLX GPU is available.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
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
    try prefix_cache_mod.testFillCache(&pslot.cache, s, 2, 512);
    const pv = pslot.view();
    finalizeSlotOnce(sch.host(), &pv, .{ .commit = true, .release = true, .release_reason = "cancelled" }, null);
    try testing.expect(pslot.prefix_committed);
    try testing.expect(pslot.state_released);
    try testing.expectEqual(@as(usize, 1), m_gpu.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(usize, 320), m_gpu.prefix_cache.?.entries.items[0].tokens.len);

    // Write-through callback checks writer/stream/span gates and hands chunk prefix to `hooks.write_through`.
    {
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
        m_gpu.prefix_cache.?.disk.?.writer = @ptrFromInt(8);
        defer {
            m_gpu.prefix_cache.?.disk.?.writer = null;
            m_gpu.prefix_cache.?.disk.?.deinit();
            m_gpu.prefix_cache.?.disk = null;
        }
        try testing.expect(!writeThroughArmed(&pv, 200));
        try testing.expect(writeThroughArmed(&pv, 256));
        var wt_ctx = WriteThroughCtx{
            .slot = &pslot,
            .view_slot = StubSlot.viewOpaque,
            .hooks = &stub_hooks,
        };
        StubOpsState.write_through_handled = true;
        prefillWriteThroughCb(&wt_ctx, 256, &.{}, false);
        try testing.expectEqual(@as(u32, 1), wt_ctx.chunks);
        try testing.expectEqual(@as(usize, 1), StubOpsState.write_through_calls);
        try testing.expectEqual(@as(usize, 256), StubOpsState.write_through_last_len);
        try testing.expectEqual(@as(?u64, 42), wt_ctx.entry_id);
    }
}
