//! Scheduler prefix-cache commit, write-through, restore bookkeeping, cull/cleanup
//! orchestration, and unified idempotent slot finalization (`finalizeSlotOnce`).
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, or architecture modules; accepts typed scheduler/slot values and
//! arch/bill hook bundles through `anytype` / comptime parameters.
const std = @import("std");
const testing = std.testing;
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const cooler_side = @import("../cooler_side.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const sched_policy = @import("../sched_policy.zig");
const slot_mod = @import("slot.zig");
const trunk = @import("../trunk.zig");

/// The write-through hook's per-call flush bound: one byte, so the chunk loop stops after the first chunk it writes.
pub const WRITE_THROUGH_FLUSH_BOUND_BYTES: u64 = 1;

pub fn WriteThroughCtx(comptime SlotType: type) type {
    return struct {
        slot: *SlotType,
        chunks: u32 = 0,
        /// The SSD entry this prefill is writing, for an arch whose entry grows across chunks.
        entry_id: ?u64 = null,
    };
}

/// Type-erased write-through context stored inside `SlotPrefill` so `prefill_driver.zig`
/// remains independent of the concrete `Slot` type.
pub const OpaqueWriteThroughCtx = struct {
    slot: *anyopaque,
    chunks: u32 = 0,
    entry_id: ?u64 = null,
};

pub const FinalizeMode = slot_mod.FinalizeMode;

fn slotIsCancelled(slot: anytype) bool {
    const Child = std.meta.Child(@TypeOf(slot));
    if (@hasDecl(Child, "isCancelled")) return slot.isCancelled();
    return slot.cancelled.load(.acquire);
}

pub fn dflashContextCoversPrefix(context_len: usize, prefix_len: usize) bool {
    return context_len == prefix_len;
}

/// Only an all-pad generation poisons the prefix; a zero-token one still holds a real prefill.
pub fn commitDeclinesPadOnly(n_gen: usize, all_pad: bool) bool {
    return n_gen > 0 and all_pad;
}

/// Whether the slot's model runs on Sushi Cooler, where a request reserved its last row.
pub fn coolerSlot(slot: anytype) bool {
    const config = slot.model.config orelse return false;
    return cooler_side.onEngine(config);
}

/// A Sushi Cooler request reserved its last row, and a hot-cache entry bills the capacity of its buffers: the cache is cut
/// to the rows it holds before it is committed (`KVCache.shrinkToRows`, priced by `bills.commitTrimBytes`).
/// Skipped when RAM prefix caching is off (`!hc.ram_enabled`), since SSD-only commits slice `0..step` rows directly and
/// `slot.cache` is released when the slot drains.
pub fn shrinkForCommit(slot: anytype, hc: *const prefix_cache_mod.HotPrefixCache) !void {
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
pub fn writeThroughArmed(slot: anytype, new_span: usize) bool {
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
    comptime SlotType: type,
    comptime ops: anytype,
    opaque_ctx: *anyopaque,
    abs_kv_pos: usize,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
) void {
    const wc: *WriteThroughCtx(SlotType) = @ptrCast(@alignCast(opaque_ctx));
    prefillWriteThroughImpl(ops, wc.slot, &wc.chunks, &wc.entry_id, abs_kv_pos, cps, prompt_end);
}

pub fn prefillWriteThroughOpaqueCb(
    comptime SlotType: type,
    comptime ops: anytype,
    opaque_ctx: *anyopaque,
    abs_kv_pos: usize,
    cps: []trunk.SSMCheckpoint,
    prompt_end: bool,
) void {
    const wc: *OpaqueWriteThroughCtx = @ptrCast(@alignCast(opaque_ctx));
    const slot: *SlotType = @ptrCast(@alignCast(wc.slot));
    prefillWriteThroughImpl(ops, slot, &wc.chunks, &wc.entry_id, abs_kv_pos, cps, prompt_end);
}

fn prefillWriteThroughImpl(
    comptime ops: anytype,
    slot: anytype,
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
    if (ops.writeThrough(hc, slot, entry_id, slot.full_prompt[0..abs_kv_pos], media, cps, prompt_end, s)) return;
    hc.commit_media_chain = slot.media_chain;
    // RAM-backed mode banks one chunk as crash salvage. SSD-only mode must keep pace with
    // prefill or the first completed turn can leave most of its prefix unavailable after restart.
    hc.writeThroughHybrid(
        slot.cache.entries,
        slot.cache.config,
        slot.full_prompt[0..abs_kv_pos],
        slot.has_tools,
        media,
        slot.restored_disk,
        cps,
        slot.ssm_entries orelse &.{},
        if (hc.ram_enabled) WRITE_THROUGH_FLUSH_BOUND_BYTES else std.math.maxInt(u64),
        s,
    );
}

/// A restore that landed `matched` tokens from `source`: on the slot at once, so a live row shows it through the
/// prefill. `discardRestore` takes it back.
pub fn noteRestore(slot: anytype, matched: u32, source: cache_stats.Source) void {
    const Child = std.meta.Child(@TypeOf(slot));
    slot.cached_tokens = matched;
    if (@hasDecl(Child, "setRestoreTier")) {
        slot.setRestoreTier(source);
    } else {
        slot.restore_tier = source;
    }
}

/// Counts the tier hit of the restore a request keeps, once its prefill completes: a restore a retry or an abort throws
/// away is no hit, so hits never exceed the requests that logged `cached_tokens`.
pub fn recordKeptRestore(slot: anytype) void {
    const Child = std.meta.Child(@TypeOf(slot));
    const tier = if (@hasDecl(Child, "takeRestoreTier"))
        slot.takeRestoreTier() orelse return
    else blk: {
        const t = slot.restore_tier orelse return;
        slot.restore_tier = null;
        break :blk t;
    };
    cache_stats.process.recordHit(tier);
}

/// The cold re-prefill of a request whose restore failed its check: nothing it restored stays.
pub fn discardRestore(slot: anytype) void {
    const Child = std.meta.Child(@TypeOf(slot));
    if (@hasDecl(Child, "setRestoreTier")) {
        slot.setRestoreTier(null);
    } else {
        slot.restore_tier = null;
    }
    slot.cached_tokens = 0;
    if (@hasField(Child, "restored_entry")) slot.restored_entry = 0;
    if (@hasField(Child, "restored_whole")) slot.restored_whole = false;
    if (@hasField(Child, "restored_disk")) slot.restored_disk = null;
    if (@hasField(Child, "cache")) slot.cache.ring_marks = &.{};
    if (@hasField(Child, "ring_cps")) slot.ring_cps.deinit();
    if (@hasField(Child, "prefill_progress")) {
        slot.prefill_progress.processed.store(0, .monotonic);
        slot.prefill_progress.cache.store(0, .monotonic);
    }
}

/// Does the next prompt repeat `generated` token for token? Read off the edges the template trims.
pub fn replyReRendered(slot: anytype, generated: []const u32) bool {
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
pub fn takeDecodeEndPoint(slot: anytype, gen: anytype) ?mtp_plan.EndPoint {
    if (!gen.end_point_armed) return null;
    const stop = gen.stop_token orelse return .not_eos;
    if (slotIsCancelled(slot) or !generate_mod.isEosId(stop, slot.eos_token_ids)) return .not_eos;
    const generated = gen.generated_ids.items;
    if (generated.len == 0) return .not_eos;
    if (!replyReRendered(slot, generated)) return .edges;
    // The template writes `<|im_end|>` after the reply: only that stop is the next prompt's token at the point.
    const im_end = if (slot.model.tokenizer) |tok| tok.specialTokenId("<|im_end|>") else null;
    return gen.handOverEndPoint(slot.full_prompt.len + generated.len, if (im_end == stop) stop else null);
}

/// A thought the next prompt would re-render differently is no restore point: its state is dropped before the commit.
pub fn settleThoughtPoint(slot: anytype, gen: anytype) void {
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
    const style: mtp_plan.CloserStyle = if (gen.native_dflash) .bare_closer else .newline_before_closer;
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
pub fn commitCancelledPrefillSlot(slot: anytype, hc: *prefix_cache_mod.HotPrefixCache, comptime ops: anytype) void {
    const Child = std.meta.Child(@TypeOf(slot));
    const salvage = if (@hasDecl(Child, "cancelledPrefillSalvage"))
        (slot.cancelledPrefillSalvage() orelse return)
    else
        &slot.cancelled_prefill;
    if (slot.ssm_entries != null and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no stride checkpoints — a hybrid entry would restore as a miss; not committed\n", .{});
        return;
    }
    if (ops.cancelledNeedsCheckpoints(slot) and salvage.checkpoints.len == 0) {
        log.debug("[hot-cache] cancelled prefill carried no checkpoints — {s} would restore as a miss; not committed\n", .{ops.cancelledEntryLabel(slot)});
        return;
    }
    const len = cancelledPrefillCommitLen(salvage.forwarded, slot.full_prompt.len) orelse {
        log.debug("[hot-cache] cancelled prefill forwarded < {d} tokens — below the commit floor; not committed\n", .{prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS});
        return;
    };
    const cps: ?[]trunk.SSMCheckpoint = if (salvage.checkpoints.len > 0) salvage.checkpoints else null;
    ops.prepareCommit(slot) catch return;
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, len);
    const media_start: ?usize = if (media.start) |v| @as(usize, v) else null;
    if (@hasDecl(Child, "clearCancelledPrefill")) {
        slot.clearCancelledPrefill();
    } else {
        slot.cancelled_prefill = .{};
    }
    defer _ = hc.takeCommitMeta();
    if (ops.commitOwn(hc, slot, null, slot.full_prompt[0..len], cps, len)) return;
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot);
    const st = hc.commitWithMediaState(&slot.cache, slot.full_prompt[0..len], slot.has_tools, media.key, slot.cache_key, media_start, cps, null, null, len) catch |err| {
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
pub fn commitSlotIfApplicable(sch: anytype, slot: anytype, comptime ops: anytype) void {
    const Child = std.meta.Child(@TypeOf(slot));
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    if (slot.error_code != null) return;
    if (mlx.errorPending()) return;
    defer mlx.settleHandled("[hot-cache] the commit");
    defer _ = hc.takeCommitMeta();
    const gen_ptr = if (slot.legacy_gen) |*g| g else {
        commitCancelledPrefillSlot(slot, hc, ops);
        ops.publishHotCacheResidency(sch);
        return;
    };
    const n_gen = gen_ptr.generated_ids.items.len;
    const pad_only = if (@hasDecl(Child, "wasPadOnly")) slot.wasPadOnly() else slot.was_pad_only;
    if (commitDeclinesPadOnly(n_gen, pad_only)) return;

    const total_len = slot.full_prompt.len + gen_ptr.generated_ids.items.len;
    ops.prepareCommit(slot) catch |err| {
        log.warn("[hot-cache] {s} failed: {s} — not committed\n", .{ ops.prepareCommitLabel(slot), mlx.settledErrorName(err) });
        return;
    };
    shrinkForCommit(slot, hc) catch |err| {
        log.warn("[hot-cache] cutting the cache to its rows failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        return;
    };
    const total_tokens = sch.allocator.alloc(u32, total_len) catch return;
    defer sch.allocator.free(total_tokens);
    @memcpy(total_tokens[0..slot.full_prompt.len], slot.full_prompt);
    @memcpy(total_tokens[slot.full_prompt.len..], gen_ptr.generated_ids.items);
    ops.publishLive(sch, slot, hc, total_tokens);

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
    if (ops.commitOwn(hc, slot, gen_ptr, total_tokens, ssm_cps_opt, slot.full_prompt.len)) {
        ops.publishHotCacheResidency(sch);
        return;
    }
    const mtp_commit: ?prefix_cache_mod.DflashCommit = blk: {
        const mc = if (gen_ptr.mtp_cache) |*m| m else break :blk null;
        if (gen_ptr.mtpModuleHeadReleased()) break :blk null;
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
            const parts = ops.mtpHeadCommit(slot, t, own_rows) orelse break :blk null;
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
    if (ssm_cps_opt) |cps| ops.handoffHistory(slot, cps);
    const dflash_commit: ?prefix_cache_mod.DflashCommit = if (gen_ptr.dflash_ctx) |*dc|
        if (dflashContextCoversPrefix(dc.absLen(), total_len))
            .{ .cache = &dc.cache, .base_pos = dc.base_pos }
        else
            null
    else
        null;
    const ring_cps = slot.ring_cps;
    slot.ring_cps = .{};
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    hc.commit_slot = @intFromPtr(slot);
    const finish_st = hc.commitWithRing(&slot.cache, total_tokens, slot.has_tools, slot.vision_key, slot.cache_key, slot.media_start, ssm_cps_opt, dflash_commit, mtp_commit, slot.full_prompt.len, ring_cps) catch |err| {
        log.warn("[hot-cache] commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return;
    };
    ops.publishHotCacheResidency(sch);
    _ = finish_st;
}

/// The end of a request's native state, the one sequence of every path that ends one: its prefix-cache checkout is
/// released (so an entry it held counts as parked and evictable), its state is freed or parked on the model, and its
/// reservation gives way to what the model now parks (`requestEnded`, or `syncParked` if a checkout/state moved without
/// a live ledger reservation). The bill reads the parked bytes after the state moved, never before. A no-op second call
/// on an already-ended slot changes no ledger line.
pub fn releaseRequestState(slot: anytype, why: []const u8, comptime ops: anytype) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.legacy_gen) |*g| g.dropPending();
    slot.cache.releaseSharedViews();
    const released_checkout = if (slot.model.prefix_cache) |*hc| hc.releaseCheckoutMoved(@intFromPtr(slot), why) else false;
    if (@hasField(@TypeOf(slot.*), "restored_entry")) slot.restored_entry = 0;
    if (@hasField(@TypeOf(slot.*), "restored_whole")) slot.restored_whole = false;
    const state_before = if (slot.request) |*r| r.residentBytes() else 0;
    ops.releaseState(slot);
    const state_after = if (slot.request) |*r| r.residentBytes() else 0;
    const had_ledger = slot.ledger != null;
    ops.requestEnded(slot);
    if (!had_ledger and (released_checkout or state_before != state_after)) ops.syncParked(slot.model);
}

/// Idempotently releases request/checkout/ledger state at most once per slot (`slot.state_released`), inside
/// the model's engine turn. Used directly by error/retry paths that do not hold a `Scheduler`.
pub fn releaseStateOnce(slot: anytype, reason: []const u8, comptime ops: anytype) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.state_released) return;
    slot.state_released = true;
    releaseRequestState(slot, reason, ops);
}

/// Unified idempotent slot finalizer for paths without a `Scheduler` handle (e.g. `failPrefill`,
/// `releaseNativeState`): closes any active `SlotPrefill`, releases request/checkout/ledger state
/// once, and transitions `exec_phase` to `.terminated`. Never commits prefix state.
pub fn finalizeSlotWithoutCommitOnce(slot: anytype, reason: []const u8, comptime ops: anytype) void {
    const Bridge = struct {
        pub fn beginTurn(s: anytype) mlx.engine.Turn {
            return arch_handle.turnFor(s.model.handle, s.model.config);
        }
        pub fn closePrefill(s: anytype) void {
            if (@hasDecl(ops, "closePrefill")) ops.closePrefill(s);
        }
        pub fn commit(_: void, _: anytype) void {}
        pub fn release(s: anytype, why: []const u8) void {
            releaseRequestState(s, why, ops);
        }
    };
    slot_mod.runFinalizeOnce({}, slot, .{
        .close_prefill = true,
        .commit = false,
        .release = true,
        .release_reason = reason,
        .terminate_phase = true,
    }, Bridge, null);
}

/// Unified idempotent finalizer for every slot termination path (`finishSlot`, `postPrefillTerminalWith`,
/// `cullDecodingWith`, `commitCancelledAtCleanup`, `cleanupSlot`). Delegates to `slot.runFinalizeOnce`,
/// enforcing `closePrefill -> commit -> release -> enterTerminated` ordering under the model's engine
/// turn and latching `prefix_committed` and `state_released` independently so each runs at most once.
pub fn finalizeSlotOnce(
    sch: anytype,
    slot: anytype,
    mode: FinalizeMode,
    comptime ops: anytype,
    custom_commit: ?*const fn (@TypeOf(sch), @TypeOf(slot)) void,
) void {
    const Bridge = struct {
        pub fn beginTurn(s: anytype) mlx.engine.Turn {
            return arch_handle.turnFor(s.model.handle, s.model.config);
        }
        pub fn closePrefill(s: anytype) void {
            if (@hasDecl(ops, "closePrefill")) ops.closePrefill(s);
        }
        pub fn commit(sc: anytype, s: anytype) void {
            commitSlotIfApplicable(sc, s, ops);
        }
        pub fn release(s: anytype, why: []const u8) void {
            releaseRequestState(s, why, ops);
        }
    };
    slot_mod.runFinalizeOnce(sch, slot, mode, Bridge, custom_commit);
}

fn takeDeferredFinish(slot: anytype) ?slot_mod.DeferredFinish {
    const Child = std.meta.Child(@TypeOf(slot));
    if (@hasDecl(Child, "takeDeferredFinish")) return slot.takeDeferredFinish();
    const reason = slot.deferred_finish_reason orelse {
        if (slot.deferred_finish_error) |err_name| {
            slot.deferred_finish_error = null;
            return .{ .reason = "", .error_name = err_name };
        }
        return null;
    };
    const err_name = slot.deferred_finish_error;
    slot.deferred_finish_reason = null;
    slot.deferred_finish_error = null;
    return .{ .reason = reason, .error_name = err_name };
}

/// A cancelled decode-phase slot commits at the cull when its state is not the slot's own, or is reset right after
/// (`sched.commitsAtCull`), or its model runs on the static ledger (so `static_bill.requestEnded` observes the
/// committed prefix-cache entry before releasing the slot's reservation).
pub fn commitsAtCull(slot: anytype, comptime ops: anytype) bool {
    if (!sched_policy.cancelOpen(slotIsCancelled(slot), slot.finished, slot.error_code != null)) return false;
    if (slot.model.config) |c| if (c.static_ledger != null) return true;
    return ops.commitsAtCull(slot);
}

/// A slot cancelled as its prefill ends joins neither `decoding` nor the cleanup queue until its connection completes
/// it, so the next exclusive request may take the state first: it commits here (when `commitsAtCull`), before the
/// release, as a cull does.
pub fn postPrefillTerminalWith(
    sch: anytype,
    slot: anytype,
    comptime ops: anytype,
    commit: *const fn (@TypeOf(sch), @TypeOf(slot)) void,
) bool {
    if (slot.state == .errored) return true;
    if (!slotIsCancelled(slot)) return false;
    finalizeSlotOnce(
        sch,
        slot,
        .{
            .commit = commitsAtCull(slot, ops),
            .release = true,
            .release_reason = "slot release",
        },
        ops,
        commit,
    );
    return true;
}

/// Drops finished/errored/detached/cancelled slots from `decoding`, settling any deferred finish and committing
/// cancelled slots whose native state is shared or ledger-billed before releasing their request state.
pub fn cullDecodingWith(
    sch: anytype,
    comptime ops: anytype,
    commit: *const fn (@TypeOf(sch), @TypeOf(sch.decoding.items[0])) void,
) void {
    var dropped: std.ArrayList(@TypeOf(sch.decoding.items[0])) = .empty;
    defer dropped.deinit(sch.allocator);
    sch.queue_mu.lockUncancelable(sch.io);
    var i: usize = 0;
    while (i < sch.decoding.items.len) {
        const s = sch.decoding.items[i];
        const drop = !s.joinsTick();
        if (drop and if (dropped.append(sch.allocator, s)) true else |_| false) {
            _ = sch.decoding.orderedRemove(i);
            // Hold a pass reference across post-unlock finalization so a concurrent
            // `Scheduler.complete` blocks in `waitPassesOut` until finish/commit/release ends.
            _ = s.in_pass.fetchAdd(1, .seq_cst);
        } else i += 1;
    }
    if (sch.decoding.items.len == 0) sch.resetJoinedGauge();
    ops.publishLiveKvResidency(sch);
    sch.queue_mu.unlock(sch.io);
    defer sch.leavePassBatch(dropped.items);

    for (dropped.items) |s| {
        const turn = arch_handle.turnFor(s.model.handle, s.model.config);
        defer turn.end();
        if (takeDeferredFinish(s)) |df| {
            if (df.error_name) |name| {
                s.markError(name);
                finalizeSlotOnce(sch, s, .{ .commit = false, .release = true, .release_reason = "slot release" }, ops, null);
            } else if (s.error_code != null) {
                finalizeSlotOnce(sch, s, .{ .commit = false, .release = true, .release_reason = "slot release" }, ops, null);
            } else if (slotIsCancelled(s)) {
                finalizeSlotOnce(sch, s, .{ .commit = commitsAtCull(s, ops), .release = true, .release_reason = "slot release" }, ops, commit);
            } else {
                ops.finishSlot(sch, s, df.reason);
            }
            continue;
        }
        finalizeSlotOnce(sch, s, .{ .commit = commitsAtCull(s, ops), .release = true, .release_reason = "slot release" }, ops, commit);
    }
    if (dropped.items.len > 0) {
        sch.queue_mu.lockUncancelable(sch.io);
        ops.publishLiveKvResidency(sch);
        sch.queue_mu.unlock(sch.io);
        ops.ranOther(sch);
    }
}

pub fn commitCancelledAtCleanup(
    sch: anytype,
    s: anytype,
    comptime ops: anytype,
    commit: *const fn (@TypeOf(sch), @TypeOf(s)) void,
) void {
    finalizeSlotOnce(sch, s, .{ .commit = true, .release = false }, ops, commit);
}

/// Inference-thread cleanup step for one completed slot before `deinit`.
/// Applies any deferred hosted error before checking commit eligibility, commits a genuine
/// unfinished cancellation if not already committed at cull, flushes pending disk writes, and
/// idempotently releases request/ledger state.
pub fn cleanupSlot(sch: anytype, s: anytype, comptime ops: anytype) void {
    const turn = arch_handle.turnFor(s.model.handle, s.model.config);
    defer turn.end();
    if (takeDeferredFinish(s)) |df| {
        if (df.error_name) |name| s.markError(name);
    }
    if (slotIsCancelled(s) and !s.finished and s.error_code == null) {
        if (s.legacy_gen) |*g| {
            ops.finishSpec(s, g);
            g.logArchMeters();
        }
        finalizeSlotOnce(sch, s, .{ .commit = true, .release = false }, ops, null);
        if (s.model.prefix_cache) |*hc| {
            if (s.model.handle) |h| {
                const flushed = hc.disk_dirty;
                hc.flushPendingDisk(arch_handle.stream(h));
                if (flushed) ops.syncParked(s.model);
            }
        }
        mlx.settleHandled("[disk-cache] a cancelled request's flush");
    }
    ops.finishSpecAtCleanup(s);
    if (s.model.handle) |h| ops.resetTables(arch_handle.trunk(h));
    finalizeSlotOnce(sch, s, .{ .commit = false, .release = true, .release_reason = "slot cleanup" }, ops, null);
    if (s.model.config) |c| ops.closeRequest(c);
    ops.publishModelReserved(sch, s.model);
}

// ============================================================================
// Unit Tests
// ============================================================================

const StubModel = struct {
    handle: ?arch_handle.Handle = null,
    config: ?*model_mod.ModelConfig = null,
    tokenizer: ?*const @import("../tokenizer.zig").Tokenizer = null,
    prefix_cache: ?prefix_cache_mod.HotPrefixCache = null,
};

const StubMtp = struct {
    pub fn truncate(_: *@This(), _: usize, _: mlx.mlx_stream) !void {}
    pub fn kv(_: *@This()) ?*trunk.KVCache {
        return null;
    }
    pub fn activate(_: *@This()) void {}
    pub fn head(_: *@This()) ?*trunk.Trunk {
        return null;
    }
};

const StubDflash = struct {
    cache: trunk.KVCache,
    base_pos: usize = 0,
    pub fn absLen(_: *const @This()) usize {
        return 0;
    }
};

const StubGen = struct {
    dropped_pending: usize = 0,
    generated_ids: std.ArrayList(u32) = .empty,
    end_point_armed: bool = false,
    stop_token: ?u32 = null,
    thought_point: ?struct { state: enum { taken } = .taken, closer: u32 = 0 } = null,
    native_dflash: bool = false,
    ssm_checkpoint_alloc: ?std.mem.Allocator = null,
    mtp_cache: ?StubMtp = null,
    mtp_position_base: usize = 0,
    dflash_ctx: ?StubDflash = null,

    pub fn dropPending(self: *@This()) void {
        self.dropped_pending += 1;
    }
    pub fn logArchMeters(_: *@This()) void {}
    pub fn handOverEndPoint(_: *@This(), _: usize, _: ?u32) mtp_plan.EndPoint {
        return .taken;
    }
    pub fn dropThoughtPoint(_: *@This()) void {}
    pub fn takeSsmCheckpoints(_: *@This()) []trunk.SSMCheckpoint {
        return &.{};
    }
    pub fn mtpModuleHeadReleased(_: *const @This()) bool {
        return false;
    }
    pub fn mtpCommittedHistoryLen(_: *const @This()) usize {
        return 0;
    }
};

const StubRequest = struct {
    bytes: u64 = 0,
    pub fn residentBytes(self: *const @This()) u64 {
        return self.bytes;
    }
};

const StubSlot = struct {
    const CancelledPrefill = struct {
        forwarded: usize = 0,
        checkpoints: []trunk.SSMCheckpoint = &.{},
    };
    const SlotState = enum { pending_prefill, decoding, errored };

    allocator: std.mem.Allocator = testing.allocator,
    model: *StubModel,
    cache: trunk.KVCache,
    legacy_gen: ?StubGen = null,
    request: ?StubRequest = null,
    ledger: ?*anyopaque = null,
    ssm_entries: ?[]trunk.SSMCacheEntry = null,
    cancelled_prefill: CancelledPrefill = .{},
    full_prompt: []const u32 = &.{},
    eos_token_ids: []const u32 = &.{},
    media_chain: []const @import("../prefix_policy.zig").MediaSpan = &.{},
    ring_cps: prefix_cache_mod.SlotRingCps = .{},
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    media_start: ?usize = null,
    has_tools: bool = false,
    restored_disk: ?@import("../kv_disk_cache.zig").RestoredRows = null,
    restored_entry: u64 = 0,
    restored_whole: bool = false,
    was_pad_only: bool = true,
    finished: bool = false,
    error_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    detached: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_pass: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    state: SlotState = .decoding,
    prefix_committed: bool = false,
    state_released: bool = false,
    deferred_finish_reason: ?[]const u8 = null,
    deferred_finish_error: ?[]const u8 = null,
    facts: struct { always_write_through: bool = false } = .{},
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
};

const StubSch = struct {
    allocator: std.mem.Allocator = testing.allocator,
    io: std.Io = testing.io,
    queue_mu: std.Io.Mutex = .init,
    decoding: std.ArrayList(*StubSlot) = .empty,
    joined_resets: usize = 0,
    leave_pass_calls: usize = 0,

    pub fn resetJoinedGauge(self: *@This()) void {
        self.joined_resets += 1;
    }

    pub fn leavePassBatch(self: *@This(), slots: []const *StubSlot) void {
        for (slots) |s| {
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
    pub fn prepareCommit(_: anytype) !void {}
    pub fn prepareCommitLabel(_: anytype) []const u8 {
        return "stub";
    }
    pub fn publishLive(_: anytype, _: anytype, _: anytype, _: anytype) void {}
    pub fn commitOwn(_: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: usize) bool {
        return false;
    }
    pub fn mtpHeadCommit(_: anytype, _: anytype, _: bool) ?struct {
        entry: ?*const trunk.SSMCacheEntry = null,
        pos_base: c_int = 0,
        marks: []const trunk.QsaHeadMark = &.{},
    } {
        return null;
    }
    pub fn handoffHistory(_: anytype, _: anytype) void {}
    pub fn cancelledNeedsCheckpoints(_: anytype) bool {
        return false;
    }
    pub fn cancelledEntryLabel(_: anytype) []const u8 {
        return "stub";
    }
    pub fn writeThrough(
        _: *prefix_cache_mod.HotPrefixCache,
        _: anytype,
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
    pub fn commitsAtCull(_: anytype) bool {
        return StubOpsState.commits_at_cull_val;
    }
    pub fn releaseState(slot: anytype) void {
        StubOpsState.release_state_calls += 1;
        StubOpsState.pushEvent('R');
        if (slot.request) |*r| r.bytes = 0;
    }
    pub fn requestEnded(slot: anytype) void {
        StubOpsState.request_ended_calls += 1;
        StubOpsState.pushEvent('E');
        slot.ledger = null;
    }
    pub fn syncParked(_: anytype) void {
        StubOpsState.sync_parked_calls += 1;
        StubOpsState.pushEvent('S');
    }
    pub fn publishHotCacheResidency(_: anytype) void {
        StubOpsState.publish_hot_calls += 1;
    }
    pub fn publishLiveKvResidency(_: anytype) void {}
    pub fn ranOther(_: anytype) void {}
    pub fn finishSlot(_: anytype, slot: anytype, _: []const u8) void {
        StubOpsState.finish_slot_calls += 1;
        slot.finished = true;
    }
    pub fn finishSpec(_: anytype, _: anytype) void {}
    pub fn finishSpecAtCleanup(_: anytype) void {
        StubOpsState.finish_spec_calls += 1;
    }
    pub fn resetTables(_: anytype) void {
        StubOpsState.reset_tables_calls += 1;
    }
    pub fn closeRequest(_: anytype) void {
        StubOpsState.close_request_calls += 1;
    }
    pub fn publishModelReserved(_: anytype, _: anytype) void {
        StubOpsState.publish_reserved_calls += 1;
    }
};

fn stubCustomCommit(_: *StubSch, _: *StubSlot) void {
    StubOpsState.commits += 1;
    StubOpsState.pushEvent('C');
}

test "prefix_ops: cancelled-prefill commit length floor, clamp, and zero" {
    // A cancelled prefill only pays its way into the LRU once the forwarded
    // prefix is past the chat-template-prologue class (~dozens of tokens);
    // below the floor the entry is pollution, not saved work.
    try testing.expect(cancelledPrefillCommitLen(0, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(1, 1000) == null);
    try testing.expect(cancelledPrefillCommitLen(255, 1000) == null);
    try testing.expectEqual(@as(?usize, 256), cancelledPrefillCommitLen(256, 1000));
    try testing.expectEqual(@as(?usize, 300), cancelledPrefillCommitLen(300, 1000));
    // cache.step can never exceed the prompt (restore clamps to matched and
    // chunks stop at the tail); clamp defensively anyway so a bad step can
    // never key tokens the KV does not hold.
    try testing.expectEqual(@as(?usize, 1000), cancelledPrefillCommitLen(5000, 1000));
    // A short prompt is not worth an entry at any step.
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

    var model = StubModel{};
    var slot = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    };
    try testing.expect(!writeThroughArmed(&slot, 4096));
}

test "prefix_ops: noteRestore, discardRestore, and recordKeptRestore track kept hits once" {
    const Stub = struct {
        restore_tier: ?cache_stats.Source = null,
        cached_tokens: u32 = 0,
        restored_entry: u64 = 99,
        restored_whole: bool = true,
    };
    const before = cache_stats.process.snapshot();
    var slot = Stub{};
    noteRestore(&slot, 900, .held);
    try testing.expectEqual(@as(u32, 900), slot.cached_tokens);
    try testing.expectEqual(@as(?cache_stats.Source, .held), slot.restore_tier);
    discardRestore(&slot);
    try testing.expectEqual(@as(u32, 0), slot.cached_tokens);
    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    recordKeptRestore(&slot);

    var kept = Stub{ .restore_tier = .ssd, .cached_tokens = 900 };
    recordKeptRestore(&kept);
    recordKeptRestore(&kept);
    var cold = Stub{};
    recordKeptRestore(&cold);
    const after = cache_stats.process.snapshot();
    try testing.expectEqual(before.hits[0], after.hits[0]);
    try testing.expectEqual(before.hits[1] + 1, after.hits[1]);
}

test "prefix_ops: finalizeSlotOnce commits before releasing and is strictly idempotent" {
    StubOpsState.reset();
    var sch = StubSch{};
    var model = StubModel{};
    var slot = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request = .{ .bytes = 4096 },
        .legacy_gen = .{},
    };

    finalizeSlotOnce(&sch, &slot, .{ .commit = true, .release = true, .release_reason = "finish" }, StubOps, stubCustomCommit);
    try testing.expect(slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
    try testing.expectEqual(@as(usize, 1), slot.legacy_gen.?.dropped_pending);
    try testing.expectEqualStrings("CRES", StubOpsState.events[0..StubOpsState.events_len]);

    // Second call (e.g. cleanup after finish/cull) must skip both commit and release.
    finalizeSlotOnce(&sch, &slot, .{ .commit = true, .release = true, .release_reason = "slot cleanup" }, StubOps, stubCustomCommit);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
}

test "prefix_ops: release at cull leaves deferred cleanup commit able to run once" {
    StubOpsState.reset();
    var sch = StubSch{};
    var cfg = model_mod.ModelConfig{};
    var model = StubModel{ .config = &cfg };
    var slot = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request = .{ .bytes = 2048 },
        .cancelled = .init(true),
    };
    defer sch.decoding.deinit(testing.allocator);
    try sch.decoding.append(testing.allocator, &slot);

    // `commitsAtCull == false`: cull drops & releases state (`state_released = true`), leaving `prefix_committed = false`.
    cullDecodingWith(&sch, StubOps, stubCustomCommit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(usize, 1), sch.leave_pass_calls);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
    try testing.expect(!slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expectEqual(@as(usize, 0), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);

    // Deferred cleanup commit runs once via commitCancelledAtCleanup and skips redundant release.
    commitCancelledAtCleanup(&sch, &slot, StubOps, stubCustomCommit);
    commitCancelledAtCleanup(&sch, &slot, StubOps, stubCustomCommit);
    finalizeSlotOnce(&sch, &slot, .{ .commit = false, .release = true, .release_reason = "slot cleanup" }, StubOps, null);
    try testing.expect(slot.prefix_committed);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);
    try testing.expectEqual(@as(usize, 1), StubOpsState.release_state_calls);
}

test "prefix_ops: releaseRequestState keeps parked ledger accurate and clears restored state" {
    const ledger_mod = @import("../ledger.zig");
    StubOpsState.reset();
    var led = ledger_mod.Ledger{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 128 * 1024);

    var cfg = model_mod.ModelConfig{};
    cfg.static_ledger = &led;
    var model = StubModel{
        .config = &cfg,
        .prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0),
    };
    defer model.prefix_cache.?.deinit();

    var slot = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .restored_entry = 7,
        .restored_whole = true,
        .ledger = null,
        .request = null,
    };

    // No checkout and no state delta -> `requestEnded` runs, `syncParked` does not.
    releaseRequestState(&slot, "slot cleanup", StubOps);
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
    releaseRequestState(&slot, "slot cleanup", StubOps);
    try testing.expect(hc.entries.items[0].checkout == null);
    try testing.expectEqual(@as(usize, 1), StubOpsState.sync_parked_calls);
}

test "prefix_ops: postPrefillTerminalWith, deferred_finish_error cleanup, and cancelled prefill commit" {
    StubOpsState.reset();
    StubOpsState.commits_at_cull_val = true;
    var sch = StubSch{};
    var model = StubModel{};

    var cancelled_pre = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
    };
    try testing.expect(postPrefillTerminalWith(&sch, &cancelled_pre, StubOps, stubCustomCommit));
    try testing.expect(cancelled_pre.prefix_committed);
    try testing.expect(cancelled_pre.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);

    // Cleanup with a deferred finish error must apply error before commit check and leave `prefix_committed` false.
    var err_race = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
        .deferred_finish_reason = "stop",
        .deferred_finish_error = "MlxError",
    };
    cleanupSlot(&sch, &err_race, StubOps);
    try testing.expectEqualStrings("MlxError", err_race.error_code.?);
    try testing.expect(!err_race.prefix_committed);
    try testing.expect(err_race.state_released);
    try testing.expectEqual(@as(usize, 1), StubOpsState.commits);

    // Cancelled prefill without Generator commits forwarded chunks when MLX GPU is available.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var m_gpu = StubModel{
        .prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0),
    };
    defer m_gpu.prefix_cache.?.deinit();
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var pslot = StubSlot{
        .model = &m_gpu,
        .cache = try trunk.KVCache.init(testing.allocator, 2),
        .cancelled_prefill = .{ .forwarded = 320 },
        .full_prompt = &tokens,
        .was_pad_only = true,
    };
    defer pslot.cache.deinit();
    try prefix_cache_mod.testFillCache(&pslot.cache, s, 2, 512);
    finalizeSlotOnce(&sch, &pslot, .{ .commit = true, .release = true, .release_reason = "cancelled" }, StubOps, null);
    try testing.expect(pslot.prefix_committed);
    try testing.expect(pslot.state_released);
    try testing.expectEqual(@as(usize, 1), m_gpu.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(usize, 320), m_gpu.prefix_cache.?.entries.items[0].tokens.len);

    // Write-through callback checks writer/stream/span gates and hands chunk prefix to `ops.writeThrough`.
    {
        const kv_disk_cache = @import("../kv_disk_cache.zig");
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
        try testing.expect(!writeThroughArmed(&pslot, 200));
        try testing.expect(writeThroughArmed(&pslot, 256));
        var wt_ctx = WriteThroughCtx(StubSlot){ .slot = &pslot };
        StubOpsState.write_through_handled = true;
        prefillWriteThroughCb(StubSlot, StubOps, &wt_ctx, 256, &.{}, false);
        try testing.expectEqual(@as(u32, 1), wt_ctx.chunks);
        try testing.expectEqual(@as(usize, 1), StubOpsState.write_through_calls);
        try testing.expectEqual(@as(usize, 256), StubOpsState.write_through_last_len);
        try testing.expectEqual(@as(?u64, 42), wt_ctx.entry_id);
    }
}
