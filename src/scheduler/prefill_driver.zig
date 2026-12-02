//! Acyclic leaf owning the `SlotPrefill` state machine and prefill phase driver
//! (`restore -> encode -> plan -> chunks`), chunk-width pricing callbacks, interleave
//! budget switch, checkpoint/thought-point helpers, and prefill failure/QSA-retry teardown.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `scheduler.zig`, `server.zig`,
//! scheduler callers, or architecture modules. Scheduler/arch/admission/vision hooks are supplied
//! via comptime `ops` parameters.
const std = @import("std");
const builtin = @import("builtin");
const arch_handle = @import("../arch/handle.zig");
const cache_stats = @import("../cache_stats.zig");
const dflash_mod = @import("../dflash.zig");
const generate_mod = @import("../generate.zig");
const prefill_job = @import("../prefill_job.zig");
const io_util = @import("../io_util.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const prefix_ops = @import("prefix_ops.zig");
const prefill_plan = @import("../prefill_plan.zig");
const restore_dump = @import("../restore_dump.zig");
const restore_tape_emit = @import("../restore_tape_emit.zig");
const sched_policy = @import("../sched_policy.zig");
const services_mod = @import("services.zig");
const token_sink = @import("token_sink.zig");
const trunk = @import("../trunk.zig");

const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;

pub const PrefillStep = enum { more, done };
pub const Phase = enum { restore, encode, plan, chunks };

/// Kill switch for prefill-side interleaving (`SUSHI_PREFILL_INTERLEAVE=0`: a prefill that started
/// runs to its end before another, at its own width, and streams tick once after each). Default ON.
var prefill_interleave_cached: std.atomic.Value(u8) = .init(0);

pub fn prefillInterleaveEnabled() bool {
    const cached = prefill_interleave_cached.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw = std.c.getenv("SUSHI_PREFILL_INTERLEAVE");
    const on = raw == null or !std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0");
    prefill_interleave_cached.store(if (on) 2 else 1, .release);
    return on;
}

pub fn swapPrefillInterleaveForTest(next: ?bool) ?bool {
    const encoded: u8 = if (next) |on| (if (on) 2 else 1) else 0;
    const prev = prefill_interleave_cached.swap(encoded, .acq_rel);
    return switch (prev) {
        0 => null,
        1 => false,
        else => true,
    };
}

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
pub fn ssmCheckpointCap(slot: anytype, cp_max: u32, write_through: bool) u32 {
    if (!ssmCheckpointCapped(slot, write_through)) return cp_max;
    const cap = trunk.SSM_RESIDENT_MAX - 1;
    return if (cp_max == 0) cap else @min(cp_max, cap);
}

pub fn ssmCheckpointCapped(slot: anytype, write_through: bool) bool {
    if (write_through or !slot.facts.caps_ssm_checkpoints) return false;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return false;
    return hc.disk != null;
}

/// Does this request's prefill move each checkpoint to SSD and free its RAM copy?
pub fn checkpointsRelease(slot: anytype, new_span: usize) bool {
    return slot.facts.releases_checkpoints and prefix_ops.writeThroughArmed(slot, new_span);
}

/// The request shape that takes a thought point: admission bills the state from this answer, arming acts on it.
pub fn thoughtPointWanted(slot: anytype, checkpoints_on: bool) bool {
    if (!checkpoints_on or !slot.has_tools or !slot.enable_thinking) return false;
    if (slot.full_prompt.len < kv_disk_cache.MIN_PERSIST_TOKENS) return false;
    return switch (slot.facts.thought_point) {
        .off => false,
        .always => true,
        .with_mtp => slot.enable_mtp,
    };
}

/// Arms the thought restore point on `gen` right behind the generated `</think>` for recurrent archs.
pub fn armThoughtPoint(slot: anytype, gen: *Generator, checkpoints_on: bool, comptime ops: anytype) void {
    if (!thoughtPointWanted(slot, checkpoints_on)) return;
    const grid: u32 = ops.thoughtGrid(slot, gen) orelse if (gen.specParadigm() == .autoregressive_mtp and slot.ssm_entries != null)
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
pub fn armDecodeEndPoint(slot: anytype, gen: *Generator, checkpoints_on: bool) void {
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
    return ok(cfg, wc.kv_bits, pos, want, wc.loop_end, wc.room, chunkWidthStagedBytes(wc));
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

/// A lookup's restore targets and its accumulated lookup/restore time.
pub fn LookupFor(comptime RestoreTarget: type) type {
    return struct {
        target: ?RestoreTarget,
        rec: prefix_cache_mod.Recurrent,
        dfl: ?dflash_mod.DflashCtx = null,
        dfl_base: usize = 0,
        mtp: ?generate_mod.MtpCacheRef = null,
        mtp_base: usize = 0,
        ns: u64 = 0,

        pub fn deinit(l: *@This()) void {
            if (l.dfl) |*dc| dc.deinit();
            if (l.mtp) |*mc| mc.deinit();
        }
    };
}

/// A request's prefill state machine across loop units: restore, media encode steps,
/// admission/plan, and prefix chunks. Lives on `Slot.exec_phase.prefilling.driver` from
/// its first unit until prefill completion or teardown.
///
/// Parameterized on `RestoreTarget` and `MediaEncode` so `SlotPrefill` carries zero
/// comptime dependency on `Slot` or `Scheduler`.
pub fn SlotPrefillFor(comptime RestoreTarget: type, comptime MediaEncode: type) type {
    const Lookup = LookupFor(RestoreTarget);
    return struct {
        const Self = @This();
        pub const LookupState = Lookup;

        /// Opaque scheduler pointer forwarded only to `ops.publishDiskStats` on pending-restore abort.
        sch_ctx: *anyopaque,
        /// Scheduler in-flight prefill gauges updated by `publish` and unwound by `reset`.
        inflight_tokens: *std.atomic.Value(u64),
        inflight_expected: *std.atomic.Value(u64),
        phase: Phase = .restore,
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
        /// Active restore targets while SSD restore runs across units.
        lookup: ?Lookup = null,
        qsa_gap_retried: bool = false,
        /// `--metrics` was active when prefill started, plus this prefill's contribution to in-flight gauges.
        observed: bool = false,
        gauge_tokens: u64 = 0,
        gauge_expected: u64 = 0,
        chunks_seen: u32 = 0,

        use_head_mtp: bool = false,
        use_drafter_rounds: bool = false,
        use_dflash: bool = false,
        hot_matched: u32 = 0,
        /// Restored rows belong to this slot (checkout or SSD restore) and are credited in admission.
        hot_checked_out: bool = false,
        /// Spec caches restored with the prefix until `PrefillJob.init` adopts them.
        dflash_restored: ?dflash_mod.DflashCtx = null,
        mtp_restored: ?generate_mod.MtpRestored = null,
        vision_consumed: usize = 0,
        vision_skipped: usize = 0,
        media: ?MediaEncode = null,
        cp_stride: u32 = 0,
        write_through_on: bool = false,
        write_through: prefix_ops.OpaqueWriteThroughCtx,
        width: ChunkWidthCtx,
        job: ?prefill_job.PrefillJob = null,

        pub fn of(sch: anytype, slot: anytype) !*Self {
            if (slot.prefillDriver()) |sp| return sp;
            const sp = try slot.allocator.create(Self);
            sp.* = .{
                .sch_ctx = @ptrCast(sch),
                .inflight_tokens = &sch.inflight_prefill_tokens,
                .inflight_expected = &sch.inflight_prefill_expected,
                .write_through = .{ .slot = @ptrCast(slot) },
                .width = .{
                    .adapt = sch.services.admission.adapt,
                    .widen_ok = sch.services.admission.widen_ok,
                    .cfg = slot.model.config,
                    .kv_bits = 16,
                    .hc = null,
                },
            };
            slot.setPrefillDriver(sp);
            return sp;
        }

        /// Frees resources held by the prefill driver and resets it to `.restore` (caller holds model turn).
        pub fn reset(sp: *Self, slot: anytype, comptime ops: anytype) void {
            if (sp.lookup) |*lk| {
                if (slot.model.prefix_cache) |*hc| if (hc.pending_restore != null) {
                    const xfm = arch_handle.trunk(slot.model.handle.?);
                    const had_deferred = if (hc.disk) |*d| d.budget_deferred else false;
                    if (lk.target != null) ops.restoreResume(slot, xfm);
                    _ = hc.finishRestore(&slot.moe_seq_offset, error.Cancelled);
                    if (had_deferred) ops.publishDiskStatsOpaque(sp.sch_ctx);
                    if (lk.target != null) ops.restoreEnd(slot, xfm);
                };
                lk.deinit();
            }
            if (sp.job) |*j| j.deinit();
            if (sp.media) |*m| m.end();
            if (sp.dflash_restored) |*dc| dc.deinit();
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
            };
            sp.* = .{
                .sch_ctx = kept[0],
                .inflight_tokens = kept[1],
                .inflight_expected = kept[2],
                .ns = kept[3],
                .interleaved = kept[4],
                .qsa_gap_retried = kept[5],
                .write_through = .{ .slot = @ptrCast(slot) },
                .width = kept[6],
                .hosted_ns = kept[7],
                .restored = kept[8],
            };
        }

        /// Publishes this prefill's delta to the scheduler's in-flight token gauges.
        pub fn publish(sp: *Self, slot: anytype) void {
            if (!sp.observed) return;
            const tokens: u64 = slot.prefill_computed;
            const expected: u64 = if (sp.job) |*j| j.loop_end else sp.gauge_expected;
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
    };
}

/// Closes and frees `slot`'s active `SlotPrefill` driver, if any. Idempotent.
pub fn closePrefill(slot: anytype, comptime ops: anytype) void {
    const sp = slot.prefillDriver() orelse return;
    {
        const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
        defer turn.end();
        sp.reset(slot, ops);
    }
    slot.allocator.destroy(sp);
    slot.setPrefillDriver(null);
}

/// Units a prefill has left for `sched_policy.pickPrefill`.
pub fn prefillUnitsLeft(slot: anytype) u32 {
    const sp = slot.prefillDriver() orelse return 1;
    if (sp.phase == .restore) return 1;
    const beside: usize = if (slot.model.config) |c| c.interleave_prefill_chunk else 0;
    if (sp.job) |*j| return j.stepsLeft(beside);
    const pinned: usize = if (slot.model.config) |c| c.pinned_prefill_chunk else 0;
    const own = if (pinned != 0) pinned else sched_policy.UNPINNED_PICK_WIDTH;
    const width = if (beside != 0) @min(own, beside) else own;
    const chunks = std.math.divCeil(usize, slot.full_prompt.len -| sp.hot_matched, width) catch 1;
    const before: usize = if (sp.phase == .encode) (if (sp.media) |*m| m.stepsLeft() else @intFromBool(slot.deferred_media != null)) else 0;
    return @intCast(@min(@max(chunks, 1) + before, std.math.maxInt(u32)));
}

/// Records a prefix restore on `slot` and updates prefill progress before publishing live residency.
pub fn publishRestoredPrefill(
    sch: anytype,
    slot: anytype,
    matched: u32,
    source: cache_stats.Source,
    watch_prefill: bool,
    comptime ops: anytype,
) void {
    if (matched > 0) prefix_ops.noteRestore(slot, matched, source);
    if (watch_prefill) {
        slot.prefill_progress.processed.store(matched, .release);
        slot.prefill_progress.cache.store(matched, .release);
    }
    if (matched > 0 and sch.metrics != null) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        ops.publishLiveKvResidency(sch);
    }
}

/// Fails a slot whose prefill erred: latches settled error name, closes `SlotPrefill`, releases
/// native/ledger state once, and transitions `exec_phase` to `.terminated`.
pub fn failPrefill(slot: anytype, err: anyerror, comptime ops: anytype) void {
    const name = mlx.settledErrorName(err);
    log.err("[scheduler] prefill failed for slot: {s} req={d}\n", .{ name, slot.request_id });
    slot.markError(name);
    prefix_ops.finalizeSlotWithoutCommitOnce(slot, "slot release", ops);
}

/// Drops a restored prefix entry that tripped `QsaHistoryGap` and resets the slot for a cold prefill retry.
pub fn retryQsaHistoryGap(slot: anytype, sp: anytype, comptime ops: anytype) void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    if (slot.model.prefix_cache) |*hc| {
        hc.releaseCheckout(@intFromPtr(slot), "QSA history gap");
        hc.setLastRestored(sp.restored);
        _ = prefix_cache_mod.HotPrefixCache.dropQsaGapEntry(hc);
    }
    sp.restored = .{};
    ops.syncParked(slot.model);
    if (slot.ssm_entries) |ents| prefix_cache_mod.HotPrefixCache.resetSsmEntries(ents);
    if (slot.legacy_gen) |*g| {
        g.deinit(slot.allocator);
        slot.legacy_gen = null;
    }
    if (slot.model.handle) |h| {
        const xf = arch_handle.trunk(h);
        slot.cache.truncate(0, xf.s) catch |e| log.warn("[hot-cache] dropping the restored rows failed: {s}\n", .{mlx.settledErrorName(e)});
        ops.resetTables(xf);
        ops.resetForRetry(slot, xf);
    }
    slot.moe_seq_offset = 0;
    prefix_ops.discardRestore(slot);
    slot.prefill_computed = 0;
    slot.setSkipPrefixCache(true);
    log.warn("[hot-cache] restored entry failed the QSA history check — dropped, cold prefill\n", .{});
    sp.qsa_gap_retried = true;
}

/// Drives one unit of `slot`'s prefill state machine (`restore -> encode -> plan -> chunks`).
pub fn prefillPhases(sch: anytype, slot: anytype, sp: anytype, comptime ops: anytype) !PrefillStep {
    sp.looked_up = false;
    // In `.chunks`, `PrefillJob.step` checks cancel itself so it can salvage forwarded progress and SSM checkpoints.
    // In every earlier phase no chunks have run yet: abort before evicting cache, donating checkouts, or encoding media.
    if (shouldAbortEarlyOnCancel(sp.phase, slot.cancelled.load(.acquire))) return error.Cancelled;
    if (sp.phase == .restore) {
        if (try prefillRestore(sch, slot, sp, ops) == .more) return .more;
        const has_media = if (slot.deferred_media) |d| blk: {
            const skip = ops.skippedMedia(d.blocks, sp.vision_consumed);
            if (skip.blocks >= d.blocks.len) {
                if (slot.vision_embeddings) |old| {
                    ops.freeVisionArray(old);
                    slot.vision_embeddings = null;
                }
                sp.vision_skipped = skip.rows;
                slot.ctx.vision_embeddings = null;
                break :blk false;
            }
            break :blk true;
        } else false;
        sp.phase = if (has_media) .encode else .plan;
        // Restore + admit + first chunk run in one unit so another request cannot interleave between
        // restored state and first rows; media encode steps remain separate units.
        sp.looked_up = has_media;
        if (sp.looked_up) return .more;
    }
    if (sp.phase == .encode) {
        if (slot.deferred_media) |d| return prefillEncode(sch, slot, sp, d, ops);
        sp.phase = .plan;
    }
    if (sp.phase == .plan) {
        try prefillPlan(sch, slot, sp, ops);
        sp.phase = .chunks;
    }
    return prefillChunk(sch, slot, sp, ops);
}

/// One step of deferred media encoding; yields back to the loop after each block so cancel stops promptly.
pub fn prefillEncode(sch: anytype, slot: anytype, sp: anytype, d: anytype, comptime ops: anytype) !PrefillStep {
    const MediaEncodeType = @TypeOf(sp.media.?);
    if (sp.media == null) {
        if (slot.vision_embeddings) |old| {
            ops.freeVisionArray(old);
            slot.vision_embeddings = null;
        }
        sp.media = @as(MediaEncodeType, undefined);
        sp.media.?.begin(sch, slot.model, d, sp.vision_consumed, .{ .cancel = &slot.cancelled }) catch |e| {
            sp.media = null;
            return e;
        };
    }
    if (sp.media.?.step() == .more) return .more;
    const encoded = sp.media.?.finish(&slot.media_refusal) catch |err| {
        if (err == error.MediaRefused) log.warn("[scheduler] media refused: {s}\n", .{if (slot.media_refusal) |*r| r.text() else "no text"});
        return err;
    };
    sp.media.?.end();
    sp.media = null;
    slot.vision_embeddings = encoded.embeddings;
    sp.vision_skipped = encoded.skipped_rows;
    slot.ctx.vision_embeddings = slot.vision_embeddings;
    sp.phase = .plan;
    return .more;
}

/// Before lookup: advertises live residency, admits on the static ledger, binds `ForwardCtx`, and wires spec modes.
pub fn prefillAdmit(sch: anytype, slot: anytype, sp: anytype, comptime ops: anytype) !void {
    const observe = sch.metrics != null;
    if (observe) {
        sp.observed = true;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        ops.publishLiveKvResidency(sch);
    }
    try ops.admitStaticLedger(sch, slot);
    const watch_prefill = slot.return_progress or observe;
    if (watch_prefill) {
        slot.prefill_progress.total.store(slot.full_prompt.len, .release);
        slot.prefill_progress.cache.store(0, .monotonic);
        slot.prefill_progress.processed.store(0, .monotonic);
        slot.prefill_progress.elapsed_ms.store(0, .monotonic);
    }

    slot.ctx.cache = &slot.cache;
    slot.ctx.moe_seq_offset = &slot.moe_seq_offset;
    slot.ctx.ssm_entries = slot.ssm_entries;
    slot.ctx.vision_embeddings = slot.vision_embeddings;
    ops.setMrope(&slot.ctx.arch_ctx, slot.mrope.pos, slot.mrope.total, slot.mrope.delta);
    slot.ctx.capture_hidden = null;
    if (slot.model.handle) |h| try ops.releaseGroup(arch_handle.trunk(h), &slot.ctx);

    const owns_module_state = slot.model.handle != null and
        arch_handle.trunk(slot.model.handle.?).moduleSpecWiring();
    const module_spec_rollback = slot.model.handle != null and
        arch_handle.trunk(slot.model.handle.?).moduleStateSpecRollback();
    const wiring = sched_policy.specInitWiring(
        owns_module_state,
        module_spec_rollback,
        slot.enable_mtp,
        slot.mtp != null,
        slot.enable_drafter,
        slot.dflash != null,
    );
    const use_mtp = wiring.use_mtp;
    const use_drafter_rounds = use_mtp and if (slot.mtp) |h| h.usesDrafterRounds() else false;
    const use_head_mtp = use_mtp and !use_drafter_rounds;
    const use_dflash = wiring.use_dflash or ops.nativeDflashArmed(slot);
    log.debug("[spec-wiring] mtp={} dflash={} (slot: drafter_flag={} dflash_handle={})\n", .{
        use_mtp,             use_dflash,
        slot.enable_drafter, slot.dflash != null,
    });
    sp.use_head_mtp = use_head_mtp;
    sp.use_drafter_rounds = use_drafter_rounds;
    sp.use_dflash = use_dflash;
}

/// First prefill phase: admits request, wires spec modes, and runs prefix-cache lookup / stepped SSD restore.
pub fn prefillRestore(sch: anytype, slot: anytype, sp: anytype, comptime ops: anytype) !PrefillStep {
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const stepping = sp.lookup != null;
    if (!stepping) try prefillAdmit(sch, slot, sp, ops);
    const hc = if (slot.model.prefix_cache) |*c| c else {
        sp.hot_matched = 0;
        sp.hot_checked_out = false;
        sp.vision_consumed = 0;
        return .done;
    };
    defer sp.restored = hc.lastRestored();
    const sw = io_util.Stopwatch.init(sch.io);
    var lookup_res: anyerror!prefix_cache_mod.LookupResult = undefined;
    if (!stepping) {
        const target = ops.restoreTarget(slot, xfm_ptr);
        sp.lookup = .{ .target = target, .rec = if (target) |t| t.rec else if (slot.ssm_entries) |e| .{ .ssm = e } else .none };
        const lk = &sp.lookup.?;
        if (sp.use_dflash and slot.dflash != null) lk.dfl = dflash_mod.DflashCtx.init(slot.allocator, slot.dflash.?, 0) catch null;
        if (sp.use_head_mtp and slot.mtp != null) lk.mtp = slot.mtp.?.makeCache(slot.allocator) catch null;
        lookup_res = restoreLookup(sch, slot, hc, lk, xfm_ptr, .stepped, ops);
        const pending = if (lookup_res) |r| r.pending else |_| false;
        if (pending) {
            if (target != null) ops.restorePause(slot, xfm_ptr);
            lk.ns += sw.read();
            return .more;
        }
    } else {
        const lk = &sp.lookup.?;
        const failed: ?anyerror = if (hc.stepRestore(sch.restore_unit_bytes)) |more| blk: {
            if (more) {
                lk.ns += sw.read();
                return .more;
            }
            break :blk null;
        } else |err| err;
        const had_deferred = if (hc.disk) |*d| d.budget_deferred else false;
        if (lk.target != null) ops.restoreResume(slot, xfm_ptr);
        const finished = hc.finishRestore(&slot.moe_seq_offset, failed);
        if (had_deferred) ops.publishDiskStats(sch);
        lookup_res = finished orelse restoreLookup(sch, slot, hc, lk, xfm_ptr, .off, ops);
    }
    const lk = &sp.lookup.?;
    defer {
        lk.deinit();
        sp.lookup = null;
    }
    lk.ns += sw.read();
    const lookup_ns = lk.ns;
    slot.restore_ns = (slot.restore_ns orelse 0) + lookup_ns;
    const target = lk.target;
    if (target != null) ops.restoreEnd(slot, xfm_ptr);
    const watch_prefill = slot.return_progress or sp.observed;
    var hot_matched: u32 = 0;
    var hot_checked_out: bool = false;
    var dflash_restored: ?dflash_mod.DflashCtx = null;
    errdefer if (dflash_restored) |*dc| dc.deinit();
    var mtp_restored: ?generate_mod.MtpRestored = null;
    errdefer if (mtp_restored) |*mr| mr.cache.deinit();
    var lookup = lookup_res catch |err| blk: {
        if (err == error.QsaHistoryGap) return err;
        log.warn("[hot-cache] lookup failed: {s} — proceeding with cold prefill\n", .{mlx.settledErrorName(err)});
        break :blk prefix_cache_mod.LookupResult{ .matched = 0, .full_match = false };
    };
    if (target != null and slot.cache.step == 0) {
        if (lookup.checked_out) hc.releaseCheckout(@intFromPtr(slot), "restoreEnd cold fallback");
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
        slot.restored_entry = lookup.entry_id;
        slot.restored_whole = lookup.entry_id != 0 and (lookup.checked_out or lookup.whole_entry);
        slot.restored_disk = lookup.disk_restore;
    }
    publishRestoredPrefill(sch, slot, hot_matched, if (hot_matched > 0) hc.lastRestoredTier() else .hot, watch_prefill, ops);
    if (hot_matched >= prefix_cache_mod.RING_RESTORE_MIN_TOKENS and !lookup.full_match and slot.ring_cps.fork == null) {
        slot.ring_cps.fork = slot.cache.ringCheckpoint(hot_matched, xfm_ptr.s) catch |err| blk: {
            log.warn("[hot-cache] ring checkpoint at the restore failed: {s}\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
    }
    if (lk.dfl) |*dc| {
        if (lookup.dflash_base != null and lk.dfl_base + dc.cache.step == hot_matched) {
            dc.base_pos = lk.dfl_base;
            dflash_restored = dc.*;
        } else {
            dc.deinit();
        }
        lk.dfl = null;
    }
    if (lk.mtp) |*mc| {
        if (lookup.mtp_base != null and lk.mtp_base + mc.step() == hot_matched) {
            mtp_restored = .{ .cache = mc.*, .base = lk.mtp_base };
        } else {
            mc.deinit();
        }
        lk.mtp = null;
    }
    if (restore_tape_emit.tapeOn()) restore_tape_emit.tapeLookup(.{
        .hc = hc,
        .request = slot.request_id,
        .prompt = slot.full_prompt,
        .matched = hot_matched,
        .cache = &slot.cache,
        .rec = lk.rec,
        .dflash = if (dflash_restored) |*d| d else null,
        .dflash_base = lookup.dflash_base,
        .mtp = if (mtp_restored) |*m| &m.cache else null,
        .mtp_base = lookup.mtp_base,
        .entry_id = lookup.entry_id,
        .s = xfm_ptr.s,
    });
    sp.hot_matched = hot_matched;
    sp.hot_checked_out = hot_checked_out;
    sp.dflash_restored = takeOwned(dflash_mod.DflashCtx, &dflash_restored);
    sp.mtp_restored = takeOwned(generate_mod.MtpRestored, &mtp_restored);
    sp.vision_consumed = if (hot_matched > 0)
        prefill_plan.countSpliceRows(@ptrCast(slot.full_prompt[0..hot_matched]), xfm_ptr.config.image_token_id, xfm_ptr.config.video_token_id)
    else
        0;
    return .done;
}

/// Runs `HotPrefixCache.lookupImpl` into `lk`, shielding any entries whose buffers live siblings still share.
pub fn restoreLookup(
    sch: anytype,
    slot: anytype,
    hc: *prefix_cache_mod.HotPrefixCache,
    lk: anytype,
    xfm_ptr: *Trunk,
    disk_arm: prefix_cache_mod.DiskArm,
    comptime ops: anytype,
) !prefix_cache_mod.LookupResult {
    const target = lk.target;
    const dfl_restore: ?prefix_cache_mod.DflashTarget = if (lk.dfl) |*dc| .{ .cache = &dc.cache, .base_pos = &lk.dfl_base } else null;
    const mtp_kv: ?*KVCache = if (lk.mtp) |*mc| mc.kv() else null;
    const mtp_head: ?*Trunk = if (lk.mtp) |*mc| mc.head() else null;
    var live_shared = ops.newEntryIdSet();
    defer live_shared.deinit(sch.allocator);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        try live_shared.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
    }
    return hc.lookupImpl(
        &slot.cache,
        &slot.moe_seq_offset,
        lk.rec,
        xfm_ptr.s,
        slot.full_prompt,
        slot.has_tools,
        slot.vision_key,
        slot.media_start,
        slot.media_chain,
        if (target == null or target.?.takes_dflash) dfl_restore else null,
        if (target == null or target.?.takes_mtp) (if (mtp_kv) |k| .{ .cache = k, .base_pos = &lk.mtp_base, .head = mtp_head } else null) else null,
        @intFromPtr(slot),
        slot.skipPrefixCache(),
        live_shared.items(),
        disk_arm,
    );
}

fn prefillProgressWake(comptime SlotType: type) *const fn (*anyopaque) void {
    return struct {
        fn wake(ctx: *anyopaque) void {
            const slot: *SlotType = @ptrCast(@alignCast(ctx));
            slot.notePrefillProgress();
        }
    }.wake;
}

/// Before the first chunk: runs the eviction-to-admit pass, picks chunk width and checkpoints,
/// donates any checkout, and initializes `prefill_job.PrefillJob`.
pub fn prefillPlan(sch: anytype, slot: anytype, sp: anytype, comptime ops: anytype) !void {
    const SlotType = std.meta.Child(@TypeOf(slot));
    const observe = sp.observed;
    const watch_prefill = slot.return_progress or observe;
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const hot_matched = sp.hot_matched;
    var hot_checked_out = sp.hot_checked_out;
    const prefill_tokens: []const u32 = slot.full_prompt[hot_matched..];
    if (slot.model.prefix_cache) |*hc| hc.setLastRestored(sp.restored);
    var cp_stride: u32 = walkCheckpointStride(slot.model);
    var cp_max: u32 = slot.model.ssm_checkpoint_max;

    var admitted_prefill_chunk: u32 = 0;
    var evicted_live_bytes: u64 = 0;
    if (ops.admissionPassArmed(slot.model.config)) if (sch.services.admission.fits) |fits_fn| {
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
                fn call(ctx: ?*anyopaque) bool {
                    const self: *@This() = @ptrCast(@alignCast(ctx.?));
                    return self.fits(self.cfg, self.seq, self.max_tokens, self.kv_cfg, self.unchunked, self.warm_matched, self.warm_capacity, self.warm_will_donate, self.enable_mtp, self.checkpoints);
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
                .unchunked = prefill_plan.visionPrefillUnchunked(slot.vision_embeddings != null),
                .warm_matched = hot_matched,
                .warm_capacity = slot.cache.residentCapacityTokens(),
                .warm_will_donate = hot_checked_out,
                .enable_mtp = slot.enable_mtp,
                .checkpoints = .{
                    .keep = if (slot.facts.bills_checkpoints and cp_stride > 0) cp_max else 0,
                    .released = checkpointsRelease(slot, slot.full_prompt.len - hot_matched),
                    .thought = thoughtPointWanted(slot, cp_stride > 0),
                },
                .fits = fits_fn,
            };
            var fits = Probe.call(&probe);
            var live_shared = ops.newEntryIdSet();
            defer live_shared.deinit(sch.allocator);
            if (!fits and !hot_checked_out and hot_matched > 0) {
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                try live_shared.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
            }
            if (!fits and !hot_checked_out and hot_matched > 0) if (slot.model.prefix_cache) |*hc| {
                if (hc.checkoutRestored(@intFromPtr(slot), false, live_shared.items())) {
                    hot_checked_out = true;
                    probe.warm_will_donate = true;
                    fits = Probe.call(&probe);
                }
            };
            if (!fits) {
                if (sch.services.admission.request_chunk) |pick_pre| {
                    admitted_prefill_chunk = pick_pre(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp);
                }
                var protect = ops.newEntryIdSet();
                defer protect.deinit(sch.allocator);
                if (sp.restored.entry_id != 0) try protect.add(sch.allocator, sp.restored.entry_id);
                {
                    sch.queue_mu.lockUncancelable(sch.io);
                    defer sch.queue_mu.unlock(sch.io);
                    try protect.addLive(sch.allocator, sch, @intFromPtr(slot.model));
                    try protect.addLiveShared(sch.allocator, sch, @intFromPtr(slot.model), slot);
                }
                var report = if (slot.model.prefix_cache) |*hc|
                    hc.evictLruToAdmitProtecting(slot.full_prompt.len, &probe, Probe.call, protect.items())
                else
                    prefix_cache_mod.EvictionReport{ .admitted = false };
                if (!report.admitted and !hot_checked_out and hot_matched > 0) if (slot.model.prefix_cache) |*hc| {
                    if (hc.checkoutRestored(@intFromPtr(slot), true, live_shared.items())) {
                        hot_checked_out = true;
                        probe.warm_will_donate = true;
                        report.admitted = Probe.call(&probe);
                    }
                };
                ops.publishHotCacheResidency(sch);
                ops.publishModelReserved(sch, slot.model);
                evicted_live_bytes = report.bytes;
                const kept: ?u32 = if (!report.admitted and slot.facts.bills_checkpoints and cp_stride > 0)
                    ops.fewerCheckpointsToAdmit(cp_max, &probe, Probe.keeping)
                else
                    null;
                if (kept) |n| {
                    ops.logCheckpointsKept(slot, n, cp_max);
                    cp_max = n;
                    if (n == 0) cp_stride = 0;
                }
                if (!report.admitted and kept == null) {
                    log.warn("[scheduler] prefill refused: {d} tokens do not fit after evicting every hot-cache entry but the one it restores from\n", .{slot.full_prompt.len});
                    if (sch.services.admission.refused_log) |report_fn| {
                        slot.memory_context_refusal = report_fn(cfg, slot.model, slot.full_prompt.len, slot.max_tokens, slot.cache.config, probe.unchunked, probe.warm_matched, probe.warm_capacity, probe.warm_will_donate, probe.enable_mtp, probe.checkpoints);
                    }
                    return error.PrefillDoesNotFit;
                }
            }
        }
    };

    const req_prefill_chunk: u32 = if (slot.model.config) |cfg| blk: {
        const pin = cfg.pinned_prefill_chunk;
        const pick = sch.services.admission.request_chunk orelse break :blk pin;
        const reasked = pick(
            cfg,
            slot.full_prompt.len,
            slot.max_tokens,
            slot.cache.config,
            prefill_plan.visionPrefillUnchunked(slot.vision_embeddings != null),
            hot_matched,
            slot.cache.residentCapacityTokens(),
            hot_checked_out,
            slot.enable_mtp,
        );
        const decision = ops.postEvictionPrefillChunk(admitted_prefill_chunk, reasked);
        const kv_bits: u64 = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits;
        slot.admission.growth_commit = ops.growthCommitAt(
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
    const write_through_on = prefix_ops.writeThroughArmed(slot, prefill_tokens.len);
    cp_max = ssmCheckpointCap(slot, cp_max, write_through_on);
    sp.width = .{
        .adapt = sch.services.admission.adapt,
        .widen_ok = sch.services.admission.widen_ok,
        .cfg = slot.model.config,
        .kv_bits = if (slot.cache.config.scheme == .off) 16 else slot.cache.config.bits,
        .hc = if (slot.model.prefix_cache) |*p| p else null,
    };

    if (slot.model.prefix_cache != null and slot.cache.swa_ring_window > 0) {
        var at: [prefix_cache_mod.RING_MARKS_MAX]usize = undefined;
        const positions = if (slot.model.tokenizer.?.specialTokenId(prefix_cache_mod.RING_MARK_TOKEN)) |im_start|
            prefix_cache_mod.ringMarkPositions(slot.full_prompt, hot_matched, im_start, &at)
        else
            at[0..0];
        slot.ring_cps.armMarks(&slot.cache, positions);
    }
    slot.cache.ring_marks = slot.ring_cps.markSlice();

    // Transfer ownership of restored spec caches before `PrefillJob.init` so errdefers never double-free.
    const dflash_pass = takeOwned(dflash_mod.DflashCtx, &sp.dflash_restored);
    const mtp_pass = takeOwned(generate_mod.MtpRestored, &sp.mtp_restored);
    if (slot.model.prefix_cache) |*hc| hc.donateCheckout(@intFromPtr(slot));
    if (hot_checked_out) slot.cache.adoptRestored();
    const pricing = sp.pricing();
    sp.cp_stride = cp_stride;
    sp.write_through_on = write_through_on;
    sp.job = try prefill_job.PrefillJob.init(
        sch.io,
        slot.allocator,
        xfm_ptr,
        slot.model.tokenizer.?,
        prefill_tokens,
        slot.max_tokens,
        slot.sampling,
        slot.eos_token_ids,
        .{
            .drafter_block_size = slot.spec_cfg.drafter_block_size,
            .dflash_enabled = sp.use_dflash,
            .dflash = if (sp.use_dflash) slot.dflash else null,
            .dflash_block_size = slot.spec_cfg.drafter_block_size,
            .mtp_enabled = sp.use_head_mtp,
            .mtp = if (sp.use_head_mtp) slot.mtp else null,
            .model_has_mtp = slot.mtp != null,
            .mtp_depth = slot.spec_cfg.mtp_depth,
            .lookup_prompt = slot.full_prompt,
            .ctx = slot.ctx,
            .skip_lazy_preforward = !sp.use_head_mtp and !sp.use_dflash,
            .drafter_enabled = sp.use_drafter_rounds,
            .ssm_checkpoint_stride = cp_stride,
            .ssm_checkpoint_max = cp_max,
            .ssm_checkpoint_pos_offset = hot_matched,
            .vision_rows_before = if (slot.vision_embeddings != null) sp.vision_consumed - sp.vision_skipped else 0,
            .pinned_prefill_chunk = req_prefill_chunk,
            .dflash_ctx_restored = dflash_pass,
            .mtp_cache_restored = mtp_pass,
            .cancel_flag = &slot.cancelled,
            .cancelled_checkpoint_sink = slot.cancelledPrefillSink(),
            .prefill_computed = &slot.prefill_computed,
            .prefill_progress_abs = if (watch_prefill) &slot.prefill_progress.processed else null,
            .prefill_progress_ms = if (watch_prefill) &slot.prefill_progress.elapsed_ms else null,
            .prefill_wake = if (slot.return_progress) .{ .ctx = slot, .call = prefillProgressWake(SlotType) } else null,
            .write_through_hook = if (write_through_on)
                .{ .ctx = &sp.write_through, .call = ops.writeThroughCb }
            else
                null,
            .width_priced = pricing != null,
            .adaptive_chunk_width = ops.adaptiveChunkWidthFor(sch.services.admission, sp.width.cfg),
            .top_logprobs = slot.top_logprobs,
        },
    );
}

/// Chunk width cap while another stream is decoding (0 = keep prefill's own width).
pub fn interleaveCap(sch: anytype, slot: anytype, comptime ops: anytype) usize {
    const cfg = slot.model.config orelse return 0;
    if (cfg.interleave_prefill_chunk == 0 or !prefillInterleaveEnabled()) return 0;
    return if (ops.hasActiveDecoders(sch)) cfg.interleave_prefill_chunk else 0;
}

/// One chunk of the prefix; the last finishes the job and installs `slot.legacy_gen`.
pub fn prefillChunk(sch: anytype, slot: anytype, sp: anytype, comptime ops: anytype) !PrefillStep {
    const job = &sp.job.?;
    const pricing = sp.pricing();
    if (pricing) |p| {
        try job.repriceWidth(p);
        job.confirmWiden(p);
    }
    const pos_before = job.pos;
    const stepped = try job.step(interleaveCap(sch, slot, ops));
    const ran_chunk = job.pos > pos_before;
    if (stepped == .more or sched_policy.yieldBeforePrefillFinish(prefillInterleaveEnabled(), ran_chunk, ops.hasActiveDecoders(sch))) {
        sp.chunks_seen += 1;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        if (comptime builtin.is_test) if (sch.cancel_after_chunks_for_test) |n| {
            if (sp.chunks_seen == n) slot.cancelled.store(true, .release);
        };
        ops.publishLiveKvResidency(sch);
        return .more;
    }
    var gen = try job.finish();
    job.deinit();
    sp.job = null;
    const xfm_ptr: *Trunk = arch_handle.trunk(slot.model.handle.?);
    const hot_matched = sp.hot_matched;
    const cp_stride = sp.cp_stride;
    slot.cache.ring_marks = &.{};
    slot.ring_cps.keepCompleteMarks(&slot.cache);
    gen.timeout_ns = slot.spec_cfg.timeout_ns;
    gen.work_epoch = sch.work_epoch;

    slot.legacy_gen = gen;
    ops.armArchThoughtPoint(slot, &slot.legacy_gen.?, sp.write_through_on and cp_stride > 0);
    armThoughtPoint(slot, &slot.legacy_gen.?, cp_stride > 0, ops);
    armDecodeEndPoint(slot, &slot.legacy_gen.?, cp_stride > 0);
    // Stream MTP handover t1 directly without transitioning `exec_phase` while `sp` is still live.
    if (token_sink.handoverToken(
        slot.legacy_gen.?.specParadigm() == .autoregressive_mtp,
        slot.legacy_gen.?.completion_tokens,
        slot.legacy_gen.?.done,
        slot.legacy_gen.?.next_token_id,
        slot.eos_token_ids,
    )) |t1| {
        slot.pushToken(t1);
        slot.handover_token = t1;
    }
    if (slot.model.prefix_cache != null and slot.ring_cps.prompt_end == null) {
        slot.ring_cps.prompt_end = slot.cache.ringCheckpoint(slot.full_prompt.len, xfm_ptr.s) catch |err| blk: {
            log.warn("[hot-cache] ring checkpoint failed: {s}; the entry restores at its end only\n", .{mlx.settledErrorName(err)});
            break :blk null;
        };
    }
    if (slot.legacy_gen) |*g| g.clearPoolBeforeDecode();
    slot.cached_tokens = hot_matched;
    prefix_ops.recordKeptRestore(slot);
    slot.prompt_tokens = gen.prompt_tokens + slot.cached_tokens;
    slot.state = .decoding;
    if (hot_matched == 0) {
        const cold_pos = if (slot.moe_seq_offset > 0) slot.moe_seq_offset else slot.cache.step;
        _ = restore_dump.dumpRestoreIfEnabled(&slot.cache, slot.ssm_entries, xfm_ptr.s, .{
            .kind = "cold",
            .pos = cold_pos,
            .source = "cold",
        });
    }
    return .done;
}

// ============================================================================
// Unit tests (MLX-free logic, run in `test-generate` or `test-host`)
// ============================================================================

const testing = std.testing;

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
    const StubTarget = struct {};
    const TestPrefill = SlotPrefillFor(StubTarget, StubMedia);

    const StubModel = struct {
        config: ?*model_mod.ModelConfig = null,
        handle: ?arch_handle.Handle = null,
        prefix_cache: ?prefix_cache_mod.HotPrefixCache = null,
    };
    const StubSlot = struct {
        allocator: std.mem.Allocator = testing.allocator,
        model: *StubModel,
        cache: KVCache,
        moe_seq_offset: usize = 0,
        full_prompt: []const u32 = &.{},
        deferred_media: ?*u8 = null,
        prefill_computed: u32 = 0,
        driver: ?*TestPrefill = null,
        cancelled: std.atomic.Value(bool) = .init(false),

        pub fn prefillDriver(self: *const @This()) ?*TestPrefill {
            return self.driver;
        }
        pub fn setPrefillDriver(self: *@This(), d: ?*TestPrefill) void {
            self.driver = d;
        }
    };
    const StubSch = struct {
        inflight_prefill_tokens: std.atomic.Value(u64) = .init(0),
        inflight_prefill_expected: std.atomic.Value(u64) = .init(0),
        services: services_mod.Services = .{},
    };
    const StubOps = struct {
        pub fn restoreResume(_: anytype, _: *Trunk) void {}
        pub fn restoreEnd(_: anytype, _: *Trunk) void {}
        pub fn publishDiskStatsOpaque(_: *anyopaque) void {}
    };

    var cfg = model_mod.ModelConfig{ .pinned_prefill_chunk = 100 };
    var model = StubModel{ .config = &cfg };
    var sch = StubSch{};
    const prompt: [350]u32 = @splat(1);
    var slot = StubSlot{
        .model = &model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .full_prompt = &prompt,
    };

    // Unstarted slot is 1 unit; restore phase is 1 unit; plan phase scales by remaining chunks.
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(&slot));
    const sp = try TestPrefill.of(&sch, &slot);
    defer closePrefill(&slot, StubOps);
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(&slot));

    sp.phase = .plan;
    try testing.expectEqual(@as(u32, 4), prefillUnitsLeft(&slot));
    sp.hot_matched = 250;
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(&slot));
    sp.hot_matched = 0;

    // Encode phase adds remaining media steps; plan phase adds none even with deferred_media present.
    var dummy_media: u8 = 0;
    slot.deferred_media = &dummy_media;
    try testing.expectEqual(@as(u32, 4), prefillUnitsLeft(&slot));
    sp.phase = .encode;
    sp.media = .{ .steps = 2 };
    try testing.expectEqual(@as(u32, 6), prefillUnitsLeft(&slot));

    // Gauge publishing updates scheduler atomics and `closePrefill` unwinds them to 0 cleanly.
    sp.observed = true;
    sp.gauge_expected = 0;
    slot.prefill_computed = 128;
    sp.publish(&slot);
    try testing.expectEqual(@as(u64, 128), sch.inflight_prefill_tokens.load(.monotonic));
    closePrefill(&slot, StubOps);
    try testing.expect(slot.prefillDriver() == null);
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_tokens.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_expected.load(.monotonic));
}

test "prefill_driver: early cancel aborts restore, encode, and plan but lets chunks salvage" {
    for ([_]Phase{ .restore, .encode, .plan }) |ph| {
        try testing.expect(shouldAbortEarlyOnCancel(ph, true));
        try testing.expect(!shouldAbortEarlyOnCancel(ph, false));
    }
    try testing.expect(!shouldAbortEarlyOnCancel(.chunks, true));
    try testing.expect(!shouldAbortEarlyOnCancel(.chunks, false));
}
