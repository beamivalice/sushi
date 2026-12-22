//! Hot prefix cache lookup, restorability ranking, restore orchestration, and residency digests.
//!
//! Strictly acyclic leaf (Rank 3): depends only on `prefix_cache_types.zig`, `prefix_cache_evict.zig`,
//! `restore_dump.zig`, and `kv_disk_cache.zig`. Never imports `prefix_cache.zig`, `prefix_cache_commit.zig`,
//! or `prefix_cache_admin.zig`.

const std = @import("std");
const mlx = @import("tensor.zig");
const trunk_mod = @import("trunk.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const restore_dump = @import("restore_dump.zig");
const prefix_arch = @import("arch/prefix_aux.zig");
const arch_handles = @import("arch/handles.zig");
const arch_traits = @import("arch/traits.zig");
const arch_vtable = @import("arch/vtable.zig");
const prefix_policy = @import("prefix_policy.zig");
const types = @import("prefix_cache_types.zig");
const prefix_cache_evict = @import("prefix_cache_evict.zig");

const KVCache = trunk_mod.KVCache;
const KVCacheSnapshot = trunk_mod.KVCacheSnapshot;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SSMCheckpoint = trunk_mod.SSMCheckpoint;
const restoreSsmCheckpoint = trunk_mod.restoreSsmCheckpoint;
const applyQsaHistoryAt = prefix_arch.aux.applyQsaHistoryAt;
const checkpointHasQsaPooled = prefix_arch.aux.checkpointHasQsaPooled;
const entriesHaveQsaHistory = prefix_arch.aux.entriesHaveQsaHistory;
const qsaRestoreSatisfiesForward = prefix_arch.aux.qsaRestoreSatisfiesForward;

const Entry = types.Entry;
const Recurrent = types.Recurrent;
const RamMatch = types.RamMatch;
const MediaSpan = types.MediaSpan;
const MediaRule = types.MediaRule;
const MatchProbe = types.MatchProbe;
const LookupResult = types.LookupResult;
const DiskArm = types.DiskArm;
const SpecSnap = types.SpecSnap;
const SpecTarget = types.SpecTarget;
const specAdoptPlan = types.specAdoptPlan;
const mediaShareLimit = types.mediaShareLimit;
const missKind = types.missKind;
const MIN_CANCELLED_COMMIT_TOKENS = types.MIN_CANCELLED_COMMIT_TOKENS;
const RING_RESTORE_MIN_TOKENS = types.RING_RESTORE_MIN_TOKENS;
const restoreWouldPinEntry = prefix_cache_evict.restoreWouldPinEntry;

pub const RestoreKey = types.RestoreKey;
pub const EntryDigest = types.EntryDigest;
pub const DIGEST_PREFIX_TOKENS = types.DIGEST_PREFIX_TOKENS;
pub const prefixFingerprint = types.prefixFingerprint;
pub const reclaimableFromDigests = types.reclaimableFromDigests;
pub const highestCheckpointAtOrBelow = types.highestCheckpointAtOrBelow;
pub const resetSsmEntries = types.resetSsmEntries;

fn resetRecurrent(rec: Recurrent) void {
    switch (rec) {
        .none => {},
        .ssm => |entries| resetSsmEntries(entries),
        .arch => |state| arch_vtable.get(state.tag).prefix.reset.?(state.ptr),
    }
}

fn liveRecordOf(cs: *const arch_handles.PrefixCacheState, i: usize) ?arch_traits.LiveRecord {
    const tag = cs.tag orelse return null;
    const ptr = cs.ptr orelse return null;
    const f = arch_vtable.get(tag).prefix.live_record orelse return null;
    return f(ptr, i);
}

/// Restore a committed MTP history cache into the caller's cache, clamped to
/// the trunk's restored length. Returns the base position on success, null when
/// there is nothing to restore, the snap starts PAST what the trunk actually
/// reused, or the snap ends BEFORE it (a history with a gap right below
/// the generation point is worse than a blind start). Best-effort by
/// contract: a failure leaves the caller blind, never wrong.
pub fn restoreSpecSnap(snap_opt: ?*const SpecSnap, target: ?SpecTarget, matched: usize, s: mlx.mlx_stream, what: []const u8) ?usize {
    const t = target orelse return null;
    const snap = snap_opt orelse return null;
    const plan = specAdoptPlan(snap.base_pos, snap.snapshot.step, matched, t.head != null, snap.head_aux != null);
    if (plan == .skip) {
        log.info("  [hot-cache] {s} not adopted: want {d} tokens from base {d}, snap holds {d} (matched {d})\n", .{ what, matched -| snap.base_pos, snap.base_pos, snap.snapshot.step, matched });
        return null;
    }
    // An in-checkpoint head adopts its KV and aux halves together or not at all.
    if (t.head) |xfm| {
        if (arch_vtable.get(xfm.arch).prefix.adopt_spec_head) |f| return f(xfm.toOpaque(), plan, snap.toOpaqueConst(), t.base_pos);
        return null;
    }
    const want = plan.kv_only;
    const had_error = mlx.errorPending();
    t.cache.restore(&snap.snapshot) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("  [hot-cache] {s} restore failed: {s} — starts blind\n", .{ what, @errorName(err) });
        return null;
    };
    t.cache.truncate(want, s) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("  [hot-cache] {s} clamp failed: {s} — starts blind\n", .{ what, @errorName(err) });
        t.cache.truncate(0, s) catch {};
        return null;
    };
    t.base_pos.* = snap.base_pos;
    log.debug("  [hot-cache] {s} restored: {d} tokens from base {d}\n", .{ what, want, snap.base_pos });
    return snap.base_pos;
}

pub fn restoreMtp(e: *const Entry, target: ?SpecTarget, matched: usize, s: mlx.mlx_stream) ?usize {
    return restoreSpecSnap(if (e.mtp) |*m| m else null, target, matched, s, "mtp history");
}

/// Disk-tier variant: load the persisted spec snapshot (v4 sidecar) as a
/// transient and adopt it under the EXACT same clamp rule as the RAM
/// tier (`restoreSpecSnap`). The trunk restore already forwarded nothing,
/// so without this a disk hit drafted blind — the 92.6% → 66.5%
/// acceptance class the RAM tier already fixed.
pub fn diskRestoreSpec(
    d: *kv_disk_cache.DiskTier,
    idx: usize,
    target: ?SpecTarget,
    matched: usize,
    s: mlx.mlx_stream,
) ?usize {
    const t = target orelse return null;
    const loaded = d.loadSpecSnap(idx, t.cache.entries.len, t.cache.config) orelse return null;
    // restore() refcount-shares the arrays into the target, so the
    // transient snapshot is freed right after. A pre-v5 sidecar carries no head half, so a
    // head target declines it.
    var snap = SpecSnap{
        .snapshot = loaded.snap,
        .base_pos = loaded.base,
        .head_aux = loaded.head_aux,
        .head_pos_base = loaded.head_pos_base,
        .head_marks = loaded.head_marks,
    };
    defer snap.deinit();
    return restoreSpecSnap(&snap, target, matched, s, "mtp history");
}

/// Why a restore stops short of the match: the request that committed `e` left no point at its end, or the
/// prompt diverges inside the entry past its last point below the match.
pub fn lostReason(e: *const Entry, shared: usize, restored: usize) []const u8 {
    if (shared <= restored) return "";
    const noted = e.end_note.len > 0 and !std.mem.eql(u8, e.end_note, "taken");
    return if (shared >= e.tokens.len and noted) e.end_note else "no-point";
}

pub fn highestCoveringCheckpoint(cps: []const SSMCheckpoint, limit: usize) ?*const SSMCheckpoint {
    var lo: usize = 0;
    var hi: usize = cps.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cps[mid].pos <= limit) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    var pooled_src: ?*const SSMCheckpoint = null;
    var pooled_resolved = false;
    var i = lo;
    while (i > 0) {
        i -= 1;
        const cp = &cps[i];
        if (cp.layers.len == 0 or cp.isReleased()) continue;
        if (cp.lean) {
            const has_holder = for (cps[i + 1 ..]) |*later| {
                if (later.pos > cp.pos and !later.lean and !later.isReleased() and later.layers.len > 0) break true;
            } else false;
            if (!has_holder) continue;
        }
        if (!pooled_resolved) {
            var j = cps.len;
            while (j > 0) {
                j -= 1;
                if (checkpointHasQsaPooled(&cps[j])) {
                    pooled_src = &cps[j];
                    break;
                }
            }
            pooled_resolved = true;
        }
        const src = pooled_src orelse cp;
        if (prefix_arch.aux.checkpointQsaCoversPos(cp, src, cp.pos)) return cp;
        if (cp.pos == 0) break;
        while (i > 0 and cps[i - 1].pos == cp.pos) i -= 1;
    }
    return null;
}

/// The rows a restore will deliver, which is not the rows it matched: a hybrid restore is
/// clamped to its highest QSA-covering SSM checkpoint at or below the match, so the lien test must weigh this.
pub fn deliverableShare(cps: ?[]const SSMCheckpoint, hybrid: bool, shared: usize) usize {
    if (!hybrid) return shared;
    const list = cps orelse return 0;
    const cp = highestCoveringCheckpoint(list, shared) orelse return 0;
    return cp.pos;
}

/// Deliverable rows for `e` at `shared` matched tokens of a `prompt_len`-token prompt:
/// hybrid restores clamp to the highest QSA-covering SSM checkpoint at or below `clampLen(shared, prompt_len)`,
/// while non-hybrid restores clamp to `ringRestore(e, shared, prompt_len)` (equals `shared` for unringed entries,
/// the best usable ring checkpoint for ringed entries, or 0 if un-restorable).
fn entryDeliverableShare(e: *const Entry, hybrid: bool, shared: usize, prompt_len: usize) usize {
    if (hybrid) return deliverableShare(e.ssm_checkpoints, true, clampLen(shared, prompt_len));
    return if (ringRestore(e, shared, prompt_len)) |rr| rr.len else 0;
}

/// Latest checkpoint that carries the pooled indexer bank, unless it IS `restored`
/// (restoreSsmCheckpoint already installed that bank at full length). Every checkpoint
/// carries its own leftover; only one carries the bank.
pub fn qsaHistorySource(cps: []const SSMCheckpoint, restored: *const SSMCheckpoint) ?*const SSMCheckpoint {
    var i = cps.len;
    while (i > 0) {
        i -= 1;
        if (!checkpointHasQsaPooled(&cps[i])) continue;
        if (&cps[i] == restored) return null;
        return &cps[i];
    }
    return null;
}

/// How many leading tokens of a `prompt_len`-token prompt the entry `e` may serve a request of `key`, or null when it
/// serves none: the ONE compatibility read of the lookup and of admission's credit, so the two cannot disagree. A
/// checked-out entry's buffers belong to another slot (its snapshot is empty), and an entry committed under another
/// KV layout restores nothing; under another media key it serves only the text before the first block the
/// two prompts do not share (placeholder ids do not encode pixels). `has_tools` is intentionally ignored because
/// tools are rendered purely into prompt tokens and never enter forward math.
pub fn servedSpan(e: *const Entry, key: RestoreKey, prompt_len: usize) ?usize {
    if (e.checkout != null) return null;
    if (!std.meta.eql(e.quant_config, key.quant_config)) return null;
    const limit = mediaShareLimit(e.vision_key, e.media_start, key.vision_key, key.media_start, key.media_chain) orelse return null;
    return @min(@min(e.tokens.len, prompt_len), limit);
}

/// Tokens of an entry's head the lookup compares inline (`Entry.head`).
pub const HEAD_PREFILTER_TOKENS = types.HEAD_PREFILTER_TOKENS;

pub const EntryHead = types.EntryHead;
pub const entryHead = types.entryHead;

/// How many leading tokens of `prompt` the head `head` shares with it, comparing no further than the head holds:
/// exactly `commonPrefixLen(entry.tokens, prompt, min(prompt.len, HEAD_PREFILTER_TOKENS))`. `prompt` must already
/// be cut to the served span.
pub fn headShared(head: []const u32, prompt: []const u32) usize {
    const n = @min(head.len, prompt.len);
    var m: usize = 0;
    while (m < n and head[m] == prompt[m]) m += 1;
    return m;
}

pub const RingRestore = struct { len: usize, cp: ?*const KVCacheSnapshot };

/// Where an entry restores a match of `shared` tokens. A ringed entry's own ring holds the
/// window at its END; below that only a ring checkpoint (`cp`) can serve, the one reaching
/// highest at its position or the match, whichever is lower. Null = un-restorable. Any
/// other entry holds a prefix and restores at `shared`.
pub fn ringRestore(e: *const Entry, shared: usize, prompt_len: usize) ?RingRestore {
    if (e.snapshot.ringServes(clampLen(shared, prompt_len))) return .{ .len = shared, .cp = null };
    var best: ?RingRestore = null;
    for (e.ring_cps orelse return null) |*cp| {
        const at = @min(shared, cp.step);
        if (at < RING_RESTORE_MIN_TOKENS or !cp.ringServes(clampLen(at, prompt_len))) continue;
        if (best == null or at > best.?.len) best = .{ .len = at, .cp = cp };
    }
    return best;
}

/// The length a restore of `len` matched tokens clamps to: a full match re-forwards its last token.
pub fn clampLen(len: usize, prompt_len: usize) usize {
    return if (len == prompt_len and len > 1) len - 1 else len;
}

/// An unreadable or corrupt file fails the same way on every later lookup, so its entry dies;
/// a coverage miss (no checkpoint, QSA gap) can still serve a shorter prefix, so it stays, and so does an entry
/// whose restore was refused for memory (`refusals_before`: `mlx.memoryRefusals()` as the restore began).
pub fn poisonUnreadable(d: *kv_disk_cache.DiskTier, idx: usize, err: anyerror, refusals_before: u64) void {
    if (idx >= d.entries.items.len) return;
    switch (err) {
        error.TensorError, error.DiskCacheCorruptChunk, error.DiskCacheCorruptRing, error.DiskCacheCorruptSsm => {
            if (mlx.memoryRefusals() != refusals_before) {
                log.warn("  [disk-cache] e{d} kept: its restore was refused for memory\n", .{d.entries.items[idx].id});
                return;
            }
            _ = d.poisonId(d.entries.items[idx].id, @errorName(err));
        },
        else => {},
    }
}

/// The entry a request of `key` with `prompt` will restore whole: the longest retained entry the lookup may serve it
/// from (`servedSpan`) whose tokens are a prefix of it. Its tokens are inside the request's own reservation, so the pool
/// must not count them a second time; it must also never be evicted for that request. An entry the lookup would reject
/// or cut short earns no credit: its tokens stay in the pool's count.
pub const RestoreMatch = struct { id: u64 = 0, tokens: u64 = 0 };

/// Output of `HotPrefixCache.respelledPromptWithMedia`: the spliced prompt token sequence along with
/// relocated media coordinates (`media_chain` is non-null iff the input `media.chain.len > 0`).
/// Caller owns `tokens` and `media_chain` (when non-null).
pub const RespelledPrompt = struct {
    tokens: []u32,
    media_chain: ?[]prefix_policy.MediaSpan = null,
    media_start: ?usize = null,

    pub fn deinit(self: RespelledPrompt, a: std.mem.Allocator) void {
        a.free(self.tokens);
        if (self.media_chain) |c| a.free(c);
    }
};

const RespellCaps = struct { p_cap: usize, r_cap: usize };

fn firstMediaBoundary(rule: MediaRule) usize {
    if (rule.media_start) |ms| {
        return if (rule.chain.len > 0) @min(ms, rule.chain[0].start) else ms;
    }
    return if (rule.chain.len > 0) rule.chain[0].start else 0;
}

fn respellCaps(prompt_len: usize, rule: MediaRule, r_len: usize, r_vkey: u64, r_ms: ?usize) RespellCaps {
    const req_has_media = rule.vision_key != 0 or rule.media_start != null or rule.chain.len > 0;
    if (!req_has_media) {
        if (r_vkey == 0) return .{ .p_cap = prompt_len, .r_cap = r_len };
        return .{ .p_cap = prompt_len, .r_cap = @min(r_ms orelse 0, r_len) };
    }
    const first_boundary = @min(firstMediaBoundary(rule), prompt_len);
    // Empty chain (or synthetic media_start preceding chain[0].start): never cross unspanned media.
    if (rule.chain.len == 0 or (rule.media_start != null and rule.media_start.? < rule.chain[0].start)) {
        const r_cap = if (r_vkey == 0) r_len else @min(r_ms orelse 0, r_len);
        return .{ .p_cap = first_boundary, .r_cap = r_cap };
    }
    if (r_vkey == 0) {
        return .{ .p_cap = first_boundary, .r_cap = r_len };
    }
    if (rule.vision_key != 0 and r_vkey == rule.vision_key and r_ms != null) {
        return .{ .p_cap = prompt_len, .r_cap = r_len };
    }
    if (rule.chain.len > 1 and r_ms != null) {
        for (rule.chain[0 .. rule.chain.len - 1], rule.chain[1..]) |span, next| {
            if (span.key == r_vkey) {
                return .{ .p_cap = @min(next.start, prompt_len), .r_cap = r_len };
            }
        }
    }
    return .{ .p_cap = first_boundary, .r_cap = @min(r_ms orelse 0, r_len) };
}

pub fn Ops(comptime HotPrefixCache: type, comptime restoreMoveEnabled: fn () bool) type {
    const evict = prefix_cache_evict.Ops(HotPrefixCache, restoreMoveEnabled);
    return struct {
        /// True when SSD-first would decline `e` at `shared` tokens as a lien on the whole entry.
        fn entryDeclinedByLien(self: *const HotPrefixCache, e: *const Entry, hybrid: bool, shared: usize, prompt_len: usize) bool {
            if (!self.ssd_first) return false;
            const deliverable = entryDeliverableShare(e, hybrid, shared, prompt_len);
            return restoreWouldPinEntry(e.kv_bytes, self.restore_pin_min_bytes, e.tokens.len, deliverable);
        }

        pub fn findBestRestorableMatch(
            self: *const HotPrefixCache,
            prompt_ids: []const u32,
            has_tools: bool,
            vision_key: u64,
            media_start: ?usize,
            media_chain: []const MediaSpan,
            quant_config: kv_quant.KVQuantConfig,
            require_ssm_checkpoint: bool,
            probe: ?*MatchProbe,
        ) ?RamMatch {
            const key: RestoreKey = .{ .has_tools = has_tools, .vision_key = vision_key, .media_start = media_start, .media_chain = media_chain, .quant_config = quant_config, .require_ssm_checkpoint = require_ssm_checkpoint };
            var best: prefix_policy.BestMatch = .{};
            for (self.entries.items, 0..) |*e, i| {
                const max_shared = servedSpan(e, key, prompt_ids.len) orelse continue;
                // The head compare reads the ids inline on the entry; only an entry whose whole head matched walks
                // the rest of its tokens (from where the head ended), and one whose first token disagrees serves
                // nothing, so it is counted and skipped without touching `e.tokens`.
                var fresh: EntryHead = undefined;
                const head: []const u32 = if (e.head_len == types.HEAD_UNSET) blk: {
                    fresh = entryHead(e.tokens);
                    break :blk fresh.ids[0..fresh.len];
                } else e.head[0..e.head_len];
                std.debug.assert(std.mem.eql(u32, head, e.tokens[0..head.len]));
                const h = @min(head.len, max_shared);
                const head_shared = headShared(head[0..h], prompt_ids[0..h]);
                const shared = if (head_shared < h) head_shared else h + prefix_policy.commonPrefixLen(e.tokens[h..], prompt_ids[h..], max_shared - h);

                // Record the RAW match before the restorability filter can drop
                // this candidate — a null return with a long raw match is the
                // expensive miss, and the only place that fact still exists.
                if (probe) |p| {
                    p.candidates += 1;
                    if (shared > p.best_raw) p.best_raw = shared;
                }
                if (h > 0 and head_shared == 0) continue;

                // An un-restorable ringed or QSA-gap candidate stays eligible at 0, so any healthy covering
                // entry strictly outranks it while a lookup with nothing better still surfaces the named miss/gap.
                // Rank hybrid candidates by their deliverable checkpoint (`<= effective_cap`), where
                // `effective_cap = clampLen(shared, prompt_ids.len)` applies the final-token clamp before
                // ranking (`PrefixSoundness.hybrid_ranking_loss`, `PrefixSoundness.one_search`).
                // Under `ssd_first`, entries declined by `restoreWouldPinEntry` deliver 0 tokens and are skipped
                // so they cannot shadow a healthy compact RAM entry or inflate `ram_eff`/`ram_len` against SSD.
                const effective = if (require_ssm_checkpoint) blk: {
                    const cps = e.ssm_checkpoints orelse continue;
                    const effective_cap = clampLen(shared, prompt_ids.len);
                    if (highestCoveringCheckpoint(cps, effective_cap)) |cp| break :blk cp.pos;
                    if (highestCheckpointAtOrBelow(cps, effective_cap) != null) break :blk 0;
                    continue;
                } else if (ringRestore(e, shared, prompt_ids.len)) |rr| rr.len else 0;
                if (self.ssd_first and restoreWouldPinEntry(e.kv_bytes, self.restore_pin_min_bytes, e.tokens.len, effective)) continue;
                best.offer(i, effective, shared);
            }
            if (best.idx) |idx| return .{ .idx = idx, .shared = best.shared };
            return null;
        }

        pub fn findBestMatch(self: *const HotPrefixCache, prompt_ids: []const u32, has_tools: bool, vision_key: u64, quant_config: kv_quant.KVQuantConfig) ?RamMatch {
            const match = findBestRestorableMatch(self, prompt_ids, has_tools, vision_key, null, &.{}, quant_config, false, null) orelse return null;
            return .{ .idx = match.idx, .shared = match.shared };
        }

        /// Try to restore a matching entry into `target_cache`. On success, returns
        /// the matched prefix length. On miss, fully resets `target_cache` and
        /// returns 0. Caller should prefill the trailing tokens after this.
        ///
        /// The `target_*` parameters generalize the legacy single-slot path
        /// (`xfm.cache`, `xfm.moe_seq_offset`, `xfm.ssm_entries`) so Phase 2
        /// per-slot caches can reuse the same restore machinery.
        pub fn lookupAndRestore(
            self: *HotPrefixCache,
            target_cache: *KVCache,
            target_moe_seq_offset: *usize,
            target_ssm_entries: ?[]SSMCacheEntry,
            s: mlx.mlx_stream,
            prompt_ids: []const u32,
            has_tools: bool,
            vision_key: u64,
            mtp_target: ?SpecTarget,
        ) !LookupResult {
            return lookupAndRestoreWithMedia(
                self,
                target_cache,
                target_moe_seq_offset,
                target_ssm_entries,
                s,
                prompt_ids,
                has_tools,
                vision_key,
                null,
                &.{},
                mtp_target,
                null,
                false,
            );
        }

        /// The checkout-capable entry point: `slot_id` names the slot that will own the restored buffers.
        pub fn lookupAndRestoreForSlot(
            self: *HotPrefixCache,
            target_cache: *KVCache,
            target_moe_seq_offset: *usize,
            target_ssm_entries: ?[]SSMCacheEntry,
            s: mlx.mlx_stream,
            prompt_ids: []const u32,
            has_tools: bool,
            vision_key: u64,
            media_start: ?usize,
            mtp_target: ?SpecTarget,
            slot_id: usize,
        ) !LookupResult {
            return lookupAndRestoreWithMedia(
                self,
                target_cache,
                target_moe_seq_offset,
                target_ssm_entries,
                s,
                prompt_ids,
                has_tools,
                vision_key,
                media_start,
                &.{},
                mtp_target,
                slot_id,
                false,
            );
        }

        pub fn lookupAndRestoreWithMedia(
            self: *HotPrefixCache,
            target_cache: *KVCache,
            target_moe_seq_offset: *usize,
            target_ssm_entries: ?[]SSMCacheEntry,
            s: mlx.mlx_stream,
            prompt_ids: []const u32,
            has_tools: bool,
            vision_key: u64,
            media_start: ?usize,
            media_chain: []const MediaSpan,
            mtp_target: ?SpecTarget,
            slot_id: ?usize,
            skip: bool,
        ) !LookupResult {
            const rec: Recurrent = if (target_ssm_entries) |e| .{ .ssm = e } else .none;
            return lookupImpl(self, target_cache, target_moe_seq_offset, rec, s, prompt_ids, has_tools, vision_key, media_start, media_chain, mtp_target, slot_id, skip, &.{}, .whole);
        }

        pub fn lookupImpl(
            self: *HotPrefixCache,
            target_cache: *KVCache,
            target_moe_seq_offset: *usize,
            rec: Recurrent,
            caller_stream: mlx.mlx_stream,
            prompt_ids: []const u32,
            has_tools: bool,
            vision_key: u64,
            media_start: ?usize,
            /// The request's media blocks (`MediaSpan`); an entry holding a prefix
            /// of them restores up to the first block it lacks.
            media_chain: []const MediaSpan,
            mtp_target: ?SpecTarget,
            /// Restore by move: non-null opts this request into the checkout (the caller promises
            /// `releaseCheckout` on every path that ends the slot).
            slot_id: ?usize,
            skip: bool,
            /// Entry ids whose buffers another live sibling slot still shares (`shared_view` / pre-append);
            /// up-front checkout declines for any id in this set so donation never loses sole ownership.
            live_shared_ids: []const u64,
            disk_arm: DiskArm,
        ) !LookupResult {
            if (self.pending_restore != null) return error.RestoreBusy;
            const s = self.arrays_on orelse caller_stream;
            self.last_restored_entry_id = 0;
            self.last_restored_snapshot_gen = 0;
            self.last_restored_disk_id = null;
            self.last_restored_held = false;
            self.last_restored_live = false;
            if (rec == .arch) {
                if (arch_vtable.get(rec.arch.tag).prefix.check_lent) |f| try f(rec.arch.ptr).unwrap();
            }
            if (skip) {
                if (rec == .arch) {
                    if (arch_vtable.get(rec.arch.tag).prefix.handover) |f| f(self.toOpaque(), rec.arch.ptr, s);
                }
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                return .{ .matched = 0, .full_match = false };
            }
            // Each disk record carries the media chain its rows were computed under (manifest v10), so
            // these limits hold every candidate to what the ONE rule (`crossKeyBoundary`) allows: the
            // whole prefix under an equal key, up to the first block it lacks when its chain is this
            // request's first k blocks, and otherwise the text before either side's first media row.
            // The rule is load-bearing in BOTH directions — placeholder ids are ordinary vocabulary
            // entries, so tokens can match past a boundary while the rows there are the other side's
            // pixels.
            const media_rule: MediaRule = .{ .vision_key = vision_key, .media_start = media_start, .chain = media_chain };
            const media_limits = media_rule.limits();
            if (rec == .arch and (if (arch_vtable.get(rec.arch.tag).prefix.live_variant) |f| f(rec.arch.ptr) else false)) {
                if (arch_vtable.get(rec.arch.tag).prefix.rollback_live) |f| {
                    if (f(self.toOpaque(), rec.arch.ptr, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, null)) |res| return res;
                }
                if (arch_vtable.get(rec.arch.tag).prefix.handover) |f| f(self.toOpaque(), rec.arch.ptr, s);
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                return .{ .matched = 0, .full_match = false };
            }
            var probe: MatchProbe = .{};
            const match = findBestRestorableMatch(
                self,
                prompt_ids,
                has_tools,
                vision_key,
                media_start,
                media_chain,
                target_cache.config,
                rec.hybrid(),
                &probe,
            );

            if (rec == .arch) {
                if (arch_vtable.get(rec.arch.tag).prefix.rollback_live) |f| {
                    if (f(self.toOpaque(), rec.arch.ptr, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, match)) |res| return res;
                }
            }

            // ── SSD tier: consult when it can beat the RAM match meaningfully
            // (fresh boot, post-eviction). Phase 3 handles hybrid targets too —
            // the tier persists per-position SSM checkpoints beside the KV chunks
            // and restores both.
            if (self.disk) |*d| disk: {
                if (disk_arm == .off) break :disk;
                if (rec == .arch) {
                    const ram_eff: usize = if (match) |m| blk: {
                        const cps = self.entries.items[m.idx].ssm_checkpoints orelse break :blk 0;
                        const cp = highestCoveringCheckpoint(cps, clampLen(m.shared, prompt_ids.len)) orelse break :blk 0;
                        break :blk cp.pos;
                    } else 0;
                    const pv = arch_vtable.get(rec.arch.tag).prefix;
                    const disk_res = if (disk_arm == .stepped and pv.plan_disk_restore != null)
                        pv.plan_disk_restore.?(self.toOpaque(), d.toOpaque(), rec.arch.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits)
                    else
                        pv.restore_disk.?(self.toOpaque(), d.toOpaque(), rec.arch.ptr, target_cache, ram_eff, prompt_ids, has_tools, media_limits, s);
                    if (disk_res) |res| {
                        if (!res.pending) target_moe_seq_offset.* = res.matched;
                        return res;
                    }
                    break :disk;
                }
                const disk_limit: u32 = std.math.lossyCast(u32, prompt_ids.len);
                // A ringed cache restores only at a ring file: the chunks hold its other layers alone.
                if (target_cache.swa_ring_window > 0) {
                    const ram_eff: usize = if (match) |m| blk: {
                        const rr = ringRestore(&self.entries.items[m.idx], m.shared, prompt_ids.len) orelse break :blk 0;
                        break :blk rr.len;
                    } else 0;
                    const rm = d.bestRingMatch(prompt_ids, has_tools, target_cache.config, disk_limit, target_cache.swa_ring_window, media_limits) orelse break :disk;
                    if (@as(usize, rm.at) < ram_eff +| kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) break :disk;
                    const full_match = rm.at == prompt_ids.len;
                    const final_len: u32 = if (full_match and rm.at > 1) rm.at - 1 else rm.at;
                    const sw = io_util.Stopwatch.init(d.io);
                    const refusals = mlx.memoryRefusals();
                    d.restoreIntoRinged(target_cache, rm.idx, rm.pos, final_len, s) catch |err| {
                        log.warn("  [disk-cache] ring restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                        poisonUnreadable(d, rm.idx, err, refusals);
                        target_cache.truncate(0, s) catch {};
                        break :disk;
                    };
                    target_moe_seq_offset.* = final_len;
                    self.last_restored_disk_id = d.entries.items[rm.idx].id;
                    log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (ring@{d})\n", .{ final_len, prompt_ids.len, sw.read() / std.time.ns_per_ms, rm.pos });
                    const disk_mtp = diskRestoreSpec(d, rm.idx, mtp_target, final_len, s);
                    return .{
                        .matched = final_len,
                        .full_match = full_match,
                        .mtp_base = disk_mtp,
                        .disk_restore = .{ .id = d.entries.items[rm.idx].id, .rows = @intCast(final_len) },
                    };
                }
                const dm = d.bestMatch(prompt_ids, has_tools, target_cache.config, media_limits) orelse {
                    // Silent no-entry misses are why a 40 GB disk tier looked
                    // dead in a live post-mortem (2026-09-07): nothing in the
                    // log ever said the tier was consulted and found nothing.
                    if (d.entryCount() > 0)
                        log.debug("  [disk-cache] lookup miss: {d} entries on disk, none share a token prefix under this (tools, quant) key\n", .{d.entryCount()});
                    break :disk;
                };
                const usable: u32 = @min(dm.usable, disk_limit);

                if (rec.ssmEntries()) |ssm_entries| {
                    // Hybrid: compare EFFECTIVE restorable positions — the largest
                    // SSM checkpoint ≤ the match on each tier, not the raw prefix
                    // length (KV alone is useless without matching SSM state).
                    // The disk side ranks entries by that checkpoint too (#312's
                    // RAM lesson: a longer raw match whose checkpoints sit past
                    // the divergence restores nothing — and it must not shadow a
                    // shorter entry with a higher restorable position).
                    const ram_eff: usize = if (match) |m| blk: {
                        const e = &self.entries.items[m.idx];
                        const cps = e.ssm_checkpoints orelse break :blk 0;
                        const cp = highestCoveringCheckpoint(cps, clampLen(m.shared, prompt_ids.len)) orelse break :blk 0;
                        break :blk cp.pos;
                    } else 0;
                    const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, disk_limit, media_limits) orelse break :disk;
                    const disk_cp = hm.cp;
                    if (@as(usize, disk_cp) < ram_eff +| kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) break :disk;
                    const sw = io_util.Stopwatch.init(d.io);
                    const refusals = mlx.memoryRefusals();
                    const restored = d.restoreIntoHybrid(target_cache, ssm_entries, hm.idx, disk_cp, s) catch |err| {
                        log.warn("  [disk-cache] hybrid restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                        poisonUnreadable(d, hm.idx, err, refusals);
                        // A failed restore can leave the cache AND ssm entries
                        // half-rebuilt; reset both before the fall-through.
                        target_cache.truncate(0, s) catch {};
                        resetSsmEntries(ssm_entries);
                        break :disk;
                    };
                    if (self.qsa_history_required and !(entriesHaveQsaHistory(ssm_entries) and qsaRestoreSatisfiesForward(ssm_entries, restored))) {
                        log.warn("  [disk-cache] hybrid restore carries no QSA history — falling back to RAM/cold path\n", .{});
                        target_cache.truncate(0, s) catch {};
                        resetSsmEntries(ssm_entries);
                        break :disk;
                    }
                    // A checkpoint is always ≤ prompt_len−1, so a hybrid restore
                    // never takes the full-match branch (same as the RAM path).
                    target_moe_seq_offset.* = restored;
                    self.last_restored_disk_id = d.entries.items[hm.idx].id;
                    const ms = sw.read() / std.time.ns_per_ms;
                    const lost = @as(usize, hm.usable) -| restored;
                    self.last_restored_held = d.last_point_held;
                    log.info("  [disk-cache] restored {d}/{d} tokens from {s} in {d}ms (ssm@{d}), matched {d}, lost {d}{s}\n", .{
                        restored, prompt_ids.len, if (d.last_point_held) "a held restore point (RAM)" else "SSD", ms, disk_cp, hm.usable, lost, if (lost > 0) ": no-point" else "",
                    });
                    const disk_mtp = diskRestoreSpec(d, hm.idx, mtp_target, restored, s);
                    return .{
                        .matched = restored,
                        .full_match = false,
                        // The spec sidecar of the entry the TRUNK came from: `dm` ranks by raw
                        // length, `hm` by restorable checkpoint, so they routinely differ.
                        .mtp_base = disk_mtp,
                        .slot_owned = true,
                        .disk_restore = .{ .id = d.entries.items[hm.idx].id, .rows = @intCast(restored) },
                    };
                }

                const ram_len: usize = if (match) |m| m.shared else 0;
                // Plain disk advantage threshold (`PrefixSoundness.advantage`).
                if (@as(usize, usable) < ram_len +| kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) break :disk;
                // `usable` is `dm.usable` clamped to the entry's kv_len (see
                // DiskTier.bestMatch) and to the request's media boundary, so it
                // IS the restorable length — restore
                // only the chunks covering it. Loading the whole entry
                // (restoreInto) would read a long stored prefix in full to serve a
                // short shared prefix, making a diverged-prefix "hit" slower than a
                // cold miss.
                const effective: usize = usable;
                const full_match = effective == prompt_ids.len;
                const final_len: usize = if (full_match and effective > 1) effective - 1 else effective;
                const sw = io_util.Stopwatch.init(d.io);
                const refusals = mlx.memoryRefusals();
                d.restorePrefixInto(target_cache, dm.idx, @intCast(final_len), s) catch |err| {
                    log.warn("  [disk-cache] restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    poisonUnreadable(d, dm.idx, err, refusals);
                    // A failed restore can leave a half-rebuilt cache; reset it.
                    target_cache.truncate(0, s) catch {};
                    break :disk;
                };
                target_moe_seq_offset.* = final_len;
                self.last_restored_disk_id = d.entries.items[dm.idx].id;
                const ms = sw.read() / std.time.ns_per_ms;
                log.info("  [disk-cache] restored {d}/{d} tokens from SSD ({d} chunks) in {d}ms\n", .{ final_len, prompt_ids.len, d.chunks_loaded_last, ms });
                const disk_mtp = diskRestoreSpec(d, dm.idx, mtp_target, final_len, s);
                return .{
                    .matched = final_len,
                    .full_match = full_match,
                    .mtp_base = disk_mtp,
                    .slot_owned = true,
                    .disk_restore = .{ .id = d.entries.items[dm.idx].id, .rows = @intCast(final_len) },
                };
            }

            if (match == null) {
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                // The filter dropped every candidate. This arm used to be silent,
                // so a 393k-token prompt that the cache almost had cold-prefilled
                // for 560 s with no `[hot-cache]` line at all. Same phrasing as
                // the one-entry miss below — one string to grep for.
                switch (missKind(probe.candidates, probe.best_raw)) {
                    .cold => {},
                    .no_checkpoint => log.info(
                        "  [hot-cache] hybrid miss (no checkpoint ≤ {d} of {d} in {d} entries); cold prefill\n",
                        .{ probe.best_raw, prompt_ids.len, probe.candidates },
                    ),
                }
                return .{ .matched = 0, .full_match = false };
            }
            const m = match.?;
            const e = &self.entries.items[m.idx];
            // Decline a restore that is a lien (`restoreWouldPinEntry`), before the bump and before
            // `last_restored_entry_id`; weighed on the DELIVERABLE share (a hybrid is clamped to its
            // highest QSA-covering checkpoint at or below the post-clamp match, and a ringed entry to
            // `ringRestore`). SSD-first only.
            const restore_cap: usize = if (rec.hybrid()) clampLen(m.shared, prompt_ids.len) else m.shared;
            const deliverable = entryDeliverableShare(e, rec.hybrid(), m.shared, prompt_ids.len);
            if (self.ssd_first and restoreWouldPinEntry(e.kv_bytes, self.restore_pin_min_bytes, e.tokens.len, deliverable)) {
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                log.info("  [hot-cache] declined a {d}-token restore ({d} deliverable) from a {d}-token entry ({d} MB): the share is a lien on the whole entry; cold prefill\n", .{
                    m.shared,
                    deliverable,
                    e.tokens.len,
                    e.kv_bytes / (1024 * 1024),
                });
                return .{ .matched = 0, .full_match = false };
            }
            // A full reuse re-forwards the last token; a one-token prompt has nothing before it.
            if (prompt_ids.len == 1) {
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                return .{ .matched = 0, .full_match = false };
            }
            if (e.ssm_checkpoints) |cps| {
                if (highestCoveringCheckpoint(cps, restore_cap) == null and highestCheckpointAtOrBelow(cps, restore_cap) != null) {
                    // Record the broken entry's identity so `dropQsaGapEntry` can locate and evict it before cold retry.
                    self.last_restored_entry_id = e.id;
                    self.last_restored_snapshot_gen = e.snapshot_gen;
                    target_cache.truncate(0, s) catch {};
                    resetRecurrent(rec);
                    target_moe_seq_offset.* = 0;
                    return error.QsaHistoryGap;
                }
            }
            const used_before_restore = e.last_used;
            e.last_used = types.bumpCounter(&self.counter);
            // Identity of the entry this request runs on: evicting it frees nothing (shared buffers).
            self.last_restored_entry_id = e.id;
            self.last_restored_snapshot_gen = e.snapshot_gen;
            self.last_restored_shared = m.shared;

            // The sole caller reads an error as "no match" and cold-prefills the whole prompt, so a
            // failed restore must hand back an EMPTY cache, never a half-bound one.
            errdefer {
                target_cache.truncate(0, s) catch {};
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                self.last_restored_entry_id = 0;
                self.last_restored_snapshot_gen = 0;
                e.last_used = used_before_restore;
            }
            try target_cache.restore(&e.snapshot);

            // Hybrid path: if the entry carries SSM checkpoints, restore the SSM
            // state at the largest stride-aligned position ≤ m.shared and clamp
            // the effective matched length to that position. KV is positionally
            // trimmable; SSM is only restorable at the snapshotted positions.
            // The two MUST stay in sync, so we rewind KV further too.
            var dump = restore_dump.RestoreDumpMeta{ .kind = "restore", .pos = 0 };
            var effective_matched: usize = restore_cap;
            if (rec == .arch) {
                effective_matched = try arch_vtable.get(rec.arch.tag).prefix.restore_entry.?(self.toOpaque(), rec.arch.ptr, e.toOpaque(), restore_cap, prompt_ids).unwrap();
                if (effective_matched == 0) resetRecurrent(rec);
            } else if (rec.ssmEntries()) |entries| {
                if (e.ssm_checkpoints) |cps| {
                    if (highestCoveringCheckpoint(cps, restore_cap)) |cp| {
                        try restoreSsmCheckpoint(entries, cp, s);
                        effective_matched = cp.pos;
                        const bank = qsaHistorySource(cps, cp);
                        if (bank) |src| {
                            try applyQsaHistoryAt(entries, src, cp.pos, s, false);
                        }
                        const ring_rows: c_int = blk: {
                            for (entries) |*ent| {
                                if (ent.aux_state.ctx == null) continue;
                                const sh = mlx.getShape(ent.aux_state);
                                if (sh.len >= 2) break :blk sh[1];
                            }
                            break :blk 0;
                        };
                        dump.cp = cp.pos;
                        dump.bank_from = if (bank) |b| b.pos else cp.pos;
                        dump.source = if (bank == null) "own" else "donor";
                        dump.entry_idx = m.idx + 1;
                        dump.entry_count = self.entries.items.len;
                        log.debug("  [hot-cache] restore pos={d} cp={d} bank_from=cp@{d} ring_rows={d} source={s}\n", .{
                            effective_matched,
                            dump.cp,
                            dump.bank_from,
                            ring_rows,
                            dump.source,
                        });
                        if (self.qsa_history_required and !(entriesHaveQsaHistory(entries) and qsaRestoreSatisfiesForward(entries, effective_matched))) {
                            resetSsmEntries(entries);
                            effective_matched = 0;
                        }
                    } else {
                        // No checkpoint at or before this prefix length — reset
                        // SSM and treat the match as zero-effective (we have to
                        // cold-prefill anyway because SSM state would be wrong).
                        resetSsmEntries(entries);
                        effective_matched = 0;
                    }
                } else {
                    // Hybrid model without checkpoints (e.g., committed pre-Phase-1).
                    // Reset and treat as cold prefill — we can't safely reuse.
                    resetSsmEntries(entries);
                    effective_matched = 0;
                }
            } else if (ringRestore(e, restore_cap, prompt_ids.len)) |rr| {
                if (rr.cp) |cp| {
                    try target_cache.restoreRing(cp);
                    effective_matched = rr.len;
                    log.info("  [hot-cache] ring checkpoint @{d} serves the match of {d} (the entry's ring ends at {d})\n", .{ cp.step, m.shared, e.snapshot.step });
                }
            }
            target_moe_seq_offset.* = effective_matched;

            // Miss path (hybrid without a usable checkpoint, and the QSA-history
            // decline that funnels into it): also reset KV.
            if (effective_matched == 0) {
                try target_cache.truncate(0, s);
                // A 0-token outcome is not a restore: the marker was set above the restore (the hybrid
                // clamp needs the entry live) and would otherwise shield a fully reclaimable entry from
                // the admission pass. Promoted, the entry would make a usable one the next eviction victim.
                self.last_restored_entry_id = 0;
                self.last_restored_snapshot_gen = 0;
                e.last_used = used_before_restore;
                log.info("  [hot-cache] hybrid miss (no checkpoint ≤ {d} of {d}); cold prefill\n", .{ m.shared, prompt_ids.len });
                return .{ .matched = 0, .full_match = false };
            }

            const full_match = effective_matched == prompt_ids.len;
            const final_len: usize = if (full_match and effective_matched > 1) effective_matched - 1 else effective_matched;

            // ALWAYS clamp the restored cache to the matched length. The old guard
            // (`final_len < e.tokens.len`) skipped this on a WHOLE-entry match — but a
            // snapshot can be committed with a KV buffer LONGER than its logical token
            // count: PLD/speculative decode leaves stale draft positions in the buffer
            // past the committed step, and `commit` snapshots them. Restoring that
            // (then skipping the truncate) left `cache.offset` AHEAD of the matched
            // length that generation tracks (`moe_seq_offset`) — a silent drift that
            // corrupts RoPE positions and CRASHES the sliding-window prefill mask
            // (`broadcast_shapes` mask-vs-KV mismatch). truncate is a no-op when the buffer is
            // already `final_len`, so unconditional clamping is safe and restores the
            // invariant cache.offset == matched. The stale KV tail has no matching
            // token id, so the match can never reach into it — discarding it is correct.
            const had_trunc_err = mlx.errorPending();
            target_cache.truncate(final_len, s) catch |err| {
                mlx.dropLatchedErrorUnless(had_trunc_err);
                // A ringed sliding layer holds a window, not a prefix: a clamp below
                // the rows it kept cannot be served, so this match is not restorable
                // and the request cold-prefills.
                log.warn("  [hot-cache] clamp to {d} declined: {s}; cold prefill\n", .{ final_len, @errorName(err) });
                try target_cache.truncate(0, s);
                resetRecurrent(rec);
                target_moe_seq_offset.* = 0;
                self.last_restored_entry_id = 0;
                self.last_restored_snapshot_gen = 0;
                // Nothing was restored: promoted, this entry made a usable one the next eviction victim.
                e.last_used = used_before_restore;
                return .{ .matched = 0, .full_match = false };
            };

            const full_reuse = full_match and effective_matched > 1;
            const matched = if (full_reuse) effective_matched - 1 else effective_matched;
            evict.recordHit(self, m.idx);
            if (full_reuse) {
                target_moe_seq_offset.* = matched;
                log.info("  [hot-cache] full reuse {d}/{d}, re-forwarding last token\n", .{ matched, prompt_ids.len });
            } else {
                log.info("  [hot-cache] reused {d}/{d} tokens (matched {d}; entry {d}/{d}; lost {d}{s}{s})\n", .{
                    effective_matched,                              prompt_ids.len,                             m.shared, m.idx + 1, self.entries.items.len, m.shared -| effective_matched,
                    if (m.shared > effective_matched) ": " else "", lostReason(e, m.shared, effective_matched),
                });
            }
            var res: LookupResult = .{
                .matched = matched,
                .full_match = full_match,
                .mtp_base = restoreMtp(e, mtp_target, matched, s),
                .entry_id = e.id,
                .whole_entry = m.shared == e.tokens.len,
            };
            res.checked_out = evict.checkoutIfEligible(self, m.idx, m.shared, slot_id, live_shared_ids);
            dump.pos = res.matched;
            dump.mtp_base = res.mtp_base;
            dump.entry_idx = m.idx + 1;
            dump.entry_count = self.entries.items.len;
            _ = restore_dump.dumpRestoreIfEnabled(target_cache, rec.ssmEntries(), s, dump);
            return res;
        }

        /// Prompt tokens the entries retained in RAM hold, never one a live slot has checked out (that slot's own
        /// reservation already holds it). What a model's `max_kv_tokens` pool counts beside its live slots; the SSD
        /// tier's records hold nothing in RAM and are not counted.
        pub fn retainedTokens(self: *const HotPrefixCache) u64 {
            var tokens: u64 = 0;
            for (self.entries.items) |e| {
                if (e.checkout != null) continue;
                tokens +|= e.tokens.len;
            }
            return tokens;
        }

        pub fn restoreEntry(self: *const HotPrefixCache, prompt: []const u32, key: RestoreKey) RestoreMatch {
            if (prompt.len <= 1) return .{};
            const m = findBestRestorableMatch(
                self,
                prompt,
                key.has_tools,
                key.vision_key,
                key.media_start,
                key.media_chain,
                key.quant_config,
                key.require_ssm_checkpoint,
                null,
            ) orelse return .{};
            const e = &self.entries.items[m.idx];
            if (m.shared != e.tokens.len) return .{};
            // Parity with `lookupImpl`: an SSD-first entry whose deliverable share is a lien is declined at lookup.
            const cap = clampLen(m.shared, prompt.len);
            if (entryDeclinedByLien(self, e, key.require_ssm_checkpoint, m.shared, prompt.len)) return .{};
            if (key.require_ssm_checkpoint) {
                const cps = e.ssm_checkpoints orelse return .{};
                if (highestCoveringCheckpoint(cps, cap) == null) return .{};
            } else if (ringRestore(e, m.shared, prompt.len) == null) {
                return .{};
            }
            return .{ .id = e.id, .tokens = e.tokens.len };
        }

        /// Bytes an eviction pass can prove it will get back: the residency minus the largest
        /// single entry (a restore pins at most one, and the guard cannot know which).
        pub fn reclaimableBytes(self: *const HotPrefixCache) u64 {
            var largest: u64 = 0;
            // A checked-out entry is neither restorable nor evictable; it comes off the base.
            var checked_out: u64 = 0;
            for (self.entries.items) |*e| {
                if (e.checkout != null) {
                    checked_out += e.kv_bytes;
                    continue;
                }
                largest = @max(largest, e.kv_bytes);
            }
            return self.current_kv_bytes -| checked_out -| largest;
        }

        /// Snapshot the resident entries for publication. Caller owns the slice.
        pub fn digestsAlloc(self: *const HotPrefixCache, allocator: std.mem.Allocator) ![]EntryDigest {
            var out = std.ArrayList(EntryDigest).empty;
            errdefer out.deinit(allocator);
            for (self.entries.items) |*e| {
                if (e.checkout != null) continue;
                const fp = prefixFingerprint(e.tokens) orelse continue;
                try out.append(allocator, .{
                    .fingerprint = fp,
                    .len = @intCast(@min(e.tokens.len, std.math.maxInt(u32))),
                    .kv_bytes = e.kv_bytes,
                });
            }
            return out.toOwnedSlice(allocator);
        }

        /// `reclaimableBytes` with the prompt in hand: only an entry this prompt could restore from
        /// is unevictable. Conservative on both counts (key filters not applied, the LARGEST match
        /// withheld), so never larger than the truth and never smaller than `reclaimableBytes()`.
        pub fn reclaimableBytesFor(self: *const HotPrefixCache, prompt_tokens: []const u32) u64 {
            var pinned: u64 = 0;
            var checked_out: u64 = 0;
            for (self.entries.items) |*e| {
                if (e.checkout != null) {
                    checked_out += e.kv_bytes;
                    continue;
                }
                const shared = prefix_policy.commonPrefixLen(e.tokens, prompt_tokens, @min(e.tokens.len, prompt_tokens.len));
                if (shared < MIN_CANCELLED_COMMIT_TOKENS) continue;
                pinned = @max(pinned, e.kv_bytes);
            }
            return self.current_kv_bytes -| checked_out -| pinned;
        }

        /// A stamp of the token records `respelledPromptWithMedia` reads: it moves when one is added, extended
        /// (including post-media tails), replaced, rewritten in place, dropped, or flips eligibility (`checkout`,
        /// `poisoned`, `ready`, `has_tools`, `quant`, media boundary). Disk entries use their cached `tokensHash()`
        /// to avoid scanning SSD token arrays under `queue_mu`.
        pub fn recordsStamp(self: *const HotPrefixCache) u64 {
            var h = std.hash.Wyhash.init(0);
            const add = struct {
                fn run(
                    w: *std.hash.Wyhash,
                    tokens: []const u32,
                    tokens_hash: ?u64,
                    eligible: bool,
                    has_tools: bool,
                    quant: kv_quant.KVQuantConfig,
                    vision_key: u64,
                    media_start: ?usize,
                    id: u64,
                    gen: u64,
                ) void {
                    const flags: u8 = (@as(u8, @intFromBool(eligible)) << 0) |
                        (@as(u8, @intFromBool(media_start != null)) << 2);
                    _ = has_tools;
                    w.update(&.{flags});
                    const q_scheme = @backingInt(quant.scheme);
                    w.update(std.mem.asBytes(&q_scheme));
                    w.update(std.mem.asBytes(&quant.bits));
                    w.update(std.mem.asBytes(&quant.group_size));
                    w.update(std.mem.asBytes(&vision_key));
                    const ms: usize = media_start orelse 0;
                    w.update(std.mem.asBytes(&ms));
                    w.update(std.mem.asBytes(&id));
                    w.update(std.mem.asBytes(&gen));
                    w.update(std.mem.asBytes(&tokens.len));
                    if (tokens_hash) |th| {
                        w.update(std.mem.asBytes(&th));
                    } else {
                        w.update(std.mem.sliceAsBytes(tokens));
                    }
                }
            }.run;
            for (self.entries.items) |*e| add(&h, e.tokens, if (e.tokens_hash != 0) e.tokens_hash else null, e.checkout == null, e.has_tools, e.quant_config, e.vision_key, e.media_start, e.id, e.snapshot_gen);
            if (self.pending_disk) |*p| add(&h, p.tokens, if (p.tokens_hash != 0) p.tokens_hash else null, true, p.has_tools, p.snapshot.config, p.media.key, if (p.media.start) |m| @as(usize, m) else null, 0, 0);
            if (self.disk) |*d| for (d.entries.items) |*e| add(&h, e.tokens, e.tokensHash(), !e.poisoned, e.has_tools, e.quant, e.vision_key, if (e.media_start) |m| @as(usize, m) else null, e.id, 0);
            var i: usize = 0;
            while (liveRecordOf(&self.arch, i)) |r| : (i += 1) {
                add(&h, r.tokens, liveTokensHash(&self.arch, i), r.ready, r.has_tools, r.quant, r.vision_key, r.media_start, 0, 0);
            }
            return h.final();
        }

        fn liveTokensHash(cs: *const arch_handles.PrefixCacheState, idx: usize) ?u64 {
            var at = idx;
            const sinfo = @typeInfo(arch_handles.PrefixCacheState).@"struct";
            inline for (sinfo.field_names, sinfo.field_types) |fname, FType| {
                if (comptime FType != void and @typeInfo(FType) == .@"struct" and @hasField(FType, "recs")) {
                    const recs = &@field(cs, fname).recs;
                    if (at < recs.len) {
                        const Rec = @TypeOf(recs[0]);
                        if (comptime @typeInfo(Rec) == .@"struct" and @hasField(Rec, "tokens_hash")) {
                            const th = recs[at].tokens_hash;
                            return if (th != 0) th else null;
                        }
                        return null;
                    }
                    at -= recs.len;
                }
            }
            return null;
        }

        /// Media-chain-aware prompt respelling (`prefix_policy.respellMatchSegmented`) over every token record
        /// the cache keeps under `has_tools` and `quant`: non-checked-out RAM entries, pending SSD commit, SSD
        /// entries, and ready arch live records. Returns null when no record reaches further by bytes than one
        /// does token-for-token. Caller owns `tokens` and `media_chain` (when non-null).
        pub fn respelledPromptWithMedia(
            self: *const HotPrefixCache,
            a: std.mem.Allocator,
            prompt: []const u32,
            has_tools: bool,
            quant: kv_quant.KVQuantConfig,
            media: MediaRule,
            sp: prefix_policy.Speller,
        ) !?RespelledPrompt {
            if (prompt.len == 0) return null;
            const Best = struct {
                m: prefix_policy.RespelledSegmented = .{},
                record: []const u32 = &.{},
            };
            var best: Best = .{};
            var scratch: prefix_policy.RespellScratch = .{};
            defer scratch.deinit(a);

            const consider = struct {
                fn run(
                    b: *Best,
                    sc: *prefix_policy.RespellScratch,
                    al: std.mem.Allocator,
                    p: []const u32,
                    rule: MediaRule,
                    record: []const u32,
                    r_vkey: u64,
                    r_ms: ?usize,
                    s: prefix_policy.Speller,
                ) !bool {
                    const caps = respellCaps(p.len, rule, record.len, r_vkey, r_ms);
                    if (caps.p_cap == 0 or caps.r_cap == 0) return false;
                    // Prune only on `p_cap`: never skip on `r_cap < b.m.prompt` because a shorter record in
                    // tokens can match more prompt tokens under BPE splits.
                    if (caps.p_cap < b.m.prompt or (caps.p_cap == b.m.prompt and !b.m.changed)) return false;

                    // A record the speller cannot read (an id with no text) is no record to follow; the others still are.
                    const m = prefix_policy.respellMatchSegmented(al, p, caps.p_cap, record, caps.r_cap, rule.chain, s, sc) catch |e| switch (e) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return false,
                    };
                    // The furthest reach wins; of two that reach as far, the one that needs no respelling.
                    if (m.prompt > b.m.prompt or (m.prompt == b.m.prompt and b.m.changed and !m.changed)) {
                        try sc.commitBest(al, m.matched_spans);
                        b.* = .{ .m = m, .record = record };
                        if (m.prompt == p.len and !m.changed) return true;
                    }
                    return false;
                }
            }.run;

            _ = has_tools;
            for (self.entries.items) |*e| {
                if (e.checkout == null and std.meta.eql(e.quant_config, quant)) {
                    if (try consider(&best, &scratch, a, prompt, media, e.tokens, e.vision_key, e.media_start, sp)) return null;
                }
            }
            if (self.pending_disk) |*p| {
                if (std.meta.eql(p.snapshot.config, quant)) {
                    if (try consider(&best, &scratch, a, prompt, media, p.tokens, p.media.key, if (p.media.start) |m| @as(usize, m) else null, sp)) return null;
                }
            }
            if (self.disk) |*d| for (d.entries.items) |*e| {
                if (!e.poisoned and std.meta.eql(e.quant, quant)) {
                    if (try consider(&best, &scratch, a, prompt, media, e.tokens, e.vision_key, if (e.media_start) |m| @as(usize, m) else null, sp)) return null;
                }
            };
            var i: usize = 0;
            while (liveRecordOf(&self.arch, i)) |r| : (i += 1) {
                if (r.ready and std.meta.eql(r.quant, quant)) {
                    if (try consider(&best, &scratch, a, prompt, media, r.tokens, r.vision_key, r.media_start, sp)) return null;
                }
            }
            if (!best.m.changed) return null;
            const spliced = try prefix_policy.respelledWithSpans(
                a,
                prompt,
                best.record,
                best.m,
                media.chain,
                scratch.bestStarts(best.m.matched_spans),
            );
            const next_media_start: ?usize = if (media.media_start) |old_ms| blk: {
                if (spliced.spans.len > 0 and old_ms >= media.chain[0].start) {
                    break :blk spliced.spans[0].start + (old_ms - media.chain[0].start);
                }
                break :blk old_ms - best.m.prompt + best.m.record;
            } else null;
            return .{
                .tokens = spliced.tokens,
                .media_chain = if (spliced.spans.len > 0) spliced.spans else null,
                .media_start = next_media_start,
            };
        }

        /// Text-only wrapper over `respelledPromptWithMedia`. Caller owns the returned slice.
        pub fn respelledPrompt(self: *const HotPrefixCache, a: std.mem.Allocator, prompt: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, sp: prefix_policy.Speller) !?[]u32 {
            const res = (try respelledPromptWithMedia(self, a, prompt, has_tools, quant, .{}, sp)) orelse return null;
            std.debug.assert(res.media_chain == null);
            return res.tokens;
        }
    };
}
