//! Hot prefix cache commits, SSD tier flush/spill/write-through, and checkpoint/ring donor inheritance.
//!
//! Strictly acyclic leaf (Rank 3): depends only on `prefix_cache_types.zig`, `prefix_cache_evict.zig`,
//! and `kv_disk_cache.zig`. Never imports `prefix_cache.zig`, `prefix_cache_index.zig`, or `prefix_cache_admin.zig`.

const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const disk_format = @import("disk_format.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const prefix_arch = @import("arch/prefix_vtable.zig");
const prefix_policy = @import("prefix_policy.zig");
const runtime_cells = @import("runtime_cells.zig");
const types = @import("prefix_cache_types.zig");
const prefix_cache_evict = @import("prefix_cache_evict.zig");
const expectError = @import("test_expect.zig").expectError;

const trunk_mod = struct {
    pub const KVCacheEntry = kv_cache.KVCacheEntry;
    pub const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
    pub const ThinPolicy = ssm_cache.ThinPolicy;
    pub const shareSsmCheckpoint = ssm_cache.shareSsmCheckpoint;
    pub const ssmCheckpointDropIndex = ssm_cache.ssmCheckpointDropIndex;
};
const KVCache = kv_cache.KVCache;
const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const SSMCheckpoint = ssm_cache.SSMCheckpoint;
const ssmCheckpointBytes = ssm_cache.ssmCheckpointBytes;
const checkpointHasQsaPooled = prefix_arch.aux.checkpointHasQsaPooled;
const checkpointListHasQsaPooled = prefix_arch.aux.checkpointListHasQsaPooled;
const sliceQsaHistoryOntoCheckpoint = prefix_arch.aux.sliceQsaHistoryOntoCheckpoint;
const keepOnlyLatestQsaHistory = prefix_arch.aux.keepOnlyLatestQsaHistory;

const Entry = types.Entry;
const RamMatch = types.RamMatch;
const MediaSpan = types.MediaSpan;
const MediaRule = types.MediaRule;
const MediaStamp = types.MediaStamp;
const TrimDecline = types.TrimDecline;
const CommitStatus = types.CommitStatus;
const SlotRingCps = types.SlotRingCps;
const PendingDiskFlush = types.PendingDiskFlush;
const SpecSnap = types.SpecSnap;
const SpecCommit = types.SpecCommit;
const diskTextLen = types.diskTextLen;
const mediaShareLimit = types.mediaShareLimit;
const RING_RESTORE_MIN_TOKENS = types.RING_RESTORE_MIN_TOKENS;
const RING_CHECKPOINT_MAX = types.RING_CHECKPOINT_MAX;
const RING_CHECKPOINT_RAM_KEEP = types.RING_CHECKPOINT_RAM_KEEP;
const SLOT_RING_CHECKPOINTS = types.SLOT_RING_CHECKPOINTS;
const CHECKPOINT_HOT_KEPT = types.CHECKPOINT_HOT_KEPT;

const snapshotBytes = types.snapshotBytes;
const snapshotRowBytes = prefix_cache_evict.snapshotRowBytes;
const specSnapBytes = prefix_cache_evict.specSnapBytes;
const ringedBytes = prefix_cache_evict.ringedBytes;
const ringTrimLen = prefix_cache_evict.ringTrimLen;
const logTrimInputs = prefix_cache_evict.logTrimInputs;
const truncateCheckpointsCap = prefix_cache_evict.truncateCheckpointsCap;
const endCheckout = prefix_cache_evict.endCheckout;

pub const ringStepOf = types.ringStepOf;
pub const thinRingCps = types.thinRingCps;
pub const freeRingCps = types.freeRingCps;
pub const ringCpsBytes = types.ringCpsBytes;

/// A ringed snapshot's restore points for the disk tier; null for a cache that does not ring.
pub fn ringCommitOf(snap: *const KVCacheSnapshot, cps: ?[]const KVCacheSnapshot) ?kv_disk_cache.RingCommit {
    if (snap.swa_ring_window == 0) return null;
    return .{ .window = snap.swa_ring_window, .cps = cps orelse &.{} };
}

pub const EntrySpecs = struct {
    mtp: ?kv_disk_cache.SpecCommit = null,
};

/// The disk-tier spec payloads for one RAM entry; the flush and the idle spill must not drift.
pub fn entrySpecCommits(e: *Entry) EntrySpecs {
    return .{
        .mtp = if (e.mtp) |*mm| .{
            .entries = mm.snapshot.entries,
            .step = mm.snapshot.step,
            .config = mm.snapshot.config,
            .base_pos = mm.base_pos,
            .head_aux = if (mm.head_aux) |*a| a else null,
            .head_pos_base = mm.head_pos_base,
            .head_marks = mm.head_marks.slice(),
        } else null,
    };
}

/// Why pass 1 could not leave a durable copy of `e` (for the log).
pub fn unpersistableReason(d: *kv_disk_cache.DiskTier, e: *const Entry) []const u8 {
    if (d.store_declined) return "store declined: volume is short";
    if (e.tokens.len < @as(usize, kv_disk_cache.MIN_PERSIST_TOKENS)) return "under the persist floor";
    const target = kv_disk_cache.persistTargetLen(e.snapshot.entries, e.snapshot.step, e.tokens.len);
    for (e.snapshot.entries) |*le| {
        if (le.initialized and le.offset < target) return "layer offset short of the range";
    }
    return "partial copy";
}

/// The pending flush's checkpoints: `inherited` and `own` in one ascending list, `own`'s kept at
/// a tie. Unthinned: the SSD tier thins its own set. Consumes both on every path.
pub fn mergeDiskCheckpoints(allocator: std.mem.Allocator, inherited: []SSMCheckpoint, own_opt: ?[]SSMCheckpoint) ![]SSMCheckpoint {
    const own = own_opt orelse return inherited;
    defer {
        allocator.free(inherited);
        allocator.free(own);
    }
    var out = std.ArrayList(SSMCheckpoint).empty;
    var i: usize = 0;
    var j: usize = 0;
    errdefer {
        for (out.items) |*c| c.deinit(allocator);
        out.deinit(allocator);
        for (inherited[i..]) |*c| c.deinit(allocator);
        for (own[j..]) |*c| c.deinit(allocator);
    }
    while (i < inherited.len or j < own.len) {
        while (i + 1 < inherited.len and inherited[i + 1].pos == inherited[i].pos) {
            inherited[i].deinit(allocator);
            i += 1;
        }
        while (j + 1 < own.len and own[j + 1].pos == own[j].pos) {
            own[j].deinit(allocator);
            j += 1;
        }
        const next = if (j == own.len or (i < inherited.len and inherited[i].pos < own[j].pos)) blk: {
            const c = inherited[i];
            i += 1;
            break :blk c;
        } else blk: {
            if (i < inherited.len and inherited[i].pos == own[j].pos) {
                inherited[i].deinit(allocator);
                i += 1;
            }
            const c = own[j];
            j += 1;
            break :blk c;
        };
        if (out.items.len > 0 and out.items[out.items.len - 1].pos == next.pos) {
            out.items[out.items.len - 1].deinit(allocator);
            out.items[out.items.len - 1] = next;
        } else {
            out.append(allocator, next) catch |err| {
                var dropped = next;
                dropped.deinit(allocator);
                return err;
            };
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Tokens a key-compatible entry provably shares with `tokens`; null = another key.
pub fn donorShared(
    e: *const Entry,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
) ?usize {
    _ = has_tools;
    if (!std.meta.eql(e.quant_config, quant_config)) return null;
    const limit = mediaShareLimit(e.vision_key, e.media_start, vision_key, media_start, media_chain) orelse return null;
    const max_shared = @min(@min(e.tokens.len, tokens.len), limit);
    return prefix_policy.commonPrefixLen(e.tokens, tokens, max_shared);
}

pub const RingDonor = struct { idx: usize, limit: usize };

/// Refcount-share `src`'s ring checkpoints with `step <= limit` into an ascending slice the
/// caller owns, thinned to `RING_CHECKPOINT_MAX` and to `budget` (null = unbounded). Null
/// when none qualifies. Billed again per entry, as `cloneCheckpointsUpTo` explains.
pub fn shareRingCpsUpTo(allocator: std.mem.Allocator, src: []const KVCacheSnapshot, limit: usize, budget: ?u64) !?[]KVCacheSnapshot {
    var n: usize = 0;
    for (src) |*cp| n += @intFromBool(cp.step <= limit);
    if (n == 0) return null;
    const out = try allocator.alloc(KVCacheSnapshot, n);
    var total: u64 = 0;
    {
        var filled: usize = 0;
        errdefer {
            for (out[0..filled]) |*c| c.deinit();
            allocator.free(out);
        }
        for (src) |*cp| {
            if (cp.step > limit) continue;
            out[filled] = try cp.share();
            total += snapshotBytes(cp);
            filled += 1;
        }
    }
    return thinRingCps(allocator, out, RING_CHECKPOINT_MAX, if (budget) |b| total -| b else 0);
}

/// One ascending list from two owned ones (a tie keeps `new`'s), thinned to
/// `RING_CHECKPOINT_MAX` (`thinRingCps`). Consumes both on every path.
pub fn mergeRingCps(allocator: std.mem.Allocator, old: ?[]KVCacheSnapshot, new: ?[]KVCacheSnapshot) !?[]KVCacheSnapshot {
    var none = [_]KVCacheSnapshot{};
    const a: []KVCacheSnapshot = old orelse &none;
    const b: []KVCacheSnapshot = new orelse &none;
    defer {
        if (old) |o| allocator.free(o);
        if (new) |n| allocator.free(n);
    }
    if (a.len == 0 and b.len == 0) return null;
    var out = std.ArrayList(KVCacheSnapshot).empty;
    var i: usize = 0;
    var j: usize = 0;
    errdefer {
        for (out.items) |*c| c.deinit();
        out.deinit(allocator);
        for (a[i..]) |*c| c.deinit();
        for (b[j..]) |*c| c.deinit();
    }
    while (i < a.len or j < b.len) {
        while (i + 1 < a.len and a[i + 1].step == a[i].step) {
            a[i].deinit();
            i += 1;
        }
        while (j + 1 < b.len and b[j + 1].step == b[j].step) {
            b[j].deinit();
            j += 1;
        }
        const next = if (j == b.len or (i < a.len and a[i].step < b[j].step)) blk: {
            const c = a[i];
            i += 1;
            break :blk c;
        } else blk: {
            if (i < a.len and a[i].step == b[j].step) {
                a[i].deinit();
                i += 1;
            }
            const c = b[j];
            j += 1;
            break :blk c;
        };
        if (out.items.len > 0 and out.items[out.items.len - 1].step == next.step) {
            out.items[out.items.len - 1].deinit();
            out.items[out.items.len - 1] = next;
        } else {
            out.append(allocator, next) catch |err| {
                var dropped = next;
                dropped.deinit();
                return err;
            };
        }
    }
    const merged = try out.toOwnedSlice(allocator);
    return thinRingCps(allocator, merged, RING_CHECKPOINT_MAX, 0);
}

/// The slot's own checkpoints as an ascending owned list (a tie keeps the later one, so the
/// prompt end beats the fork); best effort, like their capture.
pub fn ownRingCps(allocator: std.mem.Allocator, cps: SlotRingCps) ?[]KVCacheSnapshot {
    var all: [SLOT_RING_CHECKPOINTS]KVCacheSnapshot = undefined;
    var n: usize = 0;
    if (cps.fork) |f| {
        all[n] = f;
        n += 1;
    }
    const n_marks = @min(cps.n_marks, cps.marks.len);
    for (cps.marks[0..n_marks]) |m| {
        all[n] = m;
        n += 1;
    }
    if (cps.prompt_end) |e| {
        all[n] = e;
        n += 1;
    }
    if (n == 0) return null;
    std.sort.insertion(KVCacheSnapshot, all[0..n], {}, struct {
        fn lt(_: void, x: KVCacheSnapshot, y: KVCacheSnapshot) bool {
            return x.step < y.step;
        }
    }.lt);
    var kept: usize = 0;
    for (all[0..n]) |cp| {
        if (kept > 0 and all[kept - 1].step == cp.step) {
            all[kept - 1].deinit();
            all[kept - 1] = cp;
        } else {
            all[kept] = cp;
            kept += 1;
        }
    }
    return allocator.dupe(KVCacheSnapshot, all[0..kept]) catch {
        for (all[0..kept]) |*c| c.deinit();
        return null;
    };
}

/// The checkpoints at or below `limit`, as an owned list; consumes `cps`.
pub fn ringCpsUpTo(allocator: std.mem.Allocator, cps: []KVCacheSnapshot, limit: usize) ?[]KVCacheSnapshot {
    var kept: usize = 0;
    while (kept < cps.len and cps[kept].step <= limit) kept += 1;
    if (kept == cps.len) return cps;
    for (cps[kept..]) |*c| c.deinit();
    defer allocator.free(cps);
    if (kept == 0) return null;
    return allocator.dupe(KVCacheSnapshot, cps[0..kept]) catch {
        for (cps[0..kept]) |*c| c.deinit();
        return null;
    };
}

/// `cloneCheckpointsUpTo`, plus the pooled indexer bank: it lives on the newest checkpoint,
/// which a `limit` below it drops, so it is sliced onto the last one kept.
pub fn cloneCheckpointsWithBank(allocator: std.mem.Allocator, src: []const SSMCheckpoint, limit: usize, budget: ?u64, s: mlx.mlx_stream) !?[]SSMCheckpoint {
    const cloned = (try cloneCheckpointsUpTo(allocator, src, limit, budget)) orelse return null;
    var bank: ?*const SSMCheckpoint = null;
    for (src) |*cp| {
        if (checkpointHasQsaPooled(cp)) bank = cp;
    }
    const b = bank orelse return cloned;
    if (b.pos <= limit) return cloned;
    const last = &cloned[cloned.len - 1];
    sliceQsaHistoryOntoCheckpoint(last, b, last.pos, s) catch |err| {
        for (cloned) |*c| c.deinit(allocator);
        allocator.free(cloned);
        return err;
    };
    return cloned;
}

/// The checkpoints a record cut to `len` rows persists. `.list` is owned only when `cut`.
pub const TextCps = struct {
    list: ?[]SSMCheckpoint,
    cut: bool,

    pub fn deinit(self: TextCps, allocator: std.mem.Allocator) void {
        if (!self.cut) return;
        const l = self.list orelse return;
        for (l) |*cp| cp.deinit(allocator);
        allocator.free(l);
    }
};

/// Refcount-share `src`'s checkpoints with `pos <= limit` into a fresh
/// ASCENDING slice the caller owns. Newest-first while a budget remains
/// (the highest position is the most valuable), then re-sorted; `budget`
/// null means unbounded. Null when nothing qualifies.
pub fn cloneCheckpointsUpTo(
    allocator: std.mem.Allocator,
    src: []const SSMCheckpoint,
    limit: usize,
    budget: ?u64,
) !?[]SSMCheckpoint {
    var out = std.ArrayList(SSMCheckpoint).empty;
    errdefer {
        for (out.items) |*c| c.deinit(allocator);
        out.deinit(allocator);
    }
    var spent: u64 = 0;
    var k = src.len;
    while (k > 0) {
        k -= 1;
        const cp = &src[k];
        if (cp.layers.len == 0 or cp.isReleased()) continue;
        if (cp.pos > limit) continue;
        const cost = ssmCheckpointBytes(cp);
        if (budget) |b| {
            if (spent +| cost > b) break;
        }
        spent +|= cost;
        try out.ensureUnusedCapacity(allocator, 1);
        out.appendAssumeCapacity(try trunk_mod.shareSsmCheckpoint(allocator, cp));
    }
    if (out.items.len == 0) {
        out.deinit(allocator);
        return null;
    }
    // Collected newest-first; the list contract is ascending by pos.
    std.mem.reverse(SSMCheckpoint, out.items);
    return try out.toOwnedSlice(allocator);
}

// ── Top-level T-independent commit, checkpoint, donor, and SSD-flush helpers ──

const CommitMedia = struct {
    start: ?usize,
    vision_key: u64,
    chain: []const MediaSpan,
};

/// Trims a commit's `(media_start, vision_key, media_chain)` to `[0..covered_len)` so cleared or
/// trimmed commits never carry stale `media_chain` spans into disk capture or checkpoint donor lookup.
fn effectiveCommitMedia(
    media_start: ?usize,
    vision_key: u64,
    media_chain: []const MediaSpan,
    covered_len: usize,
) CommitMedia {
    if (vision_key == 0) return .{ .start = null, .vision_key = 0, .chain = &.{} };
    if (media_start) |ms| {
        if (ms >= covered_len) return .{ .start = null, .vision_key = 0, .chain = &.{} };
        if (media_chain.len == 0) return .{ .start = ms, .vision_key = vision_key, .chain = &.{} };
        var kept: usize = 0;
        while (kept < media_chain.len and media_chain[kept].start < covered_len) : (kept += 1) {}
        if (kept == 0) return .{ .start = null, .vision_key = 0, .chain = &.{} };
        const trimmed = media_chain[0..kept];
        return .{ .start = ms, .vision_key = prefix_policy.chainKey(trimmed), .chain = trimmed };
    }
    if (media_chain.len == 0) return .{ .start = null, .vision_key = vision_key, .chain = &.{} };
    var kept: usize = 0;
    while (kept < media_chain.len and media_chain[kept].start < covered_len) : (kept += 1) {}
    if (kept == 0) return .{ .start = null, .vision_key = 0, .chain = &.{} };
    const trimmed = media_chain[0..kept];
    return .{ .start = null, .vision_key = prefix_policy.chainKey(trimmed), .chain = trimmed };
}

fn isOwnDonatedCheckout(e: *const Entry, commit_slot: ?usize) bool {
    const slot = commit_slot orelse return false;
    const c = e.checkout orelse return false;
    return c.slot == slot and c.donated != null;
}

/// After an oversized trim changes effective media identity (`ms >= tl`), drop `replace_idx`
/// unless it is `commit_slot`'s own donated checkout (which must still be reclaimed in place).
fn replaceIdxAfterMediaTrim(entries: []const Entry, replace_idx: ?usize, commit_slot: ?usize) ?usize {
    const idx = replace_idx orelse return null;
    return if (isOwnDonatedCheckout(&entries[idx], commit_slot)) idx else null;
}

/// Maximum checkpoint/ring position from replaced entry `e` that remains valid for the incoming
/// commit `(eff_tokens, eff_vision_key, eff_media_start, eff_media_chain)`.
fn replaceKeepLimit(
    e: *const Entry,
    eff_tokens: []const u32,
    eff_vision_key: u64,
    eff_media_start: ?usize,
    eff_media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
) usize {
    if (!std.meta.eql(e.quant_config, quant_config)) return 0;
    const mlimit = mediaShareLimit(e.vision_key, e.media_start, eff_vision_key, eff_media_start, eff_media_chain) orelse return 0;
    const cap = @min(@min(e.tokens.len, eff_tokens.len), mlimit);
    return prefix_policy.commonPrefixLen(e.tokens, eff_tokens, cap);
}

fn findReplaceTarget(
    entries: []const Entry,
    tokens: []const u32,
    has_tools: bool,
    eff_vision_key: u64,
    quant_config: kv_quant.KVQuantConfig,
    commit_slot: ?usize,
) ?usize {
    _ = has_tools;
    var replace_idx: ?usize = null;
    for (entries, 0..) |*e, i| {
        // Always reclaim `commit_slot`'s own donated checkout (its KV handles were already moved to
        // the slot), even across text->media / multi-image continuations or early-cancelled prefixes.
        if (isOwnDonatedCheckout(e, commit_slot)) return i;
        if (e.vision_key != eff_vision_key) continue;
        if (!std.meta.eql(e.quant_config, quant_config)) continue;
        // Never hijack another slot's (or any, when commit_slot is unknown) checked-out entry; prefer our own checkout.
        if (e.checkout) |c| {
            if (commit_slot == null or c.slot != commit_slot.?) continue;
        }
        if (e.tokens.len <= tokens.len) {
            if (e.tokens.len > 0 and e.tokens[e.tokens.len - 1] != tokens[e.tokens.len - 1]) continue;
            if (prefix_policy.commonPrefixLen(e.tokens, tokens, e.tokens.len) == e.tokens.len) {
                replace_idx = i;
                // Keep scanning if `commit_slot` is set and this match is not our own checkout, in case our own
                // checked-out entry sits later in `entries`.
                if (commit_slot == null or (e.checkout != null and e.checkout.?.slot == commit_slot.?)) break;
            }
        }
    }
    return replace_idx;
}

const SpecSnaps = struct {
    mtp: ?SpecSnap = null,
    mtp_bytes: u64 = 0,
};

fn snapshotOptionalSpecs(arrays_on: ?mlx.mlx_stream, mtp: ?SpecCommit) SpecSnaps {
    var out: SpecSnaps = .{};
    if (mtp) |m2| {
        if (m2.cache.snapshot()) |snap| {
            out.mtp = SpecSnap.ofCommit(m2, snap, types.arraysStream(arrays_on));
            out.mtp_bytes = specSnapBytes(&out.mtp.?);
        } else |err| {
            log.warn("  [hot-cache] mtp history snapshot failed: {s}\n", .{@errorName(err)});
        }
    }
    return out;
}

/// The `last_used` of the oldest session RAM keeps whatever the allowance: the `session_floor`th most recently used.
pub fn keptFromEntries(entries: []const Entry, session_floor: u32) u64 {
    return keptFromTimes(Entry, entries, session_floor);
}

/// `keptFromEntries` over any entry carrying `last_used`: `session_floor` passes, each the largest
/// `last_used` strictly below the previous pass's bound, 8 lanes at a time.
fn keptFromTimes(comptime E: type, entries: []const E, session_floor: u32) u64 {
    var bound: u64 = std.math.maxInt(u64);
    for (0..@max(session_floor, 1)) |_| {
        var best: u64 = 0;
        var found = false;
        var i: usize = 0;
        while (i + 8 <= entries.len) : (i += 8) {
            const v: @Vector(8, u64) = .{
                entries[i + 0].last_used, entries[i + 1].last_used,
                entries[i + 2].last_used, entries[i + 3].last_used,
                entries[i + 4].last_used, entries[i + 5].last_used,
                entries[i + 6].last_used, entries[i + 7].last_used,
            };
            const below = v < @as(@Vector(8, u64), @splat(bound));
            if (!@reduce(.Or, below)) continue;
            const cand = @select(u64, below, v, @as(@Vector(8, u64), @splat(0)));
            const block_max: u64 = @reduce(.Max, cand);
            if (!found or block_max > best) {
                best = block_max;
                found = true;
            }
        }
        while (i < entries.len) : (i += 1) {
            const x = entries[i].last_used;
            if (x < bound and (!found or x > best)) {
                best = x;
                found = true;
            }
        }
        if (!found) break;
        bound = best;
    }
    return bound;
}

/// Least-recently-used idle entry (never a session RAM keeps, `keptFrom`; never a vision entry).
pub fn oldestIdleIndexIn(entries: []const Entry, keep_from: u64, durable_only: bool) ?usize {
    return oldestIdleIndexInAny(Entry, entries, keep_from, durable_only);
}

/// `oldestIdleIndexIn` over any entry carrying `last_used`, `vision_key`, `checkout` and
/// `isSpillDurable()` (or `spill_durable`): ineligible lanes become `maxInt(u64)`, so only an eligible
/// lane can win, and `@ctz` of the lowest hit reproduces the scalar's first-index-wins rule.
fn entrySpillDurable(comptime E: type, e: *const E) bool {
    return if (comptime @hasDecl(E, "isSpillDurable")) e.isSpillDurable() else e.spill_durable;
}

fn oldestIdleIndexInAny(comptime E: type, entries: []const E, keep_from: u64, durable_only: bool) ?usize {
    var best: ?usize = null;
    var best_used: u64 = std.math.maxInt(u64);
    var i: usize = 0;
    while (i + 8 <= entries.len) : (i += 8) {
        var used: @Vector(8, u64) = undefined;
        inline for (0..8) |k| {
            const e = &entries[i + k];
            const eligible = e.last_used < keep_from and e.vision_key == 0 and
                e.checkout == null and (!durable_only or entrySpillDurable(E, e));
            used[k] = if (eligible) e.last_used else std.math.maxInt(u64);
        }
        const block_min: u64 = @reduce(.Min, used);
        if (block_min < best_used) {
            const hit: @Vector(8, bool) = used == @as(@Vector(8, u64), @splat(block_min));
            best_used = block_min;
            best = i + std.simd.firstTrue(hit).?;
        }
    }
    while (i < entries.len) : (i += 1) {
        const e = &entries[i];
        if (e.last_used >= keep_from) continue;
        if (e.vision_key != 0) continue;
        if (e.checkout != null) continue;
        if (durable_only and !entrySpillDurable(E, e)) continue;
        if (e.last_used < best_used) {
            best_used = e.last_used;
            best = i;
        }
    }
    return best;
}

/// The scalar `keptFromEntries` the vector scan must reproduce, over the same stub.
fn keptFromTimesScalar(comptime E: type, entries: []const E, session_floor: u32) u64 {
    var bound: u64 = std.math.maxInt(u64);
    for (0..@max(session_floor, 1)) |_| {
        var next: ?u64 = null;
        for (entries) |*e| {
            if (e.last_used < bound and (next == null or e.last_used > next.?)) next = e.last_used;
        }
        bound = next orelse break;
    }
    return bound;
}

/// The scalar `oldestIdleIndexIn` the vector scan must reproduce, over the same stub.
fn oldestIdleIndexInScalar(comptime E: type, entries: []const E, keep_from: u64, durable_only: bool) ?usize {
    var best: ?usize = null;
    var best_used: u64 = std.math.maxInt(u64);
    for (entries, 0..) |*e, i| {
        if (e.last_used >= keep_from) continue;
        if (e.vision_key != 0) continue;
        if (e.checkout != null) continue;
        if (durable_only and !e.spill_durable) continue;
        if (e.last_used < best_used) {
            best_used = e.last_used;
            best = i;
        }
    }
    return best;
}

const ScanStub = struct {
    last_used: u64 = 0,
    vision_key: u64 = 0,
    checkout: ?u8 = null,
    spill_durable: bool = false,
};

test "keptFromEntries: the 8-lane bound scan matches the scalar over edge lengths and every shape" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x6b1d_0f32);
    const rnd = prng.random();
    for (lens) |n| {
        const entries = try a.alloc(ScanStub, n);
        defer a.free(entries);
        for (0..6) |shape| {
            for (entries, 0..) |*e, i| {
                e.last_used = switch (shape) {
                    0 => 0, // every value 0: the first pass finds 0, the second finds nothing
                    1 => std.math.maxInt(u64), // every value max
                    2 => i, // strictly ascending
                    3 => n - i, // strictly descending
                    4 => if (i < n / 2) 1 else 2, // two distinct values
                    else => rnd.uintLessThan(u64, 1000),
                };
            }
            for ([_]u32{ 0, 1, 2, 3, 7, 64, 1000 }) |floor| {
                try t.expectEqual(keptFromTimesScalar(ScanStub, entries, floor), keptFromTimes(ScanStub, entries, floor));
            }
        }
    }
}

test "keptFromEntries: a floor past the entry count holds the oldest time, never maxInt" {
    const entries = [_]ScanStub{ .{ .last_used = 9 }, .{ .last_used = 4 }, .{ .last_used = 6 } };
    try std.testing.expectEqual(@as(u64, 9), keptFromTimes(ScanStub, &entries, 1));
    try std.testing.expectEqual(@as(u64, 6), keptFromTimes(ScanStub, &entries, 2));
    try std.testing.expectEqual(@as(u64, 4), keptFromTimes(ScanStub, &entries, 3));
    try std.testing.expectEqual(@as(u64, 4), keptFromTimes(ScanStub, &entries, 99));
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)), keptFromTimes(ScanStub, entries[0..0], 1));
}

test "keepNewestCheckpointsCapAlloc: an OOM on the kept list still bounds the checkpoints in place" {
    const t = std.testing;
    const a = t.allocator;
    const cps = try a.alloc(SSMCheckpoint, 4);
    for (cps, 0..) |*cp, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{} };
    var list: ?[]SSMCheckpoint = cps;
    var cap: usize = 0;
    defer if (list) |l| {
        for (l) |*cp| cp.deinit(a);
        var full = l;
        disk_format.freeOwned(SSMCheckpoint, a, &full, &cap);
    };
    var failing = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    keepNewestCheckpointsCapAlloc(failing.allocator(), &list, &cap, 600);
    const kept = list.?;
    try t.expectEqual(@as(usize, CHECKPOINT_HOT_KEPT), kept.len);
    try t.expectEqual(@as(usize, 300), kept[0].pos);
    try t.expectEqual(@as(usize, 400), kept[1].pos);
}

test "boundCheckpointListCapAlloc: an OOM on the live list still enforces ssm_checkpoint_max in place" {
    const t = std.testing;
    const a = t.allocator;
    const cps = try a.alloc(SSMCheckpoint, 4);
    for (cps, 0..) |*cp, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{} };
    cps[1].release();
    var list: ?[]SSMCheckpoint = cps;
    var cap: usize = 0;
    defer if (list) |l| {
        for (l) |*cp| cp.deinit(a);
        var full = l;
        disk_format.freeOwned(SSMCheckpoint, a, &full, &cap);
    };
    var failing = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    boundCheckpointListCapAlloc(failing.allocator(), 2, .oldest, null, false, &list, &cap);
    const kept = list.?;
    try t.expectEqual(@as(usize, 2), kept.len);
    try t.expectEqual(@as(usize, 300), kept[0].pos);
    try t.expectEqual(@as(usize, 400), kept[1].pos);
}

test "leanPointsCapAlloc: lean points left above every row holder are freed, the list's backing kept whole" {
    const t = std.testing;
    const a = t.allocator;
    const Arch = struct {
        // Rows on the newest point not yet lean; every point below it goes lean.
        fn lean(cps: []SSMCheckpoint) void {
            var i = cps.len;
            while (i > 0 and cps[i - 1].lean) i -= 1;
            for (cps[0..i -| 1]) |*cp| cp.lean = true;
        }
    };
    const List = struct {
        fn of(al: std.mem.Allocator, lean: []const bool) !?[]SSMCheckpoint {
            const cps = try al.alloc(SSMCheckpoint, lean.len);
            for (cps, lean, 0..) |*cp, l, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{}, .lean = l };
            return cps;
        }
    };
    // No arch hook: the list is left alone.
    var list = try List.of(a, &.{ false, false });
    var cap: usize = 0;
    leanPointsCapAlloc(a, null, &list, &cap);
    try t.expect(!list.?[0].lean and cap == 0);
    // The newest holds the rows, the one below goes lean.
    leanPointsCapAlloc(a, Arch.lean, &list, &cap);
    try t.expect(list.?[0].lean and !list.?[1].lean and list.?.len == 2 and cap == 0);
    a.free(list.?);
    // A cut dropped the holder above two lean points: they go, the one that holds rows stays.
    list = try List.of(a, &.{ false, true, true });
    leanPointsCapAlloc(a, Arch.lean, &list, &cap);
    try t.expectEqual(@as(usize, 1), list.?.len);
    try t.expectEqual(@as(usize, 3), cap);
    a.free(disk_format.fullSlice(SSMCheckpoint, list.?, cap));
    // Nothing holds rows: the list goes.
    list = try List.of(a, &.{ true, true });
    cap = 0;
    leanPointsCapAlloc(a, Arch.lean, &list, &cap);
    try t.expect(list == null and cap == 0);
    // A trailing released checkpoint cannot serve as a row holder for a lean point below it.
    list = try List.of(a, &.{ true, false });
    list.?[1].released = true;
    cap = 0;
    leanPointsCapAlloc(a, Arch.lean, &list, &cap);
    try t.expect(list == null and cap == 0);
}

test "mergeCheckpointListsCapAlloc: equal-pos tie preserves non-lean row holder over incoming lean point" {
    const t = std.testing;
    const a = t.allocator;
    // Equal-pos tie where old holds rows and new is lean: old wins so the entry keeps its row holder.
    {
        const old = try a.alloc(SSMCheckpoint, 1);
        old[0] = .{ .pos = 560, .layers = &.{}, .lean = false };
        const new = try a.alloc(SSMCheckpoint, 1);
        new[0] = .{ .pos = 560, .layers = &.{}, .lean = true };
        const merged = (try mergeCheckpointListsCapAlloc(a, 8, .min_span_recency, null, false, old, 0, new, 0)).?;
        defer a.free(merged);
        try t.expectEqual(@as(usize, 1), merged.len);
        try t.expectEqual(@as(usize, 560), merged[0].pos);
        try t.expect(!merged[0].lean);
    }
    // Equal-pos tie where new also carries a newer row holder above: old's row holder survives merge
    // and `leanPointsCapAlloc` strips it cleanly afterward while keeping the newer holder.
    {
        const Arch = struct {
            fn lean(cps: []SSMCheckpoint) void {
                var i = cps.len;
                while (i > 0 and cps[i - 1].lean) i -= 1;
                for (cps[0..i -| 1]) |*cp| cp.lean = true;
            }
        };
        const old = try a.alloc(SSMCheckpoint, 1);
        old[0] = .{ .pos = 560, .layers = &.{}, .lean = false };
        const new = try a.alloc(SSMCheckpoint, 2);
        new[0] = .{ .pos = 560, .layers = &.{}, .lean = true };
        new[1] = .{ .pos = 680, .layers = &.{}, .lean = false };
        var merged = try mergeCheckpointListsCapAlloc(a, 8, .min_span_recency, null, false, old, 0, new, 0);
        var cap: usize = 0;
        defer if (merged) |m| a.free(disk_format.fullSlice(SSMCheckpoint, m, cap));
        try t.expectEqual(@as(usize, 2), merged.?.len);
        try t.expect(!merged.?[0].lean and !merged.?[1].lean);
        leanPointsCapAlloc(a, Arch.lean, &merged, &cap);
        try t.expectEqual(@as(usize, 2), merged.?.len);
        try t.expect(merged.?[0].lean and !merged.?[1].lean);
    }
}

test "bestCheckpointDonorInLean: skips lean-only donors when lean_below_pos=0, respects cap, and prefers lean below own row holder" {
    const t = std.testing;
    var dummy_layer = [_]trunk_mod.SSMCacheEntrySnapshot{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};

    var toks: [700]u32 = undefined;
    for (&toks, 0..) |*v, i| v.* = @intCast(i + 1);
    var cps_a = [_]SSMCheckpoint{
        .{ .pos = 560, .layers = &dummy_layer, .lean = true },
        .{ .pos = 680, .layers = &dummy_layer, .lean = false },
    };
    var cps_b = [_]SSMCheckpoint{
        .{ .pos = 580, .layers = &dummy_layer, .lean = false },
    };
    const entries = [_]Entry{
        .{
            .tokens = toks[0..700],
            .tokens_hash = 0,
            .has_tools = false,
            .snapshot = .{ .allocator = t.allocator, .entries = &.{}, .step = 0, .config = kv_quant.KVQuantConfig.dense },
            .last_used = 0,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = &cps_a,
        },
        .{
            .tokens = toks[0..590],
            .tokens_hash = 0,
            .has_tools = false,
            .snapshot = .{ .allocator = t.allocator, .entries = &.{}, .step = 0, .config = kv_quant.KVQuantConfig.dense },
            .last_used = 0,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = &cps_b,
        },
    };
    // With `cap = 600` and `lean_below_pos = 0`, Entry A shares 690 tokens (`full@680 > 600` is out of cap,
    // `lean@560` is disallowed) so Entry B (`full@580 <= 600`) must win.
    const d_cap = bestCheckpointDonorInLean(&entries, toks[0..690], false, 0, null, &.{}, kv_quant.KVQuantConfig.dense, 600, 0).?;
    try t.expectEqual(@as(usize, 1), d_cap.idx);
    // With `cap = 600` and `lean_below_pos = 640`, Entry B (`full@580`) still beats Entry A (`lean@560`),
    // while with `cap = 570` Entry A (`lean@560`) wins over Entry B (no checkpoint <= 570).
    const d_with_holder = bestCheckpointDonorInLean(&entries, toks[0..690], false, 0, null, &.{}, kv_quant.KVQuantConfig.dense, 570, 640).?;
    try t.expectEqual(@as(usize, 0), d_with_holder.idx);
}

test "mergeCheckpointListsCapAlloc: frees full backing slices when old and new were OOM-compacted in place" {
    const t = std.testing;
    const a = t.allocator;
    // 1. Success path: both old and new were compacted in place (cap > len) before merging.
    {
        const old_raw = try a.alloc(SSMCheckpoint, 4);
        for (old_raw, 0..) |*cp, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{} };
        var old_list: ?[]SSMCheckpoint = old_raw;
        var old_cap: usize = 0;
        var oom_old = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        keepNewestCheckpointsCapAlloc(oom_old.allocator(), &old_list, &old_cap, 1000);
        try t.expectEqual(@as(usize, CHECKPOINT_HOT_KEPT), old_list.?.len);
        try t.expectEqual(@as(usize, 4), old_cap);

        const new_raw = try a.alloc(SSMCheckpoint, 4);
        for (new_raw, 0..) |*cp, i| cp.* = .{ .pos = 500 + 100 * (i + 1), .layers = &.{} };
        var new_list: ?[]SSMCheckpoint = new_raw;
        var new_cap: usize = 0;
        var oom_new = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        keepNewestCheckpointsCapAlloc(oom_new.allocator(), &new_list, &new_cap, 1000);
        try t.expectEqual(@as(usize, CHECKPOINT_HOT_KEPT), new_list.?.len);
        try t.expectEqual(@as(usize, 4), new_cap);

        const merged = (try mergeCheckpointListsCapAlloc(a, 8, .oldest, null, false, old_list.?, old_cap, new_list.?, new_cap)).?;
        defer {
            for (merged) |*cp| cp.deinit(a);
            a.free(merged);
        }
        try t.expectEqual(@as(usize, 4), merged.len);
        try t.expectEqual(@as(usize, 300), merged[0].pos);
        try t.expectEqual(@as(usize, 400), merged[1].pos);
        try t.expectEqual(@as(usize, 800), merged[2].pos);
        try t.expectEqual(@as(usize, 900), merged[3].pos);
    }
    // 2. OOM errdefer path: failing during merge still frees both compacted backing slices by cap.
    {
        const old_raw = try a.alloc(SSMCheckpoint, 4);
        for (old_raw, 0..) |*cp, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{} };
        var old_list: ?[]SSMCheckpoint = old_raw;
        var old_cap: usize = 0;
        var oom_old = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        keepNewestCheckpointsCapAlloc(oom_old.allocator(), &old_list, &old_cap, 1000);

        const new_raw = try a.alloc(SSMCheckpoint, 4);
        for (new_raw, 0..) |*cp, i| cp.* = .{ .pos = 500 + 100 * (i + 1), .layers = &.{} };
        var new_list: ?[]SSMCheckpoint = new_raw;
        var new_cap: usize = 0;
        var oom_new = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        keepNewestCheckpointsCapAlloc(oom_new.allocator(), &new_list, &new_cap, 1000);

        var oom_merge = t.FailingAllocator.init(a, .{ .fail_index = 0 });
        try expectError(
            error.OutOfMemory,
            mergeCheckpointListsCapAlloc(oom_merge.allocator(), 8, .oldest, null, false, old_list.?, old_cap, new_list.?, new_cap),
        );
    }
}

test "oldestIdleIndexIn: the 8-lane min scan matches the scalar over edge lengths and every shape" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x1d1e_5ca7);
    const rnd = prng.random();
    for (lens) |n| {
        const entries = try a.alloc(ScanStub, n);
        defer a.free(entries);
        for (0..6) |shape| {
            for (entries, 0..) |*e, i| {
                e.* = switch (shape) {
                    // every lane eligible, ascending times
                    0 => .{ .last_used = i },
                    // every lane eligible and tied: the first index must win
                    1 => .{ .last_used = 5 },
                    // a third are vision entries, a third checked out
                    2 => .{ .last_used = i, .vision_key = if (i % 3 == 0) 7 else 0, .checkout = if (i % 3 == 1) @as(u8, 1) else null },
                    // durable_only splits the list
                    3 => .{ .last_used = i, .spill_durable = i % 2 == 0 },
                    // nothing eligible
                    4 => .{ .last_used = 100 + i },
                    // random eligibility and times
                    else => .{
                        .last_used = rnd.uintLessThan(u64, 8),
                        .vision_key = if (rnd.boolean()) 7 else 0,
                        .checkout = if (rnd.boolean()) @as(u8, 1) else null,
                        .spill_durable = rnd.boolean(),
                    },
                };
            }
            for ([_]u64{ 0, 1, 5, 100, std.math.maxInt(u64) }) |keep| {
                for ([_]bool{ false, true }) |durable| {
                    try t.expectEqual(
                        oldestIdleIndexInScalar(ScanStub, entries, keep, durable),
                        oldestIdleIndexInAny(ScanStub, entries, keep, durable),
                    );
                }
            }
        }
    }
}

/// Highest non-lean, non-released row-holding checkpoint position in `cps_opt`, or 0 if none.
fn maxRowHolderPos(cps_opt: ?[]const SSMCheckpoint) usize {
    const cps = cps_opt orelse return 0;
    var best: usize = 0;
    for (cps) |*cp| {
        if (!cp.lean and !cp.isReleased() and cp.layers.len > 0 and cp.pos > best) best = cp.pos;
    }
    return best;
}

/// The resident entry whose checkpoints a commit of `tokens` may inherit.
/// Lean donor points are only eligible strictly below `lean_below_pos` (0 disallows lean-only donors,
/// e.g. for SSD persistence or commits carrying no row holder of their own).
pub fn bestCheckpointDonorInLean(
    entries: []const Entry,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
    cap: usize,
    lean_below_pos: usize,
) ?RamMatch {
    var best_idx: ?usize = null;
    var best_shared: usize = 0;
    var best_pos: usize = 0;
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        const cps = e.ssm_checkpoints orelse continue;
        const shared = donorShared(e, tokens, has_tools, vision_key, media_start, media_chain, quant_config) orelse continue;
        const limit = @min(shared, cap);
        const cp = blk: {
            var j = cps.len;
            while (j > 0) {
                j -= 1;
                const cand = &cps[j];
                if (cand.pos > limit or cand.isReleased() or cand.layers.len == 0) continue;
                if (cand.lean and cand.pos >= lean_below_pos) continue;
                break :blk cand;
            }
            break :blk null;
        } orelse continue;
        if (cp.pos > best_pos) {
            best_pos = cp.pos;
            best_shared = shared;
            best_idx = i;
        }
    }
    if (best_idx) |idx| return .{ .idx = idx, .shared = best_shared };
    return null;
}

/// The resident entry whose non-lean checkpoints a commit of `tokens` may inherit.
pub fn bestCheckpointDonorIn(
    entries: []const Entry,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
) ?RamMatch {
    return bestCheckpointDonorInLean(entries, tokens, has_tools, vision_key, media_start, media_chain, quant_config, tokens.len, 0);
}

/// The resident entry holding the highest ring checkpoint a commit of `tokens` may inherit.
pub fn bestRingDonorIn(
    entries: []const Entry,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
    cap: usize,
) ?RingDonor {
    var best: ?RingDonor = null;
    var best_step: usize = 0;
    for (entries, 0..) |*e, i| {
        const cps = e.ring_cps orelse continue;
        const shared = donorShared(e, tokens, has_tools, vision_key, media_start, media_chain, quant_config) orelse continue;
        const limit = @min(shared, cap);
        for (cps) |*cp| {
            if (cp.step < RING_RESTORE_MIN_TOKENS or cp.step > limit or cp.step <= best_step) continue;
            best_step = cp.step;
            best = .{ .idx = i, .limit = limit };
        }
    }
    return best;
}

pub fn textCheckpointsAlloc(allocator: std.mem.Allocator, arrays_on: ?mlx.mlx_stream, cps: ?[]SSMCheckpoint, len: usize, tokens_len: usize) ?TextCps {
    if (len >= tokens_len) return .{ .list = cps, .cut = false };
    const src = cps orelse return .{ .list = null, .cut = true };
    const cloned = cloneCheckpointsWithBank(allocator, src, len, null, types.arraysStream(arrays_on)) catch |err| {
        log.warn("  [disk-cache] text checkpoints failed: {s} — nothing persisted\n", .{@errorName(err)});
        return null;
    };
    return .{ .list = cloned, .cut = true };
}

pub fn takeCpsIfQsaBankCapAlloc(allocator: std.mem.Allocator, qsa_history_required: bool, cps: []SSMCheckpoint, cps_cap: usize) ?[]SSMCheckpoint {
    if (!qsa_history_required) return cps;
    if (checkpointListHasQsaPooled(cps)) return cps;
    for (cps) |*cp| cp.deinit(allocator);
    const full = disk_format.fullSlice(SSMCheckpoint, cps, cps_cap);
    if (full.len > 0) allocator.free(full);
    log.info("  [hot-cache] dropped checkpoints: no QSA indexer bank\n", .{});
    return null;
}

pub const leanPointsCapAlloc = prefix_cache_evict.leanPointsCapAlloc;

/// Merge two OWNED checkpoint lists into one ascending, pos-deduped list (on a tie `new` wins unless
/// `old` holds rows and `new` is lean), re-apply `ssm_checkpoint_max`, and collapse to ONE QSA history.
/// Consumes BOTH slices on every path.
pub fn mergeCheckpointListsCapAlloc(
    allocator: std.mem.Allocator,
    ssm_checkpoint_max: u32,
    cp_thin: trunk_mod.ThinPolicy,
    arrays_on: ?mlx.mlx_stream,
    qsa_history_required: bool,
    old: []SSMCheckpoint,
    old_cap: usize,
    new: []SSMCheckpoint,
    new_cap: usize,
) !?[]SSMCheckpoint {
    var merged = std.ArrayList(SSMCheckpoint).empty;
    var i: usize = 0;
    var j: usize = 0;
    var sources_freed = false;
    errdefer {
        for (merged.items) |*c| c.deinit(allocator);
        merged.deinit(allocator);
        if (!sources_freed) {
            for (old[@min(i, old.len)..]) |*c| c.deinit(allocator);
            for (new[@min(j, new.len)..]) |*c| c.deinit(allocator);
            const full_old = disk_format.fullSlice(SSMCheckpoint, old, old_cap);
            if (full_old.len > 0) allocator.free(full_old);
            const full_new = disk_format.fullSlice(SSMCheckpoint, new, new_cap);
            if (full_new.len > 0) allocator.free(full_new);
        }
    }
    while (i < old.len or j < new.len) {
        if (i < old.len and old[i].isReleased()) {
            old[i].deinit(allocator);
            i += 1;
            continue;
        }
        if (j < new.len and new[j].isReleased()) {
            new[j].deinit(allocator);
            j += 1;
            continue;
        }
        const pick: SSMCheckpoint = if (i >= old.len) blk: {
            const c = new[j];
            j += 1;
            break :blk c;
        } else if (j >= new.len) blk: {
            const c = old[i];
            i += 1;
            break :blk c;
        } else if (old[i].pos < new[j].pos) blk: {
            const c = old[i];
            i += 1;
            break :blk c;
        } else if (old[i].pos > new[j].pos) blk: {
            const c = new[j];
            j += 1;
            break :blk c;
        } else blk: {
            if (!old[i].lean and new[j].lean) {
                var dropped = new[j];
                dropped.deinit(allocator);
                j += 1;
                const c = old[i];
                i += 1;
                break :blk c;
            }
            var dropped = old[i];
            dropped.deinit(allocator);
            i += 1;
            const c = new[j];
            j += 1;
            break :blk c;
        };
        if (merged.items.len > 0 and merged.items[merged.items.len - 1].pos == pick.pos) {
            if (!merged.items[merged.items.len - 1].lean and pick.lean) {
                var dropped = pick;
                dropped.deinit(allocator);
            } else {
                merged.items[merged.items.len - 1].deinit(allocator);
                merged.items[merged.items.len - 1] = pick;
            }
        } else {
            merged.append(allocator, pick) catch |err| {
                var owned_pick = pick;
                owned_pick.deinit(allocator);
                return err;
            };
        }
    }
    const full_old = disk_format.fullSlice(SSMCheckpoint, old, old_cap);
    if (full_old.len > 0) allocator.free(full_old);
    const full_new = disk_format.fullSlice(SSMCheckpoint, new, new_cap);
    if (full_new.len > 0) allocator.free(full_new);
    sources_freed = true;
    if (merged.items.len == 0) {
        merged.deinit(allocator);
        return null;
    }
    thinCheckpointList(allocator, &merged, ssm_checkpoint_max, cp_thin, arrays_on);
    const owned = try merged.toOwnedSlice(allocator);
    keepOnlyLatestQsaHistory(owned);
    return takeCpsIfQsaBankCapAlloc(allocator, qsa_history_required, owned, 0);
}

/// Minimum stride-bucket width used when thinning under `unlimited_cp` (`ssm_checkpoint_max == 0`),
/// matching `settings_resolve.chunk_rung_top` so multi-turn tail accumulation stays within the
/// triangular budget `divCeil(M + 5, 2) * reach` even when `--ssm-checkpoint-stride` is finer than
/// the MoE walk stride (`8192`).
pub const unlimited_cp_stride_floor: usize = prefix_policy.unlimited_cp_stride_floor;

fn unlimitedCheckpointBucketStride(ssm_checkpoint_max: u32) usize {
    const rt = runtime_cells.runtime_state_cell.get();
    if (ssm_checkpoint_max != 0 or rt.ssm_checkpoint_max != 0) return 0;
    const base = rt.ssm_checkpoint_stride;
    if (base == 0) return 0;
    return @max(@as(usize, base), unlimited_cp_stride_floor);
}

fn needsUnlimitedBucketThin(cps: []const SSMCheckpoint, bucket_stride: usize) bool {
    if (bucket_stride == 0 or cps.len <= 2) return false;
    const last_bucket = cps[cps.len - 1].pos / bucket_stride;
    var i: usize = 0;
    while (i < cps.len) {
        const b = cps[i].pos / bucket_stride;
        var j = i + 1;
        while (j < cps.len and cps[j].pos / bucket_stride == b) : (j += 1) {}
        const limit: usize = if (b == last_bucket) 2 else 1;
        if (j - i > limit) return true;
        i = j;
    }
    return false;
}

/// Enforces the triangular-bound invariant in `unlimited_cp` mode (`ssm_checkpoint_max == 0`):
/// at most 1 checkpoint per earlier stride bucket `[b*S, (b+1)*S)` and at most 2 tail checkpoints
/// in the newest bucket `last_bucket`. Operates in place with zero allocations.
fn thinUnlimitedByStrideBuckets(
    allocator: std.mem.Allocator,
    merged: *std.ArrayList(SSMCheckpoint),
    bucket_stride: usize,
) void {
    if (bucket_stride == 0 or merged.items.len <= 2) return;
    const last_bucket = merged.items[merged.items.len - 1].pos / bucket_stride;
    var i: usize = 0;
    while (i < merged.items.len) {
        const b = merged.items[i].pos / bucket_stride;
        var j = i + 1;
        while (j < merged.items.len and merged.items[j].pos / bucket_stride == b) : (j += 1) {}
        const limit: usize = if (b == last_bucket) 2 else 1;
        var run_len = j - i;
        while (run_len > limit) : (run_len -= 1) {
            // Preserve the newest QSA-bank carrier inside this bucket even when an older superseded
            // bank still sits in an earlier bucket (prior to `keepOnlyLatestQsaHistory`); otherwise
            // drop the oldest in the bucket so the newest `limit` checkpoints survive.
            var bank_idx: ?usize = null;
            for (merged.items, 0..) |*cp, mi| {
                if (checkpointHasQsaPooled(cp)) {
                    bank_idx = mi;
                }
            }
            const drop: usize = if (bank_idx != null and bank_idx.? == i) i + 1 else i;
            var dropped = merged.orderedRemove(drop);
            dropped.deinit(allocator);
        }
        i += run_len;
    }
}

fn thinCheckpointList(
    allocator: std.mem.Allocator,
    merged: *std.ArrayList(SSMCheckpoint),
    ssm_checkpoint_max: u32,
    cp_thin: trunk_mod.ThinPolicy,
    arrays_on: ?mlx.mlx_stream,
) void {
    const unlimited_stride = unlimitedCheckpointBucketStride(ssm_checkpoint_max);
    if (unlimited_stride > 0) {
        thinUnlimitedByStrideBuckets(allocator, merged, unlimited_stride);
        return;
    }
    while (ssm_checkpoint_max > 0 and merged.items.len > ssm_checkpoint_max) {
        // Protect the newest QSA-bank carrier from interior thinning (even when an older superseded
        // bank sits earlier in `merged`); if it must still be dropped, slice its bank onto `drop - 1`.
        var bank_idx: ?usize = null;
        for (merged.items, 0..) |*cp, mi| {
            if (checkpointHasQsaPooled(cp)) {
                bank_idx = mi;
            }
        }
        const protect: ?usize = bank_idx;
        const drop = trunk_mod.ssmCheckpointDropIndex(merged.items, cp_thin, protect);
        if (bank_idx != null and drop == bank_idx.? and drop > 0 and !checkpointHasQsaPooled(&merged.items[drop - 1])) {
            sliceQsaHistoryOntoCheckpoint(&merged.items[drop - 1], &merged.items[drop], merged.items[drop - 1].pos, types.arraysStream(arrays_on)) catch |err| {
                log.warn("  [hot-cache] checkpoint merge thinning dropped QSA history: {s}\n", .{@errorName(err)});
            };
        }
        var dropped = merged.orderedRemove(drop);
        dropped.deinit(allocator);
    }
}

/// Enforces `ssm_checkpoint_max`, strips released placeholders, and collapses QSA history to one
/// carrier on an owned ascending checkpoint list (used on paths that do not run a two-list merge).
pub fn boundCheckpointListCapAlloc(
    allocator: std.mem.Allocator,
    ssm_checkpoint_max: u32,
    cp_thin: trunk_mod.ThinPolicy,
    arrays_on: ?mlx.mlx_stream,
    qsa_history_required: bool,
    list: *?[]SSMCheckpoint,
    cap: *usize,
) void {
    const cps = list.* orelse return;
    var has_released = false;
    for (cps) |*cp| {
        if (cp.isReleased()) {
            has_released = true;
            break;
        }
    }
    const unlimited_stride = unlimitedCheckpointBucketStride(ssm_checkpoint_max);
    if (!has_released and (ssm_checkpoint_max == 0 or cps.len <= ssm_checkpoint_max) and
        (unlimited_stride == 0 or !needsUnlimitedBucketThin(cps, unlimited_stride)))
    {
        keepOnlyLatestQsaHistory(cps);
        if (takeCpsIfQsaBankCapAlloc(allocator, qsa_history_required, cps, cap.*)) |kept| {
            list.* = kept;
        } else {
            list.* = null;
            cap.* = 0;
        }
        return;
    }
    var live = std.ArrayList(SSMCheckpoint).empty;
    live.ensureTotalCapacity(allocator, cps.len) catch {
        // OOM fallback: the list is already owned, so compact it in place — the cap must hold even
        // when no scratch list can be allocated.
        var n: usize = 0;
        for (cps) |*cp| {
            if (cp.isReleased()) {
                cp.deinit(allocator);
            } else {
                cps[n] = cp.*;
                n += 1;
            }
        }
        var in_place = std.ArrayList(SSMCheckpoint).initBuffer(cps[0..n]);
        in_place.items.len = n;
        thinCheckpointList(allocator, &in_place, ssm_checkpoint_max, cp_thin, arrays_on);
        const full_cap = if (cap.* == 0) cps.len else cap.*;
        if (in_place.items.len == 0) {
            const full = disk_format.fullSlice(SSMCheckpoint, cps, full_cap);
            if (full.len > 0) allocator.free(full);
            list.* = null;
            cap.* = 0;
            return;
        }
        keepOnlyLatestQsaHistory(in_place.items);
        list.* = takeCpsIfQsaBankCapAlloc(allocator, qsa_history_required, in_place.items, full_cap);
        cap.* = if (list.* == null) 0 else full_cap;
        return;
    };
    for (cps) |*cp| {
        if (cp.isReleased()) {
            cp.deinit(allocator);
        } else {
            live.appendAssumeCapacity(cp.*);
        }
    }
    const full = disk_format.fullSlice(SSMCheckpoint, cps, cap.*);
    if (full.len > 0) allocator.free(full);
    cap.* = 0;
    if (live.items.len == 0) {
        live.deinit(allocator);
        list.* = null;
        return;
    }
    thinCheckpointList(allocator, &live, ssm_checkpoint_max, cp_thin, arrays_on);
    const owned = live.toOwnedSlice(allocator) catch {
        for (live.items) |*cp| cp.deinit(allocator);
        live.deinit(allocator);
        list.* = null;
        return;
    };
    keepOnlyLatestQsaHistory(owned);
    list.* = takeCpsIfQsaBankCapAlloc(allocator, qsa_history_required, owned, 0);
}

/// Frees all but the newest `CHECKPOINT_HOT_KEPT` live checkpoints (plus any live post-`text_len`
/// media checkpoints) of an ascending checkpoint list, stripping released placeholders and keeping
/// only the latest QSA history carrier.
pub fn keepNewestCheckpointsCapAlloc(allocator: std.mem.Allocator, list: *?[]SSMCheckpoint, cap: *usize, text_len: usize) void {
    const cps = list.* orelse return;
    const newest: usize = CHECKPOINT_HOT_KEPT;
    var live_total: usize = 0;
    for (cps) |*cp| live_total += @intFromBool(!cp.isReleased());
    var live_seen: usize = 0;
    var n_keep: usize = 0;
    for (cps) |*cp| {
        const released = cp.isReleased();
        const live_after: usize = if (released) 0 else live_total - live_seen - 1;
        if (!released) live_seen += 1;
        if (prefix_policy.keepNewestCheckpointEntry(released, cp.pos, text_len, live_after, newest)) n_keep += 1;
    }
    if (n_keep == cps.len) {
        keepOnlyLatestQsaHistory(cps);
        return;
    }
    if (n_keep == 0) {
        for (cps) |*cp| cp.deinit(allocator);
        const full = disk_format.fullSlice(SSMCheckpoint, cps, cap.*);
        if (full.len > 0) allocator.free(full);
        list.* = null;
        cap.* = 0;
        return;
    }
    const kept = allocator.alloc(SSMCheckpoint, n_keep) catch {
        // OOM fallback: compact the kept checkpoints to the front of the owned slice in place.
        live_seen = 0;
        var at: usize = 0;
        for (cps) |*cp| {
            const released = cp.isReleased();
            const live_after: usize = if (released) 0 else live_total - live_seen - 1;
            if (!released) live_seen += 1;
            if (prefix_policy.keepNewestCheckpointEntry(released, cp.pos, text_len, live_after, newest)) {
                cps[at] = cp.*;
                at += 1;
            } else {
                cp.deinit(allocator);
            }
        }
        keepOnlyLatestQsaHistory(cps[0..at]);
        list.* = cps[0..at];
        if (cap.* == 0) cap.* = cps.len;
        return;
    };
    live_seen = 0;
    var at: usize = 0;
    for (cps) |*cp| {
        const released = cp.isReleased();
        const live_after: usize = if (released) 0 else live_total - live_seen - 1;
        if (!released) live_seen += 1;
        if (prefix_policy.keepNewestCheckpointEntry(released, cp.pos, text_len, live_after, newest)) {
            kept[at] = cp.*;
            at += 1;
        } else {
            cp.deinit(allocator);
        }
    }
    const full = disk_format.fullSlice(SSMCheckpoint, cps, cap.*);
    if (full.len > 0) allocator.free(full);
    keepOnlyLatestQsaHistory(kept);
    list.* = kept;
    cap.* = 0;
}

/// Build a `PendingDiskFlush` snapshot from the live cache and donor RAM entries.
fn buildPendingDiskRecord(
    allocator: std.mem.Allocator,
    arrays_on: ?mlx.mlx_stream,
    entries: []const Entry,
    source_cache: *const KVCache,
    all_tokens: []const u32,
    text_len: usize,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    restored: ?kv_disk_cache.RestoredRows,
    prompt_len: usize,
    ssm_cps: ?[]SSMCheckpoint,
    all_mtp: ?SpecCommit,
    ring_cps: ?[]const KVCacheSnapshot,
) ?PendingDiskFlush {
    const tokens = all_tokens[0..text_len];
    // The spec snapshots cover rows past a cut record.
    const cut = text_len < all_tokens.len;
    const mtp = if (cut) null else all_mtp;
    const had_error = mlx.errorPending();
    var snap = source_cache.snapshotRetained(types.arraysStream(arrays_on)) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("  [disk-cache] live snapshot failed: {s} — flushing the RAM entry instead\n", .{@errorName(err)});
        return null;
    };
    const owned_tokens = allocator.dupe(u32, tokens) catch {
        snap.deinit();
        return null;
    };
    var rec: PendingDiskFlush = .{
        .snapshot = snap,
        .tokens = owned_tokens,
        .tokens_hash = disk_format.hashTokens(owned_tokens),
        .has_tools = has_tools,
        .media = MediaStamp.of(vision_key, media_start),
        .media_chain = if (media_chain.len > 0) allocator.dupe(MediaSpan, media_chain) catch &.{} else &.{},
        .restored = restored,
    };
    if (ring_cps) |cps| rec.ring_cps = shareRingCpsUpTo(allocator, cps, std.math.maxInt(usize), null) catch null;
    if (ssm_cps) |cps| {
        rec.ssm_cps = cloneCheckpointsWithBank(allocator, cps, text_len, null, types.arraysStream(arrays_on)) catch blk: {
            mlx.dropLatchedErrorUnless(had_error);
            break :blk null;
        };
    }
    const quant = source_cache.config;
    const cap = @min(if (prompt_len == 0) text_len else prompt_len, text_len);
    if (bestCheckpointDonorInLean(entries, tokens, has_tools, vision_key, media_start, media_chain, quant, cap, 0)) |donor| inherit: {
        const limit = @min(donor.shared, cap);
        const donor_cps = entries[donor.idx].ssm_checkpoints.?;
        // A donor's QSA pooled bank and loop extra-pass QSA KV live only on its newest checkpoint,
        // which `cloneCheckpointsUpTo` drops whenever `limit < donor_bank.pos`. Slice the bank onto
        // the newest inherited checkpoint unless `rec.ssm_cps` already carries a bank at `>= limit`.
        const max_own_bank: usize = if (rec.ssm_cps) |own| blk: {
            var best: usize = 0;
            for (own) |*cp| if (!cp.isReleased() and checkpointHasQsaPooled(cp) and cp.pos > best) {
                best = cp.pos;
            };
            break :blk best;
        } else 0;
        const inherited = (if (max_own_bank < limit)
            cloneCheckpointsWithBank(allocator, donor_cps, limit, null, types.arraysStream(arrays_on))
        else
            cloneCheckpointsUpTo(allocator, donor_cps, limit, null)) catch {
            mlx.dropLatchedErrorUnless(had_error);
            break :inherit;
        } orelse break :inherit;
        rec.ssm_cps = mergeDiskCheckpoints(allocator, inherited, rec.ssm_cps) catch null;
        if (rec.ssm_cps) |cps| keepOnlyLatestQsaHistory(cps);
    }
    if (bestRingDonorIn(entries, tokens, has_tools, vision_key, media_start, media_chain, quant, cap)) |donor| inherit: {
        const inherited = (shareRingCpsUpTo(allocator, entries[donor.idx].ring_cps.?, donor.limit, null) catch break :inherit) orelse break :inherit;
        rec.ring_cps = mergeRingCps(allocator, inherited, rec.ring_cps) catch null;
    }
    if (mtp) |m2| {
        if (m2.cache.snapshot()) |ms| {
            rec.mtp = SpecSnap.ofCommit(m2, ms, types.arraysStream(arrays_on));
        } else |_| mlx.dropLatchedErrorUnless(had_error);
    }
    return rec;
}

/// Find the live RAM entry matching `(id, snapshot_gen)`, or null if replaced/evicted.
fn findEntryBySnapshot(entries: []Entry, id: u64, gen: u64) ?*Entry {
    if (id == 0) return null;
    for (entries) |*e| {
        if (e.id == id and e.snapshot_gen == gen) return e;
    }
    return null;
}

/// Verify a candidate disk entry has no queued writer chunks, no new write failures, and all chunk files on disk.
fn entryDurableOnDisk(d: *kv_disk_cache.DiskTier, disk_id: ?u64, errs_before: u64) bool {
    const id = disk_id orelse return false;
    if (d.entryWritesPending(id)) return false;
    if (d.writeErrors() != errs_before) return false;
    if (d.entryPoisoned(id)) return false;
    return d.entryWholeOnDisk(id);
}

/// Resolve the SSD entry id holding `e`'s state after persistence returned `.persisted`.
/// Validates `(has_tools, quant_config, vision_key, media_start)` and handles split-rows,
/// `points_hold_state`, ringed, and standard KV entries uniformly.
fn entryPersistedDiskId(d: *const kv_disk_cache.DiskTier, e: *const Entry) ?u64 {
    if (d.last_store_id) |id| return id;
    const text_len = diskTextLen(e.tokens.len, e.vision_key, e.media_start);
    if (text_len == 0) return null;
    const tokens = e.tokens[0..text_len];
    const media = MediaStamp.of(e.vision_key, e.media_start);
    const state_only = d.points_hold_state and !kv_disk_cache.anyInitialized(e.snapshot.entries);
    const kv_target: usize = if (state_only)
        @min(e.snapshot.step, tokens.len)
    else
        kv_disk_cache.persistTargetLen(e.snapshot.entries, e.snapshot.step, tokens.len);
    if (kv_target == 0) return null;
    const is_ringed = !state_only and e.snapshot.swa_ring_window > 0 and blk: {
        for (e.snapshot.entries) |*en| {
            if (en.initialized and en.ringed) break :blk true;
        }
        break :blk false;
    };
    for (d.entries.items) |*de| {
        if (de.poisoned) continue;
        if (!std.meta.eql(de.quant, e.quant_config)) continue;
        if (de.tokens.len < tokens.len or !std.mem.eql(u32, de.tokens[0..tokens.len], tokens)) continue;
        if (kv_disk_cache.DiskTier.commitShares(de, .{ .key = media.key, .start = media.start }) < tokens.len) continue;
        if (de.kv_len < kv_target) continue;
        if (state_only) {
            if (de.ssm_positions.len > 0) return de.id;
            continue;
        }
        if (is_ringed and de.rings.len == 0) continue;
        if (d.chunk_tokens == 0) continue;
        const want: usize = (@as(usize, de.kv_len) + d.chunk_tokens - 1) / d.chunk_tokens;
        if (de.chunk_bytes.len < want) continue;
        var whole = true;
        for (de.chunk_bytes[0..want]) |b| {
            if (b == 0) {
                whole = false;
                break;
            }
        }
        if (whole) return de.id;
    }
    return null;
}

/// Write one idle RAM entry to the SSD tier and verify durability; returns true when marked `spill_durable`.
fn spillOneIdleEntry(d: *kv_disk_cache.DiskTier, e: *Entry, errs_before: u64, s: mlx.mlx_stream) bool {
    defer if (mlx.engine.isStream(s)) mlx.engine.trim();
    const specs = entrySpecCommits(e);
    const media = MediaStamp.of(e.vision_key, e.media_start);
    d.last_store_id = null;
    const outcome = d.appendCommitWith(.{
        .kv_entries = e.snapshot.entries,
        .step = e.snapshot.step,
        .config = e.snapshot.config,
        .tokens = e.tokens,
        .has_tools = e.has_tools,
        .ssm_checkpoints = e.ssm_checkpoints,
        .mtp_snap = specs.mtp,
        .ring = ringCommitOf(&e.snapshot, e.ring_cps),
        .vision_key = media.key,
        .media_start = media.start,
        .restored = e.diskRestored(),
    }, s, .{}) catch |err| {
        log.warn("  [hot-cache] idle spill failed: {s} — entry stays resident\n", .{@errorName(err)});
        return false;
    };
    if (outcome != .persisted) return false;
    const disk_id = entryPersistedDiskId(d, e) orelse {
        log.warn("  [hot-cache] idle spill: the tier does not hold the full prefix — entry stays resident\n", .{});
        return false;
    };
    if (d.entryWritesPending(disk_id)) return false;
    if (d.writeErrors() != errs_before) {
        log.warn("  [hot-cache] idle spill: background write failed — entry stays resident\n", .{});
        return false;
    }
    if (!d.entryWholeOnDisk(disk_id)) {
        log.warn("  [hot-cache] idle spill: the persisted chunks do not match the index — entry stays resident\n", .{});
        return false;
    }
    e.disk_sync.markSpillDurable(disk_id);
    return true;
}

/// Write a `PendingDiskFlush` whole to `d`; frees and returns true only on `.persisted`.
fn flushPendingRecordImpl(allocator: std.mem.Allocator, pending_ptr: *PendingDiskFlush, d: *kv_disk_cache.DiskTier, s: mlx.mlx_stream) bool {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    // LIFO: `pending_ptr.deinit` frees snapshot handles before `trim()` returns their buffers to Metal.
    defer if (mlx.engine.isStream(s)) mlx.engine.trim();
    const p_mtp: ?kv_disk_cache.SpecCommit = if (pending_ptr.mtp) |*mm| .{
        .entries = mm.snapshot.entries,
        .step = mm.snapshot.step,
        .config = mm.snapshot.config,
        .base_pos = mm.base_pos,
        .head_aux = if (mm.head_aux) |*a| a else null,
        .head_pos_base = mm.head_pos_base,
        .head_marks = mm.head_marks.slice(),
    } else null;
    const outcome = d.appendCommitWith(.{
        .kv_entries = pending_ptr.snapshot.entries,
        .step = pending_ptr.snapshot.step,
        .config = pending_ptr.snapshot.config,
        .tokens = pending_ptr.tokens,
        .has_tools = pending_ptr.has_tools,
        .ssm_checkpoints = pending_ptr.ssm_cps,
        .mtp_snap = p_mtp,
        .ring = ringCommitOf(&pending_ptr.snapshot, pending_ptr.ring_cps),
        .vision_key = pending_ptr.media.key,
        .media_start = pending_ptr.media.start,
        .media_chain = pending_ptr.media_chain,
        .restored = pending_ptr.restored,
    }, s, .{ .whole = true }) catch |err| {
        log.warn("  [disk-cache] persist failed: {s}\n", .{@errorName(err)});
        return false;
    };
    switch (outcome) {
        .persisted => {
            pending_ptr.deinit(allocator);
            return true;
        },
        .partial, .skipped => return false,
    }
}

/// Release older RAM ring checkpoints whose files the SSD tier already holds.
fn releaseRingCpsToDiskIn(allocator: std.mem.Allocator, entries: []Entry, current_kv_bytes: *u64, d: *kv_disk_cache.DiskTier) void {
    for (entries) |*e| {
        if (e.checkout != null) continue;
        const cps = e.ring_cps orelse continue;
        if (cps.len <= RING_CHECKPOINT_RAM_KEEP) continue;
        const older = @min(cps.len - RING_CHECKPOINT_RAM_KEEP, RING_CHECKPOINT_MAX);
        var steps: [RING_CHECKPOINT_MAX]usize = undefined;
        var held: [RING_CHECKPOINT_MAX]bool = undefined;
        for (cps[0..older], steps[0..older]) |cp, *st| st.* = cp.step;
        const rule: MediaRule = .{ .vision_key = e.vision_key, .media_start = e.media_start, .chain = &.{} };
        d.ringPointsHeld(e.tokens, e.has_tools, e.quant_config, steps[0..older], held[0..older], rule.limits());
        var released: usize = 0;
        for (held[0..older]) |h| released += @intFromBool(h);
        if (released == 0) continue;
        const kept = allocator.alloc(KVCacheSnapshot, cps.len - released) catch continue;
        var n: usize = 0;
        var freed: u64 = 0;
        for (cps, 0..) |*cp, i| {
            if (i < older and held[i]) {
                freed += snapshotBytes(cp);
                cp.deinit();
            } else {
                kept[n] = cp.*;
                n += 1;
            }
        }
        allocator.free(cps);
        e.ring_cps = kept;
        e.kv_bytes -|= freed;
        current_kv_bytes.* -|= freed;
        log.info("  [hot-cache] released {d} ring checkpoints to the SSD tier ({d} kept in RAM)\n", .{ released, kept.len });
    }
}

fn writeThroughHybridImpl(
    d: *kv_disk_cache.DiskTier,
    media_chain: []const MediaSpan,
    kv_entries: []const trunk_mod.KVCacheEntry,
    config: kv_quant.KVQuantConfig,
    prompt: []const u32,
    has_tools: bool,
    media: MediaStamp,
    restored: ?kv_disk_cache.RestoredRows,
    cps: []SSMCheckpoint,
    live_ssm: []const SSMCacheEntry,
    flush_bound: u64,
    s: mlx.mlx_stream,
) void {
    if (live_ssm.len > 0 and cps.len == 0 and restored == null) return;
    // LIFO: drop lent views and settle checkpoints first, then return chunk/checkpoint scratch to Metal.
    defer if (mlx.engine.isStream(s)) mlx.engine.trim();
    const lent = cps.len > 0 and live_ssm.len > 0 and !checkpointHasQsaPooled(&cps[cps.len - 1]);
    if (lent) prefix_arch.aux.lendQsaHistoryToLatest(cps, live_ssm, s) catch |err| {
        log.warn("  [disk-cache] prefill write-through: QSA history not lent: {s}\n", .{@errorName(err)});
    };
    defer if (lent) prefix_arch.aux.dropQsaHistory(&cps[cps.len - 1]);
    const floor = prompt.len >= kv_disk_cache.MIN_PERSIST_TOKENS;
    _ = d.appendCommitWith(.{
        .kv_entries = kv_entries,
        .step = prompt.len,
        .config = config,
        .tokens = prompt,
        .has_tools = has_tools,
        .ssm_checkpoints = if (cps.len > 0) cps else null,
        .vision_key = media.key,
        .media_start = media.start,
        .media_chain = media_chain,
        .restored = restored,
    }, s, .{ .flush_bound = flush_bound }) catch |err| {
        log.warn("  [disk-cache] prefill write-through failed: {s}\n", .{@errorName(err)});
    };
    if (floor) d.settleCheckpoints(d.last_store_id, cps);
}

/// Flush the newest non-checked-out RAM entry to `d`; returns true if more pieces remain (`disk_dirty`).
fn flushNewestEntryToDisk(
    allocator: std.mem.Allocator,
    arrays_on: ?mlx.mlx_stream,
    entries: []Entry,
    d: *kv_disk_cache.DiskTier,
    s: mlx.mlx_stream,
) bool {
    var newest_idx: ?usize = null;
    var newest_used: u64 = 0;
    for (entries, 0..) |*e, i| {
        if (e.checkout != null) continue;
        if (newest_idx == null or e.last_used > newest_used) {
            newest_used = e.last_used;
            newest_idx = i;
        }
    }
    const newest = &entries[newest_idx orelse return false];
    const text_len = diskTextLen(newest.tokens.len, newest.vision_key, newest.media_start);
    const media = MediaStamp.of(newest.vision_key, newest.media_start);
    if (text_len == 0) return false;
    const tokens = newest.tokens[0..text_len];
    const text = textCheckpointsAlloc(allocator, arrays_on, newest.ssm_checkpoints, text_len, newest.tokens.len) orelse return false;
    defer text.deinit(allocator);
    const specs: EntrySpecs = if (text.cut) .{} else entrySpecCommits(newest);
    const mtp_spec = specs.mtp;
    const complete = d.appendCommitWith(.{
        .kv_entries = newest.snapshot.entries,
        .step = newest.snapshot.step,
        .config = newest.snapshot.config,
        .tokens = tokens,
        .has_tools = newest.has_tools,
        .ssm_checkpoints = text.list,
        .mtp_snap = mtp_spec,
        .ring = ringCommitOf(&newest.snapshot, newest.ring_cps),
        .vision_key = media.key,
        .media_start = media.start,
    }, s, .{}) catch |err| {
        log.warn("  [disk-cache] persist failed: {s}\n", .{@errorName(err)});
        return false;
    };
    if (d.last_store_id) |sid| newest.disk_sync.noteStaged(sid);
    return !complete.nothingPending();
}

fn validateHooks(comptime HotPrefixCache: type) void {
    const required_fields = .{
        "allocator",
        "entries",
        "max_entries",
        "max_kv_bytes",
        "ssm_checkpoint_max",
        "current_kv_bytes",
        "counter",
        "disk",
        "arrays_on",
        "disk_dirty",
        "qsa_history_required",
        "cp_thin",
        "ram_enabled",
        "ssd_first",
        "ssd_idle_mem",
        "session_floor",
        "pending_disk",
        "disk_only_written_id",
        "disk_only_written_seq",
        "lazy_disk_persist",
        "lazy_deferred_commits",
        "lazy_eviction_spills",
        "lazy_flush_writes",
        "deferred_evicts",
    };
    inline for (required_fields) |field| {
        if (!@hasField(HotPrefixCache, field)) {
            @compileError("prefix_cache_commit.Ops: HotPrefixCache missing required field '" ++ field ++ "'");
        }
    }
}

pub fn Ops(comptime HotPrefixCache: type, comptime restoreMoveEnabled: fn () bool) type {
    const evict = prefix_cache_evict.Ops(HotPrefixCache, restoreMoveEnabled);
    return struct {
        comptime {
            validateHooks(HotPrefixCache);
        }

        /// Does a commit record the live state for the SSD tier (`pending_disk`)? Wherever the flush
        /// lands it whole: SSD-first, or a tier with the background writer — except under lazy RAM
        /// persistence, where RAM-retained entries stay dirty in RAM until eviction, idle, or shutdown.
        pub fn capturesLiveForDisk(self: *const HotPrefixCache) bool {
            const d = if (self.disk) |*dd| dd else return false;
            if (d.kvp_required) return true;
            if (self.lazyDiskPersist()) return false;
            return self.ssd_first or d.writer != null;
        }

        pub fn commit(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool) !CommitStatus {
            return commitWithMeta(self, source_cache, tokens, has_tools, .{});
        }

        pub fn commitWithMeta(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, meta: types.CommitMeta) !CommitStatus {
            return commitWithMediaStateMeta(self, source_cache, tokens, has_tools, 0, 0, null, null, null, tokens.len, meta);
        }

        pub fn commitWithSsm(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit) !CommitStatus {
            return commitWithState(self, source_cache, tokens, has_tools, 0, ssm_cps, mtp);
        }

        pub fn commitWithState(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit) !CommitStatus {
            return commitWithMediaState(self, source_cache, tokens, has_tools, vision_key, 0, null, ssm_cps, mtp, tokens.len);
        }

        pub fn commitWithMediaState(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize) !CommitStatus {
            return commitWithMediaStateMeta(self, source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, .{});
        }

        pub fn commitWithMediaStateMeta(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, meta: types.CommitMeta) !CommitStatus {
            return commitWithRingMeta(self, source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, .{}, meta);
        }

        pub fn commitWithRing(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, ring_cps: SlotRingCps) !CommitStatus {
            return commitWithRingMeta(self, source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps, .{});
        }

        pub fn commitWithRingMeta(self: *HotPrefixCache, source_cache: *const KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, ring_cps: SlotRingCps, meta: types.CommitMeta) !CommitStatus {
            return commitImpl(self, source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps, meta);
        }

        pub fn commitImpl(
            self: *HotPrefixCache,
            source_cache: *const KVCache,
            tokens: []const u32,
            has_tools: bool,
            vision_key: u64,
            cache_key: u64,
            media_start: ?usize,
            all_cps: ?[]SSMCheckpoint,
            mtp: ?SpecCommit,
            prompt_len: usize,
            ring_cps: SlotRingCps,
            meta: types.CommitMeta,
        ) !CommitStatus {
            const owned_wide = if (mlx.engine.isStream(types.arraysStream(self.arrays_on))) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            const end_note = meta.end_note;
            const restored = meta.restored;
            const media_chain = meta.media_chain;
            const commit_slot = meta.slot_id;
            var new_rings = ownRingCps(self.allocator, ring_cps);
            defer if (new_rings) |r| freeRingCps(self.allocator, r);
            var new_ring_bytes = ringCpsBytes(new_rings);
            const quant_config = source_cache.config;
            const ssm_cps = all_cps;
            const ssm_cps_cap: usize = 0;

            // Never commit a cache whose shared KV views were already released (step > 0 with zero
            // initialized layers and no SSM/points_hold_state checkpoints):
            // doing so would overwrite a valid prefix entry with an uninitialized 0-byte snapshot.
            const has_ssm_cps = if (ssm_cps) |cps| cps.len > 0 else false;
            if (source_cache.step > 0 and source_cache.entries.len > 0 and !has_ssm_cps) {
                const any_init = for (source_cache.entries) |e| {
                    if (e.initialized) break true;
                } else false;
                if (!any_init) {
                    if (ssm_cps) |cps| {
                        for (cps) |*cp| cp.deinit(self.allocator);
                        self.allocator.free(cps);
                    }
                    return .declined;
                }
            }

            const init_media = effectiveCommitMedia(media_start, vision_key, media_chain, tokens.len);
            var eff_media_start = init_media.start;
            var eff_vision_key = init_media.vision_key;
            var eff_media_chain = init_media.chain;

            const disk_len = diskTextLen(tokens.len, eff_vision_key, eff_media_start);
            const lazy_disk = self.lazyDiskPersist();
            var record_taken = false;
            var oversized_pending = false;
            if (capturesLiveForDisk(self) and disk_len > 0) {
                capturePendingDisk(self, source_cache, tokens, disk_len, has_tools, eff_vision_key, eff_media_start, eff_media_chain, restored, prompt_len, ssm_cps, mtp, new_rings);
                record_taken = self.pending_disk != null;
                if (record_taken) self.disk_dirty = true;
            }
            errdefer if (record_taken or oversized_pending) if (self.pending_disk) |*p| {
                p.deinit(self.allocator);
                self.pending_disk = null;
                self.disk_dirty = false;
            };

            const kvp_disk_only = if (self.disk) |*d| d.kvp_required else false;
            if (!self.ram_enabled or kvp_disk_only) {
                self.disk_only_written_id = null;
                self.disk_only_written_seq = 0;
                if (ssm_cps) |cps| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    self.allocator.free(cps);
                }
                if (self.pending_disk == null) return .declined;
                self.disk_dirty = true;
                return .{ .disk_only = tokens.len };
            }
            const hot_keeps_newest = self.pending_disk != null;
            const record_text: usize = disk_len;

            var replace_idx = findReplaceTarget(self.entries.items, tokens, has_tools, eff_vision_key, quant_config, commit_slot);

            var new_snap = (if (record_taken) self.pending_disk.?.snapshot.share() else source_cache.snapshotRetained(types.arraysStream(self.arrays_on))) catch |err| {
                if (ssm_cps) |cps| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    const full = disk_format.fullSlice(SSMCheckpoint, cps, ssm_cps_cap);
                    if (full.len > 0) self.allocator.free(full);
                }
                return err;
            };
            const spec_snaps = snapshotOptionalSpecs(self.arrays_on, mtp);
            var new_mtp = spec_snaps.mtp;
            var new_mtp_bytes = spec_snaps.mtp_bytes;

            var new_kv_bytes = snapshotBytes(&new_snap);
            // If an arch shares growing rows across checkpoints (`lean_points`, e.g. Mistral 5
            // holding both prompt-end and decode-end checkpoints), lean older points before
            // comparing against `max_kv_bytes` whenever the newest full point alone fits the
            // budget. Leaving both full here would double-bill the rows, falsely tripping the
            // oversized trim/lazy-spill path; conversely, skipping lean when the newest full
            // point itself exceeds `max_kv_bytes` preserves the older full point for trim fallback.
            const base_bytes = new_kv_bytes + new_mtp_bytes + new_ring_bytes;
            var eff_cps = ssm_cps;
            var eff_cap = ssm_cps_cap;
            if (self.lean_points != null) if (eff_cps) |cps| {
                var full_count: usize = 0;
                var newest_full_bytes: u64 = 0;
                for (cps) |*cp| {
                    if (!cp.lean and !cp.isReleased() and cp.layers.len > 0) {
                        full_count += 1;
                        newest_full_bytes = ssmCheckpointBytes(cp);
                    }
                }
                if (full_count > 1 and (self.max_kv_bytes == 0 or base_bytes +| newest_full_bytes <= self.max_kv_bytes)) {
                    leanPointsCapAlloc(self.allocator, self.lean_points, &eff_cps, &eff_cap);
                }
            };
            var new_ssm_bytes: u64 = 0;
            if (eff_cps) |cps| {
                for (cps) |*cp| new_ssm_bytes += ssmCheckpointBytes(cp);
            }
            var new_bytes = base_bytes + new_ssm_bytes;
            var eff_tokens = tokens;
            if (self.max_kv_bytes > 0 and new_bytes > self.max_kv_bytes) {
                // Capture full untrimmed prefix before trimming/declining; do NOT gate on `pending_disk == null`,
                // so consecutive oversized commits (e.g. two cancels culled in one pass) flush the prior record first.
                if (lazy_disk and !oversized_pending and disk_len >= kv_disk_cache.MIN_PERSIST_TOKENS) {
                    capturePendingDisk(self, source_cache, tokens, disk_len, has_tools, eff_vision_key, eff_media_start, eff_media_chain, restored, prompt_len, eff_cps, mtp, new_rings);
                    if (self.pending_disk != null) {
                        self.disk_dirty = true;
                        oversized_pending = true;
                    }
                }
                var trimmed_ok = false;
                var decline: TrimDecline = .no_restorable_prefix;
                var decline_err: ?anyerror = null;
                var limit = if (eff_media_start) |ms|
                    @min(tokens.len, ms)
                else if (eff_vision_key != 0)
                    (if (eff_media_chain.len > 0) @min(tokens.len, eff_media_chain[0].start) else 0)
                else
                    tokens.len;
                var inputs_logged = false;
                trim_blk: while (true) {
                    const row_bytes = snapshotRowBytes(&new_snap);
                    const ring_bytes = ringedBytes(&new_snap);
                    var ring_cp: ?*const KVCacheSnapshot = null;
                    const tl_opt = if (ring_bytes > 0) blk: {
                        const rt = ringTrimLen(self.max_kv_bytes, limit, row_bytes, tokens.len, ring_bytes, new_rings orelse &.{}) orelse break :blk null;
                        if (rt.cp) |k| ring_cp = &new_rings.?[k];
                        break :blk rt.len;
                    } else if (row_bytes == 0 and eff_cps != null and prefix_cache_evict.checkpointRowBytes(eff_cps) > 0)
                        prefix_cache_evict.trimLenForRowHoldingBudget(self.max_kv_bytes, limit, eff_cps.?, self.cp_thin != .min_span)
                    else
                        evict.trimLenForBudget(self, self.max_kv_bytes, limit, row_bytes, eff_cps);
                    if (!inputs_logged) {
                        inputs_logged = true;
                        logTrimInputs(tokens.len, row_bytes, self.max_kv_bytes, eff_cps, tl_opt, self.cp_thin != .min_span);
                    }
                    const tl = tl_opt orelse break :trim_blk;
                    if (replace_idx) |idx| {
                        if (self.entries.items[idx].checkout == null and self.entries.items[idx].tokens.len >= tl) {
                            self.disk_only_written_id = null;
                            self.disk_only_written_seq = 0;
                            if (!oversized_pending) spillDeclinedToDisk(self, &new_snap, tokens, diskTextLen(tokens.len, eff_vision_key, eff_media_start), has_tools, MediaStamp.of(eff_vision_key, eff_media_start), eff_cps, new_rings);
                            var discarded = new_snap;
                            discarded.deinit();
                            if (new_mtp) |*m3| m3.deinit();
                            if (eff_cps) |cps| {
                                for (cps) |*cp| cp.deinit(self.allocator);
                                const full = disk_format.fullSlice(SSMCheckpoint, cps, eff_cap);
                                if (full.len > 0) self.allocator.free(full);
                            }
                            log.info("  [hot-cache] kept resident {d}-token prefix; oversized candidate ({d} tokens, {d:.2} MB > {d:.2} MB budget) trims no further\n", .{
                                self.entries.items[idx].tokens.len,
                                tokens.len,
                                @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                                @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                            });
                            return .{ .kept_resident = self.entries.items[idx].tokens.len };
                        }
                    }
                    const had_trim_err = mlx.errorPending();
                    var cand_snap = new_snap.trimmedCopy(tl, ring_cp, types.arraysStream(self.arrays_on)) catch |err| {
                        mlx.dropLatchedErrorUnless(had_trim_err);
                        decline = .snapshot_copy_failed;
                        decline_err = err;
                        if (self.cp_thin == .min_span) break :trim_blk;
                        log.warn("  [hot-cache] trimmed copy to {d} tokens failed: {s}; retrying at the next-lower checkpoint\n", .{ tl, @errorName(err) });
                        if (tl == 0) break :trim_blk;
                        limit = tl - 1;
                        continue;
                    };
                    var cand_cps = eff_cps;
                    var cand_cap = eff_cap;
                    if (eff_cps) |cps| {
                        cand_cps = truncateCheckpointsCap(self.allocator, cps, eff_cap, tl, types.arraysStream(self.arrays_on)) catch |err| {
                            mlx.dropLatchedErrorUnless(had_trim_err);
                            cand_snap.deinit();
                            decline = switch (err) {
                                error.QsaHistorySliceFailed => .qsa_history_slice_failed,
                                error.CheckpointListCopyFailed => .checkpoint_list_copy_failed,
                            };
                            decline_err = err;
                            break :trim_blk;
                        };
                        cand_cap = 0;
                    }
                    new_snap.deinit();
                    new_snap = cand_snap;
                    eff_cps = cand_cps;
                    eff_cap = cand_cap;
                    if (new_mtp) |*m3| {
                        m3.deinit();
                        new_mtp = null;
                        new_mtp_bytes = 0;
                    }
                    eff_tokens = tokens[0..tl];
                    const trimmed_media = effectiveCommitMedia(eff_media_start, eff_vision_key, eff_media_chain, tl);
                    if (trimmed_media.start != eff_media_start or trimmed_media.vision_key != eff_vision_key or trimmed_media.chain.len != eff_media_chain.len) {
                        eff_media_start = trimmed_media.start;
                        eff_vision_key = trimmed_media.vision_key;
                        eff_media_chain = trimmed_media.chain;
                        replace_idx = replaceIdxAfterMediaTrim(self.entries.items, replace_idx, commit_slot);
                    }
                    new_kv_bytes = snapshotBytes(&new_snap);
                    new_ssm_bytes = 0;
                    if (eff_cps) |cps| {
                        for (cps) |*cp| new_ssm_bytes += ssmCheckpointBytes(cp);
                    }
                    if (new_rings) |r| {
                        new_rings = ringCpsUpTo(self.allocator, r, if (ring_cp != null) tl - 1 else tl);
                        new_ring_bytes = ringCpsBytes(new_rings);
                    }
                    new_bytes = new_kv_bytes + new_ssm_bytes + new_ring_bytes;
                    log.info("  [hot-cache] trimmed oversized entry to {d}/{d} tokens ({d:.2} MB before checkpoint shedding; {d:.2} MB budget)\n", .{
                        tl,
                        tokens.len,
                        @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                        @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                    });
                    trimmed_ok = true;
                    break;
                }
                if (!trimmed_ok) {
                    self.disk_only_written_id = null;
                    self.disk_only_written_seq = 0;
                    if (!oversized_pending) spillDeclinedToDisk(self, &new_snap, tokens, diskTextLen(tokens.len, eff_vision_key, eff_media_start), has_tools, MediaStamp.of(eff_vision_key, eff_media_start), eff_cps, new_rings);
                    var discarded_snap = new_snap;
                    discarded_snap.deinit();
                    if (new_mtp) |*m3| m3.deinit();
                    if (eff_cps) |cps| {
                        for (cps) |*cp| cp.deinit(self.allocator);
                        const full = disk_format.fullSlice(SSMCheckpoint, cps, eff_cap);
                        if (full.len > 0) self.allocator.free(full);
                    }
                    const err_sep: []const u8 = if (decline_err != null) ": " else "";
                    const err_name: []const u8 = if (decline_err) |e| @errorName(e) else "";
                    log.info("  [hot-cache] skipped oversized entry ({d} tokens, {d:.2} MB > {d:.2} MB budget): {s}{s}{s}\n", .{
                        tokens.len,
                        @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                        @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                        decline.reason(),
                        err_sep,
                        err_name,
                    });
                    return .declined;
                }
            }
            const tokens_owned = self.allocator.dupe(u32, eff_tokens) catch |err| {
                var snap = new_snap;
                snap.deinit();
                if (new_mtp) |*m3| m3.deinit();
                if (eff_cps) |cps| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    const full = disk_format.fullSlice(SSMCheckpoint, cps, eff_cap);
                    if (full.len > 0) self.allocator.free(full);
                }
                return err;
            };

            if (replace_idx == null) inherit: {
                const prompt_cap = @min(if (prompt_len == 0) eff_tokens.len else prompt_len, eff_tokens.len);
                const donor = bestCheckpointDonorInLean(self.entries.items, eff_tokens, has_tools, eff_vision_key, eff_media_start, eff_media_chain, quant_config, prompt_cap, maxRowHolderPos(eff_cps)) orelse
                    break :inherit;
                const budget: ?u64 = if (self.max_kv_bytes == 0)
                    null
                else if (new_bytes >= self.max_kv_bytes)
                    break :inherit
                else
                    self.max_kv_bytes - new_bytes;
                const donor_cps = self.entries.items[donor.idx].ssm_checkpoints.?;
                const inherit_limit = @min(donor.shared, prompt_cap);
                // When the SSD record already captured donor checkpoints (`hot_keeps_newest`) and this turn's own
                // live checkpoints strictly above `inherit_limit` already fill `CHECKPOINT_HOT_KEPT`, any inherited
                // donor checkpoint would be immediately discarded by `keepNewestCheckpoints` below — skip the GPU slice.
                if (hot_keeps_newest and eff_media_start == null and eff_vision_key == 0 and inherit_limit <= record_text) {
                    if (eff_cps) |own| {
                        var above: usize = 0;
                        for (own) |*cp| {
                            if (!cp.isReleased() and cp.pos > inherit_limit) above += 1;
                        }
                        if (above >= CHECKPOINT_HOT_KEPT) break :inherit;
                    }
                }
                const had_inherit_err = mlx.errorPending();
                const cloned = (cloneCheckpointsWithBank(self.allocator, donor_cps, inherit_limit, budget, types.arraysStream(self.arrays_on)) catch |err| {
                    mlx.dropLatchedErrorUnless(had_inherit_err);
                    log.warn("  [hot-cache] checkpoint inheritance failed: {s}\n", .{@errorName(err)});
                    break :inherit;
                }) orelse break :inherit;
                if (eff_cps) |own| {
                    const merged = mergeCheckpointListsCap(self, cloned, 0, own, eff_cap) catch |err| {
                        log.warn("  [hot-cache] checkpoint merge failed: {s}\n", .{@errorName(err)});
                        eff_cps = null;
                        eff_cap = 0;
                        new_bytes -= new_ssm_bytes;
                        new_ssm_bytes = 0;
                        break :inherit;
                    };
                    if (merged) |m| {
                        eff_cps = m;
                        eff_cap = 0;
                    } else {
                        eff_cps = null;
                        eff_cap = 0;
                        new_bytes -= new_ssm_bytes;
                        new_ssm_bytes = 0;
                        break :inherit;
                    }
                } else {
                    eff_cps = cloned;
                    eff_cap = 0;
                }
                leanPointsCapAlloc(self.allocator, self.lean_points, &eff_cps, &eff_cap);
                if (eff_cps == null) {
                    new_bytes -= new_ssm_bytes;
                    new_ssm_bytes = 0;
                    break :inherit;
                }
                if (eff_cps) |cps| {
                    if (takeCpsIfQsaBankCap(self, cps, eff_cap)) |kept| {
                        eff_cps = kept;
                    } else {
                        eff_cps = null;
                        eff_cap = 0;
                        new_bytes -= new_ssm_bytes;
                        new_ssm_bytes = 0;
                        break :inherit;
                    }
                }
                var inherited_bytes: u64 = 0;
                for (eff_cps.?) |*cp| inherited_bytes += ssmCheckpointBytes(cp);
                new_bytes = new_bytes - new_ssm_bytes + inherited_bytes;
                new_ssm_bytes = inherited_bytes;
                log.info("  [hot-cache] inherited {d} checkpoints (<= {d} tokens) from a shared prefix\n", .{
                    eff_cps.?.len,
                    inherit_limit,
                });
            }

            if (replace_idx == null) ring_inherit: {
                const cap = @min(if (prompt_len == 0) eff_tokens.len else prompt_len, eff_tokens.len);
                const donor = bestRingDonor(self, eff_tokens, has_tools, eff_vision_key, eff_media_start, eff_media_chain, quant_config, cap) orelse
                    break :ring_inherit;
                const budget: ?u64 = if (self.max_kv_bytes == 0)
                    null
                else if (new_bytes >= self.max_kv_bytes)
                    break :ring_inherit
                else
                    self.max_kv_bytes - new_bytes;
                const inherited = (shareRingCpsUpTo(self.allocator, self.entries.items[donor.idx].ring_cps.?, donor.limit, budget) catch |err| {
                    log.warn("  [hot-cache] ring checkpoint inheritance failed: {s}\n", .{@errorName(err)});
                    break :ring_inherit;
                }) orelse break :ring_inherit;
                const merged = mergeRingCps(self.allocator, inherited, new_rings);
                new_rings = merged catch |err| blk: {
                    log.warn("  [hot-cache] ring checkpoint merge failed: {s}\n", .{@errorName(err)});
                    break :blk null;
                };
                const merged_bytes = ringCpsBytes(new_rings);
                new_bytes = new_bytes - new_ring_bytes + merged_bytes;
                new_ring_bytes = merged_bytes;
                log.info("  [hot-cache] inherited ring checkpoints (<= {d} tokens) from a shared prefix\n", .{donor.limit});
            }

            if (replace_idx) |idx| {
                const e = &self.entries.items[idx];
                const old_tokens_len = e.tokens.len;
                const keep_old_limit = replaceKeepLimit(e, eff_tokens, eff_vision_key, eff_media_start, eff_media_chain, quant_config);

                var merged_cps_cap: usize = 0;
                var merged_cps: ?[]SSMCheckpoint = blk: {
                    var old = e.ssm_checkpoints orelse {
                        merged_cps_cap = eff_cap;
                        break :blk eff_cps;
                    };
                    var old_cap = e.ssm_checkpoints_cap;
                    e.ssm_checkpoints = null;
                    e.ssm_checkpoints_cap = 0;
                    if (keep_old_limit == 0) {
                        for (old) |*cp| cp.deinit(self.allocator);
                        const full_old = disk_format.fullSlice(SSMCheckpoint, old, old_cap);
                        if (full_old.len > 0) self.allocator.free(full_old);
                        merged_cps_cap = eff_cap;
                        break :blk eff_cps;
                    }
                    if (keep_old_limit < old_tokens_len) {
                        old = truncateCheckpointsCap(self.allocator, old, old_cap, keep_old_limit, types.arraysStream(self.arrays_on)) catch |err| {
                            for (old) |*cp| cp.deinit(self.allocator);
                            const full_old = disk_format.fullSlice(SSMCheckpoint, old, old_cap);
                            if (full_old.len > 0) self.allocator.free(full_old);
                            if (eff_cps) |ncps| {
                                for (ncps) |*cp| cp.deinit(self.allocator);
                                const full_new = disk_format.fullSlice(SSMCheckpoint, ncps, eff_cap);
                                if (full_new.len > 0) self.allocator.free(full_new);
                            }
                            self.allocator.free(tokens_owned);
                            var snap = new_snap;
                            snap.deinit();
                            if (new_mtp) |*m3| m3.deinit();
                            evict.evictAtNoSpill(self, idx, "checkpoint trim failed");
                            return err;
                        };
                        old_cap = 0;
                        if (old.len == 0) {
                            self.allocator.free(old);
                            merged_cps_cap = eff_cap;
                            break :blk eff_cps;
                        }
                    }
                    const new = eff_cps orelse {
                        merged_cps_cap = old_cap;
                        break :blk old;
                    };
                    break :blk mergeCheckpointListsCap(self, old, old_cap, new, eff_cap) catch |err| {
                        self.allocator.free(tokens_owned);
                        var snap = new_snap;
                        snap.deinit();
                        if (new_mtp) |*m3| m3.deinit();
                        evict.evictAtNoSpill(self, idx, "checkpoint merge failed");
                        return err;
                    };
                };

                self.allocator.free(e.tokens);
                e.snapshot.deinit();
                if (e.mtp) |*m4| m4.deinit();
                e.mtp = null;
                var old_rings = e.ring_cps;
                e.ring_cps = null;
                if (old_rings) |r| {
                    if (keep_old_limit == 0) {
                        freeRingCps(self.allocator, r);
                        old_rings = null;
                    } else if (keep_old_limit < old_tokens_len) {
                        old_rings = ringCpsUpTo(self.allocator, r, keep_old_limit);
                    }
                }
                const merged_rings = mergeRingCps(self.allocator, old_rings, new_rings);
                new_rings = null;
                e.ring_cps = merged_rings catch |err| blk: {
                    log.warn("  [hot-cache] ring checkpoint merge failed: {s}\n", .{@errorName(err)});
                    break :blk null;
                };
                const ring_bytes = ringCpsBytes(e.ring_cps);
                self.current_kv_bytes -|= e.kv_bytes;

                if (hot_keeps_newest) {
                    keepNewestCheckpointsCap(self, &merged_cps, &merged_cps_cap, record_text);
                } else {
                    boundCheckpointListCapAlloc(self.allocator, self.ssm_checkpoint_max, self.cp_thin, self.arrays_on, self.qsa_history_required, &merged_cps, &merged_cps_cap);
                }
                leanPointsCapAlloc(self.allocator, self.lean_points, &merged_cps, &merged_cps_cap);
                var merged_ssm_bytes: u64 = 0;
                if (merged_cps) |cps| {
                    for (cps) |*cp| merged_ssm_bytes += ssmCheckpointBytes(cp);
                }
                e.tokens = tokens_owned;
                e.stampHead();
                e.tokens_hash = disk_format.hashTokens(tokens_owned);
                e.snapshot = new_snap;
                e.snapshot_gen = types.bumpCounter(&self.counter);
                if (e.id == 0) e.id = types.bumpCounter(&self.counter);
                e.has_tools = has_tools;
                e.vision_key = eff_vision_key;
                e.cache_key = cache_key;
                e.media_start = eff_media_start;
                e.quant_config = quant_config;
                e.end_note = end_note;
                const ssd_already_covers = if (restored) |r| eff_tokens.len <= r.rows else false;
                const entry_dirty = lazy_disk and !oversized_pending and !ssd_already_covers and diskTextLen(eff_tokens.len, eff_vision_key, eff_media_start) >= kv_disk_cache.MIN_PERSIST_TOKENS;
                const kept_restored: ?kv_disk_cache.RestoredRows = if (e.diskRestored()) |dr|
                    if (dr.rows <= keep_old_limit) dr else null
                else
                    null;
                e.disk_sync = types.DiskSync.forCommit(entry_dirty, restored orelse kept_restored);
                e.kv_bytes = new_kv_bytes + merged_ssm_bytes + new_mtp_bytes + ring_bytes;
                e.ssm_checkpoints = merged_cps;
                e.ssm_checkpoints_cap = merged_cps_cap;
                e.ssm_bytes = merged_ssm_bytes;
                e.mtp = new_mtp;
                e.mtp_bytes = new_mtp_bytes;
                endCheckout(e);
                const replaced_used = types.bumpCounter(&self.counter);
                const replaced_id = e.id;
                const replaced_gen = e.snapshot_gen;
                e.last_used = replaced_used;
                evict.recordHit(self, idx);
                self.disk_only_written_id = null;
                self.disk_only_written_seq = 0;
                self.current_kv_bytes += e.kv_bytes;
                if (self.max_kv_bytes > 0) {
                    while (self.current_kv_bytes > self.max_kv_bytes and self.entries.items.len > 1) {
                        if (!evict.reclaimFromLruProtecting(self, "byte budget", null, replaced_used, self.current_kv_bytes - self.max_kv_bytes)) break;
                    }
                    // Skip destructive checkpoint shedding if the replaced entry still cannot fit afterward,
                    // so self-eviction lazy-spills its merged checkpoints intact to SSD.
                    const rep_unfit = if (self.current_kv_bytes > self.max_kv_bytes)
                        if (findEntryBySnapshot(self.entries.items, replaced_id, replaced_gen)) |rep|
                            self.current_kv_bytes -| evict.sheddableCheckpointBytes(rep) > self.max_kv_bytes
                        else
                            false
                    else
                        false;
                    if (!rep_unfit) evict.shedCheckpointsToFit(self);
                    while (self.current_kv_bytes > self.max_kv_bytes and self.entries.items.len > 0) {
                        if (!evict.evictOneLruProgress(self, "byte budget", null)) break;
                    }
                }
                const retained = findEntryBySnapshot(self.entries.items, replaced_id, replaced_gen) != null;
                if (!retained) {
                    // Self-evicted under the byte budget: report `.declined` and skip `lazy_deferred_commits`.
                    types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
                    return .declined;
                }
                if (record_taken or oversized_pending) if (self.pending_disk) |*p| {
                    p.ram_entry_id = replaced_id;
                    p.ram_snapshot_gen = replaced_gen;
                };
                if (self.disk != null and !lazy_disk) {
                    self.disk_dirty = true;
                } else if (entry_dirty) {
                    self.lazy_deferred_commits += 1;
                }
                types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
                return .{ .ok = eff_tokens.len };
            }

            if (hot_keeps_newest) {
                keepNewestCheckpointsCap(self, &eff_cps, &eff_cap, record_text);
            } else if (eff_cps != null) {
                boundCheckpointListCapAlloc(self.allocator, self.ssm_checkpoint_max, self.cp_thin, self.arrays_on, self.qsa_history_required, &eff_cps, &eff_cap);
            }
            leanPointsCapAlloc(self.allocator, self.lean_points, &eff_cps, &eff_cap);
            if (self.lean_points != null and (eff_cps == null or eff_cps.?.len == 0) and new_rings == null) {
                const any_kv_init = for (new_snap.entries) |e| {
                    if (e.initialized) break true;
                } else false;
                if (!any_kv_init) {
                    self.allocator.free(tokens_owned);
                    var discarded_snap = new_snap;
                    discarded_snap.deinit();
                    if (new_mtp) |*m3| m3.deinit();
                    return .declined;
                }
            }
            {
                var kept_bytes: u64 = 0;
                if (eff_cps) |cps| for (cps) |*cp| {
                    kept_bytes += ssmCheckpointBytes(cp);
                };
                new_bytes = (new_bytes -| new_ssm_bytes) + kept_bytes;
                new_ssm_bytes = kept_bytes;
            }
            const ssd_already_covers = if (restored) |r| eff_tokens.len <= r.rows else false;
            const incoming_dirty = lazy_disk and !oversized_pending and !ssd_already_covers and diskTextLen(eff_tokens.len, eff_vision_key, eff_media_start) >= kv_disk_cache.MIN_PERSIST_TOKENS;
            const incoming_id = types.bumpCounter(&self.counter);
            const incoming_gen = types.bumpCounter(&self.counter);
            self.disk_only_written_id = null;
            self.disk_only_written_seq = 0;
            const incoming_head = types.entryHead(tokens_owned);
            const incoming: Entry = .{
                .tokens = tokens_owned,
                .head = incoming_head.ids,
                .head_len = incoming_head.len,
                .tokens_hash = disk_format.hashTokens(tokens_owned),
                .has_tools = has_tools,
                .vision_key = eff_vision_key,
                .cache_key = cache_key,
                .media_start = eff_media_start,
                .snapshot = new_snap,
                .id = incoming_id,
                .snapshot_gen = incoming_gen,
                .last_used = types.bumpCounter(&self.counter),
                .quant_config = quant_config,
                .disk_sync = types.DiskSync.forCommit(incoming_dirty, restored),
                .end_note = end_note,
                .kv_bytes = new_bytes,
                .ssm_checkpoints = eff_cps,
                .ssm_checkpoints_cap = eff_cap,
                .ssm_bytes = new_ssm_bytes,
                .mtp = new_mtp,
                .mtp_bytes = new_mtp_bytes,
                .ring_cps = new_rings,
            };
            new_rings = null;
            if (!try evict.retainNewEntry(self, incoming)) return .declined;
            if (record_taken or oversized_pending) if (self.pending_disk) |*p| {
                p.ram_entry_id = incoming_id;
                p.ram_snapshot_gen = incoming_gen;
            };
            if (self.max_kv_bytes > 0) evict.shedCheckpointsToFit(self);
            if (self.disk != null and !lazy_disk) {
                self.disk_dirty = true;
            } else if (incoming_dirty) {
                self.lazy_deferred_commits += 1;
            }
            types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
            return .{ .ok = eff_tokens.len };
        }

        pub fn spillDeclinedToDisk(
            self: *HotPrefixCache,
            snap: *const KVCacheSnapshot,
            all_tokens: []const u32,
            text_len: usize,
            has_tools: bool,
            media: MediaStamp,
            all_cps: ?[]SSMCheckpoint,
            ring_cps: ?[]const KVCacheSnapshot,
        ) void {
            const d = if (self.disk) |*dd| dd else return;
            if (self.qsa_history_required) d.qsa_history_required = true;
            if (text_len == 0) return;
            const tokens = all_tokens[0..text_len];
            const text = textCheckpoints(self, all_cps, text_len, all_tokens.len) orelse return;
            defer text.deinit(self.allocator);
            const cps = text.list;
            if (capturesLiveForDisk(self)) {
                if (self.pending_disk != null) self.disk_dirty = true;
                return;
            }
            if (tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
            const saved_cap = d.max_flush_bytes;
            d.max_flush_bytes = @max(saved_cap, kv_disk_cache.DECLINE_SPILL_FLUSH_FLOOR);
            defer d.max_flush_bytes = saved_cap;
            d.last_store_id = null;
            const outcome = d.appendCommitWith(.{
                .kv_entries = snap.entries,
                .step = snap.step,
                .config = snap.config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = cps,
                .ring = ringCommitOf(snap, ring_cps),
                .vision_key = media.key,
                .media_start = media.start,
            }, types.arraysStream(self.arrays_on), .{}) catch |err| {
                log.warn("  [disk-cache] declined-candidate spill failed: {s}\n", .{@errorName(err)});
                return;
            };
            if (d.last_store_id) |disk_id| {
                self.disk_only_written_id = disk_id;
                self.disk_only_written_seq = types.bumpCounter(&self.counter);
            }
            const note: []const u8 = switch (outcome) {
                .persisted => "complete",
                .partial => "byte-capped, continues on later commits",
                .skipped => "already persisted — nothing new to write",
            };
            log.info("  [disk-cache] declined RAM candidate spilled to SSD ({d} tokens, {s})\n", .{ tokens.len, note });
        }

        pub fn capturePendingDisk(
            self: *HotPrefixCache,
            source_cache: *const KVCache,
            all_tokens: []const u32,
            text_len: usize,
            has_tools: bool,
            vision_key: u64,
            media_start: ?usize,
            media_chain: []const MediaSpan,
            restored: ?kv_disk_cache.RestoredRows,
            prompt_len: usize,
            ssm_cps: ?[]SSMCheckpoint,
            all_mtp: ?SpecCommit,
            ring_cps: ?[]const KVCacheSnapshot,
        ) void {
            const owned_wide = if (mlx.engine.isStream(types.arraysStream(self.arrays_on))) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            // An earlier commit not flushed yet (two cancels culled in one pass) lands first.
            if (self.pending_disk != null) {
                if (self.disk) |*d| flushPendingRecord(self, d, types.arraysStream(self.arrays_on));
            }
            if (self.pending_disk) |*stale| {
                // Previous flush skipped/failed: drop the superseded record so it never leaks, and mark
                // its retained RAM entry dirty if eligible so SSD persistence stays retryable.
                if (findEntryBySnapshot(self.entries.items, stale.ram_entry_id, stale.ram_snapshot_gen)) |e| {
                    if (diskTextLen(e.tokens.len, e.vision_key, e.media_start) >= kv_disk_cache.MIN_PERSIST_TOKENS) {
                        e.disk_sync.markPending();
                    }
                }
                stale.deinit(self.allocator);
                self.pending_disk = null;
            }
            self.disk_only_written_id = null;
            self.disk_only_written_seq = 0;
            self.pending_disk = buildPendingDiskRecord(
                self.allocator,
                self.arrays_on,
                self.entries.items,
                source_cache,
                all_tokens,
                text_len,
                has_tools,
                vision_key,
                media_start,
                media_chain,
                restored,
                prompt_len,
                ssm_cps,
                all_mtp,
                ring_cps,
            );
            if (self.pending_disk) |*p| p.commit_seq = types.bumpCounter(&self.counter);
        }

        pub fn spillIdleEntries(self: *HotPrefixCache, caller_stream: mlx.mlx_stream) void {
            const s = self.arrays_on orelse caller_stream;
            if (!self.ssd_first) return;
            if (self.entries.items.len <= @max(self.session_floor, 1)) return;
            const d = if (self.disk) |*dd| dd else return;

            const keep_from = keptFrom(self);

            _ = d.harvestWriteFailures();
            const errs_before = d.writeErrors();
            var spilled: usize = 0;
            var idle_bytes: u64 = 0;
            for (self.entries.items) |*e| {
                e.disk_sync.clearSpillDurable();
                if (!prefix_policy.idleSpillEligible(e.last_used, keep_from, e.checkout != null, e.vision_key)) continue;
                idle_bytes +|= e.kv_bytes;
                if (spillOneIdleEntry(d, e, errs_before, s)) spilled += 1;
            }

            var evicted: usize = 0;
            while (idle_bytes > self.ssd_idle_mem) {
                const idx = oldestIdleIndex(self, keep_from, true) orelse break;
                idle_bytes -|= self.entries.items[idx].kv_bytes;
                evict.evictAtNoSpill(self, idx, "SSD-first idle spill");
                evicted += 1;
            }
            while (idle_bytes > self.ssd_idle_mem) {
                const idx = oldestIdleIndex(self, keep_from, false) orelse break;
                const e = &self.entries.items[idx];
                log.info("  [hot-cache] idle allowance exceeded: dropped unpersistable entry ({s}) {d} tokens, {d:.1} MB\n", .{
                    unpersistableReason(d, e),
                    e.tokens.len,
                    @as(f64, @floatFromInt(e.kv_bytes)) / (1024.0 * 1024.0),
                });
                idle_bytes -|= e.kv_bytes;
                evict.evictForSpace(self, idx, "SSD-first idle allowance");
                evicted += 1;
            }

            if (spilled > 0 or evicted > 0) {
                log.info("  [hot-cache] SSD-first: wrote {d} idle entries to disk, evicted {d}; RAM holds the {d} newest session(s) + {d} MB idle allowance\n", .{
                    spilled, evicted, @max(self.session_floor, 1), self.ssd_idle_mem >> 20,
                });
            }
        }

        pub fn keptFrom(self: *const HotPrefixCache) u64 {
            return keptFromEntries(self.entries.items, self.session_floor);
        }

        pub fn oldestIdleIndex(self: *HotPrefixCache, keep_from: u64, durable_only: bool) ?usize {
            return oldestIdleIndexIn(self.entries.items, keep_from, durable_only);
        }

        pub fn writeThroughHybrid(
            self: *HotPrefixCache,
            kv_entries: []const trunk_mod.KVCacheEntry,
            config: kv_quant.KVQuantConfig,
            prompt: []const u32,
            has_tools: bool,
            media: MediaStamp,
            restored: ?kv_disk_cache.RestoredRows,
            cps: []SSMCheckpoint,
            live_ssm: []const SSMCacheEntry,
            flush_bound: u64,
            s: mlx.mlx_stream,
        ) void {
            writeThroughHybridWithChain(self, kv_entries, config, prompt, has_tools, media, &.{}, restored, cps, live_ssm, flush_bound, s);
        }

        pub fn writeThroughHybridWithChain(
            self: *HotPrefixCache,
            kv_entries: []const trunk_mod.KVCacheEntry,
            config: kv_quant.KVQuantConfig,
            prompt: []const u32,
            has_tools: bool,
            media: MediaStamp,
            raw_media_chain: []const MediaSpan,
            restored: ?kv_disk_cache.RestoredRows,
            cps: []SSMCheckpoint,
            live_ssm: []const SSMCacheEntry,
            flush_bound: u64,
            s: mlx.mlx_stream,
        ) void {
            const eff_media = effectiveCommitMedia(if (media.start) |ms| @as(usize, ms) else null, media.key, raw_media_chain, prompt.len);
            const eff_stamp = MediaStamp.of(eff_media.vision_key, eff_media.start);
            const d = if (self.disk) |*dd| dd else return;
            if (self.qsa_history_required) d.qsa_history_required = true;
            writeThroughHybridImpl(d, eff_media.chain, kv_entries, config, prompt, has_tools, eff_stamp, restored, cps, live_ssm, flush_bound, s);
        }

        pub fn flushPendingRecord(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, s: mlx.mlx_stream) void {
            var pending = self.pending_disk orelse return;
            const ram_entry_id = pending.ram_entry_id;
            const ram_snapshot_gen = pending.ram_snapshot_gen;
            const commit_seq = pending.commit_seq;
            self.pending_disk = null;
            // Clear any prior entry's `last_store_id` before attempting persistence so a pre-commit
            // error (e.g. OOM in `rows.persist` before `appendCommitWith`) never stamps a stale disk ID.
            d.last_store_id = null;
            if (self.qsa_history_required) d.qsa_history_required = true;
            if (!flushPendingRecordImpl(self.allocator, &pending, d, s)) {
                self.pending_disk = pending;
                self.disk_dirty = true;
            }
            if (d.last_store_id) |disk_id| {
                if (findEntryBySnapshot(self.entries.items, ram_entry_id, ram_snapshot_gen)) |e| {
                    e.disk_sync.noteStaged(disk_id);
                } else if (ram_entry_id == 0) {
                    self.disk_only_written_id = disk_id;
                    self.disk_only_written_seq = commit_seq;
                }
            }
        }

        pub fn releaseRingCpsToDisk(self: *HotPrefixCache) void {
            if (!self.ram_enabled) return;
            const d = if (self.disk) |*dd| dd else return;
            releaseRingCpsToDiskIn(self.allocator, self.entries.items, &self.current_kv_bytes, d);
        }

        /// Time budget for flushing dirty lazy RAM entries during graceful server shutdown (10s).
        /// Checked between entries so shutdown stays snappy even on slow storage, while flushing all
        /// active sessions on NVMe (< 0.3s).
        pub const SHUTDOWN_FLUSH_BUDGET_NS: u64 = 10 * std.time.ns_per_s;

        pub fn flushPendingDisk(self: *HotPrefixCache, caller_stream: mlx.mlx_stream) void {
            const s = self.arrays_on orelse caller_stream;
            if (self.deferred_evicts.len > 0) evict.flushDeferredEvicts(self, s);
            if (!self.disk_dirty and self.pending_disk == null) return;
            const d = if (self.disk) |*dd| dd else return;
            if (self.qsa_history_required) d.qsa_history_required = true;
            self.disk_dirty = false;
            defer releaseRingCpsToDisk(self);
            if (self.pending_disk != null) return flushPendingRecord(self, d, s);
            if (self.lazyDiskPersist()) return;
            if (flushNewestEntryToDisk(self.allocator, self.arrays_on, self.entries.items, d, s)) {
                self.disk_dirty = true;
            }
        }

        /// Flush all dirty RAM-tier entries to the SSD tier (called on idle timeout, model unload, and
        /// graceful server shutdown). Entries flush in ascending `last_used` order (oldest -> MRU) so
        /// SSD LRU order matches RAM LRU order; on `"shutdown"`, `"unload"`, or `"evict"`, drains the
        /// background writer so every staged file lands cleanly before teardown.
        pub fn flushDirtyEntries(self: *HotPrefixCache, caller_stream: mlx.mlx_stream, why: []const u8) void {
            const s = self.arrays_on orelse caller_stream;
            if (self.deferred_evicts.len > 0) evict.flushDeferredEvicts(self, s);
            if (self.disk_dirty or self.pending_disk != null) {
                flushPendingDisk(self, s);
            }
            const d = if (self.disk) |*dd| dd else return;
            if (self.qsa_history_required) d.qsa_history_required = true;
            const is_shutdown = std.mem.eql(u8, why, "shutdown");
            const is_unload = std.mem.eql(u8, why, "unload");
            const is_evict = std.mem.eql(u8, why, "evict");
            const drain = is_shutdown or is_unload or is_evict;
            _ = d.harvestWriteFailures();
            const errs_before = d.writeErrors();
            var order_stack: [128]usize = undefined;
            var order_heap: ?[]usize = null;
            defer if (order_heap) |buf| self.allocator.free(buf);
            const order_buf: []usize = if (self.entries.items.len <= order_stack.len)
                order_stack[0..self.entries.items.len]
            else blk: {
                const buf = self.allocator.alloc(usize, self.entries.items.len) catch order_stack[0..order_stack.len];
                if (buf.ptr != &order_stack) order_heap = buf;
                break :blk buf;
            };
            const StagedFlush = struct { idx: usize, disk_id: ?u64, stored_id: ?u64 };
            var staged_stack: [128]StagedFlush = undefined;
            var staged_heap: ?[]StagedFlush = null;
            defer if (staged_heap) |buf| self.allocator.free(buf);
            const staged_buf: []StagedFlush = if (order_buf.len <= staged_stack.len)
                staged_stack[0..order_buf.len]
            else blk: {
                const buf = self.allocator.alloc(StagedFlush, order_buf.len) catch staged_stack[0..staged_stack.len];
                if (buf.ptr != &staged_stack) staged_heap = buf;
                break :blk buf;
            };
            var n_staged: usize = 0;
            const confirmEntry = struct {
                fn check(
                    hc: *HotPrefixCache,
                    disk_tier: *kv_disk_cache.DiskTier,
                    e: *Entry,
                    disk_id: ?u64,
                    stored_id: ?u64,
                    base_errs: u64,
                    count: *usize,
                ) void {
                    if (!entryDurableOnDisk(disk_tier, disk_id, base_errs)) return;
                    e.disk_sync.markClean(stored_id orelse disk_id);
                    count.* += 1;
                    hc.lazy_flush_writes += 1;
                }
            }.check;
            const n = prefix_policy.selectDirtyFlushOrder(Entry, self.entries.items, order_buf);
            var flushed: usize = 0;
            var skipped_budget: usize = 0;
            const sw = io_util.Stopwatch.init(d.io);
            for (order_buf[0..n], 0..) |idx, i| {
                if (is_shutdown and (flushed + n_staged) > 0 and sw.read() >= SHUTDOWN_FLUSH_BUDGET_NS) {
                    skipped_budget = n - i;
                    break;
                }
                const e = &self.entries.items[idx];
                switch (prefix_cache_evict.persistEntryToDisk(d, e, s, true)) {
                    .persisted => {
                        const stored_id = d.last_store_id;
                        const disk_id = entryPersistedDiskId(d, e);
                        if (stored_id) |sid| e.disk_sync.noteStaged(sid);
                        if (drain) {
                            if (n_staged < staged_buf.len) {
                                staged_buf[n_staged] = .{ .idx = idx, .disk_id = disk_id, .stored_id = stored_id };
                                n_staged += 1;
                            } else {
                                d.drainWriter();
                                _ = d.harvestWriteFailures();
                                confirmEntry(self, d, e, disk_id, stored_id, errs_before, &flushed);
                            }
                        } else {
                            _ = d.harvestWriteFailures();
                            confirmEntry(self, d, e, disk_id, stored_id, errs_before, &flushed);
                        }
                    },
                    .skipped, .failed => {},
                }
            }
            if (drain) {
                d.drainWriter();
                _ = d.harvestWriteFailures();
                for (staged_buf[0..n_staged]) |st| {
                    confirmEntry(self, d, &self.entries.items[st.idx], st.disk_id, st.stored_id, errs_before, &flushed);
                }
            }
            if (flushed > 0) releaseRingCpsToDisk(self);
            if (flushed > 0 or skipped_budget > 0) {
                const elapsed_ms = sw.read() / std.time.ns_per_ms;
                if (skipped_budget > 0) {
                    log.info("  [disk-cache] lazy flush ({s}): persisted {d} dirty RAM entries ({d} skipped at shutdown budget, {d} ms)\n", .{ why, flushed, skipped_budget, elapsed_ms });
                } else {
                    log.info("  [disk-cache] lazy flush ({s}): persisted {d} dirty RAM entries ({d} ms)\n", .{ why, flushed, elapsed_ms });
                }
            }
        }

        pub fn mergeCheckpointLists(self: *HotPrefixCache, old: []SSMCheckpoint, new: []SSMCheckpoint) !?[]SSMCheckpoint {
            return mergeCheckpointListsCap(self, old, 0, new, 0);
        }

        pub fn mergeCheckpointListsCap(self: *HotPrefixCache, old: []SSMCheckpoint, old_cap: usize, new: []SSMCheckpoint, new_cap: usize) !?[]SSMCheckpoint {
            return mergeCheckpointListsCapAlloc(self.allocator, self.ssm_checkpoint_max, self.cp_thin, self.arrays_on, self.qsa_history_required, old, old_cap, new, new_cap);
        }

        pub fn takeCpsIfQsaBank(self: *HotPrefixCache, cps: []SSMCheckpoint) ?[]SSMCheckpoint {
            return takeCpsIfQsaBankCap(self, cps, 0);
        }

        pub fn takeCpsIfQsaBankCap(self: *HotPrefixCache, cps: []SSMCheckpoint, cps_cap: usize) ?[]SSMCheckpoint {
            return takeCpsIfQsaBankCapAlloc(self.allocator, self.qsa_history_required, cps, cps_cap);
        }

        pub fn bestCheckpointDonor(self: *const HotPrefixCache, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?usize, media_chain: []const MediaSpan, quant_config: kv_quant.KVQuantConfig) ?RamMatch {
            return bestCheckpointDonorIn(self.entries.items, tokens, has_tools, vision_key, media_start, media_chain, quant_config);
        }

        pub fn bestRingDonor(self: *const HotPrefixCache, tokens: []const u32, has_tools: bool, vision_key: u64, media_start: ?usize, media_chain: []const MediaSpan, quant_config: kv_quant.KVQuantConfig, cap: usize) ?RingDonor {
            return bestRingDonorIn(self.entries.items, tokens, has_tools, vision_key, media_start, media_chain, quant_config, cap);
        }

        pub fn textCheckpoints(self: *const HotPrefixCache, cps: ?[]SSMCheckpoint, len: usize, tokens_len: usize) ?TextCps {
            return textCheckpointsAlloc(self.allocator, self.arrays_on, cps, len, tokens_len);
        }

        pub fn keepNewestCheckpointsCap(self: *HotPrefixCache, list: *?[]SSMCheckpoint, cap: *usize, text_len: usize) void {
            keepNewestCheckpointsCapAlloc(self.allocator, list, cap, text_len);
        }
    };
}

test "S4 findReplaceTarget: O(1) tail reject + SIMD commonPrefixLen matches scalar reference" {
    const t = std.testing;
    const scalarRef = struct {
        fn run(
            entries: []const Entry,
            tokens: []const u32,
            has_tools: bool,
            eff_vision_key: u64,
            quant_config: kv_quant.KVQuantConfig,
            commit_slot: ?usize,
        ) ?usize {
            _ = has_tools;
            var replace_idx: ?usize = null;
            for (entries, 0..) |*e, i| {
                if (e.vision_key != eff_vision_key) continue;
                if (!std.meta.eql(e.quant_config, quant_config)) continue;
                if (e.checkout) |c| {
                    if (commit_slot == null or c.slot != commit_slot.?) continue;
                }
                if (e.tokens.len <= tokens.len) {
                    var shared: usize = 0;
                    while (shared < e.tokens.len and e.tokens[shared] == tokens[shared]) shared += 1;
                    if (shared == e.tokens.len) {
                        replace_idx = i;
                        if (commit_slot == null or (e.checkout != null and e.checkout.?.slot == commit_slot.?)) break;
                    }
                }
            }
            return replace_idx;
        }
    }.run;

    const dense = kv_quant.KVQuantConfig.dense;
    const q4 = kv_quant.KVQuantConfig.affine(4);
    var empty_kv = [_]trunk_mod.KVCacheEntry{};
    const snap: KVCacheSnapshot = .{ .entries = &empty_kv, .step = 0, .allocator = t.allocator, .config = dense };
    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 100);

    var sib_tail: [33]u32 = undefined;
    @memcpy(&sib_tail, prompt[0..33]);
    sib_tail[32] = 999_999; // diverges only at last token

    var sib_mid: [33]u32 = undefined;
    @memcpy(&sib_mid, prompt[0..33]);
    sib_mid[16] = 888_888; // diverges in middle, tail matches

    var sib_head: [9]u32 = undefined;
    @memcpy(&sib_head, prompt[0..9]);
    sib_head[0] = 777_777; // diverges at index 0, tail matches

    var longer: [65]u32 = undefined;
    @memcpy(longer[0..64], &prompt);
    longer[64] = 555;

    var exact_prefix: [33]u32 = undefined;
    @memcpy(&exact_prefix, prompt[0..33]);

    const entries = [_]Entry{
        .{ .tokens = &sib_tail, .has_tools = false, .snapshot = snap, .last_used = 1, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &sib_mid, .has_tools = false, .snapshot = snap, .last_used = 2, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &sib_head, .has_tools = false, .snapshot = snap, .last_used = 3, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &longer, .has_tools = false, .snapshot = snap, .last_used = 4, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &exact_prefix, .has_tools = true, .snapshot = snap, .last_used = 5, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &exact_prefix, .has_tools = false, .vision_key = 99, .snapshot = snap, .last_used = 6, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &exact_prefix, .has_tools = false, .snapshot = snap, .last_used = 7, .quant_config = q4, .kv_bytes = 0 },
        .{ .tokens = &exact_prefix, .has_tools = false, .snapshot = snap, .last_used = 8, .quant_config = dense, .kv_bytes = 0, .checkout = .{ .slot = 11, .kind = .whole } },
        .{ .tokens = &exact_prefix, .has_tools = false, .snapshot = snap, .last_used = 9, .quant_config = dense, .kv_bytes = 0 },
        .{ .tokens = &exact_prefix, .has_tools = false, .snapshot = snap, .last_used = 10, .quant_config = dense, .kv_bytes = 0, .checkout = .{ .slot = 42, .kind = .whole } },
    };

    for ([_]?usize{ null, 11, 42, 99 }) |slot| {
        for ([_]bool{ false, true }) |tools| {
            for ([_]u64{ 0, 99 }) |vkey| {
                for ([_]kv_quant.KVQuantConfig{ dense, q4 }) |qc| {
                    try t.expectEqual(
                        scalarRef(&entries, &prompt, tools, vkey, qc, slot),
                        findReplaceTarget(&entries, &prompt, tools, vkey, qc, slot),
                    );
                }
            }
        }
    }
    // Empty entries & empty e.tokens edge cases.
    try t.expectEqual(@as(?usize, null), findReplaceTarget(&.{}, &prompt, false, 0, dense, null));
    var empty_toks = [_]u32{};
    const empty_tok_entry = [_]Entry{.{ .tokens = &empty_toks, .has_tools = false, .snapshot = snap, .last_used = 1, .quant_config = dense, .kv_bytes = 0 }};
    try t.expectEqual(
        scalarRef(&empty_tok_entry, &.{}, false, 0, dense, null),
        findReplaceTarget(&empty_tok_entry, &.{}, false, 0, dense, null),
    );
}

test "proof(CacheEvictionLedger.room_test): admissionExcessBytes handles u64.max without overflow" {
    // proof/prefix-cooler/CacheEvictionLedger.lean: room_test
    const t = std.testing;
    const max = std.math.maxInt(u64);
    try t.expectEqual(@as(?u64, max - 99), prefix_cache_evict.admissionExcessBytes(max, 1, 100));
    try t.expectEqual(@as(?u64, max), prefix_cache_evict.admissionExcessBytes(max, max, max));
    try t.expectEqual(@as(?u64, max - 50), prefix_cache_evict.admissionExcessBytes(50, max, 100));
    try t.expectEqual(@as(?u64, 1), prefix_cache_evict.admissionExcessBytes(101, 0, 100));
    try t.expectEqual(@as(?u64, null), prefix_cache_evict.admissionExcessBytes(50, 50, 100));
    try t.expectEqual(@as(?u64, null), prefix_cache_evict.admissionExcessBytes(max, 0, max));
}

test "effectiveCommitMedia: clears stale media_chain when cancelled/trimmed before media and truncates mid-chain" {
    const t = std.testing;
    const chain = [_]MediaSpan{
        .{ .start = 50, .len = 10, .key = 0xAA },
        .{ .start = 80, .len = 10, .key = 0xBB },
    };

    // 1. Cancelled/trimmed at or before media_start (ms >= tl): clears start, vision_key, and chain.
    const cleared_before = effectiveCommitMedia(50, 0xBB, &chain, 40);
    try t.expectEqual(@as(?usize, null), cleared_before.start);
    try t.expectEqual(@as(u64, 0), cleared_before.vision_key);
    try t.expectEqual(@as(usize, 0), cleared_before.chain.len);

    const cleared_at = effectiveCommitMedia(50, 0xBB, &chain, 50);
    try t.expectEqual(@as(?usize, null), cleared_at.start);
    try t.expectEqual(@as(u64, 0), cleared_at.vision_key);
    try t.expectEqual(@as(usize, 0), cleared_at.chain.len);

    // 2. Cancelled mid-chain (span 0 covered, span 1 not covered): truncates chain and updates vision_key.
    const mid = effectiveCommitMedia(50, 0xBB, &chain, 80);
    try t.expectEqual(@as(?usize, 50), mid.start);
    try t.expectEqual(@as(u64, 0xAA), mid.vision_key);
    try t.expectEqual(@as(usize, 1), mid.chain.len);

    // 3. Full coverage preserves all spans and full vision_key.
    const full = effectiveCommitMedia(50, 0xBB, &chain, 120);
    try t.expectEqual(@as(?usize, 50), full.start);
    try t.expectEqual(@as(u64, 0xBB), full.vision_key);
    try t.expectEqual(@as(usize, 2), full.chain.len);

    // 3b. Text-only commit (`vision_key == 0`) with stale `media_start`/`media_chain` never resurrects media identity.
    const text_only = effectiveCommitMedia(50, 0, &chain, 120);
    try t.expectEqual(@as(?usize, null), text_only.start);
    try t.expectEqual(@as(u64, 0), text_only.vision_key);
    try t.expectEqual(@as(usize, 0), text_only.chain.len);

    // 4. Cleared commit cannot inherit post-media SSM checkpoints from a media donor entry.
    var dummy_layer = [_]trunk_mod.SSMCacheEntrySnapshot{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    var toks: [120]u32 = undefined;
    for (&toks, 0..) |*v, i| v.* = @intCast(i + 1);
    var cps = [_]SSMCheckpoint{
        .{ .pos = 30, .layers = &dummy_layer, .lean = false },
    };
    const donor_entries = [_]Entry{.{
        .tokens = toks[0..100],
        .tokens_hash = 0,
        .has_tools = false,
        .vision_key = 0xAA,
        .media_start = 10,
        .snapshot = .{ .allocator = t.allocator, .entries = &.{}, .step = 0, .config = kv_quant.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = &cps,
    }};
    // Donor has image at token 10 and checkpoint at token 30 (post-media).
    // Trimmed text-only commit (len=40, cleared media) must NOT inherit donor's post-media checkpoint@30.
    try t.expect(bestCheckpointDonorInLean(&donor_entries, toks[0..40], false, cleared_before.vision_key, cleared_before.start, cleared_before.chain, kv_quant.KVQuantConfig.dense, 40, 0) == null);
    // Ring donor lookup also rejects post-media ring checkpoints for the cleared commit.
    var rings = [_]KVCacheSnapshot{
        .{ .allocator = t.allocator, .entries = &.{}, .step = 30, .config = kv_quant.KVQuantConfig.dense },
    };
    const ring_entries = [_]Entry{.{
        .tokens = toks[0..100],
        .tokens_hash = 0,
        .has_tools = false,
        .vision_key = 0xAA,
        .media_start = 10,
        .snapshot = .{ .allocator = t.allocator, .entries = &.{}, .step = 0, .config = kv_quant.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ring_cps = &rings,
    }};
    try t.expect(bestRingDonorIn(&ring_entries, toks[0..40], false, cleared_before.vision_key, cleared_before.start, cleared_before.chain, kv_quant.KVQuantConfig.dense, 40) == null);
}

test "findReplaceTarget & replaceKeepLimit: reclaims own donated checkout across text-to-media, multi-image, and early cancel" {
    const t = std.testing;
    const dense = kv_quant.KVQuantConfig.dense;
    var empty_kv = [_]trunk_mod.KVCacheEntry{};
    const snap: KVCacheSnapshot = .{ .entries = &empty_kv, .step = 0, .allocator = t.allocator, .config = dense };

    var tok_full: [700]u32 = undefined;
    for (0..600) |i| tok_full[i] = @intCast(i + 1);
    for (600..700) |i| tok_full[i] = @intCast(200_000 + i);

    const donated_text = Entry{
        .tokens = tok_full[0..600],
        .has_tools = false,
        .vision_key = 0,
        .media_start = null,
        .snapshot = snap,
        .last_used = 1,
        .quant_config = dense,
        .kv_bytes = 0,
        .checkout = .{ .slot = 7, .kind = .whole, .donated = 1024 },
    };
    const donated_img1 = Entry{
        .tokens = tok_full[0..600],
        .has_tools = false,
        .vision_key = 0x1111,
        .media_start = 100,
        .snapshot = snap,
        .last_used = 2,
        .quant_config = dense,
        .kv_bytes = 0,
        .checkout = .{ .slot = 8, .kind = .whole, .donated = 1024 },
    };
    const other_idle = Entry{
        .tokens = tok_full[0..300],
        .has_tools = false,
        .vision_key = 0x1111,
        .media_start = 100,
        .snapshot = snap,
        .last_used = 3,
        .quant_config = dense,
        .kv_bytes = 0,
    };
    const entries = [_]Entry{ other_idle, donated_text, donated_img1 };

    // 1. Text -> image continuation (vision_key 0 -> 0x1111): slot 7 reclaims its own donated entry (idx 1)
    //    even though idx 0 matches vision_key 0x1111 as a non-checked-out prefix.
    try t.expectEqual(@as(?usize, 1), findReplaceTarget(&entries, &tok_full, false, 0x1111, dense, 7));

    // 2. Multi-image continuation (vision_key 0x1111 -> 0x2222): slot 8 reclaims its own donated entry (idx 2).
    try t.expectEqual(@as(?usize, 2), findReplaceTarget(&entries, &tok_full, false, 0x2222, dense, 8));

    // 3. Early-cancelled `.whole` checkout (`e.tokens.len = 600 > tokens.len = 400`): slot 7 reclaims idx 1.
    try t.expectEqual(@as(?usize, 1), findReplaceTarget(&entries, tok_full[0..400], false, 0, dense, 7));

    // 4. Another slot (slot 9) never hijacks slot 7 or slot 8's donated checkouts.
    try t.expectEqual(@as(?usize, 0), findReplaceTarget(&entries, &tok_full, false, 0x1111, dense, 9));
    try t.expectEqual(@as(?usize, null), findReplaceTarget(&entries, &tok_full, false, 0x2222, dense, 9));

    // 5. replaceKeepLimit preserves all 600 tokens on text->image and multi-image continuations,
    //    clamps to pre-media boundary (100) when a multimodal donated entry is trimmed to text-only,
    //    and clamps to 400 on early-cancelled prefix.
    const chain1 = [_]MediaSpan{.{ .start = 600, .len = 80, .key = 0x1111 }};
    try t.expectEqual(@as(usize, 600), replaceKeepLimit(&donated_text, &tok_full, 0x1111, 600, &chain1, dense));
    const chain2 = [_]MediaSpan{
        .{ .start = 100, .len = 80, .key = 0x1111 },
        .{ .start = 600, .len = 80, .key = 0x2222 },
    };
    try t.expectEqual(@as(usize, 600), replaceKeepLimit(&donated_img1, &tok_full, 0x2222, 100, &chain2, dense));
    try t.expectEqual(@as(usize, 100), replaceKeepLimit(&donated_img1, tok_full[0..400], 0, null, &.{}, dense));
    try t.expectEqual(@as(usize, 400), replaceKeepLimit(&donated_text, tok_full[0..400], 0, null, &.{}, dense));
    const q8: kv_quant.KVQuantConfig = kv_quant.KVQuantConfig.affine(8);
    try t.expectEqual(@as(usize, 0), replaceKeepLimit(&donated_text, &tok_full, 0x1111, 600, &chain1, q8));

    // 6. Oversized trim (:1995): keeps replace_idx iff it is commit_slot's own donated checkout.
    try t.expectEqual(@as(?usize, 1), replaceIdxAfterMediaTrim(&entries, 1, 7));
    try t.expectEqual(@as(?usize, null), replaceIdxAfterMediaTrim(&entries, 0, 7));
    try t.expectEqual(@as(?usize, null), replaceIdxAfterMediaTrim(&entries, 2, 7));
    try t.expectEqual(@as(?usize, null), replaceIdxAfterMediaTrim(&entries, 1, null));
}

test "commitImpl: reclaims own donated checkout across text-to-media, image1-to-image1+2, and truncates post-divergence checkpoints" {
    const t = std.testing;
    const a = t.allocator;

    const TestCache = struct {
        entries: std.ArrayList(Entry) = .empty,
        max_entries: u32 = 1,
        max_kv_bytes: u64 = 0,
        ssm_checkpoint_max: u32 = 8,
        lean_points: ?prefix_arch.LeanPoints = null,
        current_kv_bytes: u64 = 0,
        allocator: std.mem.Allocator,
        counter: u64 = 0,
        disk: ?kv_disk_cache.DiskTier = null,
        arrays_on: ?mlx.mlx_stream = null,
        disk_dirty: bool = false,
        qsa_history_required: bool = false,
        cp_thin: trunk_mod.ThinPolicy = .min_span,
        ram_enabled: bool = true,
        ssd_first: bool = true,
        ssd_idle_mem: u64 = 0,
        session_floor: u32 = 1,
        pending_disk: ?PendingDiskFlush = null,
        disk_only_written_id: ?u64 = null,
        disk_only_written_seq: u64 = 0,
        lazy_disk_persist: bool = false,
        lazy_deferred_commits: u64 = 0,
        lazy_eviction_spills: u64 = 0,
        lazy_flush_writes: u64 = 0,
        deferred_evicts: std.Deque(Entry) = .empty,
        last_restored_entry_id: u64 = 0,
        last_restored_snapshot_gen: u64 = 0,
        last_restored_shared: usize = 0,

        pub fn lazyDiskPersist(_: *const @This()) bool {
            return false;
        }

        fn deinit(self: *@This()) void {
            for (self.entries.items) |*e| {
                self.allocator.free(e.tokens);
                e.snapshot.deinit();
                if (e.ssm_checkpoints) |cps| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    const full = disk_format.fullSlice(SSMCheckpoint, cps, e.ssm_checkpoints_cap);
                    if (full.len > 0) self.allocator.free(full);
                }
                if (e.ring_cps) |r| freeRingCps(self.allocator, r);
            }
            self.entries.deinit(self.allocator);
            self.deferred_evicts.deinit(self.allocator);
        }
    };
    const restoreMoveOn = struct {
        fn enabled() bool {
            return true;
        }
    }.enabled;
    const commit_ops = Ops(TestCache, restoreMoveOn);
    const evict_ops = prefix_cache_evict.Ops(TestCache, restoreMoveOn);

    const makeCps = struct {
        fn run(al: std.mem.Allocator, positions: []const usize) ![]SSMCheckpoint {
            const cps = try al.alloc(SSMCheckpoint, positions.len);
            for (cps, positions) |*cp, pos| cp.* = .{ .pos = pos, .layers = &.{} };
            return cps;
        }
    }.run;

    var cache = try KVCache.init(a, 0);
    defer cache.deinit();

    var tok1: [600]u32 = undefined;
    for (&tok1, 0..) |*v, i| v.* = @intCast(i + 1);
    var tok2: [700]u32 = undefined;
    @memcpy(tok2[0..600], &tok1);
    for (600..700) |i| tok2[i] = @intCast(200_000 + i);

    // Case 1: Text -> image continuation on own donated checkout (`max_entries == 1`).
    {
        var hc: TestCache = .{ .allocator = a, .max_entries = 1 };
        defer hc.deinit();
        cache.step = tok1.len;
        const cps1 = try makeCps(a, &.{ 256, 512 });
        const st1 = try commit_ops.commitWithMediaState(&hc, &cache, &tok1, false, 0, 0, null, cps1, null, tok1.len);
        try t.expectEqual(CommitStatus{ .ok = 600 }, st1);
        hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };
        evict_ops.donateCheckout(&hc, 7);

        const chain1 = [_]MediaSpan{.{ .start = 600, .len = 80, .key = 0x1111 }};
        cache.step = tok2.len;
        const st2 = try commit_ops.commitWithMediaStateMeta(&hc, &cache, &tok2, false, 0x1111, 0, 600, null, null, tok2.len, .{
            .slot_id = 7,
            .media_chain = &chain1,
        });
        try t.expectEqual(CommitStatus{ .ok = 700 }, st2);
        try t.expectEqual(@as(usize, 1), hc.entries.items.len);
        const e = &hc.entries.items[0];
        try t.expect(e.checkout == null);
        try t.expectEqual(@as(u64, 0x1111), e.vision_key);
        try t.expectEqual(@as(?usize, 600), e.media_start);
        try t.expectEqual(@as(usize, 2), e.ssm_checkpoints.?.len);
        try t.expectEqual(@as(usize, 256), e.ssm_checkpoints.?[0].pos);
        try t.expectEqual(@as(usize, 512), e.ssm_checkpoints.?[1].pos);
    }

    // Case 2: Image 1 -> Image 1 + Image 2 continuation on own donated checkout preserves pre- and post-image1 checkpoints.
    {
        var hc: TestCache = .{ .allocator = a, .max_entries = 1 };
        defer hc.deinit();
        const chain1 = [_]MediaSpan{.{ .start = 100, .len = 80, .key = 0x1111 }};
        cache.step = tok1.len;
        const cps1 = try makeCps(a, &.{ 64, 384 });
        const st1 = try commit_ops.commitWithMediaStateMeta(&hc, &cache, &tok1, false, 0x1111, 0, 100, cps1, null, tok1.len, .{
            .media_chain = &chain1,
        });
        try t.expectEqual(CommitStatus{ .ok = 600 }, st1);
        hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };
        evict_ops.donateCheckout(&hc, 7);

        const chain2 = [_]MediaSpan{
            .{ .start = 100, .len = 80, .key = 0x1111 },
            .{ .start = 600, .len = 80, .key = 0x2222 },
        };
        cache.step = tok2.len;
        const st2 = try commit_ops.commitWithMediaStateMeta(&hc, &cache, &tok2, false, 0x2222, 0, 100, null, null, tok2.len, .{
            .slot_id = 7,
            .media_chain = &chain2,
        });
        try t.expectEqual(CommitStatus{ .ok = 700 }, st2);
        try t.expectEqual(@as(usize, 1), hc.entries.items.len);
        const e = &hc.entries.items[0];
        try t.expect(e.checkout == null);
        try t.expectEqual(@as(u64, 0x2222), e.vision_key);
        try t.expectEqual(@as(usize, 2), e.ssm_checkpoints.?.len);
        try t.expectEqual(@as(usize, 64), e.ssm_checkpoints.?[0].pos);
        try t.expectEqual(@as(usize, 384), e.ssm_checkpoints.?[1].pos);
    }

    // Case 3: Post-divergence `merge_cap` truncation on own donated checkout drops incompatible checkpoints
    // (both token divergence and incompatible image replacement at media_start).
    {
        var hc: TestCache = .{ .allocator = a, .max_entries = 1 };
        defer hc.deinit();
        cache.step = tok1.len;
        const cps1 = try makeCps(a, &.{ 128, 450 });
        const st1 = try commit_ops.commitWithMediaState(&hc, &cache, &tok1, false, 0x1111, 0, 200, cps1, null, tok1.len);
        try t.expectEqual(CommitStatus{ .ok = 600 }, st1);
        hc.entries.items[0].disk_sync = .{ .restored = .{ .id = 42, .rows = 450 } };
        hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };
        evict_ops.donateCheckout(&hc, 7);

        // Diverged multimodal commit with a different image (0x9999) at media_start=200:
        // merge_cap == 200, so checkpoint@128 survives, post-media checkpoint@450 is truncated away,
        // and stale disk_restored (rows=450 > 200) is cleared.
        var tok_div: [500]u32 = undefined;
        @memcpy(tok_div[0..300], tok1[0..300]);
        for (300..500) |i| tok_div[i] = @intCast(500_000 + i);
        const chain_new = [_]MediaSpan{.{ .start = 200, .len = 80, .key = 0x9999 }};
        cache.step = tok_div.len;
        const st2 = try commit_ops.commitWithMediaStateMeta(&hc, &cache, &tok_div, false, 0x9999, 0, 200, null, null, tok_div.len, .{
            .slot_id = 7,
            .media_chain = &chain_new,
        });
        try t.expectEqual(CommitStatus{ .ok = 500 }, st2);
        try t.expectEqual(@as(usize, 1), hc.entries.items.len);
        const e = &hc.entries.items[0];
        try t.expect(e.checkout == null);
        try t.expect(e.diskRestored() == null);
        try t.expectEqual(@as(u64, 0x9999), e.vision_key);
        try t.expectEqual(@as(usize, 1), e.ssm_checkpoints.?.len);
        try t.expectEqual(@as(usize, 128), e.ssm_checkpoints.?[0].pos);
    }
}
