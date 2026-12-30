const std = @import("std");
const test_note = @import("test_note.zig");
const arch_handle = @import("arch/handle.zig");
const arch_kernels = @import("arch/config.zig");
const trunk = @import("trunk.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;
const ModelConfig = model_mod.ModelConfig;
const LoadedModel = model_registry_mod.LoadedModel;
const prefill_plan = @import("prefill_plan.zig");
const testing = std.testing;
const scheduler_state = @import("scheduler/state.zig");
const scheduler_mod = @import("module_root").scheduler_backend.scheduler;
const mtp_policy = @import("mtp_policy.zig");
const services_mod = @import("scheduler/services.zig");
const Scheduler = scheduler_state.Scheduler;
const Slot = scheduler_state.Slot;
const submitTestScheduler = scheduler_state.submitTestScheduler;
const sched = @import("arch/sched.zig");
const sched_policy = @import("sched_policy.zig");
const split = @import("unit_split.zig");
const mlb_call = @import("model_load_billing_call.zig");
const billing_ledger = @import("billing/ledger.zig");
const forward_refusal_mod = @import("forward_refusal.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const prefix_cache_index = @import("prefix_cache_types.zig");
const RestoreKey = prefix_cache_index.RestoreKey;
const RestoreMatch = prefix_cache_index.RestoreMatch;

pub const PostEvictionWidth = @import("scheduler/services.zig").PostEvictionWidth;

/// The prefill width to run, given the width admission was billed at before the eviction
/// pass and the width re-asked against live memory after it. The re-ask wins in both
/// directions: `@max` would widen on memory that is gone. `admitted == 0` = no pass ran.
pub fn postEvictionPrefillChunk(admitted: u32, reasked: u32) PostEvictionWidth {
    return .{
        .width = reasked,
        .widened = admitted != 0 and reasked > admitted,
        .moved = admitted != 0 and reasked < admitted,
    };
}

/// The growth a request commits once the eviction pass re-asked its width: the cache it reserves at the width it runs
/// (`bills.admissionCommitBytes`), re-priced where the re-ask moved the width or the request restores a cache (the admitted
/// commit priced a cold one: a restore's decode regrow starts from the capacity it holds).
pub fn growthCommitAt(cfg: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, admitted_commit: u64, decision: PostEvictionWidth, warm: billing_ledger.WarmPrefix) u64 {
    if (!decision.widened and !decision.moved and warm.matched_tokens == 0) return admitted_commit;
    if (comptime split.call_model_load_billing_extern) {
        return mlb_call.billingAdmissionCommitBytes(cfg, prompt_len, max_tokens, kv_bits, decision.width, warm);
    }
    return @import("module_root").model_load_billing_backend.billing_ledger_plan.admissionCommitBytes(cfg, prompt_len, max_tokens, kv_bits, decision.width, warm);
}

/// A GLM request whose prefix-cache checkpoints do not fit even with the hot cache evicted keeps
/// fewer rather than be refused: the most below `cap` that `fits` admits, 0 = none; null = not
/// even that.
pub fn fewerCheckpointsToAdmit(cap: u32, ctx: ?*anyopaque, fits: *const fn (?*anyopaque, u32) bool) ?u32 {
    var n = cap;
    while (n > 0) {
        n -= 1;
        if (fits(ctx, n)) return n;
    }
    return null;
}

/// Does the inference thread run the evict-to-admit / restore-by-move pass for this model? The connection
/// thread's credits (`server.creditedAdmissionBill`) read the same predicate. Ledger archs without a RAM hot
/// cache return false via `admissionEvictsHotCache()`; Qwen4 keeps its RAM hot-cache eviction and takeover pass.
pub fn admissionPassArmed(cfg: ?*const ModelConfig) bool {
    const c = cfg orelse return false;
    return c.admissionEvictsHotCache();
}

/// What `Generator.InitOptions.adaptive_chunk_width` gets for a slot.
pub fn adaptiveChunkWidthFor(admission: services_mod.AdmissionHooks, cfg: ?*const model_mod.ModelConfig) bool {
    const c = cfg orelse return false;
    const enabled = admission.adaptive_enabled orelse return false;
    return enabled(c);
}

// The pure decisions live in `sched_policy.zig`; these keep their old names for callers.

/// Does the loaded model's config batch at all? The arch half of `batchVerdict`,
/// shared with `/props`, `/v1/models` and the serve-mode startup line.
pub fn configBatchesDecode(cfg: *const model_mod.ModelConfig) bool {
    return sched.batches(cfg);
}

/// The rows one batched forward carries: the arch's bound, where it declares one (`sched.rowCap`).
pub fn batchGroupCap(cfg: *const model_mod.ModelConfig) usize {
    return sched.rowCap(cfg) orelse sched_policy.MAX_BATCH_GROUP;
}

/// One line per slot the first time it decodes serial beside live company;
/// the counter moves every tick so the rate is visible under `--metrics`.
pub fn noteSerial(sch: *Scheduler, slot: *Slot, why: sched_policy.BatchVerdict) void {
    if (sch.metrics) |m| m.decode_serial_total[@backingInt(why)].inc();
    if (slot.isSerialReasonLogged()) return;
    slot.markSerialReasonLogged();
    log.info("[batched] slot serial: {s} (model={s}) req={d}\n", .{ @tagName(why), slot.model.id, slot.request_id });
}

pub fn padWasteKeepCount(group: []*Slot, gate_batch_kv_len: bool, kv_lens: *[sched_policy.MAX_BATCH_GROUP]u32) usize {
    var ctx_max: u32 = 0;
    // The stable insertion sort is part of the change: `std.sort.pdq` is unstable and
    // off qwen4_exp every key is `cache.step` == 0, so the sort decides the ordering.
    if (gate_batch_kv_len) {
        var caches_buf: [sched_policy.MAX_BATCH_GROUP]*const KVCache = undefined;
        for (group, 0..) |g, i| {
            caches_buf[i] = &g.cache;
        }
        fillGroupPadWasteKvLens(caches_buf[0..group.len], group[0].model.config, 1, kv_lens[0..group.len]);
        ctx_max = groupCtxMax(caches_buf[0..group.len]);
        sched_policy.sortByKeyStable(*Slot, group, kv_lens[0..group.len]);
    } else {
        std.sort.pdq(*Slot, group, {}, struct {
            fn lt(_: void, a: *Slot, b: *Slot) bool {
                return a.cache.step < b.cache.step;
            }
        }.lt);
        for (group, 0..) |g, i| kv_lens[i] = @intCast(g.cache.step);
    }
    return sched_policy.groupKeepCount(kv_lens[0..group.len], ctx_max);
}

pub fn groupCtxMax(caches: []const *const KVCache) u32 {
    var m: usize = 0;
    for (caches) |c| m = @max(m, c.kvLenForBatching());
    return @intCast(@min(m, std.math.maxInt(u32)));
}

/// One source for the length the batched group is sorted and capped by. `cache.step`
/// advances only on global layer 0, so on a linear-layer-0 trunk (GDN, gated-conv, Mamba2,
/// KDA) it is 0 forever and the pad-waste cap never fired. `KVCache.kvLenForBatching` reads
/// the first attention layer's own offset there.
pub fn batchKvLenOf(cache: *const KVCache, cfg: ?*const model_mod.ModelConfig) u32 {
    return batchKvLenOfWith(cache, cfg, 1);
}

pub fn batchKvLenOfWith(cache: *const KVCache, cfg: ?*const model_mod.ModelConfig, seq_len: c_int) u32 {
    // Arch gate: the multi-stream batched wins on the 27B were measured with the cap dead,
    // so every other arch keeps `cache.step` (and the dead cap) pending a measurement.
    const c = cfg orelse return @intCast(cache.step);
    if (!c.longCtxGated()) return @intCast(cache.step);
    const raw: u32 = @intCast(cache.kvLenForBatching());
    const gather_on = arch_kernels.batchedGatherOn(c, seq_len);
    const min_kv: u32 = @intCast(arch_kernels.batchedGatherFloor(c, seq_len, cache.config.isQuant()));
    return c.batchedEffectiveKvLen(raw, gather_on, min_kv);
}

pub fn fillGroupPadWasteKvLens(
    caches: []const *const KVCache,
    cfg: ?*const model_mod.ModelConfig,
    seq_len: c_int,
    out: []u32,
) void {
    for (caches, 0..) |c, i| out[i] = batchKvLenOfWith(c, cfg, seq_len);
}

/// A model whose per-request decode state is MODULE-OWNED (one per model,
/// not per slot) — at most ONE in-flight request may touch it. Ask the
/// transformer which archs own their decode state; never key on
/// a batching verdict and never name one arch here.
pub fn modelExclusiveDecode(model: *const model_registry_mod.LoadedModel) bool {
    const t = arch_handle.trunk(model.handle orelse return false);
    return t.ownsModuleDecodeState();
}

/// Per-SLOT exclusivity: the model's own bit, OR a slot that will drive a
/// module-owned MTP head (qwen4: `Qwen4Mtp.cache` is one per model). Plain
/// slots on the same model keep interleaving/batching beside it; two MTP
/// slots serialize, until one of them releases the head.
pub fn slotExclusiveDecode(slot: *const Slot) bool {
    const head = slot.model.mtp;
    return sched_policy.headExclusiveFor(
        modelExclusiveDecode(slot.model),
        if (head) |h| h.moduleOwned() else false,
        slot.enable_mtp,
        if (slot.legacy_gen) |*g| mtp_policy.mtpModuleHeadReleased(g) else false,
    );
}

/// A cancel can land after the tick's cull, and `complete()` moves a slot from `decoding` to
/// `cleanup_head` without a cull in between: until the inference thread has released it, the slot
/// still owns its native state and keeps blocking exclusive admission.
fn slotHoldsAdmission(slot: *const Slot) bool {
    return sched_policy.holdsAdmission(slot.finished, slot.error_code != null);
}

/// Walks `decoding`, `prefilling`, and the intrusive `cleanup_head` list (`queue_mu` held).
const ActiveSlotIter = struct {
    lists: [2][]const *Slot,
    list_idx: usize = 0,
    item_idx: usize = 0,
    cleanup: ?*Slot,

    fn init(sch: *const Scheduler) ActiveSlotIter {
        return .{
            .lists = .{ sch.decoding.items, sch.prefilling.items },
            .cleanup = sch.cleanup_head,
        };
    }

    fn next(self: *ActiveSlotIter) ?*Slot {
        while (self.list_idx < self.lists.len) {
            const list = self.lists[self.list_idx];
            if (self.item_idx < list.len) {
                const s = list[self.item_idx];
                self.item_idx += 1;
                return s;
            }
            self.list_idx += 1;
            self.item_idx = 0;
        }
        const s = self.cleanup orelse return null;
        self.cleanup = s.cleanup_next;
        return s;
    }
};

/// The prompts plus `max_tokens` a live slot reserved.
pub fn slotReservation(s: *const Slot) u64 {
    return @as(u64, s.full_prompt.len) +| s.max_tokens;
}

/// Exact mathematical reservation (`prompt_len + max_tokens`), immune to `maxInt(u64)` saturation
/// (`Admission.max_cap_saturation`).
pub fn slotReservationExact(s: *const Slot) u128 {
    return @as(u128, s.full_prompt.len) + s.max_tokens;
}

/// Live slots of `model` (decoding, prefilling, or queued for cleanup and not freed) and the tokens they reserved.
pub const ModelLive = struct {
    slots: u32 = 0,
    reserved: u64 = 0,
    reserved_overflow: bool = false,
};

pub fn liveCountFor(sch: *Scheduler, model: usize) u32 {
    var n: u32 = 0;
    var it = ActiveSlotIter.init(sch);
    while (it.next()) |s| {
        if (@intFromPtr(s.model) == model and slotHoldsAdmission(s)) n +|= 1;
    }
    return n;
}

pub fn liveFor(sch: *Scheduler, model: usize) ModelLive {
    var live: ModelLive = .{};
    var total: u128 = 0;
    var it = ActiveSlotIter.init(sch);
    while (it.next()) |s| {
        if (@intFromPtr(s.model) != model or !slotHoldsAdmission(s)) continue;
        live.slots +|= 1;
        total += slotReservationExact(s);
    }
    if (total > std.math.maxInt(u64)) {
        live.reserved = std.math.maxInt(u64);
        live.reserved_overflow = true;
    } else {
        live.reserved = @intCast(total);
    }
    return live;
}

/// True when `s` still holds refcount-shared buffers from `s.restored_entry` (not yet COW'd by a
/// first write, truncated, or released): another slot checking out that entry cannot donate in place.
pub fn sharesRestoredEntry(s: *const Slot) bool {
    if (s.restored_entry == 0) return false;
    if (s.cache.hasSharedView()) return true;
    // GLM restores `Entry.rows` into `slot.request` rather than `slot.cache`; before the first
    // prefill token appends and COWs the rows, the request still shares the entry's buffers.
    if (s.request) |*r| {
        if (r.residentBytes() > 0 and s.prefill_computed == 0 and s.legacy_gen == null) return true;
    }
    return false;
}

/// True when any live slot of `model` restored `entry_id` whole (matching `restoreEntry`'s whole-take rule),
/// so the token pool counts it once inside that slot's reservation and no eviction may take it. Partial restores
/// (`!s.restored_whole`) do not satisfy this because the slot's reservation does not cover `e.tokens.len`.
pub fn hasLiveEntryId(sch: *Scheduler, model: usize, entry_id: u64) bool {
    if (entry_id == 0) return false;
    var it = ActiveSlotIter.init(sch);
    while (it.next()) |s| {
        if (@intFromPtr(s.model) == model and slotHoldsAdmission(s) and s.restored_whole and s.restored_entry == entry_id) return true;
    }
    return false;
}

/// Deduplicated entry-id set for eviction protection: keeps up to 64 ids on the stack and spills to `ArrayList`
/// past 64 so live slots and pending restore targets are never silently dropped.
pub const EntryIdSet = struct {
    stack: [64]u64 = undefined,
    len: usize = 0,
    heap: std.ArrayList(u64) = .empty,

    pub fn deinit(self: *EntryIdSet, a: std.mem.Allocator) void {
        self.heap.deinit(a);
    }

    pub fn items(self: *const EntryIdSet) []const u64 {
        return if (self.heap.items.len > 0) self.heap.items else self.stack[0..self.len];
    }

    pub fn contains(self: *const EntryIdSet, id: u64) bool {
        return std.mem.indexOfScalar(u64, self.items(), id) != null;
    }

    pub fn add(self: *EntryIdSet, a: std.mem.Allocator, id: u64) !void {
        if (id == 0 or self.contains(id)) return;
        if (self.heap.items.len == 0) {
            if (self.len < self.stack.len) {
                self.stack[self.len] = id;
                self.len += 1;
                return;
            }
            try self.heap.ensureTotalCapacity(a, self.stack.len * 2);
            self.heap.appendSliceAssumeCapacity(self.stack[0..self.len]);
        }
        try self.heap.append(a, id);
    }

    pub fn addLive(self: *EntryIdSet, a: std.mem.Allocator, sch: *Scheduler, model: usize) !void {
        return self.addLiveExcluding(a, sch, model, null);
    }

    /// Entry ids held by live slots of `model` (excluding `exclude`): whole-entry restores (whose reservation
    /// covers the entry) plus any slot still sharing buffers of its restored entry (including partial restores
    /// before COW). Once a partial restore has COW'd (`!sharesRestoredEntry`), its donor is evictable again.
    pub fn addLiveExcluding(self: *EntryIdSet, a: std.mem.Allocator, sch: *Scheduler, model: usize, exclude: ?*const Slot) !void {
        var it = ActiveSlotIter.init(sch);
        while (it.next()) |s| {
            if (s == exclude or @intFromPtr(s.model) != model or !slotHoldsAdmission(s) or s.restored_entry == 0) continue;
            if (!s.restored_whole and !sharesRestoredEntry(s)) continue;
            try self.add(a, s.restored_entry);
        }
    }

    /// Entry ids a live slot of `model` restored whole: exactly the entries `hasLiveEntryId` names, so the ones
    /// `retainedTokensFor` leaves out because a slot's reservation already holds them. A partial restore that still
    /// shares its donor's buffers is protected from eviction (`addLive`) but is still counted as retained, so it is
    /// not here.
    pub fn addWholeLive(self: *EntryIdSet, a: std.mem.Allocator, sch: *Scheduler, model: usize) !void {
        var it = ActiveSlotIter.init(sch);
        while (it.next()) |s| {
            if (@intFromPtr(s.model) != model or !slotHoldsAdmission(s) or !s.restored_whole) continue;
            try self.add(a, s.restored_entry);
        }
    }

    /// Entry ids whose buffers another slot of `model` (excluding `exclude`) still shares across
    /// `decoding`, `prefilling`, and `cleanup_head` (even if finished/errored while awaiting `deinit`).
    pub fn addLiveShared(self: *EntryIdSet, a: std.mem.Allocator, sch: *Scheduler, model: usize, exclude: *const Slot) !void {
        var it = ActiveSlotIter.init(sch);
        while (it.next()) |s| {
            if (s == exclude or @intFromPtr(s.model) != model or !sharesRestoredEntry(s)) continue;
            try self.add(a, s.restored_entry);
        }
    }
};

/// Tokens the model's retained hot-cache entries hold in RAM, never an entry a live slot uses (its slot's
/// reservation holds it) and never a checked-out one. The SSD tier's records hold nothing in the token pool.
pub fn retainedTokensFor(sch: *Scheduler, model: *const model_registry_mod.LoadedModel) u64 {
    var live: EntryIdSet = .{};
    defer live.deinit(sch.allocator);
    live.addWholeLive(sch.allocator, sch, @intFromPtr(model)) catch {};
    return retainedTokensForWithLiveSet(model, live.items());
}

/// `retainedTokensFor` with the model's whole-restored live entry ids (`EntryIdSet.addWholeLive`) read once by the
/// caller, so a pass over the candidates walks the slots once instead of once per entry.
pub fn retainedTokensForWithLiveSet(model: *const model_registry_mod.LoadedModel, live_ids: []const u64) u64 {
    const hc = model.prefix_cache orelse return 0;
    var tokens: u64 = 0;
    for (hc.entries.items) |e| {
        if (e.checkout != null) continue;
        if (e.id != 0 and std.mem.indexOfScalar(u64, live_ids, e.id) != null) continue;
        tokens +|= e.tokens.len;
    }
    return tokens;
}

/// Inference thread, `queue_mu` held: publishes what `/props` reads without touching the hot cache.
pub fn publishModelReservedLocked(sch: *Scheduler, model: *model_registry_mod.LoadedModel) void {
    const n = liveFor(sch, @intFromPtr(model)).reserved +| retainedTokensFor(sch, model);
    model.reserved_tokens.store(n, .monotonic);
}

pub fn publishModelReserved(sch: *Scheduler, model: *model_registry_mod.LoadedModel) void {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    publishModelReservedLocked(sch, model);
}

/// A request's admission refusal for a `max_kv_tokens` its own reservation cannot fit, as the client reads it.
pub fn maxKvTokensRefusal(buf: []u8, cap: u64, reservation: u64, prompt: usize, max_tokens: u32) []const u8 {
    return std.fmt.bufPrint(buf, "This request reserves {d} tokens (prompt {d} + max_tokens {d}), above the model's max_kv_tokens {d}; lower the prompt or max_tokens, or raise max_kv_tokens", .{ reservation, prompt, max_tokens, cap }) catch "This request is above the model's max_kv_tokens.";
}

pub const AdmitTick = struct { admits: usize = 0, refused: usize = 0 };

/// The `[queue]` line of a candidate one of its model's caps holds this tick; null when neither cap holds it (an
/// earlier request of its model, an exclusive model's running one, or memory).
pub fn capWaitLine(buf: []u8, c: sched_policy.AdmitCand, cands: []const sched_policy.AdmitCand, verdicts: []const sched_policy.AdmitVerdict) ?[]const u8 {
    var tick_live: u32 = 0;
    for (cands, verdicts) |o, v| {
        if (v == .admit and o.model == c.model) tick_live += 1;
    }
    if (c.max_concurrent > 0 and c.live +| tick_live >= c.max_concurrent)
        return std.fmt.bufPrint(buf, "[queue] waiting for max_concurrent {d}: {d} of this model's requests run", .{ c.max_concurrent, c.live +| tick_live }) catch null;
    const held = sched_policy.heldTokensFor(c, cands, verdicts);
    if (c.max_kv_tokens > 0 and held.totalExceeds(c.reservation, c.max_kv_tokens))
        return std.fmt.bufPrint(buf, "[queue] waiting for max_kv_tokens {d}: {d} tokens held, this request reserves {d}", .{ c.max_kv_tokens, held.total(), c.reservation }) catch null;
    return null;
}

/// What `s` shares with a retained entry for the lookup to restore from it: the key its own lookup will ask with.
fn restoreKey(s: *const Slot) RestoreKey {
    const require_ssm_checkpoint = s.ssm_entries != null or (if (s.model.config) |c| @import("arch/prefix.zig").ownsState(c) else false);
    return .{
        .has_tools = s.has_tools,
        .vision_key = s.vision_key,
        .media_start = s.media_start,
        .media_chain = s.media_chain,
        .quant_config = s.cache.config,
        .require_ssm_checkpoint = require_ssm_checkpoint,
    };
}

/// The waiting requests one admission pass reads, in queue order.
pub const CAND_MAX = 64;

/// One candidate's restore match and prompt, read at most once per admission pass (and again only after a reclaim
/// pass evicted something) rather than once per reclaim pass. `gen` is the eviction generation `match` was read at;
/// `uncached` until the first read, so a candidate that never reaches the cache (no `max_kv_tokens`) never reads it.
const CandMatch = struct {
    prompt: []const u32,
    key: RestoreKey,
    match: RestoreMatch = .{},
    gen: u32 = uncached,

    const uncached = std.math.maxInt(u32);
};

/// The match read from the cache, hit or miss, unless a reclaim pass has evicted something since (`eviction_gen`
/// moved on): then a hit is kept while its entry is still there, and a miss is read again, since evicting a longer
/// partial match can expose a shorter whole one. `evictOldestForTokensDeferringSpill` is the only mutation a pass
/// makes, so between evictions every call after the first is a field read.
fn candMatchNow(cache: *const prefix_cache_mod.HotPrefixCache, cm: *CandMatch, eviction_gen: u32) RestoreMatch {
    if (cm.gen == eviction_gen) return cm.match;
    if (cm.gen != CandMatch.uncached and cm.match.id != 0) {
        var present = false;
        for (cache.entries.items) |e| if (e.id == cm.match.id) {
            present = true;
            break;
        };
        if (present) {
            cm.gen = eviction_gen;
            return cm.match;
        }
    }
    cm.match = cache.restoreEntry(cm.prompt, cm.key);
    cm.gen = eviction_gen;
    return cm.match;
}

/// Entry ids a live slot of each candidate's model restored whole, read once per admission pass
/// (`EntryIdSet.addWholeLive`) so a reclaim pass walks the slots once per model instead of once per entry.
const ModelLiveIds = struct {
    models: [CAND_MAX]usize = @splat(0),
    sets: [CAND_MAX]EntryIdSet = @splat(.{}),
    len: usize = 0,

    fn deinit(self: *ModelLiveIds, a: std.mem.Allocator) void {
        for (self.sets[0..self.len]) |*set| set.deinit(a);
    }

    /// The set of `model`'s live entry ids, built on first use.
    fn get(self: *ModelLiveIds, a: std.mem.Allocator, sch: *Scheduler, model: *LoadedModel) []const u64 {
        const model_id = @intFromPtr(model);
        for (self.models[0..self.len], 0..) |m, i| {
            if (m == model_id) return self.sets[i].items();
        }
        if (self.len == self.models.len) return &.{};
        self.models[self.len] = model_id;
        self.len += 1;
        self.sets[self.len - 1].addWholeLive(a, sch, model_id) catch {};
        return self.sets[self.len - 1].items();
    }
};

fn resolveCapVerdictsLocked(
    sch: *Scheduler,
    cand_buf: *[CAND_MAX]sched_policy.AdmitCand,
    verdicts: *[CAND_MAX]sched_policy.AdmitVerdict,
    n_cands: usize,
) void {
    var admit_idx: [16]usize = undefined;
    // Both read once for the whole reclaim loop: the match a candidate restores from, and its model's live entry
    // ids (the `retainedTokensFor` scan). `pass` re-reads only what a reclaim eviction could have changed: the match
    // is read lazily (only a candidate under `max_kv_tokens` asks for it) and `eviction_gen` counts the evictions.
    var matches: [CAND_MAX]CandMatch = undefined;
    for (sch.pending.items[0..n_cands], 0..) |s, i| matches[i] = .{ .prompt = s.full_prompt, .key = restoreKey(s) };
    var eviction_gen: u32 = 0;
    var live_ids: ModelLiveIds = .{};
    defer live_ids.deinit(sch.allocator);
    var pass: u8 = 0;
    while (true) : (pass += 1) {
        for (sch.pending.items[0..n_cands], 0..) |s, i| {
            const model = @as(usize, @intFromPtr(s.model));
            const cfg = s.model.config;
            const count_gate = if (cfg) |c| c.max_concurrent > 0 else false;
            const kv_cap = if (cfg) |c| c.max_kv_tokens > 0 else false;
            const live = if (kv_cap) liveFor(sch, model) else ModelLive{ .slots = if (count_gate) liveCountFor(sch, model) else 0 };
            const retained = if (kv_cap) retainedTokensForWithLiveSet(s.model, live_ids.get(sch.allocator, sch, s.model)) else 0;
            var own: u64 = 0;
            var own_id: u64 = 0;
            if (kv_cap and !s.skipPrefixCache()) if (s.model.prefix_cache) |*cache| {
                const match = candMatchNow(cache, &matches[i], eviction_gen);
                if (match.id != 0 and !hasLiveEntryId(sch, model, match.id)) {
                    own = match.tokens;
                    own_id = match.id;
                }
            };
            const exact_res = slotReservationExact(s);
            cand_buf[i] = .{
                .model = model,
                .exclusive = slotExclusiveDecode(s),
                .live = live.slots,
                .reserved = live.reserved,
                .retained = retained,
                .own_retained = own,
                .own_id = own_id,
                .reservation = @intCast(@min(exact_res, std.math.maxInt(u64))),
                .max_concurrent = if (cfg) |c| c.max_concurrent else 0,
                .max_kv_tokens = if (cfg) |c| c.max_kv_tokens else 0,
                .reserved_overflow = live.reserved_overflow,
                .reservation_overflow = exact_res > std.math.maxInt(u64),
            };
        }
        var live_buf: [CAND_MAX]sched_policy.AdmitCand = undefined;
        const n_live = heldExclusiveCovering(&live_buf, cand_buf[0..n_cands], &.{ sch.prefilling.items, sch.decoding.items }, sch.cleanup_head, slotExclusiveDecode);
        _ = sched_policy.admitPendingTick(cand_buf[0..n_cands], live_buf[0..n_live], &admit_idx, verdicts[0..n_cands]);
        // Retained entries are the only obstacle: give the pool room, then ask again.
        var reclaimed = false;
        for (sch.pending.items[0..n_cands], verdicts[0..n_cands], 0..) |s, v, i| {
            if (v != .reclaim) continue;
            const cfg = s.model.config orelse continue;
            const hc = if (s.model.prefix_cache) |*h| h else continue;
            const model_id = @intFromPtr(s.model);
            const live = liveFor(sch, model_id);
            var protect: EntryIdSet = .{};
            defer protect.deinit(sch.allocator);
            protect.addLive(sch.allocator, sch, model_id) catch continue;
            var credited: EntryIdSet = .{};
            defer credited.deinit(sch.allocator);
            const match = if (s.skipPrefixCache()) RestoreMatch{} else candMatchNow(hc, &matches[i], eviction_gen);
            // `own` subtracts only entries actually counted in `retainedTokensFor` (`!hasLiveEntryId`), even when
            // `protect` also shields a partially-restored entry whose buffers a live slot still shares.
            const own = if (match.id != 0 and !hasLiveEntryId(sch, model_id, match.id)) match.tokens else 0;
            if (own > 0) credited.add(sch.allocator, match.id) catch continue;
            protect.add(sch.allocator, match.id) catch continue;
            // A candidate this tick admits is not live yet: its reservation is held and its restore match kept.
            var sib_reserved: u128 = 0;
            var sib_own: u64 = 0;
            var protect_oom = false;
            for (sch.pending.items[0..n_cands], verdicts[0..n_cands], 0..) |o, ov, j| {
                if (ov != .admit or o.model != s.model) continue;
                sib_reserved += slotReservationExact(o);
                const m = if (o.skipPrefixCache()) RestoreMatch{} else candMatchNow(hc, &matches[j], eviction_gen);
                if (m.id == 0) continue;
                if (!hasLiveEntryId(sch, model_id, m.id) and !credited.contains(m.id)) {
                    sib_own +|= m.tokens;
                    credited.add(sch.allocator, m.id) catch {
                        protect_oom = true;
                        break;
                    };
                }
                protect.add(sch.allocator, m.id) catch {
                    protect_oom = true;
                    break;
                };
            }
            if (protect_oom) continue;
            const retained_now = retainedTokensForWithLiveSet(s.model, live_ids.get(sch.allocator, sch, s.model));
            const live_exact: u128 = if (live.reserved_overflow) @as(u128, std.math.maxInt(u64)) + 1 else live.reserved;
            // `Admission.credit_saturated`: single subtraction of saturating credit sum.
            const residual_retained: u64 = retained_now -| (own +| sib_own);
            const held: u128 = live_exact + sib_reserved + residual_retained + slotReservationExact(s);
            const need: u64 = @intCast(@min(held -| cfg.max_kv_tokens, std.math.maxInt(u64)));
            // `queue_mu` is held here and we are outside `arch_handle.turnFor`: defer any lazy SSD
            // eviction spills until `admitPending` unlocks `queue_mu` and enters each model's turn.
            if (need == 0 or hc.evictOldestForTokensDeferringSpill(need, protect.items()) == 0) continue;
            reclaimed = true;
            eviction_gen +%= 1;
        }
        if (!reclaimed or pass >= 8) break;
    }
}

/// A follower must still forward its last token. Short prompts already share a packed forward.
pub fn sharedPrefill(lead: *const Slot, follower: *const Slot) usize {
    if (lead.model != follower.model or lead.no_store_prefix_cache or lead.skipPrefixCache() or follower.skipPrefixCache()) return 0;
    if (lead.cancelled.load(.acquire) or follower.cancelled.load(.acquire)) return 0;
    const cap = @min(lead.full_prompt.len, follower.full_prompt.len) -| 1;
    if (cap < sched_policy.BURST_PREFILL_TOKENS) return 0;
    const hc = if (lead.model.prefix_cache) |*h| h else return 0;
    const has_disk = if (hc.disk) |*d| d.writer != null else false;
    if (!hc.ram_enabled and !hc.seats_ram_enabled and !has_disk) return 0;
    if (lead.model.ssm_checkpoint_stride == 0) return 0;
    if (lead.model.config) |cfg| {
        if (cfg.loop.active and cfg.loop.cd_omega > 0.0 and !lead.enable_thinking) return 0;
        // A RAM-only KVCache follower with deferred media skips `prefillSource` to avoid pinning the producer across `.encode`.
        if (!has_disk and follower.deferred_media != null and !@import("arch/prefix.zig").ownsState(cfg)) return 0;
        // Offloaded rows require a sidecar staged with the checkpoint, never a loan of RAM views.
        if (cfg.kv_offload_active and !(has_disk and hc.ssd_first and lead.facts.always_write_through)) return 0;
    }
    if (!std.meta.eql(lead.cache.config, follower.cache.config) or lead.enable_thinking != follower.enable_thinking) return 0;
    if (arch_handle.requestAblated(&lead.request) or arch_handle.requestAblated(&follower.request)) return 0;
    const media = prefix_cache_mod.mediaShareLimit(lead.vision_key, lead.media_start, follower.vision_key, follower.media_start, follower.media_chain) orelse return 0;
    const n = @import("prefix_policy.zig").commonPrefixLen(lead.full_prompt, follower.full_prompt, @min(cap, media));
    return if (n >= sched_policy.BURST_PREFILL_TOKENS) n else 0;
}

fn awaitPrefill(sch: *Scheduler, earlier: []const *Slot, s: *Slot) bool {
    if (s.full_prompt.len <= sched_policy.BURST_PREFILL_TOKENS or s.skipPrefixCache() or s.model.prefix_cache == null) return false;
    var ready: usize = 0;
    var pending: usize = 0;
    for (sch.prefilling.items) |lead| {
        const n = sharedPrefill(lead, s);
        if (n <= ready) continue;
        if (lead.prefillDriver()) |sp| {
            if (sp.activeJobConst()) |job| {
                if (!job.want_ssm_cp) continue;
                // A serial producer cannot lend an interior point until it yields at prompt end.
                if (sp.isPrefixDone() or (scheduler_state.prefillInterleaveEnabled() and job.ssm_cp_offset + job.pos >= job.shareTarget(n))) {
                    ready = n;
                    continue;
                }
            } else if (sp.hot_matched >= n) {
                ready = n;
                continue;
            }
        }
        pending = @max(pending, n);
    }
    for (earlier) |lead| if (sharedPrefill(lead, s) > ready) return true;
    return pending > ready;
}

/// `queue_mu` held: this tick's admits and refusals from `sch.pending`, under each model's `max_concurrent` and
/// `max_kv_tokens`. A candidate held only by retained entries first evicts them oldest-first (never one a live slot
/// holds or has checked out) and is asked again; one over the cap alone is refused with the number it needs. Fills
/// `to_prefill` and `refused` with slot pointers; the caller removes them from `pending`.
/// Passing empty slices for both `to_prefill` and `refused` runs only the cap-reclaim pass so `admitPending` can
/// flush `deferred_evicts` outside `queue_mu` before `memoryAdmitFilter` checks GPU/ledger memory.
pub fn admitWithinCaps(sch: *Scheduler, to_prefill: []*Slot, refused: []*Slot) AdmitTick {
    var cand_buf: [CAND_MAX]sched_policy.AdmitCand = undefined;
    var verdicts: [CAND_MAX]sched_policy.AdmitVerdict = undefined;
    const n_cands = @min(sch.pending.items.len, CAND_MAX);
    var tick: AdmitTick = .{};
    resolveCapVerdictsLocked(sch, &cand_buf, &verdicts, n_cands);
    if (to_prefill.len == 0 and refused.len == 0) return tick;
    // Policy first (exclusive, then the two caps), memory second: exactly the admits the policy picked are billed
    // together, and `admitted_held` is what later admissions and `/props` see.
    var admitted_idx: [64]usize = undefined;
    var n_admits: usize = 0;
    for (verdicts[0..n_cands], 0..) |v, i| {
        if (v != .admit or n_admits >= admitted_idx.len) continue;
        admitted_idx[n_admits] = i;
        n_admits += 1;
    }
    var memory_admitted_idx: [64]usize = undefined;
    const n_memory = memoryAdmitFilter(sch, admitted_idx[0..n_admits], memory_admitted_idx[0..n_admits]);
    for (sch.pending.items[0..n_cands], 0..) |s, i| {
        switch (verdicts[i]) {
            .admit => {
                if (std.mem.indexOfScalar(usize, memory_admitted_idx[0..n_memory], i) == null) continue;
                // Defer execution, not FIFO capacity: later requests may only use spare slots and bytes.
                if (awaitPrefill(sch, to_prefill[0..tick.admits], s)) continue;
                if (tick.admits < to_prefill.len) {
                    to_prefill[tick.admits] = s;
                    tick.admits += 1;
                }
            },
            .refuse => {
                const cfg = s.model.config orelse continue;
                var text = forward_refusal_mod.Text{};
                const line = maxKvTokensRefusal(&text.buf, cfg.max_kv_tokens, slotReservation(s), s.full_prompt.len, s.max_tokens);
                text.len = line.len;
                forward_refusal_mod.record(line);
                s.markError("PrefillDoesNotFit");
                log.info("[admission] refused: {s} req={d}\n", .{ line, s.request_id });
                if (tick.refused < refused.len) {
                    refused[tick.refused] = s;
                    tick.refused += 1;
                }
            },
            .wait, .reclaim => {
                if (s.isQueueLogged()) continue;
                var buf: [192]u8 = undefined;
                const line = capWaitLine(&buf, cand_buf[i], cand_buf[0..n_cands], verdicts[0..n_cands]) orelse continue;
                s.setQueueLogged(true);
                log.info("{s} req={d}\n", .{ line, s.request_id });
            },
        }
    }
    var published: [64]usize = undefined;
    var n_published: usize = 0;
    for (sch.pending.items[0..n_cands]) |s| {
        const id = @intFromPtr(s.model);
        if (std.mem.indexOfScalar(usize, published[0..n_published], id) != null) continue;
        if (n_published >= published.len) continue;
        published[n_published] = id;
        n_published += 1;
        publishModelReservedLocked(sch, s.model);
    }
    return tick;
}

/// Exclusive slots in `lists` (prefilling, decoding) and intrusive `cleanup_head` that still hold admission.
pub fn heldExclusive(
    out: []sched_policy.AdmitCand,
    lists: []const []const *Slot,
    cleanup_head: ?*const Slot,
    exclusive: *const fn (*const Slot) bool,
) usize {
    var n: usize = 0;
    const record = struct {
        fn add(dst: []sched_policy.AdmitCand, count: *usize, s: *const Slot, excl: *const fn (*const Slot) bool) bool {
            if (count.* >= dst.len) return false;
            if (slotHoldsAdmission(s) and excl(s)) {
                dst[count.*] = .{ .model = @intFromPtr(s.model), .exclusive = true };
                count.* += 1;
            }
            return true;
        }
    }.add;
    for (lists) |list| for (list) |s| {
        if (!record(out, &n, s, exclusive)) return n;
    };
    var cur = cleanup_head;
    while (cur) |s| : (cur = s.cleanup_next) {
        if (!record(out, &n, s, exclusive)) return n;
    }
    return n;
}

pub const HeldExclusiveResult = struct {
    len: usize,
    overflow: bool,
};

/// Collects distinct models currently holding an exclusive admission into `out`.
/// Sets `overflow = true` if more distinct exclusive models are active than `out.len`.
pub fn heldExclusiveModels(
    out: []sched_policy.AdmitCand,
    lists: []const []const *Slot,
    cleanup_head: ?*const Slot,
    exclusive: *const fn (*const Slot) bool,
) HeldExclusiveResult {
    var n: usize = 0;
    var overflow = false;
    const visit = struct {
        fn add(dst: []sched_policy.AdmitCand, count: *usize, ov: *bool, s: *const Slot, excl: *const fn (*const Slot) bool) void {
            if (!slotHoldsAdmission(s) or !excl(s)) return;
            const m = @intFromPtr(s.model);
            for (dst[0..count.*]) |e| if (e.model == m) return;
            if (count.* < dst.len) {
                dst[count.*] = .{ .model = m, .exclusive = true };
                count.* += 1;
            } else {
                ov.* = true;
            }
        }
    }.add;
    for (lists) |list| for (list) |s| visit(out, &n, &overflow, s, exclusive);
    var cur = cleanup_head;
    while (cur) |s| : (cur = s.cleanup_next) visit(out, &n, &overflow, s, exclusive);
    return .{ .len = n, .overflow = overflow };
}

/// Full scan for an active exclusive claim on `model` across `lists` and `cleanup_head`.
pub fn hasHeldExclusiveFor(
    lists: []const []const *Slot,
    cleanup_head: ?*const Slot,
    exclusive: *const fn (*const Slot) bool,
    model: usize,
) bool {
    for (lists) |list| for (list) |s| {
        if (@intFromPtr(s.model) == model and slotHoldsAdmission(s) and exclusive(s)) return true;
    };
    var cur = cleanup_head;
    while (cur) |s| : (cur = s.cleanup_next) {
        if (@intFromPtr(s.model) == model and slotHoldsAdmission(s) and exclusive(s)) return true;
    }
    return false;
}

/// Collects active exclusive claims covering every exclusive candidate model in `cands`.
/// Fast path records up to `out.len` distinct active exclusive models in one scan.
/// When more than `out.len` distinct exclusive models are active (`Admission.exclusive_truncation`),
/// falls back to a full scan per exclusive candidate model so slot #65+'s claim is never dropped.
pub fn heldExclusiveCovering(
    out: []sched_policy.AdmitCand,
    cands: []const sched_policy.AdmitCand,
    lists: []const []const *Slot,
    cleanup_head: ?*const Slot,
    exclusive: *const fn (*const Slot) bool,
) usize {
    const res = heldExclusiveModels(out, lists, cleanup_head, exclusive);
    if (!res.overflow) return res.len;
    var n: usize = 0;
    for (cands) |c| {
        if (!c.exclusive) continue;
        const seen = for (out[0..n]) |e| {
            if (e.model == c.model) break true;
        } else false;
        if (seen) continue;
        if (hasHeldExclusiveFor(lists, cleanup_head, exclusive, c.model)) {
            if (n < out.len) {
                out[n] = .{ .model = c.model, .exclusive = true };
                n += 1;
            }
        }
    }
    return n;
}

/// What a pending request waits behind. `running_*` describe the oldest live request; its
/// `running_max` less `running_generated` is an upper bound on the wait.
pub const QueueWait = struct {
    ahead: u32,
    running_prompt: u32 = 0,
    running_generated: u32 = 0,
    running_max: u32 = 0,
    /// Tokens per second the running request decoded so far; 0 when unmeasured.
    tps: f64 = 0,
};

/// Caller holds `queue_mu`. Null unless `slot` is still pending.
fn queueWaitLocked(sch: *Scheduler, slot: *const Slot) ?QueueWait {
    const pos = for (sch.pending.items, 0..) |p, i| {
        if (p == slot) break i;
    } else return null;
    var w = QueueWait{ .ahead = @intCast(pos) };
    var running: ?*const Slot = null;
    for ([_][]const *Slot{ sch.decoding.items, sch.prefilling.items }) |list| for (list) |s| {
        if (!slotHoldsAdmission(s) or s.cancelled.load(.acquire)) continue;
        w.ahead += 1;
        if (running == null) running = s;
    };
    if (running) |s| {
        const generated = @atomicLoad(u32, &s.completion_tokens, .monotonic);
        const decode_ns = @atomicLoad(u64, &s.decode_ns, .monotonic);
        w.running_prompt = @intCast(s.full_prompt.len);
        w.running_generated = generated;
        w.running_max = s.max_tokens;
        if (generated > 0 and decode_ns > 0) w.tps = @as(f64, @floatFromInt(generated)) * std.time.ns_per_s / @as(f64, @floatFromInt(decode_ns));
    }
    return w;
}

/// Connection thread: what `slot` waits behind, or null once it is admitted.
pub fn queueWait(sch: *Scheduler, slot: *const Slot) ?QueueWait {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return queueWaitLocked(sch, slot);
}

/// The `[queue]` log line (`log_line`) or the SSE comment line a streamed client gets, without
/// its line ending.
pub fn queueWaitText(buf: []u8, w: QueueWait, comptime log_line: bool) []const u8 {
    var out = std.Io.Writer.fixed(buf);
    out.print(if (log_line) "[queue] waiting behind {d} request(s)" else ": queued behind {d} request(s)", .{w.ahead}) catch return out.buffered();
    if (w.running_max == 0) return out.buffered();
    (if (log_line)
        out.print("; running: {d}+{d} of max {d} tokens", .{ w.running_prompt, w.running_generated, w.running_max })
    else
        out.print("; running {d} of {d} tokens", .{ w.running_generated, w.running_max })) catch return out.buffered();
    if (w.tps > 0) {
        const left: f64 = @floatFromInt(w.running_max -| w.running_generated);
        out.print(" (~{d} s at {d:.1} tok/s)", .{ @as(u64, @intFromFloat(@round(left / w.tps))), w.tps }) catch {};
    }
    return out.buffered();
}

/// Inference thread, `queue_mu` held: the one `[queue]` line a pending slot gets; null after it.
pub fn queueLogLine(sch: *Scheduler, buf: []u8, slot: *Slot) ?[]const u8 {
    if (slot.isQueueLogged()) return null;
    const w = queueWaitLocked(sch, slot) orelse return null;
    slot.setQueueLogged(true);
    return queueWaitText(buf, w, true);
}

/// The line for a slot that was logged as waiting and now starts; null when it never waited.
pub fn queueStartLine(buf: []u8, slot: *const Slot, waited_ns: u64) ?[]const u8 {
    if (!slot.isQueueLogged()) return null;
    const secs = @as(f64, @floatFromInt(waited_ns)) / std.time.ns_per_s;
    return std.fmt.bufPrint(buf, "[queue] started after {d:.1} s", .{secs}) catch null;
}

/// `commit` is the part of `needed` the request allocates after admission (cache growth the bill
/// prices up front); until it is resident, later admissions must leave it free. `held` is `needed`
/// less the bill's safety margin: what the request holds at its peak.
pub const MemoryBill = services_mod.MemoryBill;

/// How many of one tick's admits (queue order) go on to prefill. Each connection-thread bill
/// ran before any sibling allocated, so an ungated arch is re-billed here: an admit that does
/// not fit beside live requests plus this tick's earlier admits stays pending, and so does
/// every admit after it. Alone it proceeds: nobody would ever free memory for it. The gated arch
/// is billed here too, so a Qwen and a MiMo admit see each other, and again inside `runPrefill`.
/// `outstanding` is what live requests were admitted to allocate and have not yet.
pub fn admitsWithinMemory(bills: []const ?MemoryBill, live_company: bool, outstanding: u64) usize {
    var promised: u128 = outstanding;
    for (bills, 0..) |bill, i| {
        const b = bill orelse continue;
        if ((live_company or i > 0) and @as(u128, b.needed) + promised > b.available) return i;
        promised += b.needed;
    }
    return bills.len;
}

/// Like `admitsWithinMemory`, partitioned by budget domain (`?*const Ledger`): each static-ledger domain (`&l`)
/// tracks its own `live_company`, `outstanding`, same-tick `promised` bytes, and FIFO blocking independently of
/// other ledgers and off-ledger models, while off-ledger candidates (`null`) share the off-ledger pool (static
/// ledgers are already carved out globally via `ledger.unseenBeside`). Sets `admitted_out[i]` per candidate and
/// returns the total admitted count.
pub fn admitsWithinMemoryPerBillMask(
    bills: []const ?MemoryBill,
    domains: []const ?*const @import("billing/ledger.zig").Ledger,
    live_company: []const bool,
    outstanding: []const u64,
    admitted_out: []bool,
) usize {
    std.debug.assert(bills.len == domains.len);
    std.debug.assert(bills.len == live_company.len);
    std.debug.assert(bills.len == outstanding.len);
    std.debug.assert(bills.len == admitted_out.len);
    var admitted_count: usize = 0;
    for (bills, domains, live_company, outstanding, 0..) |bill, domain, live, out, i| {
        var promised: u128 = 0;
        var prior_in_domain = false;
        var domain_blocked = false;
        for (bills[0..i], domains[0..i], admitted_out[0..i]) |prev_bill, prev_domain, prev_ok| {
            if (prev_domain != domain) continue;
            if (!prev_ok) {
                domain_blocked = true;
                break;
            }
            if (prev_bill) |pb| {
                promised += pb.needed;
                prior_in_domain = true;
            }
        }
        if (domain_blocked) {
            admitted_out[i] = false;
            continue;
        }
        const b = bill orelse {
            admitted_out[i] = true;
            admitted_count += 1;
            continue;
        };
        if ((live or prior_in_domain) and @as(u128, b.needed) + out + promised > b.available) {
            admitted_out[i] = false;
            continue;
        }
        admitted_out[i] = true;
        admitted_count += 1;
    }
    return admitted_count;
}

/// Count-only wrapper around `admitsWithinMemoryPerBillMask` (returns how many candidates fit across all domains).
pub fn admitsWithinMemoryPerBill(
    bills: []const ?MemoryBill,
    domains: []const ?*const @import("billing/ledger.zig").Ledger,
    live_company: []const bool,
    outstanding: []const u64,
) usize {
    var mask: [64]bool = undefined;
    std.debug.assert(bills.len <= mask.len);
    return admitsWithinMemoryPerBillMask(bills, domains, live_company, outstanding, mask[0..bills.len]);
}

fn slotLedger(s: *const Slot) ?*const @import("billing/ledger.zig").Ledger {
    const cfg = s.model.config orelse return null;
    return cfg.static_ledger;
}

fn slotCountsForDomain(s: *const Slot, cand_ledger: ?*const @import("billing/ledger.zig").Ledger) bool {
    const s_ledger = slotLedger(s);
    if (s_ledger != cand_ledger) return false;
    // On the same static ledger, once `s.ledger != null` its reservation is already subtracted from `roomAfter(.parked)`.
    if (cand_ledger != null and s.ledger != null) return false;
    return true;
}

fn liveCompanyForDomain(sch: *const Scheduler, cand_ledger: ?*const @import("billing/ledger.zig").Ledger) bool {
    if (cand_ledger) |l| {
        if (l.of(.state) > 0 or l.of(.media) > 0) return true;
        for (sch.prefilling.items) |s| if (slotLedger(s) == l) return true;
        for (sch.decoding.items) |s| if (s.joinsTick() and slotLedger(s) == l) return true;
        var cur = sch.cleanup_head;
        while (cur) |s| : (cur = s.cleanup_next) {
            if (s.admission.hold_counted and slotLedger(s) == l) return true;
        }
        return false;
    }
    for (sch.prefilling.items) |s| if (slotLedger(s) == null) return true;
    for (sch.decoding.items) |s| if (s.joinsTick() and slotLedger(s) == null) return true;
    var static_held: u32 = 0;
    var it = ActiveSlotIter.init(sch);
    while (it.next()) |s| {
        if (s.admission.hold_counted) {
            if (slotLedger(s) == null) return true;
            static_held +|= 1;
        }
    }
    return sch.live_hold.requests > static_held;
}

fn outstandingForLedger(sch: *const Scheduler, cand_ledger: ?*const @import("billing/ledger.zig").Ledger) u64 {
    var outstanding: u64 = 0;
    for (sch.decoding.items) |s| {
        if (!s.joinsTick() or !slotCountsForDomain(s, cand_ledger)) continue;
        outstanding +|= slotOutstandingGrowth(s);
    }
    // A request still prefilling has its prefill's peak to come as well as its growth: what its bill priced it to
    // hold, less what it holds now (already subtracted from `cand_ledger` when `s.ledger != null` on the same ledger).
    for (sch.prefilling.items) |s| {
        if (!slotCountsForDomain(s, cand_ledger)) continue;
        outstanding +|= outstandingGrowth(@max(s.admission.admitted_held, s.admission.growth_commit), s.cache.residentBytes() +| sched.requestBytes(s));
    }
    return outstanding;
}

/// What a live slot was admitted to allocate and has not: its commitment less its resident
/// cache. A slot that reserves capacity up front drains its share at once.
pub fn outstandingGrowth(commit: u64, resident: u64) u64 {
    return commit -| resident;
}

fn slotOutstandingGrowth(s: *const Slot) u64 {
    var resident = s.cache.residentBytes();
    // A running request's own state (DeepSeek's decode state too) exists and `requestBytes` bills it.
    resident +|= sched.requestBytes(s);
    return outstandingGrowth(s.admission.growth_commit, resident);
}

/// The requests admitted and not yet freed, and the bytes their bills priced them to hold
/// (`Slot.admission.admitted_held`): what comes back once every one of them has finished.
pub const LiveHold = services_mod.LiveHold;

/// Connection thread: `Scheduler.live_hold`, under `queue_mu`.
pub fn liveHold(sch: *Scheduler) LiveHold {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return sch.live_hold;
}

/// `queue_mu` held: `slot` is admitted, and holds what its bill priced until `releaseHoldLocked` after its free.
pub fn countHoldLocked(sch: *Scheduler, slot: *Slot) void {
    slot.admission.hold_counted = true;
    sch.live_hold.requests += 1;
    sch.live_hold.bytes +|= slot.admission.admitted_held;
}

/// What `slots` were counted holding; read before they are freed.
pub fn heldBy(slots: []const *Slot) LiveHold {
    var hold: LiveHold = .{};
    for (slots) |s| if (s.admission.hold_counted) {
        hold.requests += 1;
        hold.bytes +|= s.admission.admitted_held;
    };
    return hold;
}

/// `queue_mu` held: `freed` (`heldBy`) has been freed.
pub fn releaseHoldLocked(sch: *Scheduler, freed: LiveHold) void {
    sch.live_hold.requests -|= freed.requests;
    sch.live_hold.bytes -|= freed.bytes;
}

/// `admitsWithinMemoryPerBillMask` over this tick's admits; writes admitted pending indices (in queue order) into
/// `admitted_out` when provided and returns the admitted count. Called under `queue_mu`.
pub fn memoryAdmitFilter(sch: *Scheduler, admit_idx: []const usize, admitted_out: ?[]usize) usize {
    const numbers_fn = sch.services.admission.numbers;
    var bills: [64]?MemoryBill = undefined;
    var domains: [64]?*const @import("billing/ledger.zig").Ledger = undefined;
    var live: [64]bool = undefined;
    var outstanding: [64]u64 = undefined;
    var admitted_mask: [64]bool = undefined;
    const n = @min(admit_idx.len, bills.len);
    for (admit_idx[0..n], 0..) |idx, i| {
        bills[i] = null;
        domains[i] = null;
        live[i] = false;
        outstanding[i] = 0;
        admitted_mask[i] = false;
        const s = sch.pending.items[idx];
        const cfg = s.model.config orelse continue;
        // A model with no handle is not loaded, except where a test's own bill hook stands in for the load.
        if (s.model.handle == null and numbers_fn == null) continue;
        const ablated = @import("arch/handle.zig").requestAblated(&s.request);
        domains[i] = cfg.static_ledger;
        if (cfg.static_ledger != null) {
            var protect: EntryIdSet = .{};
            defer protect.deinit(sch.allocator);
            protect.addLive(sch.allocator, sch, @intFromPtr(s.model)) catch {};
            bills[i] = if (comptime split.call_model_load_billing_extern)
                mlb_call.staticBillHoldBillProtecting(cfg, s.model, s.full_prompt.len, s.max_tokens, s.deferred_media, protect.items(), ablated)
            else
                @import("module_root").model_load_billing_backend.static_bill.holdBillProtectingWithAblation(cfg, s.model, s.full_prompt.len, s.max_tokens, s.deferred_media, protect.items(), ablated);
        } else if (numbers_fn) |f| {
            var bill: MemoryBill = undefined;
            f(cfg, s.full_prompt.len, s.max_tokens, &s.cache.config, prefill_plan.visionPrefillUnchunked(s.vision_embeddings != null or s.deferred_media != null), s.enable_mtp, ablated, &bill);
            bills[i] = bill;
        }
        if (bills[i] != null) {
            live[i] = liveCompanyForDomain(sch, cfg.static_ledger);
            outstanding[i] = outstandingForLedger(sch, cfg.static_ledger);
        }
    }
    const admitted = admitsWithinMemoryPerBillMask(bills[0..n], domains[0..n], live[0..n], outstanding[0..n], admitted_mask[0..n]);
    var out_n: usize = 0;
    for (admit_idx[0..n], bills[0..n], admitted_mask[0..n]) |idx, bill, ok| {
        if (!ok) continue;
        const s = sch.pending.items[idx];
        s.admission.growth_commit = if (bill) |b| b.commit else 0;
        s.admission.admitted_held = if (bill) |b| b.held else 0;
        if (admitted_out) |dst| {
            if (out_n < dst.len) dst[out_n] = idx;
        }
        out_n += 1;
    }
    for (0..n) |i| {
        if (admitted_mask[i]) continue;
        const held_bill = bills[i] orelse continue;
        var prior_blocked_in_domain = false;
        for (0..i) |j| {
            if (domains[j] == domains[i] and !admitted_mask[j]) {
                prior_blocked_in_domain = true;
                break;
            }
        }
        if (prior_blocked_in_domain) continue;
        const held = sch.pending.items[admit_idx[i]];
        if (!held.isMemoryHoldLogged()) {
            held.setMemoryHoldLogged(true);
            var siblings: u64 = 0;
            var promised: u64 = 0;
            for (bills[0..i], domains[0..i], admitted_mask[0..i]) |bill, domain, ok| {
                if (!ok or domain != domains[i]) continue;
                if (bill) |b| {
                    siblings += 1;
                    promised +|= b.needed;
                }
            }
            log.info("[admission] held: {d} tokens need ~{d}MB, ~{d}MB available beside live requests (~{d}MB of their growth outstanding, ~{d}MB to the {d} admitted with it); waiting for one to finish req={d}\n", .{
                held.full_prompt.len, held_bill.needed >> 20, held_bill.available >> 20, outstanding[i] >> 20, promised >> 20, siblings, held.request_id,
            });
        }
    }
    return admitted;
}

/// `admitsWithinMemoryPerBill` over this tick's admits; called under `queue_mu`.
pub fn memoryAdmitCount(sch: *Scheduler, admit_idx: []const usize) usize {
    return memoryAdmitFilter(sch, admit_idx, null);
}

test "admitsWithinMemory: siblings are billed together, a lone request always proceeds" {
    const gb: u64 = 1 << 30;
    const b: ?MemoryBill = .{ .needed = 8 * gb, .available = 20 * gb };
    // Four arrivals each fit alone against the same free memory; only two fit together.
    try testing.expectEqual(@as(usize, 2), admitsWithinMemory(&.{ b, b, b, b }, false, 0));
    // Beside a live request the first must fit by itself.
    const big: ?MemoryBill = .{ .needed = 30 * gb, .available = 20 * gb };
    try testing.expectEqual(@as(usize, 0), admitsWithinMemory(&.{ big, b }, true, 0));
    // Alone it proceeds whatever the bill: nothing would ever free memory for it.
    try testing.expectEqual(@as(usize, 1), admitsWithinMemory(&.{big}, false, 0));
    // A gated admit carries no bill here and never blocks the queue.
    try testing.expectEqual(@as(usize, 3), admitsWithinMemory(&.{ null, b, b }, false, 0));
}

test "admissionPassArmed: the evict-to-admit pass runs for every served arch, never an unserved one" {
    try test_note.needArchs(&.{"qwen4"});
    const qwen4 = ModelConfig{ .model_type = "qwen4_exp" };
    const unserved = ModelConfig{ .model_type = "not_a_served_arch", .has_sliding_window = true, .sliding_window = 128, .head_dim = 192 };
    try testing.expect(admissionPassArmed(&qwen4));
    try testing.expect(!admissionPassArmed(&unserved));
    try testing.expect(!admissionPassArmed(null));
}

test "the batched group is capped by padding waste: the longest slot sorts last and falls out" {
    var slots: [3]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.testSlotModel()));
    var group: [3]*Slot = undefined;
    for (&slots, &group, [_]usize{ 90_000, 1_000, 1_200 }) |*slot, *g, step| {
        slot.bindCtxForTest();
        slot.cache = .{ .entries = &.{}, .step = step, .allocator = testing.allocator, .config = .dense };
        g.* = slot;
    }
    var kv_lens: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    try testing.expectEqual(@as(usize, 2), padWasteKeepCount(&group, false, &kv_lens));
    try testing.expectEqualSlices(*Slot, &.{ &slots[1], &slots[2], &slots[0] }, &group);
    try testing.expectEqualSlices(u32, &.{ 1_000, 1_200, 90_000 }, kv_lens[0..3]);
}

test "the pad-waste cap reads the arch's TRUE attention KV length, not cache.step" {
    try test_note.needArchs(&.{"qwen4"});
    // `cache.step` is 0 forever on a linear-layer-0 trunk, so the cap never fired there.
    const lens = [_]usize{ 1_000, 1_000, 60_000 };
    const first_attn = [_]u32{ 3, 2, 7 }; // GDN / gated-conv / KDA spacings
    var caches: [3]KVCache = undefined;
    var built: usize = 0;
    defer for (caches[0..built]) |*c| c.deinit();
    for (lens, first_attn, 0..) |len, fa, i| {
        caches[i] = try KVCache.init(testing.allocator, 32);
        built += 1;
        caches[i].entries[fa].initialized = true;
        caches[i].entries[fa].offset = len;
        try testing.expectEqual(@as(usize, 0), caches[i].step); // the trap
    }

    var q4 = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    var kv_lens: [3]u32 = undefined;
    for (caches[0..], 0..) |*c, i| kv_lens[i] = batchKvLenOf(c, &q4);
    try testing.expectEqualSlices(u32, &[_]u32{ 1_000, 1_000, 60_000 }, &kv_lens);

    // Every other hybrid keeps `cache.step` (the cap stays dead there, pending a multi-stream measurement).
    for ([_][]const u8{"not_a_served_arch"}) |mt| {
        var cfg = model_mod.ModelConfig{ .model_type = mt };
        for (caches[0..]) |*c| try testing.expectEqual(@as(u32, 0), batchKvLenOf(c, &cfg));
    }
    for (caches[0..]) |*c| try testing.expectEqual(@as(u32, 0), batchKvLenOf(c, null));

    try testing.expectEqual(@as(usize, 2), sched_policy.batchedKvKeepCount(&kv_lens));
    try testing.expect(sched_policy.batchedPadWaste(&kv_lens) > sched_policy.MAX_PAD_WASTE);

    try testing.expectEqual(@as(usize, 3), sched_policy.batchedKvKeepCount(&[_]u32{ 0, 0, 0 }));
    try testing.expectEqual(@as(f64, 1.0), sched_policy.batchedPadWaste(&[_]u32{ 0, 0, 0 }));
}

test "an attention-first trunk's batching lengths are unchanged by the fix" {
    // Dense / attention-first archs are byte-identical across this change.
    const lens = [_]usize{ 1_000, 1_000, 1_000, 100_000 };
    var unserved = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    var caches: [4]KVCache = undefined;
    var built: usize = 0;
    defer for (caches[0..built]) |*c| c.deinit();
    var kv_lens: [4]u32 = undefined;
    for (lens, 0..) |len, i| {
        caches[i] = try KVCache.init(testing.allocator, 8);
        built += 1;
        caches[i].step = len;
        caches[i].entries[0].initialized = true;
        caches[i].entries[0].offset = len;
        kv_lens[i] = batchKvLenOf(&caches[i], &unserved);
    }
    try testing.expectEqualSlices(u32, &[_]u32{ 1_000, 1_000, 1_000, 100_000 }, &kv_lens);
    var q4b = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    for (caches[0..], 0..) |*c, i| try testing.expectEqual(kv_lens[i], batchKvLenOf(c, &q4b));
    try testing.expectEqual(@as(usize, 3), sched_policy.batchedKvKeepCount(&kv_lens));
    try testing.expectEqual(
        sched_policy.batchedKvKeepCount(&[_]u32{ 1_000, 1_000, 1_000, 100_000 }),
        sched_policy.batchedKvKeepCount(&kv_lens),
    );
}

test "a cancelled or queued-for-cleanup slot still blocks exclusive admission until released" {
    const Fake = struct {
        fn exclusive(_: *const Slot) bool {
            return true;
        }
    };
    var model: LoadedModel = undefined;
    var live = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    live.bindCtxForTest();
    var cancelled = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    cancelled.bindCtxForTest();
    var queued = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    queued.bindCtxForTest();
    var queued2 = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    queued2.bindCtxForTest();
    var finished = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    finished.bindCtxForTest();
    for ([_]*Slot{ &live, &cancelled, &queued, &queued2, &finished }) |s| {
        s.model = &model;
        s.finished = false;
        s.error_code = null;
        s.cancelled = .init(false);
    }
    cancelled.cancelled.store(true, .release);
    finished.finished = true;
    var out: [8]sched_policy.AdmitCand = undefined;
    const decoding = [_]*Slot{ &live, &cancelled, &finished };
    queued.cleanup_next = &queued2;
    queued2.cleanup_next = null;
    try testing.expectEqual(@as(usize, 4), heldExclusive(&out, &.{&decoding}, &queued, Fake.exclusive));
    try testing.expectEqual(@as(usize, 0), heldExclusive(&out, &.{&.{}}, null, Fake.exclusive));
}

test "postEvictionPrefillChunk: the re-asked width is the one that runs, in BOTH directions" {
    // 1. Admitted at 1024, affords 4096 after the pass: runs at 4096, logs the widen.
    {
        const d = postEvictionPrefillChunk(1024, 4096);
        try testing.expectEqual(@as(u32, 4096), d.width);
        try testing.expect(d.widened);
        try testing.expect(!d.moved);
    }
    try testing.expectEqual(@as(u32, 8192), postEvictionPrefillChunk(512, 8192).width);

    // 2. No eviction pass ran: the re-ask is the only ask, nothing reportable.
    {
        const d = postEvictionPrefillChunk(0, 1024);
        try testing.expectEqual(@as(u32, 1024), d.width);
        try testing.expect(!d.widened);
        try testing.expect(!d.moved);
    }
    try testing.expectEqual(@as(u32, 512), postEvictionPrefillChunk(0, 512).width);
    try testing.expectEqual(@as(u32, 0), postEvictionPrefillChunk(0, 0).width);

    // 3. A narrower re-ask still wins (`@max` would widen on memory that is gone).
    {
        const d = postEvictionPrefillChunk(4096, 1024);
        try testing.expectEqual(@as(u32, 1024), d.width);
        try testing.expect(d.moved);
        try testing.expect(!d.widened);
    }
    try testing.expectEqual(@as(u32, 512), postEvictionPrefillChunk(2048, 512).width);

    // 4. Unchanged memory is a no-op in both directions.
    inline for (.{ 512, 1024, 2048, 4096, 8192 }) |w| {
        const d = postEvictionPrefillChunk(w, w);
        try testing.expectEqual(@as(u32, w), d.width);
        try testing.expect(!d.widened and !d.moved);
    }

    // 5. Never below the ladder floor: this function computes no width of its own.
    inline for (.{ 512, 1024, 2048, 4096, 8192 }) |floor| {
        try testing.expectEqual(@as(u32, floor), postEvictionPrefillChunk(8192, floor).width);
    }
}

test "admitsWithinMemory: a live request's outstanding growth is not free headroom" {
    const gb: u64 = 1 << 30;
    const b: ?MemoryBill = .{ .needed = 9 * gb, .available = 10 * gb };
    try testing.expectEqual(@as(usize, 1), admitsWithinMemory(&.{b}, true, 0));
    try testing.expectEqual(@as(usize, 0), admitsWithinMemory(&.{b}, true, 2 * gb));
    // Alone nothing is outstanding, and the lone request proceeds whatever the bill.
    try testing.expectEqual(@as(usize, 1), admitsWithinMemory(&.{b}, false, 0));
}

test "a staggered admission waits for the growth an earlier request was admitted to allocate, and for a finished one's slot to be freed" {
    const gb: u64 = 1 << 30;
    const Probe = struct {
        var available: u64 = 10 * gb;
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 9 * gb, .available = available, .commit = 6 * gb };
        }
    };
    var cfg = ModelConfig{ .model_type = "unserved_arch" };
    var xfm: Trunk = undefined;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var a = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    a.bindCtxForTest();
    a.model = &model;
    a.full_prompt = &.{};
    a.max_tokens = 1;
    a.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    a.request = null;
    a.vision_embeddings = null;
    a.enable_mtp = false;
    a.setMemoryHoldLogged(true);
    a.cancelled = std.atomic.Value(bool).init(false);
    a.finished = false;
    a.error_code = null;
    a.admission.growth_commit = 0;
    var b = a;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(Probe.numbers);
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.live_hold = .{};
    defer sch.pending.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);

    try sch.pending.append(testing.allocator, &a);
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
    try testing.expectEqual(6 * gb, a.admission.growth_commit);

    // A decodes with nothing of its growth resident yet; B arrives a tick later.
    _ = sch.pending.orderedRemove(0);
    try sch.decoding.append(testing.allocator, &a);
    try sch.pending.append(testing.allocator, &b);
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));
    try testing.expectEqual(@as(u64, 0), b.admission.growth_commit);

    // A is still prefilling: the whole of what its bill holds is to come, its prefill's peak too.
    _ = sch.decoding.orderedRemove(0);
    sch.prefilling = .empty;
    defer sch.prefilling.deinit(testing.allocator);
    try sch.prefilling.append(testing.allocator, &a);
    a.admission.admitted_held = 9 * gb;
    Probe.available = 17 * gb;
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));
    Probe.available = 18 * gb;
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
    b.admission.growth_commit = 0;
    Probe.available = 10 * gb;
    _ = sch.prefilling.orderedRemove(0);
    try sch.decoding.append(testing.allocator, &a);

    // A finished A holds its memory until its slot is freed: B, short of it, waits instead of going on alone.
    a.finished = true;
    Probe.available = 8 * gb;
    defer Probe.available = 10 * gb;
    sch.live_hold = .{ .requests = 1, .bytes = 9 * gb };
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));
    // Freed, its commitment is gone and B proceeds.
    Probe.available = 10 * gb;
    sch.live_hold = .{};
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
}

test "a request held beside the siblings admitted in its tick says what they were promised" {
    const gb: u64 = 1 << 30;
    const Probe = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 4 * gb, .available = 10 * gb, .commit = 4 * gb };
        }
    };
    const path = "/tmp/sushi-admission-held.log";
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }
    var cfg = ModelConfig{ .model_type = "unserved_arch" };
    var xfm: Trunk = undefined;
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var a = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    a.bindCtxForTest();
    a.model = &model;
    a.full_prompt = &.{};
    a.max_tokens = 1;
    a.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    a.request = null;
    a.vision_embeddings = null;
    a.enable_mtp = false;
    a.setMemoryHoldLogged(false);
    a.cancelled = std.atomic.Value(bool).init(false);
    a.finished = false;
    a.error_code = null;
    a.admission.growth_commit = 0;
    var b = a;
    var c = a;
    c.request_id = 42;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(Probe.numbers);
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.live_hold = .{};
    defer sch.pending.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    for ([_]*Slot{ &a, &b, &c }) |s| try sch.pending.append(testing.allocator, s);
    // Each fits the free memory alone; the third does not fit beside the two before it.
    try testing.expectEqual(@as(usize, 2), memoryAdmitCount(&sch, &.{ 0, 1, 2 }));
    noteSerial(&sch, &c, .penalty);

    var buf: [2048]u8 = undefined;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, &buf, buf.len);
    const text = buf[0..if (n > 0) @intCast(n) else 0];
    errdefer std.debug.print("the held line: {s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "[admission] held: 0 tokens need ~4096MB, ~10240MB available beside live requests (~0MB of their growth outstanding, ~8192MB to the 2 admitted with it); waiting for one to finish req=42\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "[batched] slot serial: penalty (model=m) req=42\n") != null);
}

test "a commitment is released as the cache allocates it" {
    try testing.expectEqual(@as(u64, 6), outstandingGrowth(6, 0));
    try testing.expectEqual(@as(u64, 2), outstandingGrowth(6, 4));
    // A slot that reserves its whole capacity up front drains its share at once.
    try testing.expectEqual(@as(u64, 0), outstandingGrowth(6, 6));
    try testing.expectEqual(@as(u64, 0), outstandingGrowth(6, 7));
}

/// A slot reduced to the fields the queue report reads; no mlx state.
fn queueTestSlot(prompt_len: usize, generated: u32, max: u32, decode_s: u64) Slot {
    var s = Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.testSlotModel());
    s.full_prompt = scheduler_mod.queue_test_prompt[0..prompt_len];
    s.setCompletionTokens(generated);
    s.max_tokens = max;
    s.setDecodeNs(decode_s * std.time.ns_per_s);
    s.finished = false;
    s.error_code = null;
    s.cancelled = .init(false);
    s.setQueueLogged(false);
    return s;
}

test "a request held behind a running one logs what it waits behind, once" {
    const a = testing.allocator;
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    var running = queueTestSlot(3000, 8000, 32768, 200);
    var first = queueTestSlot(10, 0, 100, 0);
    var second = queueTestSlot(10, 0, 100, 0);
    try sch.decoding.append(a, &running);
    try sch.pending.append(a, &first);
    try sch.pending.append(a, &second);

    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "[queue] waiting behind 1 request(s); running: 3000+8000 of max 32768 tokens (~619 s at 40.0 tok/s)",
        queueLogLine(&sch, &buf, &first).?,
    );
    try testing.expect(queueLogLine(&sch, &buf, &first) == null);
    try testing.expectEqualStrings(
        "[queue] waiting behind 2 request(s); running: 3000+8000 of max 32768 tokens (~619 s at 40.0 tok/s)",
        queueLogLine(&sch, &buf, &second).?,
    );
}

test "the queue report leaves out a decode rate nobody has measured, and a slot that is not queued has none" {
    const a = testing.allocator;
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    var running = queueTestSlot(3000, 0, 32768, 0);
    var waiting = queueTestSlot(10, 0, 100, 0);
    var other = queueTestSlot(10, 0, 100, 0);
    try sch.prefilling.append(a, &running);
    try sch.pending.append(a, &waiting);
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "[queue] waiting behind 1 request(s); running: 3000+0 of max 32768 tokens",
        queueLogLine(&sch, &buf, &waiting).?,
    );
    try testing.expect(queueWaitLocked(&sch, &other) == null);
    running.finished = true;
    const w = queueWaitLocked(&sch, &waiting).?;
    try testing.expectEqual(@as(u32, 0), w.ahead);
    try testing.expectEqualStrings("[queue] waiting behind 0 request(s)", queueWaitText(&buf, w, true));
}

test "a request that waited reports how long once it starts, and one that did not stays silent" {
    var buf: [64]u8 = undefined;
    var waited = queueTestSlot(10, 0, 100, 0);
    waited.setQueueLogged(true);
    try testing.expectEqualStrings("[queue] started after 12.3 s", queueStartLine(&buf, &waited, 12_340_000_000).?);
    var direct = queueTestSlot(10, 0, 100, 0);
    try testing.expect(queueStartLine(&buf, &direct, 12_340_000_000) == null);
}

test "the streamed queue notice is one SSE comment line with the same numbers" {
    var buf: [256]u8 = undefined;
    const w = QueueWait{ .ahead = 2, .running_prompt = 3000, .running_generated = 8000, .running_max = 32768, .tps = 40 };
    try testing.expectEqualStrings(
        ": queued behind 2 request(s); running 8000 of 32768 tokens (~619 s at 40.0 tok/s)",
        queueWaitText(&buf, w, false),
    );
}

fn admissionTestEntry(allocator: std.mem.Allocator, tokens: []const u32, used: u64) !@import("prefix_cache_client.zig").Entry {
    return .{
        .tokens = try allocator.dupe(u32, tokens),
        .has_tools = false,
        .snapshot = .{ .entries = try allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = used,
        .quant_config = @import("kv_quant.zig").KVQuantConfig.dense,
        .kv_bytes = tokens.len * 10,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    };
}

fn admissionTestModel(cfg: *ModelConfig, ram: bool, model: *model_registry_mod.LoadedModel) void {
    model.* = undefined;
    model.config = cfg;
    model.handle = null;
    model.vision_encoder = null;
    model.mtp = null;
    model.prefix_cache = if (ram) @import("prefix_cache_client.zig").HotPrefixCache.initWithMem(testing.allocator, @import("prefix_cache_client.zig").unlimited_entries, 0) else null;
}

test "a request a cap holds says which cap in its queue line, and one only behind its model's earlier request says nothing" {
    const t = testing;
    var buf: [192]u8 = undefined;
    const A: usize = 0xA0;
    const cands = [_]sched_policy.AdmitCand{
        .{ .model = A, .exclusive = false, .live = 1, .max_concurrent = 2, .reservation = 10 },
        .{ .model = A, .exclusive = false, .live = 1, .max_concurrent = 2, .reservation = 10 },
    };
    const verdicts = [_]sched_policy.AdmitVerdict{ .admit, .wait };
    try t.expectEqualStrings("[queue] waiting for max_concurrent 2: 2 of this model's requests run", capWaitLine(&buf, cands[1], &cands, &verdicts).?);
    const kv = [_]sched_policy.AdmitCand{.{ .model = A, .exclusive = false, .reserved = 3410, .reservation = 3410, .max_kv_tokens = 6000 }};
    try t.expectEqualStrings("[queue] waiting for max_kv_tokens 6000: 3410 tokens held, this request reserves 3410", capWaitLine(&buf, kv[0], &kv, &.{.wait}).?);
    const fifo = [_]sched_policy.AdmitCand{.{ .model = A, .exclusive = false, .reserved = 10, .reservation = 10, .max_kv_tokens = 6000 }};
    try t.expect(capWaitLine(&buf, fifo[0], &fifo, &.{.wait}) == null);
}

test "capWaitLine counts a restored entry once when two admitted siblings restore different max_kv_tokens entries" {
    const A: usize = 0xA0;
    var buf: [192]u8 = undefined;
    const cands = [_]sched_policy.AdmitCand{
        .{ .model = A, .exclusive = false, .max_kv_tokens = 25, .own_retained = 60, .own_id = 1, .reservation = 10 },
        .{ .model = A, .exclusive = false, .max_kv_tokens = 25, .own_retained = 40, .own_id = 2, .reservation = 10 },
        .{ .model = A, .exclusive = false, .max_kv_tokens = 25, .retained = 100, .reservation = 10 },
    };
    const verdicts = [_]sched_policy.AdmitVerdict{ .admit, .admit, .wait };
    const line = capWaitLine(&buf, cands[2], &cands, &verdicts) orelse return error.NoWaitLine;
    try testing.expectEqualStrings("[queue] waiting for max_kv_tokens 25: 20 tokens held, this request reserves 10", line);
}

test "with max_kv_tokens set, a candidate evicts the oldest retained entry and admits instead of waiting" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_concurrent = 4;
    cfg.max_kv_tokens = 200;
    var model: model_registry_mod.LoadedModel = undefined;
    admissionTestModel(&cfg, true, &model);
    defer model.prefix_cache.?.deinit();
    const hc = &model.prefix_cache.?;
    try hc.entries.append(a, try admissionTestEntry(a, &.{ 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030 }, 1));
    try hc.entries.append(a, try admissionTestEntry(a, &.{ 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027, 2028, 2029, 2030 }, 2));
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);
    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 1);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 70 });
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 0), tick.refused);
    try testing.expect(planned[0] == slot);
    // The oldest entry paid; the newer one stays.
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 2001), hc.entries.items[0].tokens[0]);
}

test "a candidate over max_kv_tokens alone is refused once, naming the cap and its reservation" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_concurrent = 4;
    cfg.max_kv_tokens = 200;
    var model: model_registry_mod.LoadedModel = undefined;
    admissionTestModel(&cfg, false, &model);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 1);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 100 });
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 0), tick.admits);
    try testing.expectEqual(@as(usize, 1), tick.refused);
    try testing.expect(refused[0] == slot);
    try testing.expect(slot.errorNameIs("PrefillDoesNotFit"));
    try testing.expect(std.mem.indexOf(u8, slot.forward_refusal.?.text(), "max_kv_tokens 200") != null);
    try testing.expect(std.mem.indexOf(u8, slot.forward_refusal.?.text(), "220 tokens") != null);
}

test "the caps pick the candidates and memory admits from them: two that fit alone admit one, with their hold billed" {
    const a = testing.allocator;
    const Probe = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 8, .available = 10, .commit = 6, .held = 5 };
        }
    };
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_concurrent = 4;
    cfg.max_kv_tokens = 0;
    var model: model_registry_mod.LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.mtp = null;
    var prompt = [_]u32{1};
    var slots: [2]Slot = undefined;
    for (&slots, 0..) |*s, i| {
        s.* = Slot.initForTest(std.testing.io, a, &model);
        s.full_prompt = prompt[0..];
        s.max_tokens = 1;
        s.cache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = trunk.KVQuantConfig.dense };
        s.setMemoryHoldLogged(true);
        s.setQueueLogged(true);
        s.admission.growth_commit = 0;
        s.admission.admitted_held = 0;
        s.restored_entry = 0;
        if (i == 1) prompt[0] = 2;
    }
    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(Probe.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.pending.append(a, &slots[0]);
    try sch.pending.append(a, &slots[1]);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expect(planned[0] == &slots[0]);
    try testing.expectEqual(@as(u64, 5), slots[0].admission.admitted_held);
    try testing.expectEqual(@as(u64, 6), slots[0].admission.growth_commit);
    try testing.expectEqual(@as(u64, 0), slots[1].admission.admitted_held);
}

fn kvCapSlot(model: *model_registry_mod.LoadedModel, prompt: []u32, max_tokens: u32, restored_entry: u64) Slot {
    var s = Slot.initForTest(std.testing.io, testing.allocator, model);
    s.model = model;
    s.full_prompt = prompt;
    s.max_tokens = max_tokens;
    s.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense };
    s.request = null;
    s.vision_embeddings = null;
    s.deferred_media = null;
    s.enable_mtp = false;
    s.enable_drafter = false;
    s.legacy_gen = null;
    s.setMemoryHoldLogged(true);
    s.setQueueLogged(true);
    s.cancelled = std.atomic.Value(bool).init(false);
    s.finished = false;
    s.error_code = null;
    s.admission.growth_commit = 0;
    s.admission.admitted_held = 0;
    s.restored_entry = restored_entry;
    s.restored_whole = restored_entry != 0;
    return s;
}

fn kvCapModel(cfg: *ModelConfig, model: *model_registry_mod.LoadedModel) *@import("prefix_cache_client.zig").HotPrefixCache {
    cfg.max_concurrent = 0;
    model.config = cfg;
    model.handle = null;
    model.vision_encoder = null;
    model.mtp = null;
    model.prefix_cache = @import("prefix_cache_client.zig").HotPrefixCache.initWithMem(testing.allocator, @import("prefix_cache_client.zig").unlimited_entries, 0);
    return &model.prefix_cache.?;
}

test "shared prefill: wait only for a compatible producer, including one admitted in this tick" {
    const a = testing.allocator;
    var cfg: ModelConfig = .{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer hc.deinit();
    model.ssm_checkpoint_stride = 4096;
    var sch = submitTestScheduler(a, 4);
    defer sch.pending.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.decoding.deinit(a);
    var ids: [9242]u32 = @splat(1);
    var fork = ids;
    fork[8300] = 2;
    var lead = kvCapSlot(&model, &ids, 16, 0);
    var copy = kvCapSlot(&model, &ids, 32, 0);
    var branch = kvCapSlot(&model, &fork, 16, 0);
    var planned: [4]*Slot = undefined;
    var refused: [4]*Slot = undefined;
    var bypass = kvCapSlot(&model, ids[0..8], 4, 0);
    bypass.setSkipPrefixCache(true);
    cfg.max_concurrent = 2;
    try sch.pending.appendSlice(a, &.{ &lead, &copy, &bypass });
    try testing.expectEqual(@as(usize, 1), admitWithinCaps(&sch, &planned, &refused).admits);
    try testing.expectEqual(&lead, planned[0]);
    try sch.prefilling.append(a, sch.pending.orderedRemove(0));
    try testing.expectEqual(@as(usize, 0), admitWithinCaps(&sch, &planned, &refused).admits);
    cfg.max_concurrent = 3;
    try testing.expectEqual(@as(usize, 1), admitWithinCaps(&sch, &planned, &refused).admits);
    try testing.expectEqual(&bypass, planned[0]);
    cfg.max_concurrent = 0;
    sch.pending.items[1] = &branch;
    try testing.expectEqual(@as(usize, 0), admitWithinCaps(&sch, &planned, &refused).admits);
    lead.cancelled.store(true, .release);
    try testing.expectEqual(@as(usize, 1), admitWithinCaps(&sch, &planned, &refused).admits);
    try testing.expectEqual(&copy, planned[0]);
    lead.cancelled.store(false, .release);
    lead.no_store_prefix_cache = true;
    copy.setSkipPrefixCache(true);
    try testing.expectEqual(@as(usize, 2), admitWithinCaps(&sch, &planned, &refused).admits);
    lead.no_store_prefix_cache = false;
    lead.vision_key = 1;
    lead.media_start = 8;
    try testing.expectEqual(@as(usize, 2), admitWithinCaps(&sch, &planned, &refused).admits);
    lead.vision_key = 0;
    lead.media_start = null;
    copy.setSkipPrefixCache(false);
    cfg.kv_offload_active = true;
    try testing.expectEqual(@as(usize, 2), admitWithinCaps(&sch, &planned, &refused).admits);
    cfg.kv_offload_active = false;

    // A warm start on a shorter branch cannot serve the two identical longer prompts.
    lead.full_prompt = &fork;
    branch.full_prompt = &ids;
    const host = sch.prefillHost();
    const sv = scheduler_mod.slotPrefillView(&lead);
    const sp = try scheduler_mod.SlotPrefill.of(&host, &sv);
    defer scheduler_mod.closePrefill(&lead);
    sp.state = .plan;
    sp.hot_matched = 8300;
    try testing.expectEqual(@as(usize, 1), admitWithinCaps(&sch, &planned, &refused).admits);
    sp.hot_matched = 9241;
    lead.full_prompt = &ids;
    try testing.expectEqual(@as(usize, 2), admitWithinCaps(&sch, &planned, &refused).admits);

    // The next chunk would replace the only usable checkpoint before the prompts diverge.
    fork[6000] = 2;
    copy.full_prompt = &fork;
    sp.hot_matched = 0;
    sp.state = .{ .chunks = undefined };
    defer sp.state = .plan;
    const job = sp.activeJob().?;
    job.phase = .stepping;
    job.want_ssm_cp = true;
    job.cp_grid = 4096;
    job.ssm_cp_offset = 0;
    job.loop_end = ids.len - 1;
    job.pos = 4096;
    const saved = scheduler_mod.prefill_driver.swapPrefillInterleaveForTest(true);
    defer _ = scheduler_mod.prefill_driver.swapPrefillInterleaveForTest(saved);
    try testing.expectEqual(@as(usize, 1), admitWithinCaps(&sch, &planned, &refused).admits);
    try testing.expectEqual(&copy, planned[0]);
    _ = scheduler_mod.prefill_driver.swapPrefillInterleaveForTest(false);
    try testing.expectEqual(@as(usize, 0), admitWithinCaps(&sch, &planned, &refused).admits);
    job.pos = job.loop_end;
    job.phase = .prefix_done;
    try testing.expectEqual(@as(usize, 2), admitWithinCaps(&sch, &planned, &refused).admits);
    // The disk can stay attached after its writer failed to start.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    hc.disk = try @import("kv_disk_client.zig").DiskTier.init(a, testing.io, base, "shared", 0, 1024);
    defer {
        hc.disk.?.deinit();
        hc.disk = null;
    }
    hc.ssd_first = true;
    var points = [_]trunk.SSMCheckpoint{.{ .pos = 4096, .layers = &.{} }};
    job.ssm_checkpoints = .initBuffer(&points);
    job.ssm_checkpoints.items.len = 1;
    const src = scheduler_mod.inference_loop_mod.prefillSource(&sch, &copy) orelse return error.MissingRamFallback;
    try testing.expectEqual(&points[0], src.point);
    hc.disk.?.enableBackgroundWriter();
    try testing.expect(hc.disk.?.writer != null);
    try testing.expect(scheduler_mod.inference_loop_mod.prefillSource(&sch, &copy) == null);
    const reader = try scheduler_mod.SlotPrefill.of(&host, &scheduler_mod.slotPrefillView(&copy));
    defer scheduler_mod.closePrefill(&copy);
    reader.state = .{ .restore = .{ .target = null, .rec = .none } };
    try testing.expect(scheduler_mod.inference_loop_mod.prefillSource(&sch, &copy) != null);
    hc.ram_enabled = false;
    try testing.expect(scheduler_mod.inference_loop_mod.prefillSource(&sch, &copy) == null);

    // Both RAM and background SSD writer off: sharedPrefill declines to stall followers.
    const saved_writer = hc.disk.?.writer;
    hc.disk.?.writer = null;
    defer hc.disk.?.writer = saved_writer;
    try testing.expectEqual(@as(usize, 0), sharedPrefill(&lead, &copy));
    hc.ram_enabled = true;

    // Under kv_offload_active with a dead SSD writer, SSD-first always_write_through cannot stage `.kvp`.
    cfg.kv_offload_active = true;
    lead.facts.always_write_through = true;
    try testing.expectEqual(@as(usize, 0), sharedPrefill(&lead, &copy));
    cfg.kv_offload_active = false;
    lead.facts.always_write_through = false;

    // Deferred-media follower on a RAM-only KVCache model does not take a live KVCache loan or stall.
    lead.cache.step = 4096;
    copy.deferred_media = @ptrFromInt(8);
    try testing.expect(scheduler_mod.inference_loop_mod.prefillSource(&sch, &copy) == null);
    hc.disk.?.writer = null;
    try testing.expectEqual(@as(usize, 0), sharedPrefill(&lead, &copy));
    copy.deferred_media = null;
    lead.cache.step = 0;
    hc.disk.?.writer = saved_writer;

    // Non-thinking LoopCD requests skip prefix cache and must not stall followers.
    cfg.loop = .{ .active = true, .cd_omega = 0.5 };
    lead.enable_thinking = false;
    copy.enable_thinking = false;
    try testing.expectEqual(@as(usize, 0), sharedPrefill(&lead, &copy));
    lead.enable_thinking = true;
    copy.enable_thinking = true;
    try testing.expect(sharedPrefill(&lead, &copy) >= sched_policy.BURST_PREFILL_TOKENS);
    cfg.loop = .{};
}

test "a stale last-restored entry never blocks eviction: nothing live, the candidate admits" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 200;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var entry_tokens: [100]u32 = undefined;
    for (&entry_tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    try hc.entries.append(a, try admissionTestEntry(a, &entry_tokens, 1));
    hc.entries.items[0].id = 1;
    hc.last_restored_entry_id = 1; // the PREVIOUS request's restore, stale
    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(101 + i);
    var slot = kvCapSlot(&model, &prompt, 70, 0);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.pending.append(a, &slot);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
}

test "the candidate's own restore match is the last entry evicted, never the first" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 150;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var own: [30]u32 = undefined;
    for (&own, 0..) |*t, i| t.* = @intCast(i + 1);
    try hc.entries.append(a, try admissionTestEntry(a, &own, 1));
    hc.entries.items[0].id = 1;
    var other: [60]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(1001 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &other, 2));
    hc.entries.items[1].id = 2;
    var slot = kvCapSlot(&model, &own, 90, 0);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.pending.append(a, &slot);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 1), hc.entries.items[0].tokens[0]);
}

test "issue #1656: bypass slot gets no own_retained admission credit and submit sets mode flags cleanly" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 150;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var own: [100]u32 = undefined;
    for (&own, 0..) |*t, i| t.* = @intCast(i + 1);
    try hc.entries.append(a, try admissionTestEntry(a, &own, 1));
    hc.entries.items[0].id = 1;

    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    // Verify SubmitParams.prefix_cache_mode maps directly onto Slot flags without ambient TLS.
    const slot_ro = try sch.submit(.{ .model = &model, .prompt_ids = &own, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 10, .prefix_cache_mode = .read_only });
    defer {
        sch.complete(slot_ro);
        sch.deinitCleanupQueueForTest();
    }
    try testing.expect(slot_ro.no_store_prefix_cache);
    try testing.expect(!slot_ro.skipPrefixCache());
    _ = sch.pending.pop();

    // A bypass slot matching the 100-token retained entry (100 + 40 = 140 <= 150) cannot credit
    // the retained entry (100 + 140 = 240 > 150), so admission must reclaim it rather than double-book.
    const slot_bp = try sch.submit(.{ .model = &model, .prompt_ids = &own, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 40, .prefix_cache_mode = .bypass });
    defer {
        sch.complete(slot_bp);
        sch.deinitCleanupQueueForTest();
    }
    try testing.expect(slot_bp.no_store_prefix_cache);
    try testing.expect(slot_bp.skipPrefixCache());
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
}

test "a later candidate's reclaim never evicts the entry a candidate admitted in the same tick restores from" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 250;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var first: [80]u32 = undefined;
    for (&first, 0..) |*t, i| t.* = @intCast(i + 1);
    try hc.entries.append(a, try admissionTestEntry(a, first[0..50], 1));
    hc.entries.items[0].id = 1;
    var other: [60]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(1001 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &other, 2));
    hc.entries.items[1].id = 2;
    var second: [80]u32 = undefined;
    for (&second, 0..) |*t, i| t.* = @intCast(5001 + i);
    var slot_a = kvCapSlot(&model, &first, 20, 0);
    var slot_b = kvCapSlot(&model, &second, 70, 0);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.pending.append(a, &slot_a);
    try sch.pending.append(a, &slot_b);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    // 100 + 150 reserved fills the 250 cap once the unrelated 60 goes; the first request's 50-token match stays.
    try testing.expectEqual(@as(usize, 2), tick.admits);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 1), hc.entries.items[0].tokens[0]);
}

test "an entry a live slot restored from counts once and is never evicted" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 200;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var live_tokens: [60]u32 = undefined;
    for (&live_tokens, 0..) |*t, i| t.* = @intCast(1001 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &live_tokens, 1)); // oldest
    hc.entries.items[0].id = 1;
    var other: [30]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(2001 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &other, 2));
    hc.entries.items[1].id = 2;
    var live_prompt: [50]u32 = undefined;
    for (&live_prompt, 0..) |*p, i| p.* = @intCast(3001 + i);
    var live = kvCapSlot(&model, &live_prompt, 50, 1);
    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(4001 + i);
    var slot = kvCapSlot(&model, &prompt, 10, 0);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.decoding.append(a, &live);
    try sch.pending.append(a, &slot);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 1001), hc.entries.items[0].tokens[0]);
}

test "the reserved-token gauge is what /props reads, published without touching the hot cache" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 1000;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();
    var entry_tokens: [40]u32 = undefined;
    for (&entry_tokens, 0..) |*t, i| t.* = @intCast(1001 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &entry_tokens, 1));
    var prompt: [60]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(3001 + i);
    var slot = kvCapSlot(&model, &prompt, 40, 0);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.decoding.append(a, &slot);
    publishModelReserved(&sch, &model);
    try testing.expectEqual(@as(u64, 60 + 40 + 40), model.reserved_tokens.load(.monotonic));
}

test "live entry protection and retained token accounting handle more than 64 distinct entries" {
    const a = testing.allocator;
    const N_LIVE: usize = 65;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = N_LIVE * 25 + 75; // 1700: fits live (1625) + candidate (50), must evict unrelated (40)
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();

    var live_tokens: [N_LIVE][20]u32 = undefined;
    const live_slots = try a.alloc(Slot, N_LIVE);
    defer a.free(live_slots);
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);

    for (0..N_LIVE) |i| {
        const id: u64 = i + 1;
        for (&live_tokens[i], 0..) |*tok, j| tok.* = @intCast(10_000 + i * 100 + j);
        try hc.entries.append(a, try admissionTestEntry(a, &live_tokens[i], @intCast(i + 1)));
        hc.entries.items[hc.entries.items.len - 1].id = id;
        live_slots[i] = kvCapSlot(&model, &live_tokens[i], 5, id);
        try sch.decoding.append(a, &live_slots[i]);
    }

    // Candidate's own restore target (id 66) is older than the unrelated entry (id 67), so silent truncation would evict it first.
    var cand_tokens: [30]u32 = undefined;
    for (&cand_tokens, 0..) |*tok, j| tok.* = @intCast(80_000 + j);
    try hc.entries.append(a, try admissionTestEntry(a, &cand_tokens, 2));
    hc.entries.items[hc.entries.items.len - 1].id = N_LIVE + 1;

    var other_tokens: [40]u32 = undefined;
    for (&other_tokens, 0..) |*tok, j| tok.* = @intCast(90_000 + j);
    try hc.entries.append(a, try admissionTestEntry(a, &other_tokens, 1000));
    hc.entries.items[hc.entries.items.len - 1].id = N_LIVE + 2;

    // None of the 65 live entries may be double-billed as retained (only id 66 + id 67 = 70 tokens).
    try testing.expectEqual(@as(u64, 70), retainedTokensFor(&sch, &model));

    var cand_slot = kvCapSlot(&model, &cand_tokens, 20, 0);
    try sch.pending.append(a, &cand_slot);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    // All 65 live entries plus the candidate's own match (id 66) must survive; only the unrelated entry (id 67) is evicted.
    try testing.expectEqual(@as(usize, N_LIVE + 1), hc.entries.items.len);
    var saw_live_65 = false;
    var saw_cand_own = false;
    for (hc.entries.items) |e| {
        if (e.id == N_LIVE) saw_live_65 = true;
        if (e.id == N_LIVE + 1) saw_cand_own = true;
        try testing.expect(e.id != N_LIVE + 2);
    }
    try testing.expect(saw_live_65);
    try testing.expect(saw_cand_own);
    // The pass-wide live set reads the same 65 live entries: the helper and the delegating scan agree.
    var live: EntryIdSet = .{};
    defer live.deinit(a);
    try live.addWholeLive(a, &sch, @intFromPtr(&model));
    try testing.expectEqual(@as(usize, N_LIVE), live.items().len);
    try testing.expectEqual(retainedTokensFor(&sch, &model), retainedTokensForWithLiveSet(&model, live.items()));
}

test "memoryAdmitCount omits ledger-reserved prefilling slots for same-ledger candidates while other models still count them" {
    const a = testing.allocator;
    const gb: u64 = 1 << 30;
    const ledger_mod = @import("billing/ledger.zig");

    var l: ledger_mod.Ledger = .{};
    l.setBudget(10 * gb);
    l.terms = .{ .per_token = 4 * gb };
    var why: ledger_mod.Refusal = undefined;
    // Slot A already reserved 4 GB on `l` via `static_bill.admit`, leaving 6 GB room.
    try l.reserve(.state, 4 * gb, &why);

    var cfg_ledger = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg_ledger.static_ledger = &l;
    var model_ledger: model_registry_mod.LoadedModel = undefined;
    model_ledger.config = &cfg_ledger;
    model_ledger.handle = null;
    model_ledger.prefix_cache = null;
    model_ledger.mtp = null;

    var cfg_other = ModelConfig{ .model_type = "unserved_arch", .num_hidden_layers = 0 };
    var model_other: model_registry_mod.LoadedModel = undefined;
    model_other.config = &cfg_other;
    model_other.handle = null;
    model_other.prefix_cache = null;
    model_other.mtp = null;

    const Probe = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 4 * gb, .available = 6 * gb, .held = 4 * gb };
        }
    };
    var prompt = [_]u32{1};
    var slot_a = kvCapSlot(&model_ledger, &prompt, 0, 0);
    slot_a.ledger = .{ .reach = 4 * gb };
    slot_a.admission.admitted_held = 4 * gb;

    var cand_same = kvCapSlot(&model_ledger, &prompt, 0, 0);
    var cand_other = kvCapSlot(&model_other, &prompt, 0, 0);

    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(Probe.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);

    try sch.prefilling.append(a, &slot_a);
    try sch.pending.append(a, &cand_same);
    // Same-ledger candidate needs 4 GB out of 6 GB remaining on `l`: must admit, not double-count slot A's 4 GB.
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));

    // Unreserved prefilling slot (ledger == null) on the same ledger is not yet in `roomAfter(.parked)`, so it still counts.
    slot_a.ledger = null;
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));
    slot_a.ledger = .{ .reach = 4 * gb };

    // Candidate on an off-ledger model already has `l`'s budget carved out via `ledger.unseenBeside(null)`,
    // so static-ledger `slot_a` must not be double-counted against it; another off-ledger prefilling slot still counts.
    sch.pending.clearRetainingCapacity();
    try sch.pending.append(a, &cand_other);
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));

    var slot_other = kvCapSlot(&model_other, &prompt, 0, 0);
    slot_other.admission.admitted_held = 4 * gb;
    try sch.prefilling.append(a, &slot_other);
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));
}

test "hybrid admission neither credits nor protects an entry with shed checkpoints or only a terminal checkpoint" {
    const a = testing.allocator;
    const ssm_cache = @import("ssm_cache.zig");
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 120;
    var dummy_ssm: [0]trunk.SSMCacheEntry = .{};

    // (a) Hybrid slot vs matching prefix entry whose `ssm_checkpoints == null` (shed under pressure):
    // lookupImpl rejects it, so admission must not credit or protect it (must evict it to admit).
    {
        var model: model_registry_mod.LoadedModel = undefined;
        const hc = kvCapModel(&cfg, &model);
        defer model.prefix_cache.?.deinit();
        var prompt: [60]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast(i + 1);
        try hc.entries.append(a, try admissionTestEntry(a, prompt[0..50], 1));
        hc.entries.items[0].id = 1;
        hc.entries.items[0].ssm_checkpoints = null;

        var slot = kvCapSlot(&model, &prompt, 60, 0);
        slot.ssm_entries = &dummy_ssm;
        var sch = submitTestScheduler(a, 8);
        defer sch.pending.deinit(a);
        defer sch.decoding.deinit(a);
        defer sch.prefilling.deinit(a);
        try sch.pending.append(a, &slot);
        var planned: [16]*Slot = undefined;
        var refused: [16]*Slot = undefined;
        const tick = admitWithinCaps(&sch, &planned, &refused);
        try testing.expectEqual(@as(usize, 1), tick.admits);
        // Without credit: retained (50) + reservation (120) > 120 -> entry MUST be evicted.
        try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    }

    // (b) Hybrid slot vs full-length match whose only checkpoint is terminal (`pos == prompt.len`):
    // lookupImpl clamps `restore_cap = prompt.len - 1` and rejects it, so admission must evict it too.
    {
        var model: model_registry_mod.LoadedModel = undefined;
        const hc = kvCapModel(&cfg, &model);
        defer model.prefix_cache.?.deinit();
        var prompt: [60]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast(i + 100);
        var entry = try admissionTestEntry(a, &prompt, 1);
        entry.id = 2;
        const cps = try a.alloc(ssm_cache.SSMCheckpoint, 1);
        const layers = try a.alloc(ssm_cache.SSMCacheEntrySnapshot, 1);
        layers[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        cps[0] = .{ .pos = prompt.len, .layers = layers };
        entry.ssm_checkpoints = cps;
        try hc.entries.append(a, entry);

        var slot = kvCapSlot(&model, &prompt, 60, 0);
        slot.ssm_entries = &dummy_ssm;
        var sch = submitTestScheduler(a, 8);
        defer sch.pending.deinit(a);
        defer sch.decoding.deinit(a);
        defer sch.prefilling.deinit(a);
        try sch.pending.append(a, &slot);
        var planned: [16]*Slot = undefined;
        var refused: [16]*Slot = undefined;
        const tick = admitWithinCaps(&sch, &planned, &refused);
        try testing.expectEqual(@as(usize, 1), tick.admits);
        try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    }
}

test "partial RAM restore does not undercount retainedTokensFor or block reclaim after COW while still protecting active shared views" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 250;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();

    // Entry 1 (200 tokens): donor for a partial restore (`live` only reserves 80 tokens < 200).
    var donor_tokens: [200]u32 = undefined;
    for (&donor_tokens, 0..) |*t, i| t.* = @intCast(1000 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &donor_tokens, 1));
    hc.entries.items[0].id = 1;

    var live_prompt: [60]u32 = undefined;
    for (&live_prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    var live = kvCapSlot(&model, &live_prompt, 20, 1);
    live.restored_whole = false; // partial restore: `slotReservation(live) == 80 << 200`

    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    try sch.decoding.append(a, &live);

    // (a) Actively shared partial restore (`shared_view == true`, pre-COW):
    // Entry 1 MUST still count in `retainedTokensFor` (200 tokens), AND MUST be protected from eviction while shared.
    var shared_entries = [_]trunk.KVCacheEntry{std.mem.zeroes(trunk.KVCacheEntry)};
    shared_entries[0].initialized = true;
    shared_entries[0].shared_view = true;
    live.cache.entries = &shared_entries;

    try testing.expect(sharesRestoredEntry(&live));
    try testing.expect(!hasLiveEntryId(&sch, @intFromPtr(&model), 1));
    try testing.expectEqual(@as(u64, 200), retainedTokensFor(&sch, &model));
    {
        var protect: EntryIdSet = .{};
        defer protect.deinit(a);
        try protect.addLive(a, &sch, @intFromPtr(&model));
        try testing.expect(protect.contains(1));
    }

    // While entry 1 is shared by `live`, a candidate matching entry 1 WHOLE alongside an unrelated entry 2 (100 tokens,
    // older) and an innocent entry 3 (15 tokens, newer) must get `own_retained = 200` credit and evict ONLY entry 2
    // (never over-evicting entry 3 or touching entry 1).
    var other_tokens: [100]u32 = undefined;
    for (&other_tokens, 0..) |*t, i| t.* = @intCast(5000 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &other_tokens, 2));
    hc.entries.items[1].id = 2;
    var keep_tokens: [15]u32 = undefined;
    for (&keep_tokens, 0..) |*t, i| t.* = @intCast(7000 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &keep_tokens, 3));
    hc.entries.items[2].id = 3;
    cfg.max_kv_tokens = 320; // live (80) + entry 3 (15) + whole cand (220) = 315 <= 320 once entry 2 (100) goes
    var whole_cand = kvCapSlot(&model, &donor_tokens, 20, 0);
    try sch.pending.append(a, &whole_cand);
    var planned: [16]*Slot = undefined;
    var refused: [16]*Slot = undefined;
    const tick_shared = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick_shared.admits);
    try testing.expectEqual(@as(usize, 2), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 1), hc.entries.items[0].id);
    try testing.expectEqual(@as(u64, 3), hc.entries.items[1].id);
    sch.pending.clearRetainingCapacity();

    // (b) After COW (`shared_view == false`): partial restore no longer shares entry 1's buffers, so entry 1
    // STILL counts in `retainedTokensFor` AND is no longer protected from `.reclaim` eviction.
    shared_entries[0].shared_view = false;
    try testing.expect(!sharesRestoredEntry(&live));
    try testing.expect(!hasLiveEntryId(&sch, @intFromPtr(&model), 1));
    try testing.expectEqual(@as(u64, 215), retainedTokensFor(&sch, &model));
    {
        var protect: EntryIdSet = .{};
        defer protect.deinit(a);
        try protect.addLive(a, &sch, @intFromPtr(&model));
        try testing.expect(!protect.contains(1));
    }

    cfg.max_kv_tokens = 250; // live (80) + entry 3 (15) + unrelated cand (120) = 215 <= 250 once oldest entry 1 (200) goes
    var unrel_prompt: [100]u32 = undefined;
    for (&unrel_prompt, 0..) |*t, i| t.* = @intCast(9000 + i);
    var unrel_cand = kvCapSlot(&model, &unrel_prompt, 20, 0);
    try sch.pending.append(a, &unrel_cand);
    const tick_cow = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick_cow.admits);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 3), hc.entries.items[0].id);
}

test "releaseRequestState clears restored_entry and restored_whole so culled slots stop pinning hot-cache entries" {
    const a = testing.allocator;
    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.max_kv_tokens = 200;
    var model: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &model);
    defer model.prefix_cache.?.deinit();

    var toks: [60]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(300 + i);
    try hc.entries.append(a, try admissionTestEntry(a, &toks, 1));
    hc.entries.items[0].id = 42;

    // A mid-decode cancelled slot sitting in `cleanup_head` awaiting `drainSlots` (`finished == false, error_code == null`).
    var culled = kvCapSlot(&model, &toks, 20, 42);
    culled.ledger = null;

    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    sch.pushCleanupLocked(&culled);

    const model_id = @intFromPtr(&model);
    try testing.expect(hasLiveEntryId(&sch, model_id, 42));
    try testing.expectEqual(@as(u64, 0), retainedTokensFor(&sch, &model));

    scheduler_mod.releaseRequestState(&culled, "slot release");
    try testing.expectEqual(@as(u64, 0), culled.restored_entry);
    try testing.expect(!culled.restored_whole);
    try testing.expect(!hasLiveEntryId(&sch, model_id, 42));
    try testing.expectEqual(@as(u64, 60), retainedTokensFor(&sch, &model));
    var protect: EntryIdSet = .{};
    defer protect.deinit(a);
    try protect.addLive(a, &sch, model_id);
    try testing.expect(!protect.contains(42));
}

test "admitsWithinMemoryPerBill and memoryAdmitCount partition live_company, outstanding, and promised by budget domain" {
    const a = testing.allocator;
    const gb: u64 = 1 << 30;
    const mb: u64 = 1 << 20;
    const ledger_mod = @import("billing/ledger.zig");

    var l_a: ledger_mod.Ledger = .{};
    defer l_a.letGo();
    l_a.setBudget(20 * gb);
    try l_a.reserve(.weights, 12 * gb, null);
    l_a.terms = .{ .per_token = 1 * mb };
    l_a.sealFloor(12 * gb, 4096, 65536, 16 * gb);
    l_a.holdWhole(12 * gb);

    // Pure per-domain promised check: Model B (off-ledger, 10G/20G) and Model A (static ledger, 4G/8G) both admit in one tick.
    const bills = [_]?MemoryBill{
        .{ .needed = 10 * gb, .available = 20 * gb },
        .{ .needed = 4 * gb, .available = 8 * gb },
    };
    const domains = [_]?*const ledger_mod.Ledger{ null, &l_a };
    const live_flags = [_]bool{ false, false };
    const outs = [_]u64{ 0, 0 };
    try testing.expectEqual(@as(usize, 2), admitsWithinMemoryPerBill(&bills, &domains, &live_flags, &outs));

    // Live scheduler check: idle static-ledger Model A is not starved by off-ledger Model B's live slot,
    // and off-ledger Model B does not double-count static-ledger Model A's prefilling slot.
    var cfg_a = ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 65536 };
    cfg_a.static_ledger = &l_a;
    var lm_a: model_registry_mod.LoadedModel = undefined;
    lm_a.id = "model-a";
    lm_a.config = &cfg_a;
    lm_a.handle = null;
    lm_a.prefix_cache = null;

    var cfg_b = ModelConfig{ .model_type = "unserved_arch", .max_position_embeddings = 65536 };
    var lm_b: model_registry_mod.LoadedModel = undefined;
    lm_b.id = "model-b";
    lm_b.config = &cfg_b;
    lm_b.handle = null;
    lm_b.prefix_cache = null;

    const StubBill = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 4 * gb, .available = 12 * gb, .commit = 4 * gb, .held = 4 * gb };
        }
    };

    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(StubBill.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var prompt = [_]u32{1};
    var live_b = kvCapSlot(&lm_b, &prompt, 1, 0);
    live_b.admission.growth_commit = 10 * gb;
    live_b.admission.admitted_held = 10 * gb;
    try sch.decoding.append(a, &live_b);

    var cand_a = kvCapSlot(&lm_a, &prompt, 4095, 0);
    try sch.pending.append(a, &cand_a);
    // Idle static-ledger Model A (4G need <= 8G room) admits despite unrelated Model B's 10G live slot.
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));

    // Reverse: static-ledger Model A prefilling (10G on l_a) does not double-count against off-ledger Model B (4G/12G).
    sch.decoding.clearRetainingCapacity();
    sch.pending.clearRetainingCapacity();
    cand_a.ledger = .{ .reach = 10 * gb };
    cand_a.admission.admitted_held = 10 * gb;
    try sch.prefilling.append(a, &cand_a);

    var cand_b = kvCapSlot(&lm_b, &prompt, 1, 0);
    try sch.pending.append(a, &cand_b);
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
}

test "memoryAdmitCount holds static-ledger pending slot while a live sibling protects parked hot-cache bytes" {
    const a = testing.allocator;
    const gb: u64 = 1 << 30;
    const mb: u64 = 1 << 20;
    const ledger_mod = @import("billing/ledger.zig");

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    l.setBudget(20 * gb);
    try l.reserve(.weights, 8 * gb, null);
    l.terms = .{ .per_token = 1 * mb };
    l.sealFloor(8 * gb, 4096, 65536, 12 * gb);
    l.holdWhole(8 * gb);

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 65536 };
    cfg.static_ledger = &l;
    var lm: model_registry_mod.LoadedModel = undefined;
    const hc = kvCapModel(&cfg, &lm);
    defer lm.prefix_cache.?.deinit();

    try hc.entries.append(a, .{
        .id = 1,
        .tokens = try a.dupe(u32, &.{ 1, 2, 3, 4 }),
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 4, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 6 * gb,
        .checkout = null,
    });
    try l.reserve(.state, 4 * gb, null);
    if (comptime split.call_model_load_billing_extern)
        @import("billing/engine_call.zig").staticBillSyncParked(&lm)
    else
        @import("module_root").model_load_billing_backend.static_bill.syncParked(&lm);

    const StubBill = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 0, .available = 0 };
        }
    };
    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(StubBill.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var prompt = [_]u32{1};
    // Live Slot 1 holds Entry 1 (restored_whole=true) and 4 GiB .state.
    var slot1 = kvCapSlot(&lm, &prompt, 1, 1);
    slot1.ledger = .{ .reach = 4 * gb };
    try sch.decoding.append(a, &slot1);

    // Pending Slot 2 needs 6 GiB; roomAfter(.parked)=8 GiB, minus 6 GiB protected = 2 GiB -> must wait!
    var slot2 = kvCapSlot(&lm, &prompt, 6143, 0);
    try sch.pending.append(a, &slot2);
    try testing.expectEqual(@as(usize, 0), memoryAdmitCount(&sch, &.{0}));

    // Once Slot 1 finishes and drops protection, Entry 1 becomes evictable (room = 12 GiB) -> Slot 2 admits!
    sch.decoding.clearRetainingCapacity();
    l.release(.state, 4 * gb);
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{0}));
}

test "publishLiveKvResidency updates static-ledger live_seen from live slots so unseen does not double-count allocated state" {
    const a = testing.allocator;
    const gb: u64 = 1 << 30;
    const ledger_mod = @import("billing/ledger.zig");
    const base_unseen = ledger_mod.unseenBeside(null);

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    l.setBudget(80 * gb);
    try l.reserve(.weights, 40 * gb, null);
    l.holdWhole(40 * gb);
    try l.reserve(.state, 20 * gb, null);
    try testing.expectEqual(@as(u64, 40 * gb), l.unseenNow());

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0 };
    cfg.static_ledger = &l;
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.id = "live-seen-model";
    lm.config = &cfg;
    lm.handle = null;
    lm.prefix_cache = null;

    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var prompt = [_]u32{1};
    var slot = kvCapSlot(&lm, &prompt, 16, 0);
    slot.ledger = .{ .reach = 20 * gb };
    // Simulate a live slot with 0 resident bytes initially -> live_seen stays 0, unseen stays 40 GiB.
    try sch.decoding.append(a, &slot);
    scheduler_mod.test_hooks.publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(u64, 0), l.liveSeen());
    try testing.expectEqual(@as(u64, 40 * gb), l.unseenNow());

    // Simulate physically-allocated live KV/state (12 GiB in live_seen) -> unseen drops to 28 GiB, and release restores it.
    l.setLiveSeen(12 * gb);
    try testing.expectEqual(@as(u64, 28 * gb), l.unseenNow());
    l.release(.state, 20 * gb);
    try testing.expectEqual(@as(u64, 0), l.liveSeen());
    try testing.expectEqual(@as(u64, 40 * gb), l.unseenNow());
    l.letGo();
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "R5B-01: memoryAdmitCount and admitWithinCaps do not let a blocked model starve another model on an independent ledger" {
    const a = testing.allocator;
    const gb: u64 = 1 << 30;
    const ledger_mod = @import("billing/ledger.zig");

    // Model A's ledger has 0 free room (budget 10 GiB, weights 6 GiB + active state 4 GiB).
    var ledger_a: ledger_mod.Ledger = .{};
    defer ledger_a.letGo();
    ledger_a.setBudget(10 * gb);
    try ledger_a.reserve(.weights, 6 * gb, null);
    ledger_a.terms = .{ .per_token = 1 << 20, .fixed = 2 * gb };
    ledger_a.sealFloor(6 * gb, 4096, 65536, 8 * gb);
    ledger_a.holdWhole(6 * gb);
    try ledger_a.reserve(.state, 4 * gb, null);

    // Model B's independent ledger has 20 GiB free room (budget 30 GiB, weights 10 GiB).
    var ledger_b: ledger_mod.Ledger = .{};
    defer ledger_b.letGo();
    ledger_b.setBudget(30 * gb);
    try ledger_b.reserve(.weights, 10 * gb, null);
    ledger_b.terms = .{ .per_token = 1 << 20, .fixed = 2 * gb };
    ledger_b.sealFloor(10 * gb, 4096, 65536, 12 * gb);
    ledger_b.holdWhole(10 * gb);

    var cfg_a = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0, .max_position_embeddings = 65536, .max_concurrent = 4 };
    cfg_a.static_ledger = &ledger_a;
    var lm_a: model_registry_mod.LoadedModel = undefined;
    admissionTestModel(&cfg_a, false, &lm_a);
    lm_a.id = "model-a";
    lm_a.hot_gauge = .{};

    var cfg_b = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0, .max_position_embeddings = 65536, .max_concurrent = 4 };
    cfg_b.static_ledger = &ledger_b;
    var lm_b: model_registry_mod.LoadedModel = undefined;
    admissionTestModel(&cfg_b, false, &lm_b);
    lm_b.id = "model-b";
    lm_b.hot_gauge = .{};

    const StubBill = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 0, .available = 0 };
        }
    };
    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(StubBill.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var prompt = [_]u32{1};
    // Model A already has a live decoding request consuming all of ledger_a's free room.
    var live_a = kvCapSlot(&lm_a, &prompt, 1, 1);
    live_a.ledger = .{ .reach = 4 * gb };
    try sch.decoding.append(a, &live_a);

    // Pending queue has [req_a (blocked on ledger_a), req_b (fits easily on independent ledger_b)].
    var req_a = kvCapSlot(&lm_a, &prompt, 1024, 0);
    var req_b = kvCapSlot(&lm_b, &prompt, 1024, 0);
    try sch.pending.append(a, &req_a);
    try sch.pending.append(a, &req_b);

    // Sanity: req_b alone admits on ledger_b.
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{1}));
    // When req_a precedes req_b, Model B on its independent ledger still admits without starvation.
    try testing.expectEqual(@as(usize, 1), memoryAdmitCount(&sch, &.{ 0, 1 }));
    var selected: [4]usize = undefined;
    try testing.expectEqual(@as(usize, 1), memoryAdmitFilter(&sch, &.{ 0, 1 }, &selected));
    try testing.expectEqual(@as(usize, 1), selected[0]);

    // End-to-end `admitWithinCaps` selects `req_b` (not `req_a`) into `to_prefill`.
    var planned: [4]*Slot = undefined;
    var refused: [4]*Slot = undefined;
    const tick = admitWithinCaps(&sch, &planned, &refused);
    try testing.expectEqual(@as(usize, 1), tick.admits);
    try testing.expectEqual(@as(usize, 0), tick.refused);
    try testing.expect(planned[0] == &req_b);

    // Same-domain FIFO is preserved: a smaller candidate on ledger_a after a blocked candidate on ledger_a
    // stays blocked while ledger_b still admits.
    const bills = [_]?MemoryBill{
        .{ .needed = 10 * gb, .available = 4 * gb },
        .{ .needed = 2 * gb, .available = 20 * gb },
        .{ .needed = 1 * gb, .available = 4 * gb },
    };
    const domains = [_]?*const ledger_mod.Ledger{ &ledger_a, &ledger_b, &ledger_a };
    const live_flags = [_]bool{ true, false, true };
    const outs = [_]u64{ 0, 0, 0 };
    var mask: [3]bool = undefined;
    try testing.expectEqual(@as(usize, 1), admitsWithinMemoryPerBillMask(&bills, &domains, &live_flags, &outs, &mask));
    try testing.expectEqualSlices(bool, &.{ false, true, false }, &mask);
}

test "admitPending: frees deferred_evicts before memoryAdmitFilter so evicted GPU buffers do not stall admission" {
    const a = testing.allocator;
    const io = testing.io;
    const mlx = @import("tensor.zig");
    const gpu_mem = @import("gpu_mem.zig");
    const kv_disk_cache = @import("kv_disk_client.zig");
    const prefix_cache = @import("prefix_cache_client.zig");
    const mb: u64 = 1 << 20;

    try mlx.requireGpu();
    const cpu = mlx.gpuStream();
    const saved_wt = prefix_cache.shared().disk_write_through_override;
    defer prefix_cache.shared().disk_write_through_override = saved_wt;
    prefix_cache.shared().disk_write_through_override = false;
    const saved_override = gpu_mem.shared().active_bytes_override;
    defer gpu_mem.shared().active_bytes_override = saved_override;
    gpu_mem.shared().active_bytes_override = null;

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var tmp_buf: [512]u8 = undefined;
    const base = tmp_buf[0..try tmp.dir.realPath(io, &tmp_buf)];

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0, .max_kv_tokens = 700, .max_concurrent = 4 };
    var model = scheduler_mod.testSlotModel().*;
    model.config = &cfg;
    model.handle = null;
    model.mtp = null;
    model.prefix_cache = prefix_cache.HotPrefixCache.initWithMem(a, prefix_cache.unlimited_entries, 0);
    defer model.prefix_cache.?.deinit();
    const hc = &model.prefix_cache.?;
    hc.disk = try kv_disk_cache.DiskTier.init(a, io, base, "fp-h2-5a", 0, 128);
    hc.disk.?.enableBackgroundWriter();
    hc.lazy_disk_persist = true;

    const baseline_active = gpu_mem.activeBytes();

    // Commit a lazy-dirty 512-token entry holding real evaluated MLX tensors (~8 MiB total across K and V).
    var entry_toks: [512]u32 = undefined;
    for (&entry_toks, 0..) |*t, i| t.* = @intCast(7000 + i);
    {
        var kv = try KVCache.init(a, 1);
        defer kv.deinit();
        kv.bound(512);
        const shape = [_]c_int{ 1, 16, 512, 128 };
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_zeros(&k, &shape, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&v, &shape, 4, .float32, cpu));
        try mlx.check(mlx.mlx_array_eval(k));
        try mlx.check(mlx.mlx_array_eval(v));
        var view = try kv.update(0, k, v, cpu, 0);
        view.deinit();
        _ = try hc.commit(&kv, &entry_toks, false);
    }
    try testing.expect(hc.entries.items[0].isDiskDirty());
    const resident_active = gpu_mem.activeBytes();
    try testing.expect(resident_active > baseline_active + 4 * mb);

    const Probe = struct {
        var ceiling: u64 = 0;
        var need: u64 = 0;
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            const cur: u64 = gpu_mem.activeBytes();
            return .{ .needed = need, .available = ceiling -| cur, .commit = need, .held = need };
        }
    };
    const victim_delta = resident_active - baseline_active;
    Probe.need = victim_delta;
    Probe.ceiling = baseline_active + victim_delta;

    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(Probe.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var live_prompt = [_]u32{1};
    var live_slot = kvCapSlot(&model, &live_prompt, 50, 0);
    live_slot.admission.admitted_held = 0;
    try sch.decoding.append(a, &live_slot);

    var cand_prompt: [150]u32 = undefined;
    for (&cand_prompt, 0..) |*t, i| t.* = @intCast(9000 + i);
    const cand = try sch.submit(.{ .model = &model, .prompt_ids = &cand_prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 100 });
    defer sch.complete(cand);
    defer cand.in_pass.store(0, .release);

    const admitted = scheduler_mod.admitPending(&sch);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    // Candidate should have been admitted on this tick after evicting the lazy-dirty entry, not stalled by unfreed deferred_evicts.
    try testing.expectEqual(@as(usize, 1), admitted);
}

test "admitPending: syncs static_bill parked ledger after flushDeferredEvicts" {
    const a = testing.allocator;
    const io = testing.io;
    const mlx = @import("tensor.zig");
    const kv_disk_cache = @import("kv_disk_client.zig");
    const prefix_cache = @import("prefix_cache_client.zig");
    const ledger_mod = @import("billing/ledger.zig");
    const gb: u64 = 1 << 30;
    const mb: u64 = 1 << 20;

    const cpu = mlx.gpuStream();
    const saved_wt = prefix_cache.shared().disk_write_through_override;
    defer prefix_cache.shared().disk_write_through_override = saved_wt;
    prefix_cache.shared().disk_write_through_override = false;

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var tmp_buf: [512]u8 = undefined;
    const base = tmp_buf[0..try tmp.dir.realPath(io, &tmp_buf)];

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    l.setBudget(20 * gb);
    try l.reserve(.weights, 8 * gb, null);
    l.terms = .{ .per_token = 1 * mb };
    l.sealFloor(8 * gb, 4096, 65536, 12 * gb);
    l.holdWhole(8 * gb);

    var cfg = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0, .max_kv_tokens = 600, .max_concurrent = 4 };
    cfg.static_ledger = &l;
    var model = scheduler_mod.testSlotModel().*;
    model.config = &cfg;
    model.handle = null;
    model.mtp = null;
    model.prefix_cache = prefix_cache.HotPrefixCache.initWithMem(a, prefix_cache.unlimited_entries, 0);
    defer model.prefix_cache.?.deinit();
    const hc = &model.prefix_cache.?;
    hc.disk = try kv_disk_cache.DiskTier.init(a, io, base, "fp-h2-5b", 0, 128);
    hc.lazy_disk_persist = true;

    var entry_toks: [512]u32 = undefined;
    for (&entry_toks, 0..) |*t, i| t.* = @intCast(8000 + i);
    {
        var kv = try KVCache.init(a, 1);
        defer kv.deinit();
        try @import("prefix_cache_helpers_test.zig").testFillCache(&kv, cpu, 1, 512);
        _ = try hc.commit(&kv, &entry_toks, false);
    }
    try testing.expect(hc.entries.items[0].isDiskDirty());
    if (comptime split.call_model_load_billing_extern)
        @import("billing/engine_call.zig").staticBillSyncParked(&model)
    else
        @import("module_root").model_load_billing_backend.static_bill.syncParked(&model);
    try testing.expect(l.of(.parked) > 0);

    const StubBill = struct {
        fn numbers(_: *const ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 0, .available = 0 };
        }
    };
    var sch = submitTestScheduler(a, 8);
    sch.services.admission.numbers = services_mod.AdmissionHooks.wrapNumbers(StubBill.numbers);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var cand_prompt: [150]u32 = undefined;
    for (&cand_prompt, 0..) |*t, i| t.* = @intCast(9500 + i);
    const cand = try sch.submit(.{ .model = &model, .prompt_ids = &cand_prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 100 });
    defer sch.complete(cand);
    defer cand.in_pass.store(0, .release);

    const admitted = scheduler_mod.admitPending(&sch);
    try testing.expectEqual(@as(usize, 1), admitted);
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    // All deferred evictions were flushed and freed, so ledger .parked must be synced down to 0.
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
}

test "slot_admission: exclusive_truncation past 64 active exclusive models protects slot #65 (proof/sched-batch/Admission.lean)" {
    // Witness from `Admission.exclusive_truncation`: 65 live exclusive slots on 65 distinct models,
    // plus a pending exclusive candidate on model #64 (base 10, ask 10, cap 100) and a non-conflicting #65.
    const AlwaysExcl = struct {
        fn check(_: *const Slot) bool {
            return true;
        }
    };
    const N = sched_policy.MAX_BATCH_GROUP + 1;
    const models = try testing.allocator.alloc(LoadedModel, N + 1);
    defer testing.allocator.free(models);
    const slots = try testing.allocator.alloc(Slot, N);
    defer testing.allocator.free(slots);
    var slot_ptrs: [N]*Slot = undefined;
    for (0..N) |i| {
        slots[i] = Slot.initForTest(testing.io, testing.allocator, &models[i]);
        slots[i].bindCtxForTest();
        slots[i].model = &models[i];
        slots[i].finished = false;
        slots[i].error_code = null;
        slot_ptrs[i] = &slots[i];
    }
    const cands = [_]sched_policy.AdmitCand{
        .{ .model = @intFromPtr(&models[N - 1]), .exclusive = true, .reserved = 10, .reservation = 10, .max_kv_tokens = 100 },
        .{ .model = @intFromPtr(&models[N]), .exclusive = true, .reserved = 10, .reservation = 10, .max_kv_tokens = 100 },
    };
    var live_buf: [CAND_MAX]sched_policy.AdmitCand = undefined;
    const n_live = heldExclusiveCovering(&live_buf, &cands, &.{&slot_ptrs}, null, AlwaysExcl.check);
    var out: [4]usize = undefined;
    var verdicts: [2]sched_policy.AdmitVerdict = undefined;
    const admitted = sched_policy.admitPendingTick(&cands, live_buf[0..n_live], &out, &verdicts);
    // Model #64's exclusive claim is NOT dropped; model #65 has no conflict and admits.
    try testing.expectEqual(@as(usize, 1), admitted);
    try testing.expectEqual(sched_policy.AdmitVerdict.wait, verdicts[0]);
    try testing.expectEqual(sched_policy.AdmitVerdict.admit, verdicts[1]);
}

test "slot_admission: memory admission guards u64.max saturation (proof/sched-batch/Admission.lean)" {
    const top = std.math.maxInt(u64);
    const bills = [_]?MemoryBill{.{ .needed = 1, .available = top }};
    try testing.expectEqual(@as(usize, 0), admitsWithinMemory(&bills, true, top));
    var mask = [_]bool{true};
    try testing.expectEqual(@as(usize, 0), admitsWithinMemoryPerBillMask(&bills, &.{null}, &.{true}, &.{top}, &mask));
    try testing.expect(!mask[0]);
}

test "scheduler: allocation_stall prevented when decodeTick active append fails at capacity 0 (proof/sched-batch/SchedProgress.lean)" {
    // Witness from `SchedProgress.allocation_stall`: one joining decoder, active ArrayList capacity 0,
    // allocator failing on every allocation. Decode tick must still run the slot via stack fallback.
    const a = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model = scheduler_mod.testSlotModel().*;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(a, 4);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    sch.queue_mu.lockUncancelable(sch.io);
    _ = sch.pending.orderedRemove(0);
    _ = slot.beginPrefill();
    _ = slot.enterDecoding();
    try sch.decoding.append(a, slot);
    sch.queue_mu.unlock(sch.io);

    var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const saved_alloc = sch.allocator;
    sch.allocator = failing.allocator();
    defer sch.allocator = saved_alloc;

    var active: std.ArrayList(*Slot) = .empty;
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_model: ?usize = null;
    var ran_slots: usize = 0;
    const ran = scheduler_mod.inference_loop_mod.decodeTickWith(
        &sch,
        &active,
        &share,
        &model_share,
        &last_model,
        null,
        &ran_slots,
        struct {
            fn run(count: *usize, _: *Scheduler, slots: []*Slot) u64 {
                count.* += slots.len;
                return 1;
            }
        }.run,
    );
    try testing.expect(ran);
    try testing.expectEqual(@as(usize, 1), ran_slots);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
}

test "scheduler: starvation_trace bound guarantees started prefill advances under continuous fresh 1-token arrivals (proof/sched-batch/SchedProgress.lean)" {
    // Witness from `SchedProgress.starvation_trace`: started prefill A alongside a fresh 1-token prompt B
    // arriving every selection round. A must be picked within `MAX_FRESH_PREFILL_PASSES + 1` rounds.
    const a = testing.allocator;
    const il = scheduler_mod.inference_loop_mod;
    const saved_interleave = scheduler_mod.prefill_driver.swapPrefillInterleaveForTest(true);
    defer _ = scheduler_mod.prefill_driver.swapPrefillInterleaveForTest(saved_interleave);

    var cfg = ModelConfig{ .num_hidden_layers = 0, .pinned_prefill_chunk = 512 };
    var model = scheduler_mod.testSlotModel().*;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(a, 16);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.deinitCleanupQueueForTest();

    var long_prompt: [4096]u32 = @splat(1);
    const slot_a = try sch.submit(.{ .model = &model, .prompt_ids = &long_prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 8 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = sch.pending.orderedRemove(0);
    _ = scheduler_mod.queue_ops_mod.admitForPrefillLocked(&sch, slot_a);
    sch.queue_mu.unlock(sch.io);
    defer {
        scheduler_mod.endPrefillPass(&sch, slot_a);
        sch.complete(slot_a);
        sch.deinitCleanupQueueForTest();
    }
    var host = sch.prefillHost();
    const sv = scheduler_mod.slotPrefillView(slot_a);
    (try scheduler_mod.SlotPrefill.of(&host, &sv)).state = .plan;

    var a_picked_at: ?usize = null;
    var round: usize = 0;
    while (round <= sched_policy.MAX_FRESH_PREFILL_PASSES) : (round += 1) {
        const fresh = try sch.submit(.{ .model = &model, .prompt_ids = &.{42}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = sch.pending.orderedRemove(0);
        _ = scheduler_mod.queue_ops_mod.admitForPrefillLocked(&sch, fresh);
        sch.queue_mu.unlock(sch.io);
        defer {
            scheduler_mod.endPrefillPass(&sch, fresh);
            sch.complete(fresh);
            sch.deinitCleanupQueueForTest();
        }
        if (round == sched_policy.MAX_FRESH_PREFILL_PASSES) {
            // Burst picker also defers once A hits the fresh-pass bound.
            try testing.expectEqual(@as(?*Slot, null), il.pickBurstPrefillSlot(&sch, 0));
        }
        const picked = il.pickPrefillSlot(&sch).?;
        if (picked == slot_a) {
            a_picked_at = round;
            try testing.expectEqual(@as(u32, 0), slot_a.prefillPassed());
            break;
        }
        try testing.expectEqual(fresh, picked);
    }
    try testing.expectEqual(@as(?usize, sched_policy.MAX_FRESH_PREFILL_PASSES), a_picked_at);
}
