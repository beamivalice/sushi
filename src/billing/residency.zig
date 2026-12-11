//! Unified multi-model residency, eviction, donor-cede, and idle-sweep policy (D90/D91 amendment, #185).
//!
//! Pure, MLX-free, arch-agnostic host-tier logic shared by:
//! - `ModelRegistry.planEvictionsLocked` / `memCapForRefusalLocked` / `collectLedgerDonors` / `idleEvictScanLocked`
//! - `models_api.zig` pre-load eviction & donor-cede dry-run preview (`GET /v1/models/load-preview`)
//! - deterministic host-tier unit and stress tests (`zig build test-host`)
const std = @import("std");

/// Mirrors `ModelRegistry.LoadState` without pulling MLX or model-loading types into the host tier.
pub const State = enum {
    unloaded,
    loading,
    ready,
    error_state,
    evicting,
};

/// Point-in-time residency snapshot of one model entry.
pub const Entry = struct {
    /// Caller-supplied handle (e.g. index into a parallel `*LoadedModel` slice).
    index: usize,
    state: State,
    /// True when at least one in-flight request or load claim holds a reference (`refcount > 0`).
    pinned: bool = false,
    /// True when governed by a static ledger (`.ready` with `static_ledger != null`, or `.loading` with `load_on_ledger`).
    is_ledger: bool = false,
    /// Monotonic LRU stamp (lower = older).
    last_used_ns: i64 = 0,
    /// Boot-clock ms of last release/ready (used by idle-evict scan).
    last_used_ms: i64 = 0,
    /// Resident GPU bytes (non-zero for `.ready`/`.evicting`).
    bytes_resident: u64 = 0,
    /// Reserved estimate bytes while `.loading`.
    load_estimate: u64 = 0,
    /// Seqlock-atomic post-cede unseen budget bytes above `bytes_resident` (`CedeSnapshot.postCedeUnseenFor(bytes_resident)`), 0 for off-ledger entries.
    post_cede_unseen: u64 = 0,
    /// Idle budget room above `@max(floor, committed)` cedable without flushing parked state (`Ledger.cedableNow()`).
    cedable_now: u64 = 0,
    /// Total budget room above `@max(floor, committed -| parked)` cedable once parked state is flushed (`Ledger.cedableAfterParked()`).
    cedable_after_parked: u64 = 0,
    /// Current ledger budget `B` (0 for off-ledger entries).
    ledger_budget: u64 = 0,
    /// Sealed non-cedable ledger floor (0 for off-ledger entries).
    ledger_floor: u64 = 0,
};

/// Registry residency caps.
pub const Policy = struct {
    max_resident_models: u32,
    max_resident_mem: u64,
    /// Explicit `--max-resident-mem` binds a model loading alone too; the auto 80% working-set cap bounds
    /// co-residence only (with total projected memory bounded by `effectiveStaticCeiling()`).
    mem_cap_binds_alone: bool = true,
    /// Planning static-bill ceiling (`bills_machine.ceilingNowStatic().planning()`).
    static_ceiling_bytes: u64 = 0,

    pub fn effectiveStaticCeiling(self: Policy) u64 {
        return @max(self.max_resident_mem, self.static_ceiling_bytes);
    }

    pub fn effectiveMaxModels(self: Policy) u32 {
        return @max(self.max_resident_models, 1);
    }
};

/// Running totals across the registry. `ModelRegistry` supplies its authoritative `current_resident_bytes` and
/// `reserved_bytes` directly so an in-flight off-mutex `unloadResident()` zeroing `victim.bytes_resident` before
/// `accountEvictedLocked` never causes a temporary undercount.
pub const Totals = struct {
    resident_bytes: u64,
    reserved_bytes: u64,

    pub fn fromEntries(entries: []const Entry) Totals {
        var resident: u64 = 0;
        var reserved: u64 = 0;
        for (entries) |e| {
            switch (e.state) {
                .ready, .evicting => resident +|= e.bytes_resident,
                .loading => reserved +|= e.load_estimate,
                .unloaded, .error_state => {},
            }
        }
        return .{ .resident_bytes = resident, .reserved_bytes = reserved };
    }
};

/// Incoming model load being planned or previewed.
pub const Incoming = struct {
    /// Caller `Entry.index` of the target model (excluded from victims and donors), or null if absent from `entries`.
    target_index: ?usize = null,
    estimate_bytes: u64,
    on_ledger: bool = false,
    /// True when `target_index` is already `.loading` in `entries` and `totals.reserved_bytes` already includes `estimate_bytes`.
    already_reserved: bool = false,
};

pub const RefusalReason = enum {
    count_cap,
    memory_cap,
    victim_buffer_full,
};

pub const RefusalBounds = struct {
    cap: u64,
    held: u64,
};

pub const PlanOutcome = union(enum) {
    admit: struct {
        /// Number of victim indices written to `victims_out`, in LRU eviction order.
        victims_len: usize,
        /// True when admitted via the auto-cap sole-model exception (`!mem_cap_binds_alone` and nothing else remains).
        loads_alone: bool,
    },
    refuse: struct {
        reason: RefusalReason,
        bounds: RefusalBounds,
        /// Number of other `.ready` entries pinned by active requests (`pinned == true`).
        pinned_count: usize,
    },
};

/// One donor's planned cede contribution under the two-pass D90/D86 policy.
pub const DonorAction = struct {
    index: usize,
    /// Pass 1: idle budget headroom ceded without touching parked prefix state.
    idle_bytes: u64 = 0,
    /// Pass 2: budget headroom ceded after flushing parked prefix state above seal floor (D86).
    parked_bytes: u64 = 0,
    /// `idle_bytes + parked_bytes`.
    total_bytes: u64 = 0,
    budget_before: u64 = 0,
    budget_after: u64 = 0,
    floor_bytes: u64 = 0,
};

pub const CedePlan = struct {
    /// Number of active donors written to `out` (each has `total_bytes > 0`).
    len: usize = 0,
    total_given: u64 = 0,
    idle_given: u64 = 0,
    parked_given: u64 = 0,
    /// Portion of `want` that surviving donors could not supply above their seal floors.
    shortfall_remaining: u64 = 0,
};

pub const IdleScan = struct {
    /// Caller `Entry.index` of the oldest already-due idle entry, or null when none qualifies.
    victim_index: ?usize = null,
    /// Earliest ms until any idle (`.ready`, `!pinned`) entry expires; 0 when `victim_index != null`, null when none exists.
    min_remaining_ms: ?i64 = null,
};

fn isExcluded(entry_index: usize, target_index: ?usize) bool {
    return if (target_index) |t| entry_index == t else false;
}

fn containsIndex(list: []const usize, idx: usize) bool {
    for (list) |v| if (v == idx) return true;
    return false;
}

/// Counts entries currently held against `max_resident_models` (`.ready`, `.evicting`, and other `.loading` entries).
pub fn countHeld(entries: []const Entry, target_index: ?usize) u32 {
    var n: u32 = 0;
    for (entries) |e| {
        switch (e.state) {
            .ready, .evicting => n +|= 1,
            .loading => if (!isExcluded(e.index, target_index)) {
                n +|= 1;
            },
            .unloaded, .error_state => {},
        }
    }
    return n;
}

/// Counts `.ready` entries (excluding `target_index`) currently pinned by active requests.
pub fn countPinned(entries: []const Entry, target_index: ?usize) usize {
    var n: usize = 0;
    for (entries) |e| {
        if (e.state == .ready and e.pinned and !isExcluded(e.index, target_index)) n += 1;
    }
    return n;
}

/// Collects caller indices of `.ready` pinned entries (excluding `target_index`), ordered oldest-used first then index.
pub fn collectPinnedBlockers(entries: []const Entry, target_index: ?usize, out: []usize) usize {
    // One collection pass into positions, one sort, then the indices in order: no per-step rescan of `entries`.
    // When the stack fills before `out.len` is reached, compact to the sorted top-K so every pinned entry is
    // considered for the oldest `out.len` blockers regardless of array order (mirrors `collectDonors`).
    var pos_stack: [max_donors]usize = undefined;
    const keep = @min(pos_stack.len, out.len);
    var count: usize = 0;
    for (entries, 0..) |e, pos| {
        if (e.state != .ready or !e.pinned or isExcluded(e.index, target_index)) continue;
        if (count == pos_stack.len) {
            if (keep >= pos_stack.len) break;
            std.sort.pdq(usize, pos_stack[0..count], entries, PinnedPos.before);
            count = keep;
        }
        pos_stack[count] = pos;
        count += 1;
    }
    std.sort.pdq(usize, pos_stack[0..count], entries, PinnedPos.before);
    const n = @min(count, keep);
    for (pos_stack[0..n], 0..) |pos, i| out[i] = entries[pos].index;
    return n;
}

/// `(last_used_ns asc, index asc)` over entry positions: the deterministic pinned-blocker order.
const PinnedPos = struct {
    fn before(entries: []const Entry, a: usize, b: usize) bool {
        if (entries[a].last_used_ns != entries[b].last_used_ns) return entries[a].last_used_ns < entries[b].last_used_ns;
        if (entries[a].index != entries[b].index) return entries[a].index < entries[b].index;
        return a < b;
    }
};

/// Sums `post_cede_unseen` across remaining `.ready` entries (excluding `target_index` and any `evicted_indices`).
pub fn sumPostCedeUnseen(entries: []const Entry, target_index: ?usize, evicted_indices: []const usize) u64 {
    var total: u64 = 0;
    for (entries) |e| {
        if (e.state != .ready) continue;
        if (isExcluded(e.index, target_index)) continue;
        if (containsIndex(evicted_indices, e.index)) continue;
        total +|= e.post_cede_unseen;
    }
    return total;
}

/// Picks the least-recently-used unpinned `.ready` entry not in `target_index` or `evicted_indices`.
/// When `skip_ledger` is true, ignores static-ledger entries. Ties break deterministically on `entry.index`.
/// Returns the position in `entries` (so callers can read both `entries[pos]` and `entries[pos].index`).
pub fn pickLruVictimPos(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    skip_ledger: bool,
) ?usize {
    var best_pos: ?usize = null;
    var best_used: i64 = std.math.maxInt(i64);
    var best_idx: usize = std.math.maxInt(usize);
    for (entries, 0..) |e, pos| {
        if (e.state != .ready) continue;
        if (e.pinned) continue;
        if (isExcluded(e.index, target_index)) continue;
        if (containsIndex(evicted_indices, e.index)) continue;
        if (skip_ledger and e.is_ledger) continue;
        if (e.last_used_ns < best_used or (e.last_used_ns == best_used and e.index < best_idx)) {
            best_used = e.last_used_ns;
            best_idx = e.index;
            best_pos = pos;
        }
    }
    return best_pos;
}

/// Computes the exact binding cap and held bytes beside `incoming` for refusal messaging, matching `planLoad`.
pub fn refusalBounds(
    policy: Policy,
    totals: Totals,
    entries: []const Entry,
    incoming: Incoming,
) RefusalBounds {
    const other_reserved = if (incoming.already_reserved)
        totals.reserved_bytes -| incoming.estimate_bytes
    else
        totals.reserved_bytes;
    const total_held = totals.resident_bytes +| sumPostCedeUnseen(entries, incoming.target_index, &.{}) +| other_reserved;
    if (policy.mem_cap_binds_alone) {
        return .{ .cap = policy.max_resident_mem, .held = total_held };
    }
    const static_ceil = policy.effectiveStaticCeiling();
    if (policy.max_resident_mem > 0 and total_held +| incoming.estimate_bytes > static_ceil) {
        return .{ .cap = static_ceil, .held = total_held };
    }
    var nl_resident: u64 = 0;
    var nl_other_reserved: u64 = 0;
    for (entries) |e| {
        switch (e.state) {
            .ready, .evicting => if (!e.is_ledger) {
                nl_resident +|= e.bytes_resident;
            },
            .loading => if (!e.is_ledger and !isExcluded(e.index, incoming.target_index)) {
                nl_other_reserved +|= e.load_estimate;
            },
            .unloaded, .error_state => {},
        }
    }
    return .{ .cap = policy.max_resident_mem, .held = nl_resident +| nl_other_reserved };
}

/// Plans LRU evictions needed to admit `incoming` under `policy` without mutating any caller state.
///
/// D90/D91 rules:
/// - Every `.ready` ledger model is priced at its post-cede floor (`bytes_resident + post_cede_unseen`);
///   off-ledger models are priced at `bytes_resident`.
/// - When `mem_cap_binds_alone == true` (explicit `--max-resident-mem`): `total_projected <= max_resident_mem`
///   binds all models together (including a sole model).
/// - When `mem_cap_binds_alone == false` (auto 80% working-set cap): enforces BOTH
///   `non_ledger_projected <= max_resident_mem` AND `total_projected <= effectiveStaticCeiling()`.
///   Ledger pairs under `effectiveStaticCeiling()` co-reside without eviction even past the 80% cap, while
///   overflowing ledger or mixed pairs evict idle LRU models cleanly. A sole model past the auto cap proceeds
///   to its own load preflight once every other resident/reserved model is cleared.
pub fn planLoad(
    policy: Policy,
    totals: Totals,
    entries: []const Entry,
    incoming: Incoming,
    victims_out: []usize,
) PlanOutcome {
    const max_models = policy.effectiveMaxModels();
    const static_ceiling = policy.effectiveStaticCeiling();
    const held_count = countHeld(entries, incoming.target_index);

    const reserved_total: u64 = if (incoming.already_reserved)
        totals.reserved_bytes
    else
        totals.reserved_bytes +| incoming.estimate_bytes;
    const other_reserved: u64 = if (incoming.already_reserved)
        totals.reserved_bytes -| incoming.estimate_bytes
    else
        totals.reserved_bytes;

    var nl_resident: u64 = 0;
    var nl_other_reserved: u64 = 0;
    for (entries) |e| {
        switch (e.state) {
            .ready, .evicting => if (!e.is_ledger) {
                nl_resident +|= e.bytes_resident;
            },
            .loading => if (!e.is_ledger and !isExcluded(e.index, incoming.target_index)) {
                nl_other_reserved +|= e.load_estimate;
            },
            .unloaded, .error_state => {},
        }
    }
    const nl_reserved = nl_other_reserved +| (if (incoming.on_ledger) @as(u64, 0) else incoming.estimate_bytes);

    var n: usize = 0;
    var freed: u64 = 0;
    var freed_nl: u64 = 0;

    while (true) {
        const unseen = sumPostCedeUnseen(entries, incoming.target_index, victims_out[0..n]);
        const total_projected = (totals.resident_bytes -| freed) +| reserved_total +| unseen;
        const non_ledger_projected = (nl_resident -| freed_nl) +| nl_reserved;
        const projected_count = held_count -| @as(u32, @intCast(n)) +| 1;

        const non_ledger_ok = policy.max_resident_mem == 0 or non_ledger_projected <= policy.max_resident_mem;
        const total_ok = if (policy.mem_cap_binds_alone)
            (policy.max_resident_mem == 0 or total_projected <= policy.max_resident_mem)
        else
            (policy.max_resident_mem == 0 or total_projected <= static_ceiling);
        const mem_ok = non_ledger_ok and total_ok;
        const count_ok = projected_count <= max_models;
        if (mem_ok and count_ok) {
            return .{ .admit = .{ .victims_len = n, .loads_alone = false } };
        }

        // Under the auto cap, if only the non-ledger cap is exceeded (total fits under static_ceiling and count holds),
        // prefer evicting off-ledger victims first; fall back to any idle LRU victim so a large incoming model can
        // evict idle ledger models and load alone.
        const prefer_non_ledger = !policy.mem_cap_binds_alone and count_ok and total_ok and !non_ledger_ok;
        const victim_pos = pickLruVictimPos(entries, incoming.target_index, victims_out[0..n], prefer_non_ledger) orelse
            (if (prefer_non_ledger) pickLruVictimPos(entries, incoming.target_index, victims_out[0..n], false) else null) orelse {
            const loads_alone = !policy.mem_cap_binds_alone and
                (totals.resident_bytes -| freed) == 0 and
                other_reserved == 0;
            if (count_ok and loads_alone) {
                return .{ .admit = .{ .victims_len = n, .loads_alone = true } };
            }
            const reason: RefusalReason = if (!count_ok) .count_cap else .memory_cap;
            return .{ .refuse = .{
                .reason = reason,
                .bounds = refusalBounds(policy, totals, entries, incoming),
                .pinned_count = countPinned(entries, incoming.target_index),
            } };
        };

        if (n >= victims_out.len) {
            return .{ .refuse = .{
                .reason = .victim_buffer_full,
                .bounds = refusalBounds(policy, totals, entries, incoming),
                .pinned_count = countPinned(entries, incoming.target_index),
            } };
        }

        const victim = entries[victim_pos];
        victims_out[n] = victim.index;
        n += 1;
        freed +|= victim.bytes_resident;
        if (!victim.is_ledger) freed_nl +|= victim.bytes_resident;
    }
}

/// Donor priority ordering:
/// 1. Largest `cedable_after_parked` first (biggest unbudgeted donor yields first)
/// 2. Largest `cedable_now` first (prefer donors that can satisfy without flushing parked state)
/// 3. Oldest `last_used_ns` first (LRU donor cedes before hotter donor on equal room)
/// 4. Smallest `index` (total deterministic order)
pub fn donorBetter(a: Entry, b: Entry) bool {
    if (a.cedable_after_parked != b.cedable_after_parked) return a.cedable_after_parked > b.cedable_after_parked;
    if (a.cedable_now != b.cedable_now) return a.cedable_now > b.cedable_now;
    if (a.last_used_ns != b.last_used_ns) return a.last_used_ns < b.last_used_ns;
    return a.index < b.index;
}

/// The most donors one ranking holds at once: every caller's `out` buffer is far smaller (64 in the registry).
const max_donors = 256;

/// The total order donors are ranked in, keyed by position in the entry list.
const DonorPos = struct {
    fn before(entries: []const Entry, a: usize, b: usize) bool {
        // Entry position last: a duplicate caller index keeps the first-seen order the bubble sort had.
        return donorBetter(entries[a], entries[b]) or
            (entries[a].cedable_after_parked == entries[b].cedable_after_parked and
                entries[a].cedable_now == entries[b].cedable_now and
                entries[a].last_used_ns == entries[b].last_used_ns and
                entries[a].index == entries[b].index and a < b);
    }
};

/// One donor's Pass-2 sort key: remaining parked headroom (`parked_avail` desc, LRU asc, index asc) and its slot in
/// the ranked action list, so Pass 2 needs one sort and one walk instead of a per-take rescan.
const ParkedSlot = struct {
    avail: u64,
    last_used_ns: i64,
    index: usize,
    slot: usize,

    fn before(_: void, a: ParkedSlot, b: ParkedSlot) bool {
        if (a.avail != b.avail) return a.avail > b.avail;
        if (a.last_used_ns != b.last_used_ns) return a.last_used_ns < b.last_used_ns;
        if (a.index != b.index) return a.index < b.index;
        // Ranked slot last: the first donor in ranked order wins a full tie, as the scan did.
        return a.slot < b.slot;
    }
};

/// Collects the surviving `.ready` ledger donors' entry positions into `pos_stack`, best first, returning how many
/// were kept. Only the best `keep` (the caller's `out.len`) can matter, so when the stack fills the collection is
/// compacted in place to its best `keep` and goes on: the result is the exact top-`keep` of ALL `entries`, however
/// many there are. The ranking is a total order, so a dropped position can never outrank a kept one. A `keep` of
/// `max_donors` or more cannot be compacted (nothing to drop), and the donors past the first `max_donors` are ignored.
fn collectDonors(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    keep: usize,
    pos_stack: *[max_donors]usize,
) usize {
    var count: usize = 0;
    for (entries, 0..) |e, pos| {
        if (e.state != .ready or !e.is_ledger or e.cedable_after_parked == 0) continue;
        if (isExcluded(e.index, target_index)) continue;
        if (containsIndex(evicted_indices, e.index)) continue;
        if (count == pos_stack.len) {
            if (keep >= pos_stack.len) break;
            std.sort.pdq(usize, pos_stack[0..count], entries, DonorPos.before);
            count = keep;
        }
        pos_stack[count] = pos;
        count += 1;
    }
    std.sort.pdq(usize, pos_stack[0..count], entries, DonorPos.before);
    return count;
}

/// Collects and ranks surviving `.ready` ledger donors (`cedable_after_parked > 0`) into `out`,
/// returning the count written. Works cleanly for arbitrary `entries.len` without heap allocation.
pub fn rankDonors(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    out: []usize,
) usize {
    if (out.len == 0) return 0;
    // One collection pass into positions (so no `findByIndex` rescan), one sort, then the ranked indices.
    var pos_stack: [max_donors]usize = undefined;
    const count = collectDonors(entries, target_index, evicted_indices, out.len, &pos_stack);
    const n = @min(count, out.len);
    for (pos_stack[0..n], 0..) |pos, i| out[i] = entries[pos].index;
    return n;
}

/// Plans two-pass donor ceding for `want` bytes across surviving `.ready` ledger donors:
/// - Pass 1 takes idle headroom (`cedable_now`) across all ranked donors before flushing any parked state.
/// - Pass 2 takes remaining shortfall from parked headroom (`cedable_after_parked -| cedable_now`, D86) in ranked order.
/// Only donors with `total_bytes > 0` are returned in `out[0..plan.len]`.
pub fn planDonorCede(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    want: u64,
    out: []DonorAction,
) CedePlan {
    if (want == 0 or out.len == 0) return .{ .shortfall_remaining = want };

    // One collection pass into positions, one sort, then materialize the actions in ranked order: no per-step
    // rescan of `entries` (was O(E^2) through `findByIndex`).
    var pos_stack: [max_donors]usize = undefined;
    const count = collectDonors(entries, target_index, evicted_indices, out.len, &pos_stack);
    // Keep only the best `out.len` donors, as the buffer bounds.
    const n_kept = @min(count, out.len);
    const ranked = pos_stack[0..n_kept];
    for (ranked, 0..) |pos, slot| {
        const e = entries[pos];
        out[slot] = .{
            .index = e.index,
            .budget_before = e.ledger_budget,
            .budget_after = e.ledger_budget,
            .floor_bytes = e.ledger_floor,
        };
    }
    const n_donors = n_kept;

    // Pass 1: idle headroom only (no parked-state flush), in ranked donor order.
    var left = want;
    var idle_total: u64 = 0;
    for (out[0..n_donors], ranked[0..n_donors]) |*act, pos| {
        if (left == 0) break;
        const take = @min(left, entries[pos].cedable_now);
        if (take == 0) continue;
        act.idle_bytes = take;
        act.total_bytes +|= take;
        act.budget_after -|= take;
        left -= take;
        idle_total +|= take;
    }

    // Pass 2: flush parked prefix state above the seal floor for the remaining shortfall, visiting donors in
    // post-Pass-1 remaining parked order (`parked_avail` desc, LRU asc, index asc) to match
    // `model_load.cedeDonorsForLoad`'s second `collectLedgerDonors` ranking. `parked_avail` is
    // `cedable_after_parked -| cedable_now` and does not move with Pass 1, so its order is fixed: one sort, one walk.
    var pk_stack: [max_donors]ParkedSlot = undefined;
    const pk = pk_stack[0..n_donors];
    var n_avail: usize = 0;
    for (ranked[0..n_donors], 0..) |pos, slot| {
        const avail = entries[pos].cedable_after_parked -| entries[pos].cedable_now;
        if (avail == 0) continue;
        pk[n_avail] = .{
            .avail = avail,
            .last_used_ns = entries[pos].last_used_ns,
            .index = entries[pos].index,
            .slot = slot,
        };
        n_avail += 1;
    }
    std.sort.pdq(ParkedSlot, pk[0..n_avail], {}, ParkedSlot.before);
    var parked_total: u64 = 0;
    for (pk[0..n_avail]) |p| {
        if (left == 0) break;
        const take = @min(left, p.avail);
        const act = &out[p.slot];
        act.parked_bytes = take;
        act.total_bytes +|= take;
        act.budget_after -|= take;
        left -= take;
        parked_total +|= take;
    }

    // Compact to active donors (`total_bytes > 0`) preserving ranked order.
    var active: usize = 0;
    for (out[0..n_donors]) |act| {
        if (act.total_bytes == 0) continue;
        out[active] = act;
        active += 1;
    }

    return .{
        .len = active,
        .total_given = idle_total +| parked_total,
        .idle_given = idle_total,
        .parked_given = parked_total,
        .shortfall_remaining = left,
    };
}

/// Estimates how many bytes surviving ledger donors must cede for `incoming` to fit under the active ceiling
/// once `evicted_indices` are unloaded. Used by the dry-run pre-load preview (`GET /v1/models/load-preview`).
pub fn previewCedeShortfall(
    policy: Policy,
    entries: []const Entry,
    incoming: Incoming,
    evicted_indices: []const usize,
    fallback_ceiling: u64,
) u64 {
    const ceil: u64 = if (policy.mem_cap_binds_alone and policy.max_resident_mem > 0)
        policy.max_resident_mem
    else if (policy.effectiveStaticCeiling() > 0)
        policy.effectiveStaticCeiling()
    else
        fallback_ceiling;
    if (ceil == 0) return 0;

    var footprint: u64 = incoming.estimate_bytes;
    for (entries) |e| {
        switch (e.state) {
            .ready => {
                if (isExcluded(e.index, incoming.target_index)) continue;
                if (containsIndex(evicted_indices, e.index)) continue;
                if (e.is_ledger) {
                    const held = @max(e.ledger_budget, e.bytes_resident +| e.post_cede_unseen);
                    footprint +|= held;
                } else {
                    footprint +|= e.bytes_resident;
                }
            },
            .evicting => footprint +|= e.bytes_resident,
            .loading => if (!isExcluded(e.index, incoming.target_index)) {
                footprint +|= e.load_estimate;
            },
            .unloaded, .error_state => {},
        }
    }
    return footprint -| ceil;
}

/// Pure idle-eviction scan over `entries`: picks the oldest unpinned `.ready` entry whose idle elapsed time
/// (`now_ms - last_used_ms`) is at least `window_ms`, and reports the shortest remaining idle window otherwise.
pub fn scanIdleEvictable(entries: []const Entry, now_ms: i64, window_ms: i64) IdleScan {
    var best_idx: ?usize = null;
    var best_used: i64 = std.math.maxInt(i64);
    var min_rem: ?i64 = null;
    for (entries) |e| {
        if (e.state != .ready or e.pinned) continue;
        const elapsed = now_ms - e.last_used_ms;
        if (elapsed >= window_ms) {
            if (e.last_used_ms < best_used or (e.last_used_ms == best_used and (best_idx == null or e.index < best_idx.?))) {
                best_used = e.last_used_ms;
                best_idx = e.index;
            }
        } else {
            const rem = window_ms - elapsed;
            min_rem = if (min_rem) |cur| @min(cur, rem) else rem;
        }
    }
    return .{
        .victim_index = best_idx,
        .min_remaining_ms = if (best_idx != null) 0 else min_rem,
    };
}
