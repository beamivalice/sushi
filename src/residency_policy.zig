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
    idle_bytes: u64,
    /// Pass 2: budget headroom ceded after flushing parked prefix state above seal floor (D86).
    parked_bytes: u64,
    /// `idle_bytes + parked_bytes`.
    total_bytes: u64,
    budget_before: u64,
    budget_after: u64,
    floor_bytes: u64,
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
    var count: usize = 0;
    for (entries) |e| {
        if (e.state != .ready or !e.pinned or isExcluded(e.index, target_index)) continue;
        if (count >= out.len) break;
        out[count] = e.index;
        count += 1;
    }
    // Insertion sort by `(last_used_ns asc, index asc)` for deterministic API output.
    var i: usize = 1;
    while (i < count) : (i += 1) {
        const key_idx = out[i];
        const key_e = findByIndex(entries, key_idx).?;
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev_e = findByIndex(entries, out[j - 1]).?;
            if (prev_e.last_used_ns < key_e.last_used_ns or
                (prev_e.last_used_ns == key_e.last_used_ns and prev_e.index <= key_e.index)) break;
            out[j] = out[j - 1];
        }
        out[j] = key_idx;
    }
    return count;
}

fn findByIndex(entries: []const Entry, idx: usize) ?Entry {
    for (entries) |e| if (e.index == idx) return e;
    return null;
}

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

/// Convenience wrapper returning the victim's caller `Entry.index`.
pub fn pickLruVictim(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    skip_ledger: bool,
) ?usize {
    const pos = pickLruVictimPos(entries, target_index, evicted_indices, skip_ledger) orelse return null;
    return entries[pos].index;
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

/// Collects and ranks surviving `.ready` ledger donors (`cedable_after_parked > 0`) into `out`,
/// returning the count written. Works cleanly for arbitrary `entries.len` without heap allocation.
pub fn rankDonors(
    entries: []const Entry,
    target_index: ?usize,
    evicted_indices: []const usize,
    out: []usize,
) usize {
    if (out.len == 0) return 0;
    var count: usize = 0;
    for (entries) |e| {
        if (e.state != .ready or !e.is_ledger or e.cedable_after_parked == 0) continue;
        if (isExcluded(e.index, target_index)) continue;
        if (containsIndex(evicted_indices, e.index)) continue;

        if (count < out.len) {
            out[count] = e.index;
            count += 1;
            // Bubble into sorted position.
            var j = count - 1;
            while (j > 0) : (j -= 1) {
                const prev = findByIndex(entries, out[j - 1]).?;
                if (!donorBetter(e, prev)) break;
                out[j] = out[j - 1];
                out[j - 1] = e.index;
            }
        } else {
            const worst = findByIndex(entries, out[count - 1]).?;
            if (!donorBetter(e, worst)) continue;
            out[count - 1] = e.index;
            var j = count - 1;
            while (j > 0) : (j -= 1) {
                const prev = findByIndex(entries, out[j - 1]).?;
                if (!donorBetter(e, prev)) break;
                out[j] = out[j - 1];
                out[j - 1] = e.index;
            }
        }
    }
    return count;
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

    // Populate `out` in ranked donor order first (initializing zeroed actions), then run Pass 1 and Pass 2.
    var n_donors: usize = 0;
    for (entries) |e| {
        if (e.state != .ready or !e.is_ledger or e.cedable_after_parked == 0) continue;
        if (isExcluded(e.index, target_index)) continue;
        if (containsIndex(evicted_indices, e.index)) continue;

        const action: DonorAction = .{
            .index = e.index,
            .idle_bytes = 0,
            .parked_bytes = 0,
            .total_bytes = 0,
            .budget_before = e.ledger_budget,
            .budget_after = e.ledger_budget,
            .floor_bytes = e.ledger_floor,
        };
        if (n_donors < out.len) {
            out[n_donors] = action;
            n_donors += 1;
            var j = n_donors - 1;
            while (j > 0) : (j -= 1) {
                const prev = findByIndex(entries, out[j - 1].index).?;
                if (!donorBetter(e, prev)) break;
                out[j] = out[j - 1];
                out[j - 1] = action;
            }
        } else {
            const worst = findByIndex(entries, out[n_donors - 1].index).?;
            if (!donorBetter(e, worst)) continue;
            out[n_donors - 1] = action;
            var j = n_donors - 1;
            while (j > 0) : (j -= 1) {
                const prev = findByIndex(entries, out[j - 1].index).?;
                if (!donorBetter(e, prev)) break;
                out[j] = out[j - 1];
                out[j - 1] = action;
            }
        }
    }

    var left = want;
    var idle_total: u64 = 0;
    // Pass 1: idle headroom only (no parked-state flush).
    for (out[0..n_donors]) |*act| {
        if (left == 0) break;
        const e = findByIndex(entries, act.index).?;
        const take = @min(left, e.cedable_now);
        if (take == 0) continue;
        act.idle_bytes = take;
        act.total_bytes +|= take;
        act.budget_after -|= take;
        left -= take;
        idle_total +|= take;
    }

    var parked_total: u64 = 0;
    // Pass 2: flush parked prefix state above seal floor only for remaining shortfall,
    // visiting donors in post-Pass-1 remaining parked order (`parked_avail` desc, LRU asc, index asc)
    // to match `model_load.cedeDonorsForLoad`'s second `collectLedgerDonors` ranking.
    while (left > 0) {
        var best_pos: ?usize = null;
        var best_avail: u64 = 0;
        var best_lru: i128 = 0;
        var best_idx: usize = 0;
        for (out[0..n_donors], 0..) |act, pos| {
            if (act.parked_bytes > 0) continue;
            const e = findByIndex(entries, act.index).?;
            const parked_avail = e.cedable_after_parked -| e.cedable_now;
            if (parked_avail == 0) continue;
            const better = if (best_pos == null)
                true
            else if (parked_avail != best_avail)
                parked_avail > best_avail
            else if (e.last_used_ns != best_lru)
                e.last_used_ns < best_lru
            else
                e.index < best_idx;
            if (better) {
                best_pos = pos;
                best_avail = parked_avail;
                best_lru = e.last_used_ns;
                best_idx = e.index;
            }
        }
        const pos = best_pos orelse break;
        const take = @min(left, best_avail);
        out[pos].parked_bytes = take;
        out[pos].total_bytes +|= take;
        out[pos].budget_after -|= take;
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

// ── Host-Tier Unit & Stress Tests ─────────────────────────────────────────

const testing = std.testing;
const GiB: u64 = 1 << 30;

fn ledgerEntry(
    index: usize,
    bill: u64,
    budget: u64,
    floor: u64,
    committed: u64,
    parked: u64,
    last_used_ns: i64,
    pinned: bool,
) Entry {
    const post_cede_limit = @min(budget, @max(floor, committed -| parked));
    return .{
        .index = index,
        .state = .ready,
        .pinned = pinned,
        .is_ledger = true,
        .last_used_ns = last_used_ns,
        .bytes_resident = bill,
        .post_cede_unseen = post_cede_limit -| bill,
        .cedable_now = budget -| @max(floor, committed),
        .cedable_after_parked = budget -| @max(floor, committed -| parked),
        .ledger_budget = budget,
        .ledger_floor = floor,
    };
}

fn offLedgerEntry(index: usize, bytes: u64, last_used_ns: i64, pinned: bool) Entry {
    return .{
        .index = index,
        .state = .ready,
        .pinned = pinned,
        .is_ledger = false,
        .last_used_ns = last_used_ns,
        .bytes_resident = bytes,
    };
}

test "residency_policy: single-model auto cap loads alone past 80% cap while explicit cap refuses" {
    const entries = [_]Entry{};
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;

    // Auto cap (80% = 180 GiB, static ceiling = 220 GiB): sole 200 GiB off-ledger model proceeds to preflight.
    const auto_policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const auto_res = planLoad(auto_policy, totals, &entries, .{ .estimate_bytes = 200 * GiB, .on_ledger = false }, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = true } }, auto_res);

    // Explicit `--max-resident-mem 180 GiB`: sole 200 GiB model is refused.
    const explicit_policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = true,
    };
    const exp_res = planLoad(explicit_policy, totals, &entries, .{ .estimate_bytes = 200 * GiB, .on_ledger = false }, &victims);
    switch (exp_res) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.memory_cap, r.reason);
            try testing.expectEqual(180 * GiB, r.bounds.cap);
            try testing.expectEqual(@as(u64, 0), r.bounds.held);
            try testing.expectEqual(@as(usize, 0), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
}

test "residency_policy: 2-model ledger co-residence cedes idle headroom first then parked state, never below seal floor" {
    // 256 GB profile: auto cap = 180 GiB, static ceiling = 220 GiB.
    // Resident Model 0 (unbudgeted ledger): bill 55 GiB, floor 65 GiB, budget 215 GiB, parked 15 GiB, committed 75 GiB.
    // -> cedable_now = 215 - 75 = 140 GiB; cedable_after_parked = 215 - 65 = 150 GiB; post_cede_unseen = 10 GiB.
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const entries = [_]Entry{
        ledgerEntry(0, 55 * GiB, 215 * GiB, 65 * GiB, 75 * GiB, 15 * GiB, 10, false),
    };
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;
    var donors: [8]DonorAction = undefined;

    // Case 1: Incoming Model 1 (80 GiB) -> post-cede = 65 + 80 = 145 <= 220 -> 0 unloads; idle cede = 75 GiB, parked = 0.
    const inc_idle: Incoming = .{ .target_index = 1, .estimate_bytes = 80 * GiB, .on_ledger = true };
    const r1 = planLoad(policy, totals, &entries, inc_idle, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, r1);
    const short1 = previewCedeShortfall(policy, &entries, inc_idle, &.{}, 0);
    try testing.expectEqual(75 * GiB, short1);
    const c1 = planDonorCede(&entries, 1, &.{}, short1, &donors);
    try testing.expectEqual(@as(usize, 1), c1.len);
    try testing.expectEqual(75 * GiB, c1.idle_given);
    try testing.expectEqual(@as(u64, 0), c1.parked_given);
    try testing.expectEqual(@as(u64, 0), c1.shortfall_remaining);
    try testing.expectEqual(140 * GiB, donors[0].budget_after);
    try testing.expect(donors[0].budget_after >= donors[0].floor_bytes);

    // Case 2: Incoming Model 1 (150 GiB) -> post-cede = 65 + 150 = 215 <= 220 -> 0 unloads;
    // shortfall = 215 + 150 - 220 = 145 GiB -> Pass 1 takes 140 GiB idle, Pass 2 flushes 5 GiB parked!
    const inc_parked: Incoming = .{ .target_index = 1, .estimate_bytes = 150 * GiB, .on_ledger = true };
    const r2 = planLoad(policy, totals, &entries, inc_parked, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, r2);
    const short2 = previewCedeShortfall(policy, &entries, inc_parked, &.{}, 0);
    try testing.expectEqual(145 * GiB, short2);
    const c2 = planDonorCede(&entries, 1, &.{}, short2, &donors);
    try testing.expectEqual(@as(usize, 1), c2.len);
    try testing.expectEqual(140 * GiB, c2.idle_given);
    try testing.expectEqual(5 * GiB, c2.parked_given);
    try testing.expectEqual(145 * GiB, c2.total_given);
    try testing.expectEqual(70 * GiB, donors[0].budget_after);
    try testing.expect(donors[0].budget_after >= donors[0].floor_bytes);

    // Case 3: Incoming Model 1 (160 GiB) -> post-cede = 65 + 160 = 225 > 220 -> must unload Model 0, 0 cedes!
    const inc_evict: Incoming = .{ .target_index = 1, .estimate_bytes = 160 * GiB, .on_ledger = true };
    const r3 = planLoad(policy, totals, &entries, inc_evict, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, r3);
    try testing.expectEqual(@as(usize, 0), victims[0]);
    const short3 = previewCedeShortfall(policy, &entries, inc_evict, victims[0..1], 0);
    try testing.expectEqual(@as(u64, 0), short3);
    const c3 = planDonorCede(&entries, 1, victims[0..1], short3, &donors);
    try testing.expectEqual(@as(usize, 0), c3.len);
}

test "residency_policy: 3-model co-residence ranks donors largest-cedable then idle-before-parked then LRU, and enforces count cap" {
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    // Donor 0 (older, parked): bill 40, floor 50, budget 100, committed 70, parked 20 -> cedable_now=30, after_parked=50.
    // Donor 1 (newer, clean idle): bill 40, floor 50, budget 100, committed 40, parked 0 -> cedable_now=50, after_parked=50.
    const entries = [_]Entry{
        ledgerEntry(0, 40 * GiB, 100 * GiB, 50 * GiB, 70 * GiB, 20 * GiB, 10, false),
        ledgerEntry(1, 40 * GiB, 100 * GiB, 50 * GiB, 40 * GiB, 0, 20, false),
    };
    const totals = Totals.fromEntries(&entries);
    var victims: [8]usize = undefined;
    var donors: [8]DonorAction = undefined;

    // Incoming Model 2 (70 GiB): post-cede = 50 + 50 + 70 = 170 <= 220, count = 3 <= 3 -> 0 unloads!
    // Without ceding: 100 + 100 + 70 = 270 > 220 -> shortfall = 50 GiB.
    // Donor 1 ties Donor 0 on cedable_after_parked (50 GiB) but wins on cedable_now (50 vs 30), so Pass 1 takes
    // all 50 GiB from Donor 1's idle room with ZERO parked-state flush on Donor 0!
    const inc: Incoming = .{ .target_index = 2, .estimate_bytes = 70 * GiB, .on_ledger = true };
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, planLoad(policy, totals, &entries, inc, &victims));
    const shortfall = previewCedeShortfall(policy, &entries, inc, &.{}, 0);
    try testing.expectEqual(50 * GiB, shortfall);
    const cede = planDonorCede(&entries, 2, &.{}, shortfall, &donors);
    try testing.expectEqual(@as(usize, 1), cede.len);
    try testing.expectEqual(@as(usize, 1), donors[0].index);
    try testing.expectEqual(50 * GiB, donors[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), donors[0].parked_bytes);

    // If shortfall is 90 GiB (incoming 110 GiB): Pass 1 takes 50 from Donor 1 + 30 from Donor 0 (idle = 80),
    // then Pass 2 takes 10 parked from Donor 0 (parked = 10, total = 90).
    const inc_big: Incoming = .{ .target_index = 2, .estimate_bytes = 110 * GiB, .on_ledger = true };
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 0, .loads_alone = false } }, planLoad(policy, totals, &entries, inc_big, &victims));
    const cede_big = planDonorCede(&entries, 2, &.{}, previewCedeShortfall(policy, &entries, inc_big, &.{}, 0), &donors);
    try testing.expectEqual(@as(usize, 2), cede_big.len);
    try testing.expectEqual(@as(usize, 1), donors[0].index);
    try testing.expectEqual(50 * GiB, donors[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), donors[0].parked_bytes);
    try testing.expectEqual(@as(usize, 0), donors[1].index);
    try testing.expectEqual(30 * GiB, donors[1].idle_bytes);
    try testing.expectEqual(10 * GiB, donors[1].parked_bytes);
    try testing.expectEqual(@as(u64, 0), cede_big.shortfall_remaining);

    // With max_resident_models = 2, count cap evicts LRU Donor 0 (last_used_ns=10) and keeps Donor 1!
    var cap2 = policy;
    cap2.max_resident_models = 2;
    const r_cap2 = planLoad(cap2, totals, &entries, inc_big, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, r_cap2);
    try testing.expectEqual(@as(usize, 0), victims[0]);
    // After evicting Donor 0, Donor 1 (budget 100) + incoming 110 = 210 <= 220 -> 0 cede needed!
    try testing.expectEqual(@as(u64, 0), previewCedeShortfall(cap2, &entries, inc_big, victims[0..1], 0));
}

test "residency_policy: pinned active-request protection distinguishes memory_cap from count_cap accurately" {
    var victims: [8]usize = undefined;
    var pinned_buf: [8]usize = undefined;

    // 2 models resident under max_resident_models = 2: Model 0 is pinned (80 GiB), Model 1 is idle (10 GiB).
    // Incoming Model 2 needs 50 GiB under explicit 100 GiB cap: evicting idle Model 1 satisfies count_cap (2 <= 2),
    // but 80 + 50 = 130 > 100 fails on memory_cap because Model 0 is pinned!
    const policy: Policy = .{
        .max_resident_models = 2,
        .max_resident_mem = 100 * GiB,
        .mem_cap_binds_alone = true,
    };
    const entries = [_]Entry{
        offLedgerEntry(0, 80 * GiB, 5, true),
        offLedgerEntry(1, 10 * GiB, 10, false),
    };
    const res = planLoad(policy, Totals.fromEntries(&entries), &entries, .{ .target_index = 2, .estimate_bytes = 50 * GiB }, &victims);
    switch (res) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.memory_cap, r.reason);
            try testing.expectEqual(100 * GiB, r.bounds.cap);
            try testing.expectEqual(90 * GiB, r.bounds.held);
            try testing.expectEqual(@as(usize, 1), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
    const n_pin = collectPinnedBlockers(&entries, 2, &pinned_buf);
    try testing.expectEqual(@as(usize, 1), n_pin);
    try testing.expectEqual(@as(usize, 0), pinned_buf[0]);

    // When BOTH models are pinned under max_resident_models = 2, count_cap itself fails first!
    const both_pinned = [_]Entry{
        offLedgerEntry(0, 20 * GiB, 5, true),
        offLedgerEntry(1, 20 * GiB, 10, true),
    };
    const res_cnt = planLoad(policy, Totals.fromEntries(&both_pinned), &both_pinned, .{ .target_index = 2, .estimate_bytes = 20 * GiB }, &victims);
    switch (res_cnt) {
        .refuse => |r| {
            try testing.expectEqual(RefusalReason.count_cap, r.reason);
            try testing.expectEqual(@as(usize, 2), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
}

test "residency_policy: mixed ledger and off-ledger under auto cap prefers off-ledger victim when only non-ledger cap trips" {
    const policy: Policy = .{
        .max_resident_models = 4,
        .max_resident_mem = 96 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 160 * GiB,
    };
    // Older ledger model (40 GiB floor, last_used=1) + newer off-ledger model (60 GiB, last_used=2).
    // Incoming off-ledger model (50 GiB): total = 40 + 60 + 50 = 150 <= 160 static ceiling,
    // but non_ledger = 60 + 50 = 110 > 96 auto cap -> MUST evict off-ledger Model 1, keeping older ledger Model 0!
    const entries = [_]Entry{
        ledgerEntry(0, 35 * GiB, 80 * GiB, 40 * GiB, 35 * GiB, 0, 1, false),
        offLedgerEntry(1, 60 * GiB, 2, false),
    };
    var victims: [8]usize = undefined;
    const res = planLoad(policy, Totals.fromEntries(&entries), &entries, .{ .target_index = 2, .estimate_bytes = 50 * GiB, .on_ledger = false }, &victims);
    try testing.expectEqual(PlanOutcome{ .admit = .{ .victims_len = 1, .loads_alone = false } }, res);
    try testing.expectEqual(@as(usize, 1), victims[0]);
}

test "residency_policy: scanIdleEvictable selects oldest expired unpinned entry and computes exact next wake delay" {
    const entries = [_]Entry{
        .{ .index = 0, .state = .ready, .pinned = true, .last_used_ms = 100 }, // expired, but pinned -> skip
        .{ .index = 1, .state = .ready, .pinned = false, .last_used_ms = 900 }, // 100 ms remaining
        .{ .index = 2, .state = .ready, .pinned = false, .last_used_ms = 800 }, // 0 ms remaining -> due!
        .{ .index = 3, .state = .ready, .pinned = false, .last_used_ms = 750 }, // older due -> wins!
        .{ .index = 4, .state = .unloaded, .pinned = false, .last_used_ms = 1 }, // unloaded -> skip
    };
    const due = scanIdleEvictable(&entries, 1000, 200);
    try testing.expectEqual(@as(?usize, 3), due.victim_index);
    try testing.expectEqual(@as(?i64, 0), due.min_remaining_ms);

    const waiting = scanIdleEvictable(&entries, 950, 250);
    try testing.expectEqual(@as(?usize, null), waiting.victim_index);
    try testing.expectEqual(@as(?i64, 50), waiting.min_remaining_ms);

    const all_pinned = [_]Entry{.{ .index = 0, .state = .ready, .pinned = true, .last_used_ms = 100 }};
    const empty = scanIdleEvictable(&all_pinned, 10_000, 100);
    try testing.expectEqual(@as(?usize, null), empty.victim_index);
    try testing.expectEqual(@as(?i64, null), empty.min_remaining_ms);
}

test "residency_policy: deterministic 256 GB multi-model co-residence stress preserves all caps, floors, pins, and rollback parity" {
    // Models a 6-pack fleet on a 256 GB machine (auto cap = 180 GiB, static ceiling = 220 GiB, max_resident_models = 3).
    const policy: Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 180 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 220 * GiB,
    };
    const Spec = struct { bill: u64, floor: u64, is_ledger: bool };
    const specs = [_]Spec{
        .{ .bill = 52 * GiB, .floor = 62 * GiB, .is_ledger = true }, // medium ledger pack A
        .{ .bill = 58 * GiB, .floor = 68 * GiB, .is_ledger = true }, // medium ledger pack B
        .{ .bill = 76 * GiB, .floor = 88 * GiB, .is_ledger = true }, // large ledger pack C
        .{ .bill = 105 * GiB, .floor = 120 * GiB, .is_ledger = true }, // XL ledger pack D
        .{ .bill = 38 * GiB, .floor = 38 * GiB, .is_ledger = false }, // small off-ledger pack E
        .{ .bill = 95 * GiB, .floor = 95 * GiB, .is_ledger = false }, // medium off-ledger pack F
    };

    const SimModel = struct {
        state: State = .unloaded,
        pinned: bool = false,
        last_used_ns: i64 = 0,
        last_used_ms: i64 = 0,
        budget: u64 = 0,
        committed: u64 = 0,
        parked: u64 = 0,
    };

    var fleet: [specs.len]SimModel = @splat(.{});
    var prng = std.Random.DefaultPrng.init(0x5051_256B_0006);
    const rand = prng.random();
    var lru_clock: i64 = 1;
    var now_ms: i64 = 1000;

    const buildEntries = struct {
        fn run(fl: *const [specs.len]SimModel, out: *[specs.len]Entry) void {
            for (fl, specs, 0..) |m, sp, i| {
                if (m.state == .ready and sp.is_ledger) {
                    out[i] = ledgerEntry(i, sp.bill, m.budget, sp.floor, m.committed, m.parked, m.last_used_ns, m.pinned);
                    out[i].last_used_ms = m.last_used_ms;
                } else if (m.state == .ready) {
                    out[i] = offLedgerEntry(i, sp.bill, m.last_used_ns, m.pinned);
                    out[i].last_used_ms = m.last_used_ms;
                } else {
                    out[i] = .{ .index = i, .state = m.state, .is_ledger = sp.is_ledger };
                }
            }
        }
    }.run;

    var round: usize = 0;
    while (round < 600) : (round += 1) {
        now_ms += rand.intRangeAtMost(i64, 5, 250);
        const action = rand.intRangeAtMost(u8, 0, 9);
        const idx = rand.uintLessThan(usize, specs.len);

        if (action <= 4) {
            // Attempt to load model `idx` if unloaded.
            if (fleet[idx].state == .ready) {
                // Touch (use & release).
                lru_clock += 1;
                fleet[idx].last_used_ns = lru_clock;
                fleet[idx].last_used_ms = now_ms;
                // Optionally grow parked prefix cache within ledger budget.
                if (specs[idx].is_ledger and !fleet[idx].pinned) {
                    const room = fleet[idx].budget -| fleet[idx].committed;
                    const add_park = @min(room, rand.intRangeAtMost(u64, 0, 12) * GiB);
                    fleet[idx].parked += add_park;
                    fleet[idx].committed += add_park;
                }
            } else {
                var snap: [specs.len]Entry = undefined;
                buildEntries(&fleet, &snap);
                const totals = Totals.fromEntries(&snap);
                const inc: Incoming = .{
                    .target_index = idx,
                    .estimate_bytes = specs[idx].floor,
                    .on_ledger = specs[idx].is_ledger,
                    .already_reserved = false,
                };
                var victims: [specs.len]usize = undefined;
                const plan = planLoad(policy, totals, &snap, inc, &victims);

                switch (plan) {
                    .refuse => |r| {
                        // Pinned protection invariant: refusal only happens when pinned models block or explicit cap hit.
                        try testing.expect(r.pinned_count > 0 or policy.mem_cap_binds_alone);
                    },
                    .admit => |ad| {
                        // Invariant: no pinned model may EVER be selected as a victim.
                        for (victims[0..ad.victims_len]) |v_idx| {
                            try testing.expect(!fleet[v_idx].pinned);
                            try testing.expectEqual(State.ready, fleet[v_idx].state);
                        }

                        // Compute donor cedes on surviving ledger donors before mutating.
                        const shortfall = previewCedeShortfall(policy, &snap, inc, victims[0..ad.victims_len], 0);
                        var cede_buf: [specs.len]DonorAction = undefined;
                        const cede_plan = planDonorCede(&snap, idx, victims[0..ad.victims_len], shortfall, &cede_buf);

                        // Simulate occasional pre-seal rollback (15% of loads): donor budgets must restore bit-exactly.
                        const simulate_rollback = (round % 7 == 0);
                        if (simulate_rollback) {
                            var saved_budgets: [specs.len]u64 = undefined;
                            for (fleet, 0..) |m, k| saved_budgets[k] = m.budget;
                            for (cede_buf[0..cede_plan.len]) |act| {
                                fleet[act.index].budget -= act.total_bytes;
                                try testing.expect(fleet[act.index].budget >= specs[act.index].floor);
                            }
                            // Rollback restores exact pre-cede budgets.
                            for (cede_buf[0..cede_plan.len]) |act| {
                                fleet[act.index].budget += act.total_bytes;
                            }
                            for (fleet, 0..) |m, k| try testing.expectEqual(saved_budgets[k], m.budget);
                        } else {
                            // Commit evictions.
                            for (victims[0..ad.victims_len]) |v_idx| {
                                fleet[v_idx] = .{};
                            }
                            // Commit donor cedes (flushing parked bytes first if Pass 2 ran).
                            for (cede_buf[0..cede_plan.len]) |act| {
                                const d = &fleet[act.index];
                                if (act.parked_bytes > 0) {
                                    const drop = @min(d.parked, act.parked_bytes);
                                    d.parked -= drop;
                                    d.committed -= drop;
                                }
                                try testing.expectEqual(d.budget - act.total_bytes, act.budget_after);
                                d.budget = act.budget_after;
                                try testing.expect(d.budget >= specs[act.index].floor);
                                try testing.expect(d.budget >= d.committed);
                            }
                            // Admit target model with remaining room under static ceiling.
                            var held_after: u64 = 0;
                            for (fleet, specs, 0..) |m, sp, k| {
                                if (k == idx or m.state != .ready) continue;
                                held_after +|= if (sp.is_ledger) m.budget else sp.bill;
                            }
                            lru_clock += 1;
                            fleet[idx] = .{
                                .state = .ready,
                                .pinned = false,
                                .last_used_ns = lru_clock,
                                .last_used_ms = now_ms,
                                .budget = if (specs[idx].is_ledger) @max(specs[idx].floor, policy.static_ceiling_bytes -| held_after) else 0,
                                .committed = if (specs[idx].is_ledger) specs[idx].bill else 0,
                                .parked = 0,
                            };
                        }
                    },
                }
            }
        } else if (action <= 6) {
            // Toggle pin (simulate request start / completion) on a ready model.
            if (fleet[idx].state == .ready) {
                fleet[idx].pinned = !fleet[idx].pinned;
                if (!fleet[idx].pinned) {
                    lru_clock += 1;
                    fleet[idx].last_used_ns = lru_clock;
                    fleet[idx].last_used_ms = now_ms;
                }
            }
        } else if (action == 7) {
            // Explicit unload of an idle model.
            if (fleet[idx].state == .ready and !fleet[idx].pinned) {
                fleet[idx] = .{};
            }
        } else {
            // Periodic idle-eviction sweep (window = 1500 ms).
            var snap: [specs.len]Entry = undefined;
            buildEntries(&fleet, &snap);
            const scan = scanIdleEvictable(&snap, now_ms, 1500);
            if (scan.victim_index) |v_idx| {
                try testing.expect(!fleet[v_idx].pinned);
                try testing.expect(now_ms - fleet[v_idx].last_used_ms >= 1500);
                fleet[v_idx] = .{};
            }
        }

        // Global invariants checked after EVERY single step.
        var ready_count: u32 = 0;
        var post_cede_total: u64 = 0;
        var nl_total: u64 = 0;
        for (fleet, specs) |m, sp| {
            if (m.state != .ready) continue;
            ready_count += 1;
            if (sp.is_ledger) {
                try testing.expect(m.budget >= sp.floor);
                try testing.expect(m.budget >= m.committed);
                try testing.expect(m.committed >= m.parked);
                post_cede_total +|= @min(m.budget, @max(sp.floor, m.committed -| m.parked));
            } else {
                post_cede_total +|= sp.bill;
                nl_total +|= sp.bill;
            }
        }
        try testing.expect(ready_count <= policy.max_resident_models);
        if (ready_count > 1) {
            try testing.expect(post_cede_total <= policy.static_ceiling_bytes);
            try testing.expect(nl_total <= policy.max_resident_mem);
        }
    }
}

test "residency_policy: planDonorCede Pass-2 ranks by post-Pass-1 remaining parked headroom matching runtime" {
    // Donor A: idle=100, parked=10 (total cedable=110 -> ranked first in Pass 1).
    // Donor B: idle=0, parked=50 (total cedable=50 -> ranked second in Pass 1, but first in Pass 2 after A's idle is gone).
    const entries = [_]Entry{
        .{
            .index = 0,
            .state = .ready,
            .last_used_ns = 10,
            .is_ledger = true,
            .ledger_budget = 210,
            .ledger_floor = 100,
            .cedable_now = 100,
            .cedable_after_parked = 110,
        },
        .{
            .index = 1,
            .state = .ready,
            .last_used_ns = 20,
            .is_ledger = true,
            .ledger_budget = 150,
            .ledger_floor = 100,
            .cedable_now = 0,
            .cedable_after_parked = 50,
        },
    };
    var out: [4]DonorAction = undefined;

    // Shortfall 120: Pass 1 takes 100 idle from A; Pass 2 takes 20 parked from B ONLY (leaving A's parked untouched).
    const plan120 = planDonorCede(&entries, null, &.{}, 120, &out);
    try testing.expectEqual(@as(usize, 2), plan120.len);
    try testing.expectEqual(@as(u64, 120), plan120.total_given);
    try testing.expectEqual(@as(u64, 100), plan120.idle_given);
    try testing.expectEqual(@as(u64, 20), plan120.parked_given);
    try testing.expectEqual(@as(u64, 0), plan120.shortfall_remaining);
    try testing.expectEqual(@as(usize, 0), out[0].index);
    try testing.expectEqual(@as(u64, 100), out[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 100), out[0].total_bytes);
    try testing.expectEqual(@as(usize, 1), out[1].index);
    try testing.expectEqual(@as(u64, 0), out[1].idle_bytes);
    try testing.expectEqual(@as(u64, 20), out[1].parked_bytes);
    try testing.expectEqual(@as(u64, 20), out[1].total_bytes);

    // Shortfall 155: Pass 1 takes 100 idle from A; Pass 2 drains all 50 parked from B, then 5 parked from A.
    const plan155 = planDonorCede(&entries, null, &.{}, 155, &out);
    try testing.expectEqual(@as(usize, 2), plan155.len);
    try testing.expectEqual(@as(u64, 155), plan155.total_given);
    try testing.expectEqual(@as(u64, 100), plan155.idle_given);
    try testing.expectEqual(@as(u64, 55), plan155.parked_given);
    try testing.expectEqual(@as(u64, 0), plan155.shortfall_remaining);
    try testing.expectEqual(@as(u64, 100), out[0].idle_bytes);
    try testing.expectEqual(@as(u64, 5), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 50), out[1].parked_bytes);

    // Equal post-Pass-1 parked_avail ties break by LRU ascending (older last_used_ns flushed first).
    const tied = [_]Entry{
        .{
            .index = 0,
            .state = .ready,
            .last_used_ns = 90,
            .is_ledger = true,
            .ledger_budget = 220,
            .ledger_floor = 100,
            .cedable_now = 100,
            .cedable_after_parked = 120,
        },
        .{
            .index = 1,
            .state = .ready,
            .last_used_ns = 10,
            .is_ledger = true,
            .ledger_budget = 120,
            .ledger_floor = 100,
            .cedable_now = 0,
            .cedable_after_parked = 20,
        },
    };
    const plan_tie = planDonorCede(&tied, null, &.{}, 110, &out);
    try testing.expectEqual(@as(u64, 100), plan_tie.idle_given);
    try testing.expectEqual(@as(u64, 10), plan_tie.parked_given);
    try testing.expectEqual(@as(u64, 0), out[0].parked_bytes);
    try testing.expectEqual(@as(u64, 10), out[1].parked_bytes);
}
